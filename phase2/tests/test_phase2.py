"""Phase 2 tests. Real-snapshot tests skip if the Phase 1 snapshot is absent.

Run:  python -m pytest tests -q
"""

import copy
import json
import math
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
P2 = os.path.dirname(HERE)
sys.path.insert(0, P2)

from phase2_data import (SNAPSHOT_PATH, NODE_INDEX_PATH, EncGraph, NodeFeaturizer, SnapshotError,
                         TripleIndex, build_enc_graph, chronological_split, delta_t_hours, load_tkg,
                         threshold_policy, validate_snapshot)
from ranking import (TypedNodeSampler, filtered_rank, metrics_from_ranks, random_baseline,
                     rank_queries, sample_negatives)
from tgn_model import ConfidenceWeightedTGN
import train_tgn
import zero_day_test

HAVE_SNAPSHOT = os.path.exists(SNAPSHOT_PATH) and os.path.exists(NODE_INDEX_PATH)
needs_snapshot = pytest.mark.skipif(not HAVE_SNAPSHOT, reason="Phase 1 snapshot not present")


@pytest.fixture(scope="module")
def tkg():
    return load_tkg(verbose=False)


@pytest.fixture(scope="module")
def raw():
    return torch.load(SNAPSHOT_PATH, map_location="cpu", weights_only=False)


@pytest.fixture(scope="module")
def node_index():
    with open(NODE_INDEX_PATH, encoding="utf-8") as f:
        return json.load(f)


# ── alignment (findings 1, 2, 3, 4) ───────────────────────────────────────────

@needs_snapshot
def test_snapshot_passes_validation(raw, node_index):
    validate_snapshot(raw, node_index)


@needs_snapshot
def test_threshold_weight_taken_from_snapshot_and_matches_policy(tkg):
    pol = threshold_policy(tkg.edge_attr[:, 0]).float()
    assert torch.allclose(pol, tkg.threshold_weight, atol=1e-6)
    assert tkg.threshold_weight.shape[0] == tkg.num_edges


@needs_snapshot
def test_positional_jsonl_read_would_be_misaligned(tkg):
    """The audited loader (JSONL EDGE lines by position) disagrees with the snapshot."""
    path = os.path.join(os.path.dirname(SNAPSHOT_PATH), "tkg_mutations.jsonl")
    if not os.path.exists(path):
        pytest.skip("mutation log absent")
    w = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("type") == "EDGE":
                w.append(float(r.get("threshold_weight", 1.0)))
    assert len(w) != tkg.num_edges
    wp = torch.tensor((w + [1.0] * tkg.num_edges)[:tkg.num_edges])
    assert int(((wp - tkg.threshold_weight).abs() > 1e-6).sum()) > 0


@needs_snapshot
def test_misaligned_threshold_weight_is_rejected(raw, node_index):
    bad = copy.copy(raw)
    bad.threshold_weight = torch.roll(raw.threshold_weight, 1)
    with pytest.raises(SnapshotError):
        validate_snapshot(bad, node_index)


@needs_snapshot
def test_truncated_edge_field_is_rejected(raw, node_index):
    bad = copy.copy(raw)
    bad.edge_type = raw.edge_type[:-1]
    with pytest.raises(SnapshotError):
        validate_snapshot(bad, node_index)


@needs_snapshot
def test_relation_ids_are_true_edge_types(tkg, raw):
    assert tkg.num_relations == len(raw.relation_map) == 18
    assert torch.equal(tkg.edge_type, raw.edge_type)


@needs_snapshot
def test_node_ids_order_checked(raw, node_index):
    keys = list(node_index.keys())
    shuffled = {k: node_index[k] for k in [keys[1], keys[0]] + keys[2:]}
    with pytest.raises(SnapshotError):
        validate_snapshot(raw, shuffled)


@needs_snapshot
def test_delta_t_is_real_and_varies(tkg):
    sp = chronological_split(tkg)
    dt = delta_t_hours(tkg.edge_time[sp.train_idx], sp.t_split)
    assert float(dt.min()) == 0.0 and float(dt.max()) > 100.0
    assert torch.unique(dt).numel() > 100


# ── temporal split (finding 5) ────────────────────────────────────────────────

@needs_snapshot
def test_split_is_chronological(tkg):
    sp = chronological_split(tkg, 0.15)
    assert float(tkg.edge_time[sp.train_idx].max()) <= float(tkg.edge_time[sp.val_idx].min())
    assert sp.train_idx.numel() + sp.val_idx.numel() == tkg.num_edges
    assert abs(sp.val_idx.numel() / tkg.num_edges - 0.15) < 0.01
    assert sp.info["val_mitre"] + sp.info["val_other"] == sp.val_idx.numel()


# ── model (findings 6, 9, 3, 2) ──────────────────────────────────────────────

def _toy(n=30, e=120, R=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    ei = torch.randint(0, n, (2, e), generator=g)
    ea = torch.stack([0.5 + 0.5 * torch.rand(e, generator=g), torch.full((e,), 0.7),
                      torch.rand(e, generator=g)], 1)
    tw = threshold_policy(ea[:, 0]).float()
    et = torch.randint(0, R, (e,), generator=g)
    tm = torch.sort(torch.rand(e, generator=g, dtype=torch.float64) * 1e6).values
    graph = build_enc_graph(ei, ea, tw, et, tm, 1e6, R)
    return graph, torch.rand(n, 16, generator=g), R


def test_zero_weight_equals_no_edges():
    g, x, R = _toy()
    torch.manual_seed(0)
    m = ConfidenceWeightedTGN(16, R).eval()
    zero = EncGraph(g.edge_index, g.edge_attr, torch.zeros_like(g.threshold_weight), g.rel_dir, g.dt_hours)
    empty = EncGraph(g.edge_index[:, :0], g.edge_attr[:0], g.threshold_weight[:0], g.rel_dir[:0], g.dt_hours[:0])
    with torch.no_grad():
        # the degree input is a separate (structural) channel; switch it off so only
        # message passing differs between the two graphs
        m.deg_in.weight.zero_(); m.deg_in.bias.zero_()
        h0, he, hf = m.encode(x, zero), m.encode(x, empty), m.encode(x, g)
    assert torch.allclose(h0, he, atol=1e-5)
    assert (hf - he).abs().mean() > 1e-3
    # and at the layer level, with no change to the model
    conv = m.convs[0]
    hin = torch.randn(x.shape[0], 128)
    e = torch.randn(g.edge_index.shape[1], 64)
    with torch.no_grad():
        a = conv(hin, g.edge_index, e, torch.zeros(g.edge_index.shape[1]))
        b = conv(hin, g.edge_index[:, :0], e[:0], torch.zeros(0))
    assert torch.allclose(a, b, atol=1e-6)


def test_confidence_weight_scales_message_monotonically():
    g, x, R = _toy()
    torch.manual_seed(0)
    m = ConfidenceWeightedTGN(16, R).eval()

    def enc(scale):
        return m.encode(x, EncGraph(g.edge_index, g.edge_attr, g.threshold_weight * scale, g.rel_dir, g.dt_hours))
    with torch.no_grad():
        base = enc(0.0)                     # same graph, all messages switched off
        ds = [float((enc(s) - base).abs().mean()) for s in (0.1, 0.5, 1.0)]
    assert 0 < ds[0] < ds[1] < ds[2]


def test_composite_weight_components():
    g, x, R = _toy()
    m = ConfidenceWeightedTGN(16, R)
    t = m.edge_terms(g)
    assert torch.allclose(t["w"], t["c_nlp"] * t["a"] * t["tau"] * t["w_thr"])
    assert float(t["tau"].min()) < float(t["tau"].max())   # time actually varies tau


def test_temporal_importance_decreases_with_age():
    m = ConfidenceWeightedTGN(16, 3)
    tau = m.weight.temporal(torch.tensor([0.0, 10.0, 100.0, 1000.0]))
    assert bool((tau[1:] <= tau[:-1]).all()) and float(tau[-1]) < float(tau[0])


def test_unseen_node_gets_content_representation():
    fz = NodeFeaturizer(["MAL", "TOOL"])
    X = fz(["WannaCry ransomware", "Brand new loader", "Brand new loader"], ["MAL", "TOOL", "TOOL"])
    assert X[1].abs().sum() > 0
    assert torch.equal(X[1], X[2])          # depends only on name+type, not on index
    assert not torch.equal(X[0], X[1])


def test_relation_ids_change_scores():
    torch.manual_seed(0)
    m = ConfidenceWeightedTGN(16, 4).eval()
    h = torch.randn(5, 128)
    s0 = m.decoder(h[:2], torch.tensor([0, 0]), h[2:4])
    s1 = m.decoder(h[:2], torch.tensor([1, 1]), h[2:4])
    assert not torch.allclose(s0, s1)
    m2 = ConfidenceWeightedTGN(16, 4, use_relations=False).eval()
    a = m2.decoder(h[:2], torch.tensor([0, 0]), h[2:4])
    b = m2.decoder(h[:2], torch.tensor([3, 3]), h[2:4])
    assert torch.allclose(a, b)             # ablation really ignores relations


# ── masking and negatives (findings 7, 8) ────────────────────────────────────

def test_batches_cover_all_edges_once_and_keep_groups_together():
    groups = torch.tensor([0, 0, 1, 2, 2, 2, 3, 4, 4, 5])
    gen = torch.Generator().manual_seed(0)
    batches = list(train_tgn.make_batches(groups, 3, gen, True))
    allidx = torch.cat(batches).sort().values
    assert torch.equal(allidx, torch.arange(10))
    for b in batches:
        for gid in torch.unique(groups[b]).tolist():
            assert set(torch.nonzero(groups == gid).flatten().tolist()) <= set(b.tolist())


def test_supervised_edges_are_masked_from_message_graph(monkeypatch):
    """Every encode() call during training must not contain the batch's own edges."""
    n, e, R = 40, 200, 3
    g = torch.Generator().manual_seed(1)
    ei = torch.randint(0, n, (2, e), generator=g)
    seen = []
    orig = ConfidenceWeightedTGN.encode

    def spy(self, x, graph):
        if self.training:
            fwd = graph.rel_dir < self.num_relations
            seen.append(({tuple(p) for p in graph.edge_index[:, fwd].T.tolist()},
                         {tuple(p) for p in graph.edge_index[:, ~fwd].flip(0).T.tolist()}))
        return orig(self, x, graph)
    monkeypatch.setattr(ConfidenceWeightedTGN, "encode", spy)
    batches_seen = []
    orig_mb = train_tgn.make_batches

    def mb(*a, **k):
        for b in orig_mb(*a, **k):
            batches_seen.append(b)
            yield b
    monkeypatch.setattr(train_tgn, "make_batches", mb)
    tk = _toy_tkg(n, e, R, seed=1)
    cfg = train_tgn.TrainConfig(epochs=1, batch_size=50, select_size=10, hidden_dim=32, edge_emb_dim=16,
                                feat_dropout=0.0)
    split, fz, X, known, sel, rep = train_tgn.prepare(tk, cfg, 0)
    train_tgn.train_model(tk, X, fz, cfg, split.train_idx, sel, split.t_split, known, 0, torch.device("cpu"))
    assert len(seen) == len(batches_seen) > 0
    tr_ei = tk.edge_index[:, split.train_idx]
    for b, (fwd_edges, rev_edges) in zip(batches_seen, seen):
        for j in b.tolist():
            # the positive's position was removed; a duplicate (h,t) at another position may remain
            dup = int(((tr_ei[0] == tr_ei[0, j]) & (tr_ei[1] == tr_ei[1, j])).sum())
            if dup == 1:
                pair = (int(tr_ei[0, j]), int(tr_ei[1, j]))
                assert pair not in fwd_edges and pair not in rev_edges


def _toy_tkg(n, e, R, seed=0):
    from phase2_data import TKG
    g = torch.Generator().manual_seed(seed)
    ei = torch.randint(0, n, (2, e), generator=g)
    c = 0.5 + 0.5 * torch.rand(e, generator=g)
    ea = torch.stack([c, torch.full((e,), 0.7), torch.rand(e, generator=g)], 1)
    labels = ["A" if i % 2 else "B" for i in range(n)]
    return TKG(num_nodes=n, edge_index=ei, edge_attr=ea, threshold_weight=threshold_policy(c).float(),
               edge_type=torch.randint(0, R, (e,), generator=g),
               edge_time=torch.arange(e, dtype=torch.float64) * 3600, edge_source=torch.ones(e, dtype=torch.long),
               edge_time_simulated=torch.ones(e, dtype=torch.bool), edge_group=torch.arange(e) // 3,
               node_ids=[f"n{i}" for i in range(n)], node_labels=labels, node_names=[f"node {i}" for i in range(n)],
               relation_map={f"r{i}": i for i in range(R)}, source_map={"mitre-attack": 0, "tire": 1},
               reference_time=float(e * 3600), lambda_decay=0.01)


def test_negatives_are_filtered_and_typed():
    n, R = 20, 2
    types = torch.tensor([i % 2 for i in range(n)])
    sampler = TypedNodeSampler(types)
    heads = torch.tensor([0, 2, 4]); rels = torch.tensor([0, 1, 0]); tails = torch.tensor([1, 3, 5])
    known = TripleIndex(torch.arange(n), torch.zeros(n, dtype=torch.long), (torch.arange(n) + 1) % n, n, R)
    gen = torch.Generator().manual_seed(0)
    neg = sample_negatives(heads, rels, tails, 64, sampler, known, gen, hard_frac=1.0)
    # hard negatives keep the type of the replaced entity
    rt = neg["replace_tail"]
    assert bool((types[neg["tails"][rt]] == types[tails.view(3, 1).expand(3, 64)[rt]]).all())
    assert bool((types[neg["heads"][~rt]] == types[heads.view(3, 1).expand(3, 64)[~rt]]).all())
    # every corruption that is a known triple is marked invalid
    is_true = known.contains(neg["heads"].reshape(-1), rels.view(3, 1).expand(3, 64).reshape(-1),
                             neg["tails"].reshape(-1)).view(3, 64)
    assert not bool((is_true & neg["valid"]).any())


def test_full_softmax_loss_masks_other_true_answers():
    torch.manual_seed(0)
    m = ConfidenceWeightedTGN(8, 2)
    h = torch.randn(6, 128)
    known = TripleIndex(torch.tensor([0, 0]), torch.tensor([0, 0]), torch.tensor([1, 2]), 6, 2)
    loss, valid = train_tgn.full_softmax_loss(m, h, torch.tensor([0]), torch.tensor([0]), torch.tensor([1]),
                                              known, torch.device("cpu"))
    assert torch.isfinite(loss) and valid < 1.0


# ── metrics (findings 10, 11) ─────────────────────────────────────────────────

def test_metric_math():
    ranks = torch.tensor([1.0, 2.0, 10.0, 11.0])
    m = metrics_from_ranks(ranks)
    assert math.isclose(m["mrr"], (1 + 0.5 + 0.1 + 1 / 11) / 4)
    assert m["hits_at_1"] == 0.25 and m["hits_at_5"] == 0.5 and m["hits_at_10"] == 0.75


def test_filtered_rank_and_ties():
    scores = torch.tensor([[0.9, 0.5, 0.8, 0.5]])
    r = filtered_rank(scores, torch.tensor([1]), torch.tensor([[True, False, False, False]]))
    # col0 filtered; col2 greater; col3 tie -> 1 + 1 + 0.5
    assert float(r["rank"]) == 2.5 and float(r["n_candidates"]) == 3
    const = filtered_rank(torch.zeros(1, 101), torch.tensor([0]), torch.zeros(1, 101, dtype=torch.bool))
    assert float(const["rank"]) == 51.0       # a constant scorer is not rank 1


def test_old_protocol_hits_at_10_is_trivial_and_new_one_is_not():
    """1 pos vs 1 neg can never miss the top 10; vs all nodes a random scorer gets ~10/N."""
    g = torch.Generator().manual_seed(0)
    N = 1000
    hits_old = []
    for _ in range(200):
        s = torch.rand(2, generator=g)
        hits_old.append(int((s >= s[0]).sum()) <= 10)
    assert all(hits_old)
    scores = torch.rand(200, N, generator=g)
    r = filtered_rank(scores, torch.zeros(200, dtype=torch.long), torch.zeros(200, N, dtype=torch.bool))
    assert metrics_from_ranks(r["rank"])["hits_at_10"] < 0.05
    rb = random_baseline(torch.tensor([11.0]))
    assert math.isclose(rb["random_hits_at_10"], 10 / 11)


def test_rank_queries_filters_known_answers():
    N, R = 5, 1
    known = TripleIndex(torch.tensor([0, 0]), torch.tensor([0, 0]), torch.tensor([1, 2]), N, R)

    def fn(d, q, r):
        return torch.tensor([[0.0, 0.5, 0.9, 0.1, 0.2]]).expand(q.numel(), N)
    out = rank_queries(fn, torch.tensor([0]), torch.tensor([0]), torch.tensor([1]), known, N, ("tail",))
    assert float(out["tail"]["rank"][0]) == 1.0      # node 2 scored higher but is a known answer


# ── zero-day (findings 13, 14) ───────────────────────────────────────────────

@needs_snapshot
def test_ransomware_set_excludes_substring_false_positives(tkg):
    rw = zero_day_test.curated_ransomware_nodes(tkg)
    names = [r["name"].lower() for r in rw]
    assert not any("archive" in n for n in names)
    assert "continued access" not in names
    assert any("wannacry" in n for n in names)
    old = zero_day_test.substring_ransomware_nodes_old(tkg)
    assert len(set(old) - {r["index"] for r in rw}) >= 10


@needs_snapshot
def test_tier1_training_edges_exclude_ransomware(tkg):
    rw = [r["index"] for r in zero_day_test.curated_ransomware_nodes(tkg)]
    mask = zero_day_test.edges_touching(tkg, rw)
    sp = chronological_split(tkg)
    train_idx = sp.train_idx[~mask[sp.train_idx]]
    s = set(rw)
    ei = tkg.edge_index[:, train_idx]
    assert not any(a in s or b in s for a, b in zip(ei[0].tolist(), ei[1].tolist()))


@needs_snapshot
def test_l1_chains_are_3hop_mitre_paths(tkg):
    sp = chronological_split(tkg)
    chains = zero_day_test.sample_mitre_chains(tkg, sp.train_idx, 20, torch.Generator().manual_seed(0))
    assert len(chains) == 20
    mitre = tkg.is_mitre_edge()
    for c in chains:
        assert len(c) == 3 and all(bool(mitre[e]) for e in c)
        for e1, e2 in zip(c, c[1:]):
            assert int(tkg.edge_index[1, e1]) == int(tkg.edge_index[0, e2])


def test_l2_perturbation_changes_inputs():
    g, x, R = _toy()
    n_fwd = g.edge_index.shape[1] // 2
    sampler = TypedNodeSampler(torch.tensor([i % 2 for i in range(30)]))
    gp, info = zero_day_test.perturb_graph(g, n_fwd, None, sampler.same_type, 0.15, 0.2,
                                           torch.Generator().manual_seed(0))
    assert info["mean_abs_feature_change"] > 0.01 and info["frac_edges_rewired"] > 0
    assert not torch.equal(gp.edge_attr, g.edge_attr)
    torch.manual_seed(0)
    m = ConfidenceWeightedTGN(16, R).eval()
    with torch.no_grad():
        assert not torch.allclose(m.encode(x, g), m.encode(x, gp))


@needs_snapshot
def test_l3_new_nodes_have_new_indices_and_features(tkg):
    fz = NodeFeaturizer(tkg.node_labels)
    adv = zero_day_test.make_adversarial(tkg, fz, 10, 20, 0.0, torch.Generator().manual_seed(0))
    assert int(adv["edge_index"][0].min()) >= tkg.num_nodes     # sources are new nodes, not modulo-mapped
    assert adv["X"].shape == (10, fz.dim) and adv["X"].abs().sum() > 0


# ── reproducibility (finding 17) ─────────────────────────────────────────────

def test_generators_are_independent_and_reproducible():
    a = train_tgn.make_generators(3)
    b = train_tgn.make_generators(3)
    x1 = torch.randint(0, 10**6, (5,), generator=a["batches"])
    x2 = torch.randint(0, 10**6, (5,), generator=b["batches"])
    assert torch.equal(x1, x2)
    y = torch.randint(0, 10**6, (5,), generator=a["negatives"])
    assert not torch.equal(x1, y)


def test_training_is_reproducible_for_a_seed():
    tk = _toy_tkg(40, 200, 3, seed=2)
    cfg = train_tgn.TrainConfig(epochs=2, batch_size=50, select_size=10, hidden_dim=32, edge_emb_dim=16)
    outs = []
    for _ in range(2):
        split, fz, X, known, sel, rep = train_tgn.prepare(tk, cfg, 5)
        o = train_tgn.train_model(tk, X, fz, cfg, split.train_idx, sel, split.t_split, known, 5, torch.device("cpu"))
        outs.append(o["history"]["train_loss"])
    assert outs[0] == outs[1]


# ── plots (finding 16) ───────────────────────────────────────────────────────

def test_plot_script_fails_loudly_without_results(tmp_path):
    import plot_phase2_results as P
    with pytest.raises(P.MissingResults):
        P.fig_training(str(tmp_path), str(tmp_path / "out"))
    with pytest.raises(P.MissingResults):
        P.fig_tier1(str(tmp_path), str(tmp_path / "out"))


def test_plot_script_has_no_hardcoded_result_numbers():
    src = open(os.path.join(P2, "plot_phase2_results.py"), encoding="utf-8").read()
    for s in ("0.9800", "35640", "41,646", "37,598", "[56, 754, 200]", "0.0021", "0.772"):
        assert s not in src
