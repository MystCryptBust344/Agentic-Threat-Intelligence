"""
zero_day_test.py - Phase 2B: zero-day evaluation under a valid protocol.

Tier 1  Label novelty: a curated ransomware node set (word-boundary matching,
        explicit exclusions, list saved to JSON).  A separate model is TRAINED
        with every edge touching those nodes removed (not only masked at
        encode time), then every held-out ransomware edge is ranked against all
        nodes (filtered, both directions).  Random and popularity baselines are
        reported for the same queries.  MITRE ablation: the same queries with all
        MITRE edges removed from the encoding graph.
Tier 2  Structure novelty, three levels:
        L1  real 3-hop MITRE chains a->b->c->d (edges removed from the encoding
            graph, then ranked).  These edges were training targets: this level
            measures recall of known structure.
        L2  perturbation of the encoder's INPUTS: Gaussian noise (sigma 0.15) on
            every edge feature of the encoding graph (threshold_weight recomputed
            with the Phase 1 policy), and 20% of edges rewired to a same-type node.
            Reports the change in ranking and in node embeddings.
        L3  genuinely new node identities via content features:
            (a) validation edges whose endpoint never appears in training,
            (b) synthetic adversarial nodes appended as NEW indices N..N+M-1 with
                synthetic names, joined by FLAGGED-tier edges, encoded together
                with the graph.  The same subgraph with MITRE-like features is
                also scored, to test whether edge features change the scores.
Tier 3  Escalation: cosine similarity (centred embeddings) to the nearest
        known-malicious type centroid; < 0.40 -> "structurally novel, human
        review".  Rates are reported for every level and for reference node
        groups, so the threshold can be judged.

Usage:
    python zero_day_test.py --main-run runs/main --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import os
import re
import string
import time
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from phase2_data import (TKG, EncGraph, NodeFeaturizer, TripleIndex, build_enc_graph,
                         chronological_split, enc_graph_from_tkg, load_tkg, threshold_policy)
from ranking import (model_score_all_fn, popularity_score_all_fn, rank_queries, summarize)
from train_tgn import (HERE, RUNS_DIR, TrainConfig, aggregate, env_info, evaluate, load_checkpoint,
                       make_generators, prepare, save_checkpoint, train_model, write_json)

OOD_COSINE_THRESHOLD = 0.40
HITS_AT_10_TARGET = 0.70
MALICIOUS_TYPES = ("Malware", "MAL", "Threat-Actor", "APT", "Campaign")

# ─────────────────────────────────────────────────────────────────────────────
# Curated ransomware set (finding 13)
# ─────────────────────────────────────────────────────────────────────────────

RANSOMWARE_FAMILIES = [
    "wannacry", "wcry", "notpetya", "petya", "ryuk", "conti", "revil", "sodinokibi", "gandcrab",
    "darkside", "blackmatter", "blackcat", "alphv", "lockbit", "cl0p", "clop", "maze", "netwalker",
    "locky", "samsam", "bitpaymer", "babuk", "egregor", "ragnarlocker", "akira", "blackbyte",
    "medusalocker", "cerber", "cryptolocker", "teslacrypt", "dharma", "phobos", "avaddon",
]
# "hive" is NOT matched as a substring: it hits "archive" and Windows registry hives.
# A node would count as the Hive family only with the exact name "Hive" and a malware label.
_RW_WORD = re.compile(r"\bransomware\b", re.I)
_FAMILY = re.compile(r"\b(" + "|".join(RANSOMWARE_FAMILIES) + r")\b", re.I)


def curated_ransomware_nodes(tkg: TKG) -> List[Dict]:
    out = []
    for i, (name, label) in enumerate(zip(tkg.node_names, tkg.node_labels)):
        reason = None
        if _RW_WORD.search(name):
            reason = "word 'ransomware'"
        else:
            m = _FAMILY.search(name)
            if m:
                reason = f"family '{m.group(1).lower()}'"
            elif name.strip().lower() == "hive" and label in ("Malware", "MAL"):
                reason = "family 'hive' (exact name, malware label)"
        if reason:
            out.append({"index": i, "node_id": tkg.node_ids[i], "label": label, "name": name, "reason": reason})
    return out


def substring_ransomware_nodes_old(tkg: TKG) -> List[int]:
    """The audited rule (substring match), kept only to report what it caught."""
    kws = {"wannacry", "notpetya", "ryuk", "conti", "revil", "sodinokibi", "gandcrab", "darkside",
           "blackmatter", "blackcat", "ransomware", "lockbit", "hive", "cl0p", "maze", "netwalker"}
    return [i for i, (n, l) in enumerate(zip(tkg.node_names, tkg.node_labels))
            if any(k in n.lower() or k in l.lower() for k in kws)]


def edges_touching(tkg: TKG, nodes: List[int]) -> torch.Tensor:
    m = torch.zeros(tkg.num_nodes, dtype=torch.bool)
    m[torch.tensor(nodes, dtype=torch.long)] = True
    return m[tkg.edge_index[0]] | m[tkg.edge_index[1]]


# ─────────────────────────────────────────────────────────────────────────────
# Tier 1
# ─────────────────────────────────────────────────────────────────────────────

def run_tier1(tkg: TKG, cfg: TrainConfig, seed: int, out_dir: str, device) -> Dict:
    rw = curated_ransomware_nodes(tkg)
    rw_nodes = [r["index"] for r in rw]
    rw_edge = edges_touching(tkg, rw_nodes)
    split, featurizer, X, known_all, select_idx, _ = prepare(tkg, cfg, seed)
    train_idx = split.train_idx[~rw_edge[split.train_idx]]
    select_idx = select_idx[~rw_edge[select_idx]]
    test_idx = torch.nonzero(rw_edge).flatten()
    print(f"[tier1 seed {seed}] {len(rw_nodes)} ransomware nodes, {test_idx.numel()} held-out edges; "
          f"training on {train_idx.numel()} edges without them", flush=True)
    t0 = time.time()
    out = train_model(tkg, X, featurizer, cfg, train_idx, select_idx, split.t_split, known_all, seed,
                      device, log_prefix=f"[tier1 s{seed}] ")
    model = out["model"]
    # sanity: no training edge touches a ransomware node
    assert not rw_edge[train_idx].any()
    res = evaluate(model, X, tkg, train_idx, split.t_split, test_idx, known_all, device, cfg.eval_batch)
    # MITRE ablation at encode time (same model, same queries, no MITRE edges in the encoding graph)
    nm_idx = train_idx[~tkg.is_mitre_edge()[train_idx]]
    res_nomitre = evaluate(model, X, tkg, nm_idx, split.t_split, test_idx, known_all, device, cfg.eval_batch)
    tr = tkg.edge_index[:, train_idx]
    pop_fn = popularity_score_all_fn(tr[0], tkg.edge_type[train_idx], tr[1], tkg.num_nodes, tkg.num_relations)
    te = tkg.edge_index[:, test_idx]
    pop = summarize(rank_queries(pop_fn, te[0], tkg.edge_type[test_idx], te[1], known_all, tkg.num_nodes,
                                 ("tail", "head"), 256))
    ck = os.path.join(out_dir, f"tier1_seed{seed}", "model.pt")
    save_checkpoint(ck, model, featurizer, tkg, cfg, {"seed": seed, "tier1_excluded_nodes": rw_nodes,
                                                      "best_epoch": out["best_epoch"]})
    r = {"seed": seed, "n_ransomware_nodes": len(rw_nodes), "n_heldout_edges": int(test_idx.numel()),
         "train_edges_used": int(train_idx.numel()), "best_epoch": out["best_epoch"],
         "history": out["history"], "tier1": res, "tier1_no_mitre_encoding": res_nomitre,
         "popularity_baseline": pop, "runtime_seconds": time.time() - t0, "checkpoint": os.path.relpath(ck, HERE)}
    b = res["both"]
    print(f"[tier1 seed {seed}] MRR {b['mrr']:.4f} H@1 {b['hits_at_1']:.4f} H@10 {b['hits_at_10']:.4f} "
          f"(random {b['random_hits_at_10']:.4f}, popularity {pop['both']['hits_at_10']:.4f}, "
          f"no-MITRE encoding {res_nomitre['both']['hits_at_10']:.4f})", flush=True)
    return r


# ─────────────────────────────────────────────────────────────────────────────
# Tier 2 helpers
# ─────────────────────────────────────────────────────────────────────────────

def sample_mitre_chains(tkg: TKG, edge_pool: torch.Tensor, n_chains: int, gen: torch.Generator,
                        hops: int = 3, max_tries: int = 200000) -> List[List[int]]:
    """Directed paths of `hops` MITRE edges with distinct nodes; returns lists of edge positions."""
    mitre = edge_pool[tkg.is_mitre_edge()[edge_pool]]
    src = tkg.edge_index[0, mitre].tolist()
    dst = tkg.edge_index[1, mitre].tolist()
    out_edges: Dict[int, List[int]] = {}
    for pos, s in zip(mitre.tolist(), src):
        out_edges.setdefault(s, []).append(pos)
    starts = list(out_edges.keys())
    chains, used = [], set()
    tries = 0
    while len(chains) < n_chains and tries < max_tries:
        tries += 1
        node = starts[int(torch.randint(len(starts), (1,), generator=gen))]
        path_nodes, path_edges = [node], []
        for _ in range(hops):
            cand = out_edges.get(node, [])
            if not cand:
                break
            e = cand[int(torch.randint(len(cand), (1,), generator=gen))]
            nxt = int(tkg.edge_index[1, e])
            if nxt in path_nodes:
                break
            path_edges.append(e); path_nodes.append(nxt); node = nxt
        if len(path_edges) == hops and not (set(path_edges) & used):
            chains.append(path_edges); used.update(path_edges)
    return chains


def perturb_graph(g: EncGraph, n_fwd: int, node_type: torch.Tensor, sampler_by_type, sigma: float,
                  rewire_frac: float, gen: torch.Generator) -> Tuple[EncGraph, Dict]:
    """Noise on edge features + rewiring of forward edges' tails (reverse copies kept consistent)."""
    ea = g.edge_attr[:n_fwd].clone()
    noise = torch.randn(ea.shape, generator=gen) * sigma
    ea = ea + noise
    ea[:, 0] = ea[:, 0].clamp(0.5, 1.0)
    ea[:, 1] = ea[:, 1].clamp(0.0, 1.0)
    ea[:, 2] = ea[:, 2].clamp(0.0, 1.0)
    tw = threshold_policy(ea[:, 0]).float()
    ei = g.edge_index[:, :n_fwd].clone()
    rew = torch.rand(n_fwd, generator=gen) < rewire_frac
    ei[1, rew] = sampler_by_type(ei[1, rew], gen)
    R2 = g.rel_dir.max().item() + 1
    new = EncGraph(edge_index=torch.cat([ei, ei.flip(0)], 1), edge_attr=torch.cat([ea, ea]),
                   threshold_weight=torch.cat([tw, tw]), rel_dir=g.rel_dir, dt_hours=g.dt_hours)
    info = {"mean_abs_feature_change": float((ea - g.edge_attr[:n_fwd]).abs().mean()),
            "frac_threshold_weight_changed": float(((tw - g.threshold_weight[:n_fwd]).abs() > 1e-6).float().mean()),
            "frac_edges_rewired": float(rew.float().mean())}
    return new, info


def synthetic_name(gen: torch.Generator) -> str:
    letters = string.ascii_lowercase
    def word(n):
        return "".join(letters[int(i)] for i in torch.randint(26, (n,), generator=gen))
    suffix = ["loader", "stealer", "dropper", "rat", "backdoor", "implant"]
    return f"{word(5).capitalize()}{word(3)} {suffix[int(torch.randint(len(suffix), (1,), generator=gen))]}"


def make_adversarial(tkg: TKG, featurizer: NodeFeaturizer, n_new: int, n_edges: int,
                     t_query: float, gen: torch.Generator, mitre_like: bool = False) -> Dict:
    """New nodes N..N+n_new-1 (malicious types, synthetic names) and FLAGGED-tier edges:
    half between new nodes, half from a new node to an existing node."""
    N = tkg.num_nodes
    labels = [MALICIOUS_TYPES[int(torch.randint(len(MALICIOUS_TYPES), (1,), generator=gen))] for _ in range(n_new)]
    names = [synthetic_name(gen) for _ in range(n_new)]
    Xnew = featurizer(names, labels)
    half = n_edges // 2
    s = torch.randint(N, N + n_new, (n_edges,), generator=gen)
    d = torch.cat([torch.randint(N, N + n_new, (half,), generator=gen),
                   torch.randint(0, N, (n_edges - half,), generator=gen)])
    same = s == d
    d[same] = N + (d[same] - N + 1) % n_new
    rel = torch.full((n_edges,), tkg.relation_map["uses"], dtype=torch.long)
    if mitre_like:
        ea = torch.tensor([[1.0, 1.0, 0.2]]).repeat(n_edges, 1)
    else:
        c = 0.5 + 0.2 * torch.rand(n_edges, generator=gen)
        ea = torch.stack([c, torch.full_like(c, 0.5), torch.full_like(c, 0.198)], 1)
    tw = threshold_policy(ea[:, 0]).float()
    return {"X": Xnew, "names": names, "labels": labels, "edge_index": torch.stack([s, d]),
            "edge_attr": ea, "threshold_weight": tw, "edge_type": rel,
            "edge_time": torch.full((n_edges,), t_query, dtype=torch.float64)}


# ─────────────────────────────────────────────────────────────────────────────
# Tier 3 helpers
# ─────────────────────────────────────────────────────────────────────────────

class Escalator:
    """Max cosine to known-malicious type centroids, on embeddings centred by the
    mean of the reference (training) node embeddings."""

    def __init__(self, h_ref: torch.Tensor, ref_nodes: torch.Tensor, node_labels: List[str]):
        self.mu = h_ref[ref_nodes].mean(0, keepdim=True)
        cents, names = [], []
        lab = node_labels
        for t in MALICIOUS_TYPES:
            idx = torch.tensor([i for i in ref_nodes.tolist() if lab[i] == t], dtype=torch.long)
            if idx.numel():
                cents.append(F.normalize((h_ref[idx] - self.mu).mean(0), dim=-1)); names.append(t)
        self.centroids = torch.stack(cents)
        self.types = names

    def max_cos(self, h: torch.Tensor) -> torch.Tensor:
        z = F.normalize(h - self.mu, dim=-1)
        return (z @ self.centroids.T).max(1).values

    def report(self, h: torch.Tensor) -> Dict:
        c = self.max_cos(h)
        return {"n": int(c.numel()), "mean_max_cos": float(c.mean()) if c.numel() else None,
                "escalation_rate": float((c < OOD_COSINE_THRESHOLD).float().mean()) if c.numel() else None,
                "n_escalated": int((c < OOD_COSINE_THRESHOLD).sum())}


# ─────────────────────────────────────────────────────────────────────────────
# Tier 2 + 3 per seed
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_tier2_3(tkg: TKG, ckpt: str, seed: int, cfg: TrainConfig, device, n_chains: int = 100,
                n_l2_queries: int = 500) -> Dict:
    model, featurizer, ck = load_checkpoint(ckpt, tkg)
    model = model.to(device).eval()
    split, _, X, known_all, select_idx, report_idx = prepare(tkg, cfg, seed)
    train_idx = split.train_idx
    gens = make_generators(seed + 777)
    g_clean = enc_graph_from_tkg(tkg, train_idx, split.t_split)
    h_clean = model.encode(X.to(device), g_clean.to(device)).cpu()
    seen = torch.zeros(tkg.num_nodes, dtype=torch.bool)
    seen[tkg.edge_index[:, train_idx].flatten()] = True
    ref_nodes = torch.nonzero(seen).flatten()
    esc = Escalator(h_clean, ref_nodes, tkg.node_labels)
    out: Dict = {"seed": seed, "checkpoint": os.path.relpath(ckpt, HERE), "centroid_types": esc.types}

    # reference groups for the escalation threshold
    lab = tkg.node_labels
    mal_ref = torch.tensor([i for i in ref_nodes.tolist() if lab[i] in MALICIOUS_TYPES])
    coa_ref = torch.tensor([i for i in ref_nodes.tolist() if lab[i] == "Course-of-Action"])
    out["tier3_reference"] = {"known_malicious_train_nodes": esc.report(h_clean[mal_ref]),
                              "course_of_action_train_nodes": esc.report(h_clean[coa_ref]),
                              "all_train_nodes": esc.report(h_clean[ref_nodes])}

    # L1: 3-hop MITRE chains, edges removed from the encoding graph
    chains = sample_mitre_chains(tkg, train_idx, n_chains, gens["select"])
    ch_edges = torch.tensor(sorted({e for c in chains for e in c}), dtype=torch.long)
    keep = torch.ones(tkg.num_edges, dtype=torch.bool); keep[ch_edges] = False
    enc_l1 = train_idx[keep[train_idx]]
    l1 = evaluate(model, X, tkg, enc_l1, split.t_split, ch_edges, known_all, device, cfg.eval_batch)
    g_l1 = enc_graph_from_tkg(tkg, enc_l1, split.t_split)
    h_l1 = model.encode(X.to(device), g_l1.to(device)).cpu()
    ch_nodes = torch.unique(tkg.edge_index[:, ch_edges].flatten())
    out["L1_mitre_3hop_chains"] = {"n_chains": len(chains), "n_edges": int(ch_edges.numel()),
                                   "hops": 3, "ranking": l1, "escalation": esc.report(h_l1[ch_nodes]),
                                   "note": "chain edges were training targets; removed from encoding graph only"}

    # L2: perturbation of encoder inputs, ranked on a fixed sample of report queries
    perm = torch.randperm(report_idx.numel(), generator=gens["eval"])[:n_l2_queries]
    q_idx = report_idx[perm].sort().values
    l2_clean = evaluate(model, X, tkg, train_idx, split.t_split, q_idx, known_all, device, cfg.eval_batch)
    from train_tgn import node_type_ids
    from ranking import TypedNodeSampler
    sampler = TypedNodeSampler(node_type_ids(tkg, featurizer))
    g_p, pinfo = perturb_graph(g_clean, train_idx.numel(), None, sampler.same_type, 0.15, 0.20, gens["negatives"])
    assert pinfo["mean_abs_feature_change"] > 0 and pinfo["frac_edges_rewired"] > 0
    h_p = model.encode(X.to(device), g_p.to(device)).cpu()
    qe = tkg.edge_index[:, q_idx]
    ranked = rank_queries(model_score_all_fn(model, h_p), qe[0], tkg.edge_type[q_idx], qe[1], known_all,
                          tkg.num_nodes, ("tail", "head"), cfg.eval_batch)
    l2_pert = summarize(ranked)
    qn = torch.unique(qe.flatten())
    cos_shift = F.cosine_similarity(h_clean[qn], h_p[qn], dim=-1)
    out["L2_input_perturbation"] = {"sigma": 0.15, "rewire_frac": 0.20, "n_queries": int(q_idx.numel()),
                                    "input_change": pinfo, "ranking_clean": l2_clean, "ranking_perturbed": l2_pert,
                                    "mrr_drop": l2_clean["both"]["mrr"] - l2_pert["both"]["mrr"],
                                    "hits10_drop": l2_clean["both"]["hits_at_10"] - l2_pert["both"]["hits_at_10"],
                                    "query_node_cos_clean_vs_perturbed_mean": float(cos_shift.mean()),
                                    "escalation_clean": esc.report(h_clean[qn]),
                                    "escalation_perturbed": esc.report(h_p[qn])}

    # L3a: real nodes never seen in training (content features only + val-time-free encoding)
    unseen_nodes = torch.tensor([i for i in torch.unique(tkg.edge_index[:, report_idx].flatten()).tolist()
                                 if not seen[i]], dtype=torch.long)
    rei = tkg.edge_index[:, report_idx]
    unseen_q = report_idx[(~seen[rei[0]]) | (~seen[rei[1]])]
    l3a = evaluate(model, X, tkg, train_idx, split.t_split, unseen_q, known_all, device, cfg.eval_batch)
    out["L3a_unseen_real_nodes"] = {"n_nodes": int(unseen_nodes.numel()), "n_queries": int(unseen_q.numel()),
                                    "ranking": l3a, "escalation": esc.report(h_clean[unseen_nodes])}

    # L3b: synthetic adversarial new nodes (new indices), FLAGGED vs MITRE-like features
    res3 = {}
    for variant in ("flagged_features", "mitre_like_features"):
        g_adv = torch.Generator().manual_seed(seed * 1000 + 99)      # identical structure in both variants
        adv = make_adversarial(tkg, featurizer, 50, 100, split.t_split, g_adv, mitre_like=(variant != "flagged_features"))
        N = tkg.num_nodes
        X_ext = torch.cat([X, adv["X"]])
        base = enc_graph_from_tkg(tkg, train_idx, split.t_split)
        extra = build_enc_graph(adv["edge_index"], adv["edge_attr"], adv["threshold_weight"], adv["edge_type"],
                                adv["edge_time"], split.t_split, tkg.num_relations)
        nf, nx = train_idx.numel(), adv["edge_index"].shape[1]
        g_ext = EncGraph(
            edge_index=torch.cat([base.edge_index[:, :nf], extra.edge_index[:, :nx], base.edge_index[:, nf:], extra.edge_index[:, nx:]], 1),
            edge_attr=torch.cat([base.edge_attr[:nf], extra.edge_attr[:nx], base.edge_attr[nf:], extra.edge_attr[nx:]]),
            threshold_weight=torch.cat([base.threshold_weight[:nf], extra.threshold_weight[:nx], base.threshold_weight[nf:], extra.threshold_weight[nx:]]),
            rel_dir=torch.cat([base.rel_dir[:nf], extra.rel_dir[:nx], base.rel_dir[nf:], extra.rel_dir[nx:]]),
            dt_hours=torch.cat([base.dt_hours[:nf], extra.dt_hours[:nx], base.dt_hours[nf:], extra.dt_hours[nx:]]))
        h_ext = model.encode(X_ext.to(device), g_ext.to(device)).cpu()
        s, d = adv["edge_index"]
        p_adv = torch.sigmoid(model.decoder(h_ext[s], adv["edge_type"], h_ext[d]))
        # reference: real report edges scored on the same encoding
        p_real = torch.sigmoid(model.decoder(h_ext[rei[0]], tkg.edge_type[report_idx], h_ext[rei[1]]))
        new_nodes = torch.arange(N, N + 50)
        res3[variant] = {"n_new_nodes": 50, "n_edges": int(nx),
                         "mean_link_prob_adversarial_edges": float(p_adv.mean()),
                         "mean_link_prob_real_val_edges": float(p_real.mean()),
                         "escalation_new_nodes": esc.report(h_ext[new_nodes]),
                         "example_names": adv["names"][:5]}
    res3["link_prob_change_flagged_vs_mitre_like"] = (res3["mitre_like_features"]["mean_link_prob_adversarial_edges"]
                                                      - res3["flagged_features"]["mean_link_prob_adversarial_edges"])
    out["L3b_synthetic_new_nodes"] = res3
    return out


def summarize_seeds(rows: List[Dict], path: List[str]) -> Optional[Dict]:
    vals = []
    for r in rows:
        x = r
        for p in path:
            x = x.get(p) if isinstance(x, dict) else None
            if x is None:
                break
        if isinstance(x, (int, float)):
            vals.append(float(x))
    if not vals:
        return None
    t = torch.tensor(vals, dtype=torch.float64)
    return {"mean": float(t.mean()), "std": float(t.std()) if len(vals) > 1 else 0.0, "values": vals}


def main():
    p = argparse.ArgumentParser(description="Phase 2B zero-day evaluation (valid protocol)")
    p.add_argument("--main-run", default=os.path.join(RUNS_DIR, "main"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--out", default=os.path.join(RUNS_DIR, "zero_day"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--skip-tier1", action="store_true")
    p.add_argument("--resume", action="store_true", help="reuse finished Tier-1 seeds")
    p.add_argument("--tier1-only", action="store_true", help="train/evaluate Tier 1 only (writes tier1_summary.json)")
    a = p.parse_args()
    device = torch.device(a.device)
    tkg = load_tkg()
    cfg = TrainConfig(epochs=a.epochs)
    t0 = time.time()

    rw = curated_ransomware_nodes(tkg)
    old = substring_ransomware_nodes_old(tkg)
    cur = {r["index"] for r in rw}
    write_json(os.path.join(a.out, "ransomware_nodes.json"), {
        "rule": "word-boundary match of 'ransomware' or a curated family name; no substring 'hive'",
        "families": RANSOMWARE_FAMILIES, "nodes": rw,
        "old_substring_rule_matched": len(old),
        "old_rule_only (now excluded)": [{"index": i, "label": tkg.node_labels[i], "name": tkg.node_names[i]}
                                         for i in old if i not in cur],
        "new_rule_only": [r for r in rw if r["index"] not in set(old)]})

    tier1 = []
    if not a.skip_tier1:
        for s in a.seeds:
            done = os.path.join(a.out, f"tier1_seed{s}", "metrics.json")
            if a.resume and os.path.exists(done):
                with open(done, encoding="utf-8") as fh:
                    tier1.append(json.load(fh))
                print(f"[tier1 seed {s}] resume: using finished run {done}")
                continue
            r = run_tier1(tkg, cfg, s, a.out, device)
            tier1.append(r)
            write_json(os.path.join(a.out, f"tier1_seed{s}", "metrics.json"), r)
    if a.tier1_only:
        write_json(os.path.join(a.out, "tier1_runs.json"), tier1)
        print("tier1 done")
        return
    if a.skip_tier1:
        tier1 = []
        for s in a.seeds:
            f = os.path.join(a.out, f"tier1_seed{s}", "metrics.json")
            if not os.path.exists(f):
                raise FileNotFoundError(f"{f} missing: run with --tier1-only first")
            with open(f, encoding="utf-8") as fh:
                tier1.append(json.load(fh))
    t23 = []
    for s in a.seeds:
        ck = os.path.join(a.main_run, f"seed{s}", "model.pt")
        if not os.path.exists(ck):
            raise FileNotFoundError(f"main checkpoint missing: {ck} (run train_tgn.py first)")
        r = run_tier2_3(tkg, ck, s, cfg, device)
        t23.append(r)
        write_json(os.path.join(a.out, f"tier23_seed{s}.json"), r)

    paths = {
        "tier1_mrr": ["tier1", "both", "mrr"], "tier1_hits_at_1": ["tier1", "both", "hits_at_1"],
        "tier1_hits_at_5": ["tier1", "both", "hits_at_5"], "tier1_hits_at_10": ["tier1", "both", "hits_at_10"],
        "tier1_random_hits_at_10": ["tier1", "both", "random_hits_at_10"],
        "tier1_popularity_hits_at_10": ["popularity_baseline", "both", "hits_at_10"],
        "tier1_popularity_mrr": ["popularity_baseline", "both", "mrr"],
        "tier1_no_mitre_encoding_hits_at_10": ["tier1_no_mitre_encoding", "both", "hits_at_10"],
        "tier1_no_mitre_encoding_mrr": ["tier1_no_mitre_encoding", "both", "mrr"],
    }
    summary = {"tier1": {k: summarize_seeds(tier1, v) for k, v in paths.items()} if tier1 else None,
               "tier1_n_ransomware_nodes": len(rw),
               "tier1_n_heldout_edges": tier1[0]["n_heldout_edges"] if tier1 else None}
    p23 = {
        "L1_mrr": ["L1_mitre_3hop_chains", "ranking", "both", "mrr"],
        "L1_hits_at_10": ["L1_mitre_3hop_chains", "ranking", "both", "hits_at_10"],
        "L1_escalation_rate": ["L1_mitre_3hop_chains", "escalation", "escalation_rate"],
        "L1_mean_max_cos": ["L1_mitre_3hop_chains", "escalation", "mean_max_cos"],
        "L2_mrr_clean": ["L2_input_perturbation", "ranking_clean", "both", "mrr"],
        "L2_mrr_perturbed": ["L2_input_perturbation", "ranking_perturbed", "both", "mrr"],
        "L2_hits10_clean": ["L2_input_perturbation", "ranking_clean", "both", "hits_at_10"],
        "L2_hits10_perturbed": ["L2_input_perturbation", "ranking_perturbed", "both", "hits_at_10"],
        "L2_node_cos_clean_vs_perturbed": ["L2_input_perturbation", "query_node_cos_clean_vs_perturbed_mean"],
        "L2_escalation_rate_perturbed": ["L2_input_perturbation", "escalation_perturbed", "escalation_rate"],
        "L2_mean_max_cos_perturbed": ["L2_input_perturbation", "escalation_perturbed", "mean_max_cos"],
        "L3a_mrr": ["L3a_unseen_real_nodes", "ranking", "both", "mrr"],
        "L3a_hits_at_10": ["L3a_unseen_real_nodes", "ranking", "both", "hits_at_10"],
        "L3a_escalation_rate": ["L3a_unseen_real_nodes", "escalation", "escalation_rate"],
        "L3a_mean_max_cos": ["L3a_unseen_real_nodes", "escalation", "mean_max_cos"],
        "L3b_link_prob_flagged": ["L3b_synthetic_new_nodes", "flagged_features", "mean_link_prob_adversarial_edges"],
        "L3b_link_prob_mitre_like": ["L3b_synthetic_new_nodes", "mitre_like_features", "mean_link_prob_adversarial_edges"],
        "L3b_link_prob_real_val_edges": ["L3b_synthetic_new_nodes", "flagged_features", "mean_link_prob_real_val_edges"],
        "L3b_escalation_rate": ["L3b_synthetic_new_nodes", "flagged_features", "escalation_new_nodes", "escalation_rate"],
        "L3b_mean_max_cos": ["L3b_synthetic_new_nodes", "flagged_features", "escalation_new_nodes", "mean_max_cos"],
        "ref_known_malicious_escalation_rate": ["tier3_reference", "known_malicious_train_nodes", "escalation_rate"],
        "ref_course_of_action_escalation_rate": ["tier3_reference", "course_of_action_train_nodes", "escalation_rate"],
        "ref_all_train_escalation_rate": ["tier3_reference", "all_train_nodes", "escalation_rate"],
    }
    summary["tier2_3"] = {k: summarize_seeds(t23, v) for k, v in p23.items()}
    summary.update({"seeds": a.seeds, "ood_cosine_threshold": OOD_COSINE_THRESHOLD,
                    "hits_at_10_target": HITS_AT_10_TARGET, "env": env_info(device),
                    "snapshot_sha256": tkg.snapshot_sha256, "runtime_seconds": time.time() - t0,
                    "config": asdict(cfg)})
    write_json(os.path.join(a.out, "summary.json"), summary)
    print(json.dumps(summary["tier1"], indent=1) if tier1 else "tier1 skipped")
    print(json.dumps(summary["tier2_3"], indent=1))


if __name__ == "__main__":
    main()
