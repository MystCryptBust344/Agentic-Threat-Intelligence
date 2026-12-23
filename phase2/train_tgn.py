"""
train_tgn.py - Phase 2A: train the confidence-weighted relational TGN.

Protocol (fixes for audit findings 1-10, 17):
  * data from the snapshot only, with fail-fast alignment checks (phase2_data.py)
  * chronological 85/15 split on edge_time (ties never split)
  * true relation ids; real edge ages (hours) relative to the training cut-off
  * the supervised batch's edges (and their reverses) are removed from the
    message-passing graph at every step
  * filtered negatives: half uniform, half same-type ("hard"); head and tail corruption
  * AdamW, linear warm-up + cosine decay, gradient clipping (1.0)
  * checkpoint selected on validation MRR over a fixed random subset of the
    validation edges ("select" subset); results are also reported on the
    remaining validation edges, which never influenced selection
  * every random stream has its own torch.Generator derived from one seed

Usage:
    python train_tgn.py --seeds 0 1 2 --epochs 30 --run-name main
    python train_tgn.py --quick-check            # tiny smoke run
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from phase2_data import (TKG, NodeFeaturizer, TripleIndex, build_enc_graph, chronological_split,
                         enc_graph_from_tkg, load_tkg)
from ranking import (TypedNodeSampler, model_score_all_fn, popularity_score_all_fn, rank_queries,
                     sample_negatives, summarize)
from tgn_model import ConfidenceWeightedTGN

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(HERE, "runs")


@dataclass
class TrainConfig:
    epochs: int = 25
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 1024
    num_negatives: int = 32
    hard_frac: float = 0.5
    hidden_dim: int = 128
    edge_emb_dim: int = 64
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.1
    warmup_steps: int = 100
    min_lr_ratio: float = 0.05
    max_grad_norm: float = 1.0
    lambda_init: float = 1e-3
    val_frac: float = 0.15
    select_size: int = 1000
    eval_batch: int = 32
    use_relations: bool = True
    use_temporal: bool = True
    mask_supervised: bool = True
    mask_by_report: bool = True     # mask every edge of the same TIRE report as the batch
    feat_dropout: float = 0.2
    loss: str = "full"              # "full": filtered 1-vs-all softmax; "sampled": k negatives
    patience: int = 6


# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_generators(seed: int) -> Dict[str, torch.Generator]:
    """Independent RNG streams derived from one base seed."""
    names = ["batches", "negatives", "select", "eval"]
    return {n: torch.Generator().manual_seed(seed * 1000 + i) for i, n in enumerate(names)}


def git_commit() -> Optional[str]:
    try:
        return subprocess.check_output(["git", "-C", HERE, "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def env_info(device: torch.device) -> Dict:
    return {"device": str(device), "torch": torch.__version__, "python": platform.python_version(),
            "platform": platform.platform(), "processor": platform.processor(),
            "num_threads": torch.get_num_threads(), "git_commit": git_commit()}


def lr_lambda_factory(warmup: int, total: int, min_ratio: float):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        p = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p))
    return f


# ─────────────────────────────────────────────────────────────────────────────
# Training / evaluation core (reused by zero_day_test.py)
# ─────────────────────────────────────────────────────────────────────────────

def full_softmax_loss(model, h, heads, rels, tails, known: TripleIndex, device):
    """Filtered 1-vs-all cross-entropy for tail and head prediction. Every node is a
    negative (so all hard negatives are included); other known true answers are masked."""
    N = h.shape[0]
    B = heads.numel()
    cand = torch.arange(N).view(1, N)
    losses, valid = [], []
    for d in ("tail", "head"):
        q, tgt = (heads, tails) if d == "tail" else (tails, heads)
        logits = model.decoder.score_all(h[q.to(device)], rels.to(device), h, d)
        if d == "tail":
            keys = (heads.view(B, 1) * known.R + rels.view(B, 1)) * N + cand
        else:
            keys = (cand * known.R + rels.view(B, 1)) * N + tails.view(B, 1)
        other = torch.isin(keys, known.keys)
        other[torch.arange(B), tgt] = False
        logits = logits.masked_fill(other.to(device), float("-inf"))
        losses.append(F.cross_entropy(logits, tgt.to(device)))
        valid.append(1.0 - other.float().mean().item())
    return sum(losses) / 2, sum(valid) / 2


def make_batches(groups: torch.Tensor, batch_size: int, gen: torch.Generator, by_group: bool):
    """Yield index batches over positions 0..len(groups)-1. With by_group, whole groups
    (TIRE reports) go into the same batch, so masking the batch hides the whole report."""
    n = groups.numel()
    if not by_group:
        perm = torch.randperm(n, generator=gen)
        for s in range(0, n, batch_size):
            yield perm[s:s + batch_size]
        return
    uniq, inv = torch.unique(groups, return_inverse=True)
    order = torch.argsort(inv, stable=True)
    counts = torch.bincount(inv, minlength=uniq.numel())
    starts = torch.cumsum(counts, 0) - counts
    gperm = torch.randperm(uniq.numel(), generator=gen)
    cur, size = [], 0
    for g in gperm.tolist():
        st, c = int(starts[g]), int(counts[g])
        cur.append(order[st:st + c]); size += c
        if size >= batch_size:
            yield torch.cat(cur); cur, size = [], 0
    if cur:
        yield torch.cat(cur)


def node_type_ids(tkg: TKG, featurizer: NodeFeaturizer) -> torch.Tensor:
    return torch.tensor([featurizer.label_to_id.get(l, len(featurizer.labels_vocab))
                         for l in tkg.node_labels], dtype=torch.long)


@torch.no_grad()
def evaluate(model: ConfidenceWeightedTGN, X: torch.Tensor, tkg: TKG, enc_idx: torch.Tensor,
             t_query: float, query_idx: torch.Tensor, known: TripleIndex, device: torch.device,
             batch: int = 32, directions=("tail", "head")) -> Dict:
    model.eval()
    g = enc_graph_from_tkg(tkg, enc_idx, t_query).to(device)
    h = model.encode(X.to(device), g)
    ei, et = tkg.edge_index[:, query_idx], tkg.edge_type[query_idx]
    ranked = rank_queries(model_score_all_fn(model, h), ei[0], et, ei[1], known, tkg.num_nodes,
                          directions, batch)
    return summarize(ranked)


def train_model(tkg: TKG, X: torch.Tensor, featurizer: NodeFeaturizer, cfg: TrainConfig,
                train_idx: torch.Tensor, select_idx: torch.Tensor, t_split: float,
                known_all: TripleIndex, seed: int, device: torch.device,
                log_prefix: str = "") -> Dict:
    """Train on train_idx edges; select the epoch with the best filtered MRR on select_idx."""
    torch.manual_seed(seed)                      # parameter init + dropout
    gens = make_generators(seed)
    model = ConfidenceWeightedTGN(
        node_feat_dim=X.shape[1], num_relations=tkg.num_relations, hidden_dim=cfg.hidden_dim,
        edge_emb_dim=cfg.edge_emb_dim, num_heads=cfg.num_heads, num_layers=cfg.num_layers,
        dropout=cfg.dropout, lambda_init=cfg.lambda_init, use_relations=cfg.use_relations,
        use_temporal=cfg.use_temporal).to(device)
    opt = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    n_tr = train_idx.numel()
    steps_per_epoch = math.ceil(n_tr / cfg.batch_size) + 1
    total = cfg.epochs * steps_per_epoch
    sched = LambdaLR(opt, lr_lambda_factory(min(cfg.warmup_steps, total // 4), total, cfg.min_lr_ratio))

    known_train = TripleIndex.from_tkg(tkg, train_idx)       # negatives filtered against train truth
    sampler = TypedNodeSampler(node_type_ids(tkg, featurizer))
    tr_ei = tkg.edge_index[:, train_idx]
    tr_et = tkg.edge_type[train_idx]
    tr_group = tkg.edge_group[train_idx]
    full_train_graph = enc_graph_from_tkg(tkg, train_idx, t_split)   # forward then reverse
    Xd = X.to(device)

    hist = {"epoch": [], "train_loss": [], "lr": [], "grad_norm": [], "lambda_per_hour": [],
            "offset_hours": [], "neg_valid_frac": [], "select_mrr": [], "select_hits_at_10": [],
            "select_hits_at_1": [], "epoch_seconds": []}
    best = {"mrr": -1.0, "epoch": 0, "state": None, "metrics": None}
    bad = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0 = time.time()
        tot_loss, tot_gn, tot_valid, nb = 0.0, 0.0, 0.0, 0
        for b in make_batches(tr_group, cfg.batch_size, gens["batches"], cfg.mask_by_report):
            rels = tr_et[b]
            heads, tails = tr_ei[0, b], tr_ei[1, b]
            if cfg.mask_supervised:
                keep = torch.ones(n_tr, dtype=torch.bool)
                keep[b] = False
                keep2 = torch.cat([keep, keep])                 # forward + reverse copies
                g = type(full_train_graph)(full_train_graph.edge_index[:, keep2],
                                           full_train_graph.edge_attr[keep2],
                                           full_train_graph.threshold_weight[keep2],
                                           full_train_graph.rel_dir[keep2],
                                           full_train_graph.dt_hours[keep2])
            else:
                g = full_train_graph
            Xin = F.dropout(Xd, cfg.feat_dropout, training=True) if cfg.feat_dropout > 0 else Xd
            h = model.encode(Xin, g.to(device))
            if cfg.loss == "full":
                loss, vfrac = full_softmax_loss(model, h, heads, rels, tails, known_train, device)
            else:
                neg = sample_negatives(heads, rels, tails, cfg.num_negatives, sampler, known_train,
                                       gens["negatives"], cfg.hard_frac)
                pos = model.score(h, heads.to(device), rels.to(device), tails.to(device))
                B, K = neg["heads"].shape
                ns = model.score(h, neg["heads"].reshape(-1).to(device),
                                 rels.view(B, 1).expand(B, K).reshape(-1).to(device),
                                 neg["tails"].reshape(-1).to(device)).view(B, K)
                ns = ns.masked_fill(~neg["valid"].to(device), float("-inf"))
                logits = torch.cat([pos.view(B, 1), ns], dim=1)
                loss = F.cross_entropy(logits, torch.zeros(B, dtype=torch.long, device=device))
                vfrac = float(neg["valid"].float().mean())
            opt.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step()
            sched.step()
            tot_loss += loss.item(); tot_gn += float(gn); tot_valid += vfrac; nb += 1
        sel = evaluate(model, X, tkg, train_idx, t_split, select_idx, known_all, device, cfg.eval_batch)
        sb = sel["both"]
        tw = model.weight.temporal
        hist["epoch"].append(epoch); hist["train_loss"].append(tot_loss / nb)
        hist["lr"].append(sched.get_last_lr()[0]); hist["grad_norm"].append(tot_gn / nb)
        hist["lambda_per_hour"].append(float(tw.lam)); hist["offset_hours"].append(float(tw.offset))
        hist["neg_valid_frac"].append(tot_valid / nb)
        hist["select_mrr"].append(sb["mrr"]); hist["select_hits_at_10"].append(sb["hits_at_10"])
        hist["select_hits_at_1"].append(sb["hits_at_1"]); hist["epoch_seconds"].append(time.time() - t0)
        flag = ""
        if sb["mrr"] > best["mrr"]:
            best = {"mrr": sb["mrr"], "epoch": epoch, "metrics": sel,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            flag, bad = " *", 0
        else:
            bad += 1
        print(f"{log_prefix}epoch {epoch:3d} loss {tot_loss / nb:.4f} lr {hist['lr'][-1]:.2e} "
              f"sel MRR {sb['mrr']:.4f} H@1 {sb['hits_at_1']:.4f} H@10 {sb['hits_at_10']:.4f} "
              f"({hist['epoch_seconds'][-1]:.1f}s){flag}", flush=True)
        if bad >= cfg.patience:
            print(f"{log_prefix}early stop at epoch {epoch} (no select-MRR gain for {cfg.patience} epochs)")
            break
    model.load_state_dict(best["state"])
    return {"model": model, "history": hist, "best_epoch": best["epoch"], "best_select": best["metrics"]}


def save_checkpoint(path: str, model: ConfidenceWeightedTGN, featurizer: NodeFeaturizer,
                    tkg: TKG, cfg: TrainConfig, extra: Dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"model_state": model.state_dict(), "model_config": model.config,
                "featurizer": featurizer.to_dict(), "train_config": asdict(cfg),
                "snapshot_sha256": tkg.snapshot_sha256, "num_nodes": tkg.num_nodes,
                "relation_map": tkg.relation_map, **extra}, path)


def load_checkpoint(path: str, tkg: Optional[TKG] = None):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if tkg is not None and ck["snapshot_sha256"] != tkg.snapshot_sha256:
        raise RuntimeError(f"checkpoint {path} was trained on snapshot {ck['snapshot_sha256'][:12]}, "
                           f"current snapshot is {tkg.snapshot_sha256[:12]}")
    model = ConfidenceWeightedTGN(**ck["model_config"])
    model.load_state_dict(ck["model_state"])
    return model, NodeFeaturizer.from_dict(ck["featurizer"]), ck


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def prepare(tkg: TKG, cfg: TrainConfig, seed: int):
    split = chronological_split(tkg, cfg.val_frac)
    featurizer = NodeFeaturizer(tkg.node_labels)
    X = featurizer(tkg.node_names, tkg.node_labels)
    known_all = TripleIndex.from_tkg(tkg)
    g_sel = make_generators(seed)["select"]
    perm = torch.randperm(split.val_idx.numel(), generator=g_sel)
    sel_n = min(cfg.select_size, split.val_idx.numel() // 2)
    select_idx = split.val_idx[perm[:sel_n]].sort().values
    report_idx = split.val_idx[perm[sel_n:]].sort().values
    return split, featurizer, X, known_all, select_idx, report_idx


def run_seed(tkg: TKG, cfg: TrainConfig, seed: int, run_dir: str, device: torch.device,
             edge_filter: Optional[torch.Tensor] = None, tag: str = "") -> Dict:
    """Train + evaluate one seed. edge_filter (bool [E]) restricts which train edges are used
    (e.g. MITRE ablation); validation queries are unchanged."""
    t_start = time.time()
    split, featurizer, X, known_all, select_idx, report_idx = prepare(tkg, cfg, seed)
    train_idx = split.train_idx
    if edge_filter is not None:
        train_idx = train_idx[edge_filter[train_idx]]
    print(f"[{tag} seed {seed}] train edges {train_idx.numel()}, val {split.val_idx.numel()} "
          f"(select {select_idx.numel()}, report {report_idx.numel()})", flush=True)
    out = train_model(tkg, X, featurizer, cfg, train_idx, select_idx, split.t_split, known_all,
                      seed, device, log_prefix=f"[{tag} s{seed}] ")
    model = out["model"]
    t_eval = time.time()
    val_all = evaluate(model, X, tkg, train_idx, split.t_split, split.val_idx, known_all, device, cfg.eval_batch)
    val_report = evaluate(model, X, tkg, train_idx, split.t_split, report_idx, known_all, device, cfg.eval_batch)
    # unseen-endpoint subset of the report queries
    seen = torch.zeros(tkg.num_nodes, dtype=torch.bool)
    seen[tkg.edge_index[:, train_idx].flatten()] = True
    rei = tkg.edge_index[:, report_idx]
    unseen_idx = report_idx[(~seen[rei[0]]) | (~seen[rei[1]])]
    seen_idx = report_idx[seen[rei[0]] & seen[rei[1]]]
    val_unseen = evaluate(model, X, tkg, train_idx, split.t_split, unseen_idx, known_all, device, cfg.eval_batch) if unseen_idx.numel() else None
    val_seen = evaluate(model, X, tkg, train_idx, split.t_split, seen_idx, known_all, device, cfg.eval_batch) if seen_idx.numel() else None
    # non-learned popularity baseline on the same report queries
    tr = tkg.edge_index[:, train_idx]
    pop_fn = popularity_score_all_fn(tr[0], tkg.edge_type[train_idx], tr[1], tkg.num_nodes, tkg.num_relations)
    pop = summarize(rank_queries(pop_fn, rei[0], tkg.edge_type[report_idx], rei[1], known_all,
                                 tkg.num_nodes, ("tail", "head"), 256))
    eval_seconds = time.time() - t_eval
    ck_path = os.path.join(run_dir, f"seed{seed}", "model.pt")
    save_checkpoint(ck_path, model, featurizer, tkg, cfg,
                    {"seed": seed, "best_epoch": out["best_epoch"], "split": split.info,
                     "train_edges": int(train_idx.numel()), "tag": tag})
    res = {"seed": seed, "tag": tag, "config": asdict(cfg), "split": split.info,
           "train_edges_used": int(train_idx.numel()), "best_epoch": out["best_epoch"],
           "history": out["history"], "select": out["best_select"],
           "val_all": val_all, "val_report": val_report,
           "val_report_unseen_endpoint": val_unseen, "val_report_seen_endpoints": val_seen,
           "n_report_unseen": int(unseen_idx.numel()), "n_report_seen": int(seen_idx.numel()),
           "popularity_baseline_report": pop,
           "learned_lambda_per_hour": float(model.weight.temporal.lam),
           "learned_offset_hours": float(model.weight.temporal.offset),
           "runtime_seconds": {"total": time.time() - t_start, "eval": eval_seconds},
           "env": env_info(device), "snapshot_sha256": tkg.snapshot_sha256,
           "checkpoint": os.path.relpath(ck_path, HERE)}
    write_json(os.path.join(run_dir, f"seed{seed}", "metrics.json"), res)
    b = val_report["both"]
    print(f"[{tag} seed {seed}] report MRR {b['mrr']:.4f} H@1 {b['hits_at_1']:.4f} "
          f"H@5 {b['hits_at_5']:.4f} H@10 {b['hits_at_10']:.4f} | random H@10 {b['random_hits_at_10']:.4f} "
          f"| popularity H@10 {pop['both']['hits_at_10']:.4f}", flush=True)
    return res


def aggregate(results: List[Dict], keys=("val_report", "val_all", "val_report_unseen_endpoint",
                                          "val_report_seen_endpoints", "popularity_baseline_report")) -> Dict:
    """mean/std over seeds for every scalar metric in the listed sections (direction 'both')."""
    agg = {"seeds": [r["seed"] for r in results], "n_seeds": len(results)}
    for key in keys:
        rows = [r[key]["both"] for r in results if r.get(key)]
        if not rows:
            continue
        agg[key] = {}
        for m in rows[0]:
            vals = torch.tensor([row[m] for row in rows], dtype=torch.float64)
            agg[key][m] = {"mean": float(vals.mean()),
                           "std": float(vals.std(unbiased=True)) if len(rows) > 1 else 0.0,
                           "values": vals.tolist()}
    return agg


def main():
    p = argparse.ArgumentParser(description="Phase 2A: train the confidence-weighted relational TGN")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--run-name", default="main")
    p.add_argument("--device", default="cpu")
    p.add_argument("--quick-check", action="store_true")
    p.add_argument("--resume", action="store_true", help="reuse seeds that already have metrics.json + model.pt")
    p.add_argument("--no-relations", action="store_true", help="relation-embedding ablation")
    p.add_argument("--no-mitre", action="store_true", help="MITRE ablation: train without MITRE edges")
    p.add_argument("--no-mask", action="store_true", help="do not mask supervised edges (leaky; for comparison)")
    a = p.parse_args()
    cfg = TrainConfig(epochs=a.epochs, use_relations=not a.no_relations, mask_supervised=not a.no_mask)
    if a.quick_check:
        cfg.epochs, cfg.select_size, a.seeds = 2, 200, a.seeds[:1]
        a.run_name = a.run_name + "_quick"
    device = torch.device(a.device)
    tkg = load_tkg()
    edge_filter = (~tkg.is_mitre_edge()) if a.no_mitre else None
    run_dir = os.path.join(RUNS_DIR, a.run_name)
    results = []
    for s in a.seeds:
        done = os.path.join(run_dir, f"seed{s}", "metrics.json")
        if a.resume and os.path.exists(done) and os.path.exists(os.path.join(run_dir, f"seed{s}", "model.pt")):
            with open(done, encoding="utf-8") as fh:
                r = json.load(fh)
            if r.get("snapshot_sha256") != tkg.snapshot_sha256:
                raise RuntimeError(f"{done} was made on another snapshot")
            print(f"[{a.run_name} seed {s}] resume: using finished run {done}")
            results.append(r)
        else:
            results.append(run_seed(tkg, cfg, s, run_dir, device, edge_filter, tag=a.run_name))
    summary = aggregate(results)
    summary.update({"run_name": a.run_name, "config": asdict(cfg), "split": results[0]["split"],
                    "no_mitre": a.no_mitre, "env": results[0]["env"],
                    "runtime_seconds_per_seed": [r["runtime_seconds"]["total"] for r in results]})
    write_json(os.path.join(run_dir, "summary.json"), summary)
    m = summary["val_report"]
    print(f"[{a.run_name}] {len(results)} seeds: report MRR {m['mrr']['mean']:.4f}±{m['mrr']['std']:.4f} "
          f"H@10 {m['hits_at_10']['mean']:.4f}±{m['hits_at_10']['std']:.4f}")


if __name__ == "__main__":
    main()
