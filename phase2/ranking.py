"""
ranking.py - negative sampling, filtered ranking and ranking metrics for Phase 2.

* Negatives (finding 8): corrupt the head or the tail of each positive; half of the
  corruptions are uniform over all nodes, half are "hard" (same node type as the
  entity they replace).  Corruptions that form a known true triple are filtered
  (returned as invalid so the loss ignores them).
* Ranking (findings 10, 11): each query (h, r, ?) or (?, r, t) is ranked against
  ALL nodes, with every other known true answer removed (filtered setting).
  Ties count half (rank = 1 + #greater + #ties/2), so a constant scorer gets the
  random-expectation rank instead of rank 1.
* Metrics: MRR, Hits@1/5/10, plus the analytic random baseline for the same
  candidate sets.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
from torch import Tensor

from phase2_data import TripleIndex


# ─────────────────────────────────────────────────────────────────────────────
# Negatives
# ─────────────────────────────────────────────────────────────────────────────

class TypedNodeSampler:
    """Uniform or same-type node sampling with an explicit torch.Generator."""

    def __init__(self, node_type_ids: Tensor):
        self.N = int(node_type_ids.numel())
        order = torch.argsort(node_type_ids, stable=True)
        self.sorted_nodes = order
        types = node_type_ids[order]
        T = int(node_type_ids.max()) + 1
        self.counts = torch.bincount(types, minlength=T)
        self.offsets = torch.cumsum(self.counts, 0) - self.counts
        self.node_type = node_type_ids

    def uniform(self, n: int, gen: torch.Generator) -> Tensor:
        return torch.randint(0, self.N, (n,), generator=gen)

    def same_type(self, nodes: Tensor, gen: torch.Generator) -> Tensor:
        t = self.node_type[nodes]
        u = torch.rand(nodes.numel(), generator=gen)
        pos = self.offsets[t] + (u * self.counts[t]).long().clamp(max=self.counts[t] - 1)
        return self.sorted_nodes[pos]


def sample_negatives(heads: Tensor, rels: Tensor, tails: Tensor, k: int,
                     sampler: TypedNodeSampler, known: TripleIndex, gen: torch.Generator,
                     hard_frac: float = 0.5) -> Dict[str, Tensor]:
    """k corruptions per positive: first k//2 replace the tail, the rest the head.

    Returns neg heads/tails [B,k] (relation = positive's) and valid mask [B,k]
    (False where the corruption is a known true triple or equals the positive).
    """
    B = heads.numel()
    nh = heads.view(B, 1).repeat(1, k).clone()
    nt = tails.view(B, 1).repeat(1, k).clone()
    k_tail = k // 2
    replace_tail = torch.zeros(B, k, dtype=torch.bool)
    replace_tail[:, :k_tail] = True
    hard = torch.rand(B, k, generator=gen) < hard_frac

    # tails
    cur = nt[replace_tail]
    hd = hard[replace_tail]
    new = sampler.uniform(cur.numel(), gen)
    if hd.any():
        new[hd] = sampler.same_type(cur[hd], gen)
    nt[replace_tail] = new
    # heads
    cur = nh[~replace_tail]
    hd = hard[~replace_tail]
    new = sampler.uniform(cur.numel(), gen)
    if hd.any():
        new[hd] = sampler.same_type(cur[hd], gen)
    nh[~replace_tail] = new

    rr = rels.view(B, 1).expand(B, k)
    is_true = known.contains(nh.reshape(-1), rr.reshape(-1), nt.reshape(-1)).view(B, k)
    same = (nh == heads.view(B, 1)) & (nt == tails.view(B, 1))
    return {"heads": nh, "tails": nt, "valid": ~(is_true | same), "replace_tail": replace_tail,
            "hard": hard}


# ─────────────────────────────────────────────────────────────────────────────
# Rank computation
# ─────────────────────────────────────────────────────────────────────────────

def filtered_rank(scores: Tensor, target: Tensor, filter_mask: Tensor,
                  candidate_mask: Optional[Tensor] = None) -> Dict[str, Tensor]:
    """scores [B,M], target [B] (column index), filter_mask [B,M] True = other known
    answers to drop.  Returns rank (ties count half) and n_candidates per row."""
    B, M = scores.shape
    rows = torch.arange(B)
    pos = scores[rows, target].unsqueeze(1)
    drop = filter_mask.clone()
    if candidate_mask is not None:
        drop |= ~candidate_mask
    drop[rows, target] = False
    keep = ~drop
    greater = ((scores > pos) & keep).sum(1).float()
    ties = ((scores == pos) & keep).sum(1).float() - 1.0      # minus the target itself
    rank = 1.0 + greater + 0.5 * ties
    return {"rank": rank, "n_candidates": keep.sum(1).float()}


def metrics_from_ranks(ranks: Tensor, n_candidates: Optional[Tensor] = None,
                       ks: Sequence[int] = (1, 5, 10)) -> Dict[str, float]:
    ranks = ranks.double()
    out = {"n_queries": int(ranks.numel()), "mrr": float((1.0 / ranks).mean()),
           "mean_rank": float(ranks.mean())}
    for k in ks:
        out[f"hits_at_{k}"] = float((ranks <= k).double().mean())
    if n_candidates is not None:
        out.update(random_baseline(n_candidates, ks))
    return out


def random_baseline(n_candidates: Tensor, ks: Sequence[int] = (1, 5, 10)) -> Dict[str, float]:
    """Expected metrics of a scorer that ranks the n candidates uniformly at random."""
    n = n_candidates.double().clamp(min=1)
    harmonic = torch.tensor([float(torch.sum(1.0 / torch.arange(1, int(m) + 1, dtype=torch.float64)))
                             for m in n.tolist()], dtype=torch.float64)
    out = {"random_mrr": float((harmonic / n).mean())}
    for k in ks:
        out[f"random_hits_at_{k}"] = float((torch.clamp(n, max=k) / n).mean())
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Full filtered evaluation for a scorer
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def rank_queries(score_all_fn, heads: Tensor, rels: Tensor, tails: Tensor,
                 known: TripleIndex, num_nodes: int, directions=("tail", "head"),
                 batch_size: int = 32, candidate_mask: Optional[Tensor] = None) -> Dict[str, Tensor]:
    """score_all_fn(direction, query_nodes[B], rels[B]) -> scores [B, num_nodes].

    known must contain ALL true triples to filter (it may include the targets).
    Returns concatenated ranks and candidate counts per direction.
    """
    out: Dict[str, Dict[str, List[Tensor]]] = {}
    keys_sorted = known.keys
    N, R = known.N, known.R
    for d in directions:
        ranks, ncand = [], []
        for s in range(0, heads.numel(), batch_size):
            h, r, t = heads[s:s + batch_size], rels[s:s + batch_size], tails[s:s + batch_size]
            B = h.numel()
            q, tgt = (h, t) if d == "tail" else (t, h)
            scores = score_all_fn(d, q, r).float().cpu()
            # filter mask: candidate c is a known answer for this query
            cand = torch.arange(N).view(1, N).expand(B, N)
            if d == "tail":
                keys = (h.view(B, 1) * R + r.view(B, 1)) * N + cand
            else:
                keys = (cand * R + r.view(B, 1)) * N + t.view(B, 1)
            fm = torch.isin(keys, keys_sorted)
            cm = None if candidate_mask is None else candidate_mask.view(1, N).expand(B, N)
            res = filtered_rank(scores, tgt, fm, cm)
            ranks.append(res["rank"]); ncand.append(res["n_candidates"])
        out[d] = {"rank": torch.cat(ranks), "n_candidates": torch.cat(ncand)}
    return out


def summarize(ranked: Dict[str, Dict[str, Tensor]]) -> Dict[str, Dict[str, float]]:
    res = {d: metrics_from_ranks(v["rank"], v["n_candidates"]) for d, v in ranked.items()}
    if len(ranked) > 1:
        allr = torch.cat([v["rank"] for v in ranked.values()])
        alln = torch.cat([v["n_candidates"] for v in ranked.values()])
        res["both"] = metrics_from_ranks(allr, alln)
    return res


def model_score_all_fn(model, h: Tensor, chunk: int = 4096):
    """Wrap a ConfidenceWeightedTGN + node reps h into score_all_fn."""
    dev = h.device

    def fn(direction, q, r):
        q, r = q.to(dev), r.to(dev)
        parts = []
        for s in range(0, h.shape[0], chunk):
            parts.append(model.decoder.score_all(h[q], r, h[s:s + chunk], direction))
        return torch.cat(parts, dim=1)
    return fn


def popularity_score_all_fn(train_heads: Tensor, train_rels: Tensor, train_tails: Tensor,
                            num_nodes: int, num_relations: int):
    """Non-learned baseline: score candidate by how often it fills that slot of relation r
    in the training edges (+ tiny overall degree term to break ties)."""
    tail_cnt = torch.zeros(num_relations, num_nodes)
    head_cnt = torch.zeros(num_relations, num_nodes)
    tail_cnt.index_put_((train_rels, train_tails), torch.ones(train_rels.numel()), accumulate=True)
    head_cnt.index_put_((train_rels, train_heads), torch.ones(train_rels.numel()), accumulate=True)
    deg = torch.bincount(torch.cat([train_heads, train_tails]), minlength=num_nodes).float()
    deg = deg / (deg.max() + 1) * 1e-3

    def fn(direction, q, r):
        base = tail_cnt[r] if direction == "tail" else head_cnt[r]
        return base + deg.view(1, -1)
    return fn
