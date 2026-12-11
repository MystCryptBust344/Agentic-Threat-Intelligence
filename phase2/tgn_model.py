"""
tgn_model.py - Phase 2: confidence-weighted, relation-aware temporal graph encoder.

Changes from the audited version (see AUDIT.md):
  * Finding 6: the composite weight w = c_nlp * a * tau * w_thr now scales the
    WHOLE neighbour message (value of the neighbour + edge term), after the
    attention softmax.  w = 0 for every edge gives exactly the same node
    representation as a graph with no edges.
  * Finding 3: tau = exp(-lambda * relu(dt - delta)) with dt the real edge age in
    hours; lambda and the offset delta are learned (lambda in log space).
  * Finding 2: relation-aware.  Edge embedding includes a relation embedding
    (reverse edges get their own ids), and the decoder is a relation-specific
    Hadamard (DistMult) term plus a relation-conditioned MLP on the same product.
  * Finding 9: node inputs are content features (hashed name + node type), so a
    node never seen in training still gets a representation.  There is no
    per-node-id embedding table.

Kept: 64-d edge embeddings, 128-d node representations, 2 attention layers with
4 heads (TransformerConv-style query/key/value attention).
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax as pyg_softmax

from phase2_data import COL_C_NLP, EncGraph

EDGE_FEAT_DIM = 3


class ConfidenceEdgeEncoder(nn.Module):
    """[c_nlp, source_reputation, corroboration] (+ relation) -> 64-d edge embedding."""

    def __init__(self, num_rel_dir: int, out_dim: int = 64, use_relations: bool = True):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(EDGE_FEAT_DIM, out_dim), nn.LayerNorm(out_dim), nn.GELU(),
                                 nn.Linear(out_dim, out_dim), nn.LayerNorm(out_dim))
        self.use_relations = use_relations
        self.rel = nn.Embedding(num_rel_dir, out_dim) if use_relations else None
        if self.rel is not None:
            nn.init.normal_(self.rel.weight, std=0.1)

    def forward(self, edge_attr: Tensor, rel_dir: Tensor) -> Tensor:
        e = self.mlp(edge_attr)
        if self.use_relations:
            e = e + self.rel(rel_dir)
        return e


class TemporalImportance(nn.Module):
    """tau(dt) = exp(-lambda * relu(dt - delta)), dt in hours; lambda>0 and delta>=0 learned."""

    def __init__(self, lambda_init: float = 1e-3, offset_init_hours: float = 0.0, learn: bool = True):
        super().__init__()
        self.log_lambda = nn.Parameter(torch.tensor(math.log(lambda_init)), requires_grad=learn)
        # softplus^-1(offset) ; offset_init 0 -> small positive start
        raw = math.log(math.expm1(offset_init_hours)) if offset_init_hours > 0 else -10.0
        self.raw_offset = nn.Parameter(torch.tensor(raw), requires_grad=learn)

    @property
    def lam(self) -> Tensor:
        return self.log_lambda.exp()

    @property
    def offset(self) -> Tensor:
        return F.softplus(self.raw_offset)

    def forward(self, dt_hours: Tensor) -> Tensor:
        return torch.exp(-self.lam * F.relu(dt_hours - self.offset))


class CompositeWeight(nn.Module):
    """w = c_nlp * a(edge) * tau(dt) * threshold_weight, all per edge, in [0,1]."""

    def __init__(self, edge_emb_dim: int = 64, lambda_init: float = 1e-3, use_temporal: bool = True):
        super().__init__()
        self.attn = nn.Sequential(nn.Linear(edge_emb_dim, 32), nn.GELU(), nn.Linear(32, 1))
        self.temporal = TemporalImportance(lambda_init)
        self.use_temporal = use_temporal

    def forward(self, edge_attr: Tensor, edge_emb: Tensor, threshold_weight: Tensor,
                dt_hours: Tensor) -> Dict[str, Tensor]:
        c = edge_attr[:, COL_C_NLP]
        a = torch.sigmoid(self.attn(edge_emb)).squeeze(-1)
        tau = self.temporal(dt_hours) if self.use_temporal else torch.ones_like(c)
        w = c * a * tau * threshold_weight
        return {"w": w, "c_nlp": c, "a": a, "tau": tau, "w_thr": threshold_weight}


class ConfidenceWeightedConv(MessagePassing):
    """Multi-head attention conv where the composite weight scales the whole message.

        alpha_ij = softmax_j( q_i . (k_j + e_ij) / sqrt(C) )
        m_ij     = w_ij * alpha_ij * (v_j + e_ij)
        out_i    = W_skip x_i + sum_j m_ij
    """

    def __init__(self, dim: int = 128, heads: int = 4, edge_dim: int = 64, dropout: float = 0.1):
        super().__init__(aggr="add", node_dim=0)
        assert dim % heads == 0
        self.H, self.C = heads, dim // heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.e = nn.Linear(edge_dim, dim, bias=False)
        self.skip = nn.Linear(dim, dim)
        self.dropout = dropout

    def forward(self, x: Tensor, edge_index: Tensor, edge_emb: Tensor, w: Tensor) -> Tensor:
        H, C = self.H, self.C
        q = self.q(x).view(-1, H, C)
        k = self.k(x).view(-1, H, C)
        v = self.v(x).view(-1, H, C)
        e = self.e(edge_emb).view(-1, H, C)
        out = self.propagate(edge_index, q=q, k=k, v=v, e=e, w=w, size=None)
        return out.view(-1, H * C) + self.skip(x)

    def message(self, q_i, k_j, v_j, e, w, index, ptr, size_i):
        alpha = ((q_i * (k_j + e)).sum(-1) / math.sqrt(self.C))           # [E,H]
        alpha = pyg_softmax(alpha, index, ptr, size_i)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        return (v_j + e) * (alpha * w.view(-1, 1)).unsqueeze(-1)           # [E,H,C]


class RelationalDecoder(nn.Module):
    """Relation-aware Hadamard + relation MLP decoder.

        query(h, r)  = h * r_vec  +  MLP([h ; r_vec])          (r_vec: relation vector,
                                                                 separate vectors for
                                                                 tail and head prediction)
        score(h,r,t) = <query(h, r), t> / sqrt(d)

    Scoring every candidate is one matrix product, so training can use every node
    as a negative (filtered 1-vs-all softmax) and evaluation ranks against all nodes.
    """

    def __init__(self, num_relations: int, dim: int = 128, use_relations: bool = True):
        super().__init__()
        self.R = num_relations
        self.use_relations = use_relations
        n = num_relations if use_relations else 1
        self.rel = nn.Parameter(torch.ones(2 * n, dim) + 0.1 * torch.randn(2 * n, dim))
        self.mlp = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.scale = 1.0 / math.sqrt(dim)

    def _rvec(self, r: Tensor, direction: str) -> Tensor:
        n = self.R if self.use_relations else 1
        r = r if self.use_relations else torch.zeros_like(r)
        return self.rel[r + (n if direction == "head" else 0)]

    def query(self, hq: Tensor, r: Tensor, direction: str = "tail") -> Tensor:
        rv = self._rvec(r, direction)
        return hq * rv + self.mlp(torch.cat([hq, rv], dim=-1))

    def forward(self, h: Tensor, r: Tensor, t: Tensor) -> Tensor:
        """score of (h, r, t) via tail prediction: [B]"""
        return (self.query(h, r, "tail") * t).sum(-1) * self.scale

    def score_all(self, hq: Tensor, r: Tensor, cand: Tensor, direction: str = "tail") -> Tensor:
        """hq: [B,d] (head for tail prediction, tail for head prediction); cand [M,d] -> [B,M]"""
        return self.query(hq, r, direction) @ cand.T * self.scale


class ConfidenceWeightedTGN(nn.Module):
    def __init__(self, node_feat_dim: int, num_relations: int, hidden_dim: int = 128,
                 edge_emb_dim: int = 64, num_heads: int = 4, num_layers: int = 2,
                 dropout: float = 0.1, lambda_init: float = 1e-3,
                 use_relations: bool = True, use_temporal: bool = True):
        super().__init__()
        self.config = dict(node_feat_dim=node_feat_dim, num_relations=num_relations,
                           hidden_dim=hidden_dim, edge_emb_dim=edge_emb_dim, num_heads=num_heads,
                           num_layers=num_layers, dropout=dropout, lambda_init=lambda_init,
                           use_relations=use_relations, use_temporal=use_temporal)
        self.num_relations = num_relations
        self.node_in = nn.Sequential(nn.Linear(node_feat_dim, hidden_dim), nn.LayerNorm(hidden_dim),
                                     nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        # structural input computed from the encoding graph at encode time (inductive):
        # log1p(out-degree), log1p(in-degree) over forward edges
        self.deg_in = nn.Linear(2, hidden_dim)
        self.edge_enc = ConfidenceEdgeEncoder(2 * num_relations, edge_emb_dim, use_relations)
        self.weight = CompositeWeight(edge_emb_dim, lambda_init, use_temporal)
        self.convs = nn.ModuleList([ConfidenceWeightedConv(hidden_dim, num_heads, edge_emb_dim, dropout)
                                    for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.drop = nn.Dropout(dropout)
        self.decoder = RelationalDecoder(num_relations, hidden_dim, use_relations)

    def edge_terms(self, g: EncGraph) -> Dict[str, Tensor]:
        rel = g.rel_dir if self.config["use_relations"] else torch.zeros_like(g.rel_dir)
        e = self.edge_enc(g.edge_attr, rel)
        terms = self.weight(g.edge_attr, e, g.threshold_weight, g.dt_hours)
        terms["edge_emb"] = e
        return terms

    def degree_features(self, n: int, g: EncGraph) -> Tensor:
        fwd = g.rel_dir < self.num_relations
        ei = g.edge_index[:, fwd]
        out_d = torch.bincount(ei[0], minlength=n).float()
        in_d = torch.bincount(ei[1], minlength=n).float()
        return torch.log1p(torch.stack([out_d, in_d], 1))

    def encode(self, x: Tensor, g: EncGraph) -> Tensor:
        """x: [N, node_feat_dim] content features; returns h: [N, hidden_dim]."""
        h = self.node_in(x) + self.deg_in(self.degree_features(x.shape[0], g))
        t = self.edge_terms(g)
        for conv, norm in zip(self.convs, self.norms):
            h = h + self.drop(F.gelu(norm(conv(h, g.edge_index, t["edge_emb"], t["w"]))))
        return h

    def score(self, h: Tensor, heads: Tensor, rels: Tensor, tails: Tensor) -> Tensor:
        return self.decoder(h[heads], rels, h[tails])
