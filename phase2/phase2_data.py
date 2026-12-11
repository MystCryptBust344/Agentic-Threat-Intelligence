"""
phase2_data.py - aligned, fail-fast loading of the Phase 1 snapshot for Phase 2.

Everything Phase 2 needs per edge is read from the PyG snapshot itself, so all
per-edge tensors share one edge order by construction:

    edge_index [2,E] | edge_attr [E,3] = (c_nlp, source_reputation, corroboration)
    threshold_weight [E] | edge_type [E] (true relation id) | edge_time [E] (epoch s)

Nothing is read from tkg_mutations.jsonl by position (audit finding 1). Node
identity comes from data.node_ids / data.node_labels; tkg_node_index.json is
only used for node *names* (content features) after checking that its key order
equals data.node_ids (finding 4).

Every check raises SnapshotError; nothing is padded, truncated or defaulted.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

HERE = os.path.dirname(os.path.abspath(__file__))
P1_OUT = os.path.normpath(os.path.join(HERE, "..", "phase1", "phase1_output"))
SNAPSHOT_PATH = os.path.join(P1_OUT, "tkg_pyg_snapshot.pt")
NODE_INDEX_PATH = os.path.join(P1_OUT, "tkg_node_index.json")

# Phase 1 policy gate (HANDOFF.md): 1.0 if c>=0.90, c if 0.70-0.90, 0.3 if 0.50-0.70.
COL_C_NLP, COL_REP, COL_CORR = 0, 1, 2
MITRE_SOURCE_NAME = "mitre-attack"

# Content-feature sizes (hashing trick; stable crc32 hash, not Python's salted hash()).
NAME_HASH_DIM = 2048


class SnapshotError(RuntimeError):
    """Raised when the Phase 1 snapshot violates the Phase 2 interface."""


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise SnapshotError(msg)


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def threshold_policy(c_nlp: Tensor) -> Tensor:
    """Phase 1 policy gate, recomputed from c_nlp (used to validate threshold_weight)."""
    c = c_nlp.double()
    return torch.where(c >= 0.90, torch.ones_like(c),
                       torch.where(c >= 0.70, c, torch.full_like(c, 0.3)))


@dataclass
class TKG:
    """Validated Phase 2 view of the snapshot. All edge tensors share one order."""
    num_nodes: int
    edge_index: Tensor          # [2,E] int64 (subject -> object)
    edge_attr: Tensor           # [E,3] float32
    threshold_weight: Tensor    # [E] float32
    edge_type: Tensor           # [E] int64
    edge_time: Tensor           # [E] float64, epoch seconds, non-decreasing
    edge_source: Tensor         # [E] int64
    edge_time_simulated: Tensor  # [E] bool
    edge_group: Tensor          # [E] int64: TIRE sample (report) id group; MITRE edges are singletons
    node_ids: List[str]
    node_labels: List[str]
    node_names: List[str]
    relation_map: Dict[str, int]
    source_map: Dict[str, int]
    reference_time: float
    lambda_decay: float
    snapshot_path: str = ""
    snapshot_sha256: str = ""

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])

    @property
    def num_relations(self) -> int:
        return len(self.relation_map)

    @property
    def relation_names(self) -> List[str]:
        return [k for k, _ in sorted(self.relation_map.items(), key=lambda kv: kv[1])]

    @property
    def mitre_source_id(self) -> int:
        return self.source_map[MITRE_SOURCE_NAME]

    def is_mitre_edge(self) -> Tensor:
        return self.edge_source == self.mitre_source_id

    def threshold_counts(self) -> Dict[str, int]:
        tw = self.threshold_weight
        return {
            "accepted_full_w1": int((tw == 1.0).sum()),
            "accepted_partial_wc": int(((tw > 0.3 + 1e-6) & (tw < 1.0)).sum()),
            "flagged_w0_3": int(((tw - 0.3).abs() < 1e-6).sum()),
        }

    def subset_edges(self, mask_or_idx: Tensor) -> "TKG":
        """New TKG with the selected edges (same nodes)."""
        sel = mask_or_idx
        return TKG(
            num_nodes=self.num_nodes,
            edge_index=self.edge_index[:, sel],
            edge_attr=self.edge_attr[sel],
            threshold_weight=self.threshold_weight[sel],
            edge_type=self.edge_type[sel],
            edge_time=self.edge_time[sel],
            edge_source=self.edge_source[sel],
            edge_time_simulated=self.edge_time_simulated[sel],
            edge_group=self.edge_group[sel],
            node_ids=self.node_ids, node_labels=self.node_labels, node_names=self.node_names,
            relation_map=self.relation_map, source_map=self.source_map,
            reference_time=self.reference_time, lambda_decay=self.lambda_decay,
            snapshot_path=self.snapshot_path, snapshot_sha256=self.snapshot_sha256,
        )


def validate_snapshot(data, node_index: Optional[Dict] = None) -> None:
    """Fail-fast interface checks (raise SnapshotError). See HANDOFF.md for the contract."""
    required = ["edge_index", "edge_attr", "num_nodes", "edge_type", "relation_map",
                "edge_time", "threshold_weight", "edge_source", "source_map",
                "node_ids", "node_labels", "reference_time", "obs_count",
                "edge_time_simulated", "dt_unit"]
    keys = set(data.keys())
    missing = [k for k in required if k not in keys]
    _check(not missing, f"snapshot lacks fields {missing}; Phase 2 needs the Phase 1 "
                        f"export described in phase1/HANDOFF.md (run ingestion_pipeline.py --export-pyg)")

    N = int(data.num_nodes)
    ei = data.edge_index
    _check(ei.dim() == 2 and ei.shape[0] == 2, f"edge_index must be [2,E], got {tuple(ei.shape)}")
    _check(ei.dtype == torch.long, f"edge_index dtype {ei.dtype} != int64")
    E = int(ei.shape[1])
    _check(E > 0, "snapshot has no edges")
    _check(int(ei.min()) >= 0 and int(ei.max()) < N, "edge_index out of [0, num_nodes)")

    def per_edge(name, shape_tail=()):
        t = getattr(data, name)
        _check(tuple(t.shape) == (E, *shape_tail),
               f"{name} shape {tuple(t.shape)} != {(E, *shape_tail)} (per-edge misalignment)")
        return t

    ea = per_edge("edge_attr", (3,))
    _check(torch.isfinite(ea).all(), "edge_attr has non-finite values")
    tw = per_edge("threshold_weight")
    et = per_edge("edge_type")
    tm = per_edge("edge_time")
    src = per_edge("edge_source")
    per_edge("edge_time_simulated")
    oc = per_edge("obs_count")

    # c_nlp: rejected triples (<0.50) are not in the graph.
    c = ea[:, COL_C_NLP]
    _check(bool((c >= 0.5 - 1e-6).all() and (c <= 1.0 + 1e-6).all()), "c_nlp outside [0.5, 1]")
    # threshold_weight must equal the Phase 1 policy applied to the same edge's c_nlp.
    diff = (threshold_policy(c) - tw.double()).abs().max().item()
    _check(diff < 1e-5, f"threshold_weight not aligned with c_nlp (max diff {diff:.3g})")
    # reputation must agree with the edge's source.
    smap = dict(data.source_map)
    _check(MITRE_SOURCE_NAME in smap, f"source_map lacks {MITRE_SOURCE_NAME}: {smap}")
    is_mitre = src == smap[MITRE_SOURCE_NAME]
    _check(bool((ea[is_mitre, COL_REP] == 1.0).all()), "MITRE edges must have source_reputation 1.0")
    _check(bool((ea[~is_mitre, COL_REP] < 1.0).all()), "non-MITRE edges must have source_reputation < 1.0")
    # corroboration column = ln(1+obs)/ln(1+max obs)
    ocd = oc.double()
    corr = torch.log1p(ocd) / math.log1p(ocd.max().item())
    cd = (corr - ea[:, COL_CORR].double()).abs().max().item()
    _check(cd < 1e-5, f"corroboration column not aligned with obs_count (max diff {cd:.3g})")
    # relations
    rmap = dict(data.relation_map)
    R = len(rmap)
    _check(sorted(rmap.values()) == list(range(R)), "relation_map ids are not 0..R-1")
    _check(et.dtype == torch.long and int(et.min()) >= 0 and int(et.max()) < R, "edge_type outside relation_map")
    # time
    _check(str(data.dt_unit) == "hours", f"dt_unit {data.dt_unit!r} != 'hours'")
    _check(bool(torch.isfinite(tm).all()), "edge_time has non-finite values")
    _check(bool((tm[1:] >= tm[:-1]).all()), "edges are not in chronological order (edge_time decreases)")
    _check(float(tm.max()) <= float(data.reference_time) + 1e-6, "edge_time after reference_time")
    # nodes
    _check(len(data.node_ids) == N and len(data.node_labels) == N, "node_ids/node_labels length != num_nodes")
    _check(len(set(data.node_ids)) == N, "node_ids not unique")
    if node_index is not None:
        keys = list(node_index.keys())
        _check(keys == list(data.node_ids), "tkg_node_index.json key order != data.node_ids")
        for i in (0, N // 2, N - 1):
            rec = node_index[data.node_ids[i]]
            _check(rec.get("label") == data.node_labels[i],
                   f"node {i}: index label {rec.get('label')!r} != snapshot label {data.node_labels[i]!r}")


def load_tkg(snapshot_path: str = SNAPSHOT_PATH, node_index_path: str = NODE_INDEX_PATH,
             verbose: bool = True) -> TKG:
    if not os.path.exists(snapshot_path):
        raise FileNotFoundError(f"Phase 1 snapshot not found: {snapshot_path}")
    data = torch.load(snapshot_path, map_location="cpu", weights_only=False)
    node_index = None
    if node_index_path and os.path.exists(node_index_path):
        with open(node_index_path, "r", encoding="utf-8") as f:
            node_index = json.load(f)
    else:
        raise FileNotFoundError(f"node index not found: {node_index_path} (needed for node names)")
    validate_snapshot(data, node_index)
    names = [str(node_index[nid].get("name", "")) for nid in data.node_ids]
    _check(len(data.edge_ids) == data.edge_index.shape[1], "edge_ids length != E")
    groups: Dict[str, int] = {}
    gid = []
    for i, eid in enumerate(data.edge_ids):
        key = "tire:" + eid.split(":")[1] if eid.startswith("tire:") else f"edge:{i}"
        gid.append(groups.setdefault(key, len(groups)))
    tkg = TKG(
        num_nodes=int(data.num_nodes),
        edge_index=data.edge_index.long(),
        edge_attr=data.edge_attr.float(),
        threshold_weight=data.threshold_weight.float(),
        edge_type=data.edge_type.long(),
        edge_time=data.edge_time.double(),
        edge_source=data.edge_source.long(),
        edge_time_simulated=data.edge_time_simulated.bool(),
        edge_group=torch.tensor(gid, dtype=torch.long),
        node_ids=list(data.node_ids), node_labels=list(data.node_labels), node_names=names,
        relation_map=dict(data.relation_map), source_map=dict(data.source_map),
        reference_time=float(data.reference_time), lambda_decay=float(data.lambda_decay),
        snapshot_path=os.path.abspath(snapshot_path), snapshot_sha256=sha256_file(snapshot_path),
    )
    if verbose:
        print(f"[data] snapshot {tkg.num_nodes} nodes, {tkg.num_edges} edges, "
              f"{tkg.num_relations} relations, sha256 {tkg.snapshot_sha256[:12]}")
        print(f"[data] threshold_weight {tkg.threshold_counts()}")
    return tkg


# ─────────────────────────────────────────────────────────────────────────────
# Time
# ─────────────────────────────────────────────────────────────────────────────

def delta_t_hours(edge_time: Tensor, t_query: float) -> Tensor:
    """Age of each edge at query time, in hours (>= 0). float32."""
    return ((t_query - edge_time) / 3600.0).clamp(min=0.0).float()


# ─────────────────────────────────────────────────────────────────────────────
# Chronological split
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Split:
    train_idx: Tensor
    val_idx: Tensor
    t_split: float              # time of the last training edge
    info: Dict = field(default_factory=dict)


def chronological_split(tkg: TKG, val_frac: float = 0.15) -> Split:
    """First (1-val_frac) of edges by edge_time = train, the rest = val.

    Edges with the same timestamp are never split across the boundary
    (the boundary moves forward to the end of the tie group).
    """
    E = tkg.num_edges
    order = torch.argsort(tkg.edge_time, stable=True)
    _check(bool((order == torch.arange(E)).all()), "snapshot edges must already be sorted by time")
    n_train = E - max(1, int(E * val_frac))
    t = tkg.edge_time
    while n_train < E and t[n_train] == t[n_train - 1]:
        n_train += 1
    train_idx = torch.arange(n_train)
    val_idx = torch.arange(n_train, E)
    _check(float(t[train_idx].max()) <= float(t[val_idx].min()), "split is not chronological")
    tr_nodes = torch.zeros(tkg.num_nodes, dtype=torch.bool)
    tr_nodes[tkg.edge_index[:, train_idx].flatten()] = True
    v = tkg.edge_index[:, val_idx]
    unseen = (~tr_nodes[v[0]]) | (~tr_nodes[v[1]])
    mitre = tkg.is_mitre_edge()
    info = {
        "n_train": int(n_train), "n_val": int(E - n_train), "val_frac": val_frac,
        "t_split": float(t[n_train - 1]), "val_t_min": float(t[n_train]), "val_t_max": float(t[-1]),
        "train_mitre": int(mitre[train_idx].sum()), "train_other": int((~mitre[train_idx]).sum()),
        "val_mitre": int(mitre[val_idx].sum()), "val_other": int((~mitre[val_idx]).sum()),
        "val_time_simulated": int(tkg.edge_time_simulated[val_idx].sum()),
        "val_edges_with_unseen_endpoint": int(unseen.sum()),
    }
    return Split(train_idx=train_idx, val_idx=val_idx, t_split=float(t[n_train - 1]), info=info)


# ─────────────────────────────────────────────────────────────────────────────
# Known-triple index (for filtered ranking and filtered negatives)
# ─────────────────────────────────────────────────────────────────────────────

def triple_keys(h: Tensor, r: Tensor, t: Tensor, num_nodes: int, num_relations: int) -> Tensor:
    return (h.long() * num_relations + r.long()) * num_nodes + t.long()


class TripleIndex:
    """Sorted int64 keys of known (head, relation, tail) triples."""

    def __init__(self, heads: Tensor, rels: Tensor, tails: Tensor, num_nodes: int, num_relations: int):
        self.N, self.R = int(num_nodes), int(num_relations)
        self.keys = torch.unique(triple_keys(heads, rels, tails, self.N, self.R))  # sorted

    def contains(self, h: Tensor, r: Tensor, t: Tensor) -> Tensor:
        k = triple_keys(h, r, t, self.N, self.R)
        return torch.isin(k, self.keys)

    def tails_of(self, h: int, r: int) -> Tensor:
        lo = (h * self.R + r) * self.N
        a = torch.searchsorted(self.keys, torch.tensor([lo]))
        b = torch.searchsorted(self.keys, torch.tensor([lo + self.N]))
        return self.keys[a:b] - lo

    @staticmethod
    def from_tkg(tkg: TKG, idx: Optional[Tensor] = None) -> "TripleIndex":
        ei, et = tkg.edge_index, tkg.edge_type
        if idx is not None:
            ei, et = ei[:, idx], et[idx]
        return TripleIndex(ei[0], et, ei[1], tkg.num_nodes, tkg.num_relations)


# ─────────────────────────────────────────────────────────────────────────────
# Content-derived node features (usable for unseen nodes)
# ─────────────────────────────────────────────────────────────────────────────

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _stable_hash(s: str, dim: int) -> int:
    return zlib.crc32(s.encode("utf-8")) % dim


def name_tokens(name: str) -> List[str]:
    n = name.lower().strip()
    words = _TOKEN_RE.findall(n)
    toks = ["w:" + w for w in words]
    padded = "#" + "#".join(words) + "#"
    toks += ["c:" + padded[i:i + 3] for i in range(max(0, len(padded) - 2))]
    return toks


class NodeFeaturizer:
    """name -> hashed word + char-3gram bag (log1p, L2-normalised); label -> one-hot.

    The label vocabulary is fixed at fit time; an unknown label maps to an UNK slot.
    Nothing here depends on node index, so a brand-new node gets features from its
    name and type alone.
    """

    def __init__(self, labels_vocab: Sequence[str], hash_dim: int = NAME_HASH_DIM):
        self.labels_vocab = sorted(set(labels_vocab))
        self.label_to_id = {l: i for i, l in enumerate(self.labels_vocab)}
        self.hash_dim = hash_dim

    @property
    def dim(self) -> int:
        return self.hash_dim + len(self.labels_vocab) + 1

    def __call__(self, names: Sequence[str], labels: Sequence[str]) -> Tensor:
        assert len(names) == len(labels)
        X = torch.zeros(len(names), self.dim)
        for i, (nm, lb) in enumerate(zip(names, labels)):
            for tok in name_tokens(nm):
                X[i, _stable_hash(tok, self.hash_dim)] += 1.0
            X[i, :self.hash_dim] = torch.log1p(X[i, :self.hash_dim])
            nrm = X[i, :self.hash_dim].norm()
            if nrm > 0:
                X[i, :self.hash_dim] /= nrm
            X[i, self.hash_dim + self.label_to_id.get(lb, len(self.labels_vocab))] = 1.0
        return X

    def to_dict(self) -> Dict:
        return {"labels_vocab": self.labels_vocab, "hash_dim": self.hash_dim}

    @staticmethod
    def from_dict(d: Dict) -> "NodeFeaturizer":
        return NodeFeaturizer(d["labels_vocab"], d["hash_dim"])


# ─────────────────────────────────────────────────────────────────────────────
# Encoding graph (with reverse edges)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EncGraph:
    edge_index: Tensor       # [2, 2E'] (forward then reverse)
    edge_attr: Tensor        # [2E', 3]
    threshold_weight: Tensor  # [2E']
    rel_dir: Tensor          # [2E'] relation id, reverse edges offset by R
    dt_hours: Tensor         # [2E']

    def to(self, device) -> "EncGraph":
        return EncGraph(*(t.to(device) for t in (self.edge_index, self.edge_attr,
                                                    self.threshold_weight, self.rel_dir, self.dt_hours)))


def build_enc_graph(edge_index: Tensor, edge_attr: Tensor, threshold_weight: Tensor,
                    edge_type: Tensor, edge_time: Tensor, t_query: float,
                    num_relations: int, add_reverse: bool = True) -> EncGraph:
    E = edge_index.shape[1]
    for name, t in (("edge_attr", edge_attr), ("threshold_weight", threshold_weight),
                    ("edge_type", edge_type), ("edge_time", edge_time)):
        _check(t.shape[0] == E, f"enc graph: {name} has {t.shape[0]} rows for {E} edges")
    dt = delta_t_hours(edge_time, t_query)
    if not add_reverse:
        return EncGraph(edge_index, edge_attr, threshold_weight, edge_type, dt)
    return EncGraph(
        edge_index=torch.cat([edge_index, edge_index.flip(0)], dim=1),
        edge_attr=torch.cat([edge_attr, edge_attr]),
        threshold_weight=torch.cat([threshold_weight, threshold_weight]),
        rel_dir=torch.cat([edge_type, edge_type + num_relations]),
        dt_hours=torch.cat([dt, dt]),
    )


def enc_graph_from_tkg(tkg: TKG, idx: Tensor, t_query: float, add_reverse: bool = True) -> EncGraph:
    return build_enc_graph(tkg.edge_index[:, idx], tkg.edge_attr[idx], tkg.threshold_weight[idx],
                           tkg.edge_type[idx], tkg.edge_time[idx], t_query, tkg.num_relations, add_reverse)
