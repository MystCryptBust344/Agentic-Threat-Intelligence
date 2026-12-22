"""
kg_adapter.py - build the Phase 3 threat catalog from Phase 1, Phase 2 and ATT&CK.

Reads (never writes) the Phase 1 snapshot (through phase2_data.load_tkg, so all
Phase 2 interface checks run), the node index, enterprise-attack.json and the
Phase 2 embedding export. Produces a ThreatCatalog:

  techniques   active Attack-Pattern nodes with their ATT&CK tactics and platforms
  mitigations  active Course-of-Action nodes that mitigate >= 1 technique
               (minus "Do Not Mitigate" / "Pre-compromise")
  mitigates    [M, T] bool, from the TKG's `mitigates` edges
  actors       active Threat-Actor nodes with >= min_profile techniques
  profiles     [A, T] float, weight of each `uses` edge (Phase 1 threshold_weight:
               1.0 for MITRE, c_nlp-based for TIRE)
  split        train / held-out actors (seeded); held-out actors are the zero-day set
  embeddings   [T, d] technique and [A, d] actor vectors from Phase 2

Usage:
    python kg_adapter.py [--rebuild]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np

import config as C


class CatalogError(RuntimeError):
    pass


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise CatalogError(msg)


@dataclass
class ThreatCatalog:
    tactics: List[str]                    # ATT&CK matrix order (short names)
    tech_ids: List[str]                   # TKG node ids
    tech_names: List[str]
    tech_tactics: List[List[str]]
    tech_platforms: List[List[str]]
    mit_ids: List[str]
    mit_names: List[str]
    mitigates: np.ndarray                 # [M, T] bool
    actor_ids: List[str]
    actor_names: List[str]
    profiles: np.ndarray                  # [A, T] float32, 0 = technique not used
    train_actors: List[int]
    heldout_actors: List[int]
    tech_emb: Optional[np.ndarray] = None  # [T, d] float32
    actor_emb: Optional[np.ndarray] = None  # [A, d] float32
    meta: Dict = field(default_factory=dict)

    # ── derived views (cheap, computed on demand) ────────────────────────────
    @property
    def T(self) -> int:
        return len(self.tech_ids)

    @property
    def M(self) -> int:
        return len(self.mit_ids)

    @property
    def A(self) -> int:
        return len(self.actor_ids)

    @property
    def emb_dim(self) -> int:
        return 0 if self.tech_emb is None else int(self.tech_emb.shape[1])

    def techniques_for(self, tactics, platform: Optional[str] = None) -> np.ndarray:
        """Bool mask [T]: technique has one of `tactics` (and runs on `platform` if given)."""
        tac = set(tactics)
        out = np.zeros(self.T, dtype=bool)
        for i in range(self.T):
            if tac.intersection(self.tech_tactics[i]) and (platform is None or platform in self.tech_platforms[i]):
                out[i] = True
        return out

    def technique_frequency(self, actor_idx: Optional[List[int]] = None) -> np.ndarray:
        """Number of actors (in actor_idx, default all) that use each technique. [T] float."""
        idx = list(range(self.A)) if actor_idx is None else list(actor_idx)
        if not idx:
            return np.zeros(self.T, dtype=np.float64)
        return (self.profiles[idx] > 0).sum(0).astype(np.float64)

    def validate(self) -> None:
        T, M, A = self.T, self.M, self.A
        _check(T > 0 and M > 0 and A > 0, f"empty catalog: T={T} M={M} A={A}")
        _check(len(self.tech_names) == T and len(self.tech_tactics) == T and len(self.tech_platforms) == T,
               "technique fields have different lengths")
        _check(self.mitigates.shape == (M, T) and self.mitigates.dtype == bool, "mitigates must be bool [M,T]")
        _check(self.profiles.shape == (A, T), "profiles must be [A,T]")
        _check(bool((self.profiles >= 0).all()) and bool((self.profiles <= 1).all()), "profile weights outside [0,1]")
        _check(bool((self.mitigates.sum(1) > 0).all()), "a mitigation covers no technique")
        _check(not set(self.train_actors) & set(self.heldout_actors), "train and held-out actors overlap")
        _check(sorted(self.train_actors + self.heldout_actors) == list(range(A)), "actor split does not cover all actors")
        for t in self.tactics:
            _check(isinstance(t, str) and t, "bad tactic name")
        needed = set(C.LATERAL_TACTICS) | set(C.OBJECTIVE_TACTICS)
        for tac in C.STAGE_TACTICS.values():
            needed |= set(tac)
        missing = sorted(needed - set(self.tactics))
        _check(not missing, f"stage tactics {missing} not in the ATT&CK matrix {self.tactics}")
        if self.tech_emb is not None:
            _check(self.tech_emb.shape[0] == T and self.actor_emb is not None and self.actor_emb.shape == (A, self.tech_emb.shape[1]),
                   "embedding shapes do not match the catalog")
            _check(bool(np.isfinite(self.tech_emb).all() and np.isfinite(self.actor_emb).all()), "non-finite embeddings")

    def summary(self) -> Dict:
        sizes = (self.profiles > 0).sum(1)
        return {
            "techniques": self.T, "mitigations": self.M, "actors": self.A,
            "train_actors": len(self.train_actors), "heldout_actors": len(self.heldout_actors),
            "mitigates_edges": int(self.mitigates.sum()),
            "techniques_with_a_mitigation": int((self.mitigates.sum(0) > 0).sum()),
            "profile_size": {"min": int(sizes.min()), "median": float(np.median(sizes)), "max": int(sizes.max())},
            "tactics": self.tactics,
            "emb_dim": self.emb_dim,
            "meta": self.meta,
        }


# ──────────────────────────────────────────────────────────────────────────────
# Building from the real inputs
# ──────────────────────────────────────────────────────────────────────────────
def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _stix_id(node_id: str) -> str:
    """'Attack-Pattern::attack-pattern--uuid' -> 'attack-pattern--uuid'."""
    return node_id.split("::", 1)[1] if "::" in node_id else node_id


def parse_attack(path: str) -> Dict:
    """Tactic order from the matrix; tactics and platforms per attack-pattern STIX id."""
    with open(path, "r", encoding="utf-8") as f:
        bundle = json.load(f)
    objs = bundle["objects"]
    tactic_short = {o["id"]: o["x_mitre_shortname"] for o in objs if o.get("type") == "x-mitre-tactic"}
    matrices = [o for o in objs if o.get("type") == "x-mitre-matrix"
                and not o.get("revoked", False) and not o.get("x_mitre_deprecated", False)]
    _check(len(matrices) == 1, f"expected one ATT&CK matrix, found {len(matrices)}")
    order = [tactic_short[r] for r in matrices[0]["tactic_refs"]]
    techs = {}
    for o in objs:
        if o.get("type") != "attack-pattern":
            continue
        tac = [p["phase_name"] for p in o.get("kill_chain_phases", []) if p.get("kill_chain_name") == "mitre-attack"]
        techs[o["id"]] = {"tactics": tac, "platforms": list(o.get("x_mitre_platforms", []))}
    version = None
    for o in objs:
        if o.get("type") == "x-mitre-collection":
            version = o.get("x_mitre_version")
    return {"tactic_order": order, "techniques": techs, "attack_version": version}


def _is_active(rec: Dict) -> bool:
    props = rec.get("properties", {}) or {}
    return not bool(props.get("revoked", False)) and not bool(props.get("deprecated", False))


def split_actors(actor_ids: List[str], fraction: float, seed: int) -> (List[int], List[int]):
    """Seeded split; ids are sorted first so the split does not depend on input order."""
    order = sorted(range(len(actor_ids)), key=lambda i: actor_ids[i])
    rng = np.random.default_rng(seed)
    perm = [order[i] for i in rng.permutation(len(order))]
    n_held = int(round(fraction * len(perm)))
    held = sorted(perm[:n_held])
    train = sorted(perm[n_held:])
    return train, held


def build_catalog(cfg: Optional[C.CatalogConfig] = None, use_embeddings: bool = True) -> ThreatCatalog:
    cfg = cfg or C.CatalogConfig()
    sys.path.insert(0, C.PHASE2_DIR)
    from phase2_data import load_tkg     # validated loader (shapes, policy, order, node ids)

    tkg = load_tkg(C.SNAPSHOT_PATH, C.NODE_INDEX_PATH, verbose=True)
    with open(C.NODE_INDEX_PATH, "r", encoding="utf-8") as f:
        node_index = json.load(f)
    attack = parse_attack(C.ATTACK_JSON_PATH)

    labels, ids, names = tkg.node_labels, tkg.node_ids, tkg.node_names
    rmap = tkg.relation_map
    _check("uses" in rmap and "mitigates" in rmap, f"relation_map lacks uses/mitigates: {sorted(rmap)}")

    # techniques: active Attack-Pattern nodes known to the ATT&CK file, with >= 1 tactic
    tech_nodes = []
    for i, (lab, nid) in enumerate(zip(labels, ids)):
        if lab != "Attack-Pattern" or not _is_active(node_index[nid]):
            continue
        info = attack["techniques"].get(_stix_id(nid))
        if info is None or not info["tactics"]:
            continue
        tech_nodes.append(i)
    tech_pos = {n: k for k, n in enumerate(tech_nodes)}

    ei = tkg.edge_index.numpy()
    et = tkg.edge_type.numpy()
    tw = tkg.threshold_weight.numpy()

    # mitigations
    excluded = set(C.EXCLUDED_MITIGATION_NAMES)
    mit_cov: Dict[int, set] = {}
    for e in np.nonzero(et == rmap["mitigates"])[0]:
        s, t = int(ei[0, e]), int(ei[1, e])
        if labels[s] != "Course-of-Action" or t not in tech_pos:
            continue
        if not _is_active(node_index[ids[s]]) or names[s] in excluded:
            continue
        mit_cov.setdefault(s, set()).add(tech_pos[t])
    mit_nodes = sorted(mit_cov, key=lambda n: names[n])
    mitigates = np.zeros((len(mit_nodes), len(tech_nodes)), dtype=bool)
    for k, n in enumerate(mit_nodes):
        mitigates[k, sorted(mit_cov[n])] = True

    # actor profiles (uses -> technique); weight = Phase 1 threshold_weight
    prof: Dict[int, Dict[int, float]] = {}
    for e in np.nonzero(et == rmap["uses"])[0]:
        s, t = int(ei[0, e]), int(ei[1, e])
        if labels[s] != "Threat-Actor" or t not in tech_pos or not _is_active(node_index[ids[s]]):
            continue
        d = prof.setdefault(s, {})
        d[tech_pos[t]] = max(d.get(tech_pos[t], 0.0), float(tw[e]))
    actor_nodes = sorted([n for n, d in prof.items() if len(d) >= cfg.min_profile_techniques], key=lambda n: ids[n])
    profiles = np.zeros((len(actor_nodes), len(tech_nodes)), dtype=np.float32)
    for k, n in enumerate(actor_nodes):
        for t, w in prof[n].items():
            profiles[k, t] = w

    actor_ids = [ids[n] for n in actor_nodes]
    train, held = split_actors(actor_ids, cfg.heldout_fraction, cfg.split_seed)

    tech_emb = actor_emb = None
    emb_meta = None
    if use_embeddings:
        import torch
        _check(os.path.exists(C.EMBEDDINGS_PATH), f"Phase 2 embeddings not found: {C.EMBEDDINGS_PATH}")
        ex = torch.load(C.EMBEDDINGS_PATH, map_location="cpu", weights_only=False)
        _check(ex["snapshot_sha256"] == tkg.snapshot_sha256,
               f"embeddings were made from snapshot {ex['snapshot_sha256'][:12]}, "
               f"current snapshot is {tkg.snapshot_sha256[:12]}: re-run phase2/export_embeddings.py")
        _check(list(ex["node_ids"]) == list(ids), "embedding node_ids differ from the snapshot's node order")
        H = ex["embeddings"].float().numpy()
        _check(H.shape[0] == tkg.num_nodes and np.isfinite(H).all(), f"bad embedding matrix {H.shape}")
        tech_emb = H[tech_nodes].astype(np.float32)
        actor_emb = H[actor_nodes].astype(np.float32)
        emb_meta = {"path": os.path.relpath(C.EMBEDDINGS_PATH, C.HERE), "sha256": sha256_file(C.EMBEDDINGS_PATH),
                    "checkpoint": ex.get("checkpoint"), "dim": int(H.shape[1])}

    cat = ThreatCatalog(
        tactics=attack["tactic_order"],
        tech_ids=[ids[n] for n in tech_nodes],
        tech_names=[names[n] for n in tech_nodes],
        tech_tactics=[attack["techniques"][_stix_id(ids[n])]["tactics"] for n in tech_nodes],
        tech_platforms=[attack["techniques"][_stix_id(ids[n])]["platforms"] for n in tech_nodes],
        mit_ids=[ids[n] for n in mit_nodes],
        mit_names=[names[n] for n in mit_nodes],
        mitigates=mitigates,
        actor_ids=actor_ids,
        actor_names=[names[n] for n in actor_nodes],
        profiles=profiles,
        train_actors=train,
        heldout_actors=held,
        tech_emb=tech_emb,
        actor_emb=actor_emb,
        meta={
            "catalog_config": asdict(cfg),
            "attack_version": attack["attack_version"],
            "snapshot_sha256": tkg.snapshot_sha256,
            "attack_sha256": sha256_file(C.ATTACK_JSON_PATH),
            "node_index_sha256": sha256_file(C.NODE_INDEX_PATH),
            "embeddings": emb_meta,
            "heldout_actor_names": [names[actor_nodes[i]] for i in held],
            "profile_edges_by_weight": {"full_1.0": int((profiles == 1.0).sum()),
                                        "partial_or_flagged": int(((profiles > 0) & (profiles < 1.0)).sum())},
        },
    )
    cat.validate()
    return cat


def save_catalog(cat: ThreatCatalog, path: str = C.CATALOG_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(asdict(cat), f)
    with open(os.path.join(os.path.dirname(path), "catalog_summary.json"), "w", encoding="utf-8") as f:
        json.dump(cat.summary(), f, indent=2)


def load_catalog(path: str = C.CATALOG_PATH, rebuild: bool = False) -> ThreatCatalog:
    """Load the cached catalog; rebuild it if missing, requested, or if its inputs changed."""
    if not rebuild and os.path.exists(path):
        with open(path, "rb") as f:
            cat = ThreatCatalog(**pickle.load(f))
        stale = (cat.meta.get("snapshot_sha256") != sha256_file(C.SNAPSHOT_PATH)
                 or (cat.meta.get("embeddings") or {}).get("sha256") != (
                     sha256_file(C.EMBEDDINGS_PATH) if os.path.exists(C.EMBEDDINGS_PATH) else None))
        if not stale:
            cat.validate()
            return cat
        print("[catalog] inputs changed since the cache was built; rebuilding")
    cat = build_catalog()
    save_catalog(cat, path)
    return cat


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rebuild", action="store_true")
    a = p.parse_args()
    cat = load_catalog(rebuild=a.rebuild)
    print(json.dumps({k: v for k, v in cat.summary().items() if k != "meta"}, indent=2))
    print(f"held-out actors ({len(cat.heldout_actors)}): {', '.join(cat.meta['heldout_actor_names'])}")


if __name__ == "__main__":
    main()
