"""
entity_linking.py — link TIRE / raw-text entities to MITRE ATT&CK nodes (issue 7)
================================================================================
Tier 1 rules (exact; always on):
  * A TIRE entity "MAL::Poison Ivy" links to a MITRE node only if its
    NORMALISED name equals the normalised MITRE name or one of the MITRE
    aliases (aliases / x_mitre_aliases), AND the types are compatible.
  * Normalisation: Unicode NFKC, case-fold, drop everything that is not a
    letter or digit ("APT-28", "apt 28" and "APT28" all become "apt28").
  * Exactly one compatible MITRE candidate -> linked (the TIRE mention uses
    the MITRE node id). Two or more -> AMBIGUOUS: left unmerged and listed
    for review. Revoked / deprecated MITRE objects are never link targets.
  * Every decision is logged.
Optional tiers, tried only when tier 1 finds no candidate (gap: linking recall 0.17):
  2. Learned mention dictionary (models/link_mentions.json, built by build_link_dictionary.py
     from AnnoCTR's TRAIN linking split): a normalised surface form seen at least twice in
     train with one ATT&CK target for >= 80% of its occurrences links to that target, if the
     target type is compatible.
  3. Fuzzy name match: character 3-5-gram TF-IDF cosine between the mention and the names /
     aliases of compatible MITRE nodes; linked only if the best score >= threshold and beats
     the runner-up node by >= 0.05. The threshold is chosen on AnnoCTR DEV
     (research/stage4_linking.py), never on test.
  Each decision records its tier ("exact", "dictionary", "fuzzy").
"""

import json
import re
import unicodedata
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

# TIRE / NER entity type -> compatible MITRE node labels
COMPATIBLE = {
    "APT": {"Threat-Actor"},
    "MAL": {"Malware", "Tool"},
    "TOOL": {"Malware", "Tool"},
    "ACT": {"Attack-Pattern"},
}


def normalise(name: str) -> str:
    s = unicodedata.normalize("NFKC", name).casefold()
    return re.sub(r"[^0-9a-z]+", "", s) if s.isascii() else re.sub(r"[\W_]+", "", s)


FUZZY_MARGIN = 0.05


class EntityLinker:
    def __init__(self, mitre_nodes: Iterable, mention_dict: Optional[Dict] = None,
                 fuzzy_threshold: Optional[float] = None):
        """mitre_nodes: TKGNode objects from tkg_store.parse_mitre_bundle.
        mention_dict: {normalised mention: node_id} (tier 2); fuzzy_threshold: tier 3 on if set."""
        mitre_nodes = list(mitre_nodes)
        self._label_of = {n.node_id: n.label for n in mitre_nodes}
        self._name_of = {n.node_id: n.name for n in mitre_nodes}
        self._mention_dict = {k: v for k, v in (mention_dict or {}).items() if v in self._label_of}
        self._fuzzy_threshold = fuzzy_threshold
        self._fuzzy = None
        self._index: Dict[Tuple[str, str], List[Tuple[str, str, str]]] = defaultdict(list)
        for n in mitre_nodes:
            props = n.properties or {}
            if props.get("revoked") or props.get("deprecated"):
                continue
            # Ordered (name first, then sorted aliases), never a set: the first
            # entry per key is reported as "matched_on", so set iteration order
            # (which depends on PYTHONHASHSEED) made the link log differ between runs.
            names = list(dict.fromkeys([n.name, *sorted(props.get("aliases", []))]))
            for nm in names:
                key = normalise(nm)
                if key:
                    entry = (n.node_id, n.name, nm)
                    if entry not in self._index[(key, n.label)]:
                        self._index[(key, n.label)].append(entry)
        self.decisions: List[Dict] = []
        self._cache: Dict[Tuple[str, str], Optional[str]] = {}
        if fuzzy_threshold is not None:
            self._build_fuzzy(mitre_nodes)

    def _build_fuzzy(self, mitre_nodes) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        rows = []   # (node_id, label, surface)
        for n in mitre_nodes:
            props = n.properties or {}
            if props.get("revoked") or props.get("deprecated"):
                continue
            for nm in dict.fromkeys([n.name, *sorted(props.get("aliases", []))]):
                rows.append((n.node_id, n.label, nm))
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True, sublinear_tf=True)
        mat = vec.fit_transform([r[2] for r in rows])
        self._fuzzy = (vec, mat, rows)

    def _fuzzy_match(self, name: str, labels) -> Optional[Tuple[str, float, str]]:
        vec, mat, rows = self._fuzzy
        sims = (mat @ vec.transform([name]).T).toarray().ravel()
        best = {}   # node_id -> (score, surface)
        for k in sims.nonzero()[0]:
            nid, lbl, surf = rows[k]
            if lbl in labels and sims[k] > best.get(nid, (0.0, ""))[0]:
                best[nid] = (float(sims[k]), surf)
        if not best:
            return None
        ranked = sorted(best.items(), key=lambda kv: (-kv[1][0], kv[0]))
        top_id, (top, surf) = ranked[0]
        second = ranked[1][1][0] if len(ranked) > 1 else 0.0
        if top >= self._fuzzy_threshold and top - second >= FUZZY_MARGIN:
            return top_id, top, surf
        return None

    def resolve(self, name: str, etype: str) -> Optional[str]:
        """Return the MITRE node id for an unambiguous exact match, else None."""
        ck = (name, etype)
        if ck in self._cache:
            return self._cache[ck]
        labels = COMPATIBLE.get(etype)
        result = None
        if labels:
            key = normalise(name)
            cands = {}
            for lbl in sorted(labels):
                for node_id, mitre_name, matched in self._index.get((key, lbl), []):
                    cands.setdefault(node_id, (mitre_name, matched, lbl))
            if len(cands) == 1:
                node_id, (mname, matched, lbl) = next(iter(cands.items()))
                result = node_id
                self.decisions.append({"entity": f"{etype}::{name}", "status": "linked",
                                       "mitre_id": node_id, "mitre_name": mname,
                                       "mitre_label": lbl, "matched_on": matched,
                                       "normalised": key, "tier": "exact"})
            elif len(cands) > 1:
                self.decisions.append({"entity": f"{etype}::{name}", "status": "ambiguous",
                                       "normalised": key,
                                       "candidates": [{"mitre_id": i, "mitre_name": v[0],
                                                       "matched_on": v[1], "mitre_label": v[2]}
                                                      for i, v in sorted(cands.items())]})
            else:
                nid = self._mention_dict.get(key)
                if nid is not None and self._label_of[nid] in labels:
                    result = nid
                    self.decisions.append({"entity": f"{etype}::{name}", "status": "linked",
                                           "mitre_id": nid, "mitre_name": self._name_of[nid],
                                           "mitre_label": self._label_of[nid], "matched_on": name,
                                           "normalised": key, "tier": "dictionary"})
                elif self._fuzzy is not None:
                    m = self._fuzzy_match(name, labels)
                    if m:
                        nid, score, surf = m
                        result = nid
                        self.decisions.append({"entity": f"{etype}::{name}", "status": "linked",
                                               "mitre_id": nid, "mitre_name": self._name_of[nid],
                                               "mitre_label": self._label_of[nid], "matched_on": surf,
                                               "normalised": key, "tier": "fuzzy",
                                               "score": round(score, 4)})
        self._cache[ck] = result
        return result

    def summary(self) -> Dict[str, int]:
        linked = [d for d in self.decisions if d["status"] == "linked"]
        return {"linked_entities": len(linked),
                "linked_by_tier": {t: sum(d.get("tier") == t for d in linked)
                                   for t in ("exact", "dictionary", "fuzzy")},
                "linked_mitre_nodes": len({d["mitre_id"] for d in linked}),
                "ambiguous_entities": sum(d["status"] == "ambiguous" for d in self.decisions)}

    def write(self, links_path: str, ambiguous_path: str) -> None:
        with open(links_path, "w", encoding="utf-8") as f:
            for d in self.decisions:
                if d["status"] == "linked":
                    f.write(json.dumps(d, sort_keys=True) + "\n")
        with open(ambiguous_path, "w", encoding="utf-8") as f:
            json.dump([d for d in self.decisions if d["status"] == "ambiguous"], f,
                      indent=2, sort_keys=True)
