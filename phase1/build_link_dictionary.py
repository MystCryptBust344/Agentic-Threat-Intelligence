"""
build_link_dictionary.py — tier-2 mention dictionary for entity_linking.EntityLinker.

Source: AnnoCTR (boschresearch/anno-ctr-lrec-coling-2024, CC-BY-SA-4.0), the TRAIN split of
`AnnoCTR/linking_mitre_only/train.jsonl` only (dev is used to choose settings, test to report).
For every mention whose gold link is an ATT&CK page, the normalised surface form is counted per
ATT&CK ID. A form becomes a dictionary entry only if it was seen >= MIN_COUNT times and one target
has >= MIN_SHARE of its occurrences; the ATT&CK ID is mapped to the MITRE node id of
../enterprise-attack.json (ATT&CK 19.1). IDs not present (or revoked/deprecated) there are skipped.
Output: models/link_mentions.json ({"entries": {normalised: node_id}, provenance, counts}).
The output is derived from CC-BY-SA data: keep the attribution in the file if it is shared.
Usage: python -X utf8 build_link_dictionary.py [--annoctr DIR]
"""
import argparse
import json
import os
from collections import Counter, defaultdict

from entity_linking import normalise
from tkg_store import parse_mitre_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
MITRE = os.path.join(os.path.dirname(HERE), "enterprise-attack.json")
DEFAULT_ANNOCTR = os.path.join(HERE, "research", "data", "annoctr", "AnnoCTR")
OUT = os.path.join(HERE, "models", "link_mentions.json")
MIN_COUNT, MIN_SHARE = 2, 0.8


def attack_id_from_url(url: str):
    if "attack.mitre.org" not in url:
        return None
    parts = url.rstrip("/").split("/")
    if "techniques" in parts:
        k = parts.index("techniques")
        return ".".join(parts[k + 1:])
    return parts[-1]


def attack_id_to_node(bundle_path: str = MITRE) -> dict:
    bundle = json.load(open(bundle_path, encoding="utf-8"))
    ext = {}
    for o in bundle["objects"]:
        for r in o.get("external_references", []) or []:
            if r.get("source_name") == "mitre-attack" and r.get("external_id"):
                ext[o["id"]] = r["external_id"]
    out = {}
    for n in parse_mitre_bundle(bundle_path)["nodes"]:
        props = n.properties or {}
        if props.get("revoked") or props.get("deprecated"):
            continue
        aid = ext.get(n.node_id.split("::", 1)[1])
        if aid:
            out[aid] = n.node_id
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annoctr", default=DEFAULT_ANNOCTR)
    a = ap.parse_args()
    path = os.path.join(a.annoctr, "linking_mitre_only", "train.jsonl")
    to_node = attack_id_to_node()
    counts = defaultdict(Counter)
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        m = json.loads(line)
        aid = attack_id_from_url(m["label_link"])
        key = normalise(m["mention"])
        if aid and key:
            counts[key][aid] += 1
    entries, skipped = {}, Counter()
    for key, c in sorted(counts.items()):
        n = sum(c.values())
        aid, top = c.most_common(1)[0]
        if n < MIN_COUNT:
            skipped["seen_once"] += 1
        elif top / n < MIN_SHARE:
            skipped["no_dominant_target"] += 1
        elif aid not in to_node:
            skipped["target_not_in_attack_19_1"] += 1
        else:
            entries[key] = to_node[aid]
    out = {"source": "AnnoCTR train split, linking_mitre_only/train.jsonl (CC-BY-SA-4.0, Bosch Research)",
           "rule": {"min_count": MIN_COUNT, "min_share": MIN_SHARE},
           "n_surface_forms_seen": len(counts), "n_entries": len(entries), "skipped": dict(skipped),
           "entries": entries}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print(f"{len(entries)} entries from {len(counts)} surface forms; skipped {dict(skipped)} -> {OUT}")


if __name__ == "__main__":
    main()
