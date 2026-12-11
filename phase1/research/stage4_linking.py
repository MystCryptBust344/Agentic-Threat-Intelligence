"""
research/stage4_linking.py: Stage 4, entity linking evaluated against AnnoCTR's MITRE links.

Gold: AnnoCTR (boschresearch/anno-ctr-lrec-coling-2024, commit d510b69, CC-BY-SA-4.0),
`AnnoCTR/linking_mitre_only/{dev,test}.jsonl`: every mention annotated with a MITRE-layer entity.
A gold entity whose `label_link` is an attack.mitre.org URL has an ATT&CK ID (T..., S..., G..., TA...);
others (bosch.com placeholders) are entities outside ATT&CK, for which the right answer is NIL.
System: phase1 `entity_linking.EntityLinker` (exact normalised name / alias, compatible type,
ambiguous -> unlinked) over Enterprise ATT&CK 19.1 (`../enterprise-attack.json`).
AnnoCTR type -> linker type: GROUP->APT, MALWARE->MAL, TOOL->TOOL, TECHNIQUE->ACT; TACTIC and
CON have no compatible type in the linker, so they are never linked (counted as misses).

Metrics (per split): precision = correct ATT&CK links / all links made; recall = correct links /
mentions with an ATT&CK gold; NIL accuracy on mentions whose gold is outside ATT&CK. Secondary:
precision over links to IDs that exist in AnnoCTR's own KG dump (ATT&CK version drift), and
parent-level scores (T1059.001 counts as T1059).
Configurations: exact (tier 1), + learned dictionary (tier 2, AnnoCTR train), + fuzzy (tier 3,
threshold chosen on dev). Test is scored once per configuration.
Usage: python -X utf8 research/stage4_linking.py      Writes research/results/stage4_linking.json
"""
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE1 = os.path.dirname(HERE)
sys.path.insert(0, PHASE1)
from entity_linking import EntityLinker  # noqa: E402
from tkg_store import parse_mitre_bundle  # noqa: E402

ANNOCTR = os.path.join(HERE, "data", "annoctr", "AnnoCTR")
MITRE = os.path.join(os.path.dirname(PHASE1), "enterprise-attack.json")
TYPE_MAP = {"GROUP": "APT", "MALWARE": "MAL", "TOOL": "TOOL", "TECHNIQUE": "ACT"}


def attack_id_from_url(url: str):
    if "attack.mitre.org" not in url:
        return None
    parts = url.rstrip("/").split("/")
    # techniques/T1021/003 -> T1021.003 ; software/S0001 ; groups/G0007 ; tactics/TA0001
    if "techniques" in parts:
        k = parts.index("techniques")
        return ".".join(parts[k + 1:])
    return parts[-1]


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


FUZZY_GRID = [0.5, 0.6, 0.7, 0.8, 0.9]


def evaluate(linker, ms, ext, kb_ids):
    c = Counter()
    per_type = defaultdict(Counter)
    errors = []
    for m in ms:
        gold_ids = {attack_id_from_url(m["label_link"])} - {None}
        gold_in_attack = bool(gold_ids)
        etype = TYPE_MAP.get(m["entity_type"])
        node = linker.resolve(m["mention"], etype) if etype else None
        pred = ext.get(node.split("::", 1)[1]) if node else None
        t = per_type[m["entity_type"]]
        for x in (c, t):
            x["mentions"] += 1
            x["gold_attack" if gold_in_attack else "gold_nil"] += 1
        if pred:
            for x in (c, t):
                x["linked"] += 1
                if pred not in kb_ids:
                    x["linked_outside_annoctr_kb"] += 1
                if pred.split(".")[0] in {g.split(".")[0] for g in gold_ids}:
                    x["correct_parent_level"] += 1
                if pred in gold_ids:
                    x["correct"] += 1
            if pred not in gold_ids and len(errors) < 25:
                errors.append({"mention": m["mention"], "type": m["entity_type"], "gold": sorted(gold_ids) or "NIL",
                               "pred": pred})
        elif not gold_in_attack:
            c["nil_correct"] += 1; t["nil_correct"] += 1
    return c, per_type, errors


def prf(x):
    p = x["correct"] / x["linked"] if x["linked"] else None
    r = x["correct"] / x["gold_attack"] if x["gold_attack"] else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    kb = x["linked"] - x["linked_outside_annoctr_kb"]
    return {"precision": p, "recall": r, "f1": f,
            "precision_links_inside_annoctr_kb": x["correct"] / kb if kb else None,
            "precision_parent_level": x["correct_parent_level"] / x["linked"] if x["linked"] else None,
            "recall_parent_level": x["correct_parent_level"] / x["gold_attack"] if x["gold_attack"] else None,
            "nil_accuracy": x["nil_correct"] / x["gold_nil"] if x["gold_nil"] else None, **dict(x)}


def main():
    bundle = json.load(open(MITRE, encoding="utf-8"))
    ext = {}
    for o in bundle["objects"]:
        for r in o.get("external_references", []) or []:
            if r.get("source_name") == "mitre-attack" and r.get("external_id"):
                ext[o["id"]] = r["external_id"]
    nodes = parse_mitre_bundle(MITRE)["nodes"]
    kb_ids = {attack_id_from_url(e["idx"]) for e in load_jsonl(os.path.join(ANNOCTR, "entities", "mitre_entity.jsonl"))} - {None}
    dict_path = os.path.join(PHASE1, "models", "link_mentions.json")
    mdict = json.load(open(dict_path, encoding="utf-8"))["entries"] if os.path.exists(dict_path) else {}
    data = {sp: load_jsonl(os.path.join(ANNOCTR, "linking_mitre_only", f"{sp}.jsonl")) for sp in ("dev", "test")}
    out = {"system": "phase1 entity_linking.EntityLinker, ATT&CK 19.1",
           "configs": {}, "fuzzy_selection_dev": {}}
    # fuzzy threshold chosen on DEV only (F1), dictionary tier on
    for tau in FUZZY_GRID:
        c, _, _ = evaluate(EntityLinker(nodes, mdict, tau), data["dev"], ext, kb_ids)
        out["fuzzy_selection_dev"][str(tau)] = prf(c)
        print("dev tau", tau, {k: round(v, 3) for k, v in prf(c).items() if k in ("precision", "recall", "f1")})
    tau = max(FUZZY_GRID, key=lambda t: (out["fuzzy_selection_dev"][str(t)]["f1"] or 0, t))
    out["fuzzy_threshold_chosen_on_dev"] = tau
    configs = {"exact": (None, None), "exact+dictionary": (mdict, None), "exact+dictionary+fuzzy": (mdict, tau)}
    for name, (md, ft) in configs.items():
        out["configs"][name] = {}
        for sp, ms in data.items():
            linker = EntityLinker(nodes, md, ft)
            c, per_type, errors = evaluate(linker, ms, ext, kb_ids)
            out["configs"][name][sp] = {"overall": prf(c), "by_type": {k: prf(v) for k, v in sorted(per_type.items())},
                                        "by_tier": linker.summary()["linked_by_tier"],
                                        "error_examples": errors, "documents": len({m["document"] for m in ms})}
            o = out["configs"][name][sp]["overall"]
            print(name, sp, {k: round(v, 3) for k, v in o.items() if k in ("precision", "recall", "f1", "nil_accuracy")})
    out["splits"] = out["configs"]["exact"]     # backwards compatible with the earlier table
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "stage4_linking.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
