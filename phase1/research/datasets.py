"""
research/datasets.py: one loader per relation dataset, all returning the same records.

Doc      = one annotated text unit (TIRE sample, AZERG passage, CTINexus report)
Instance = one labelled entity pair in a doc (head, head_type, tail, tail_type, label)

Every loader returns (docs, meta). Each doc is a dict:
  {"doc_id", "text", "entities": [(name, type)], "instances": [Instance], "published_split",
   "extra": {...}}
`published_split` is the split the dataset's authors used or published (see each loader).
Labels are kept as published except for the spelling fixes listed in AZERG_LABEL_FIXES.
Data files live in research/data/ (git-ignored) or the project's own dataset folders.
"""
import csv
import glob
import hashlib
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE1 = os.path.dirname(HERE)
PROJECT = os.path.dirname(PHASE1)
DATA = os.path.join(HERE, "data")

TIRE_JSON = os.path.join(PROJECT, "TIRE", "dnrti_aug_stix2_je.json")
CYBERNER_CSV = os.path.join(PROJECT, "CyberNER", "dataset", "cyberner_combined_stix.csv")
AZERG_DIR = os.path.join(DATA, "azerg")
CTINEXUS_DIR = os.path.join(DATA, "ctinexus_repo", "ctinexus", "data")

NO_REL = "noRelation"

# AZERG: two labels in the test file are spelling variants of a train label. Mapped so a
# type-pair or text model is not penalised for a typo; counts reported in the data card.
AZERG_LABEL_FIXES = {"is attributed to": "attributed-to", "use": "uses"}


@dataclass
class Instance:
    head: str
    head_type: str
    tail: str
    tail_type: str
    label: str
    key: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def type_pair(self) -> Tuple[str, str]:
        return self.head_type, self.tail_type


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_files(paths: List[str]) -> str:
    """One digest over several files (sorted by path, path and content hashed)."""
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(os.path.relpath(p, PROJECT).replace("\\", "/").encode())
        h.update(sha256_file(p).encode())
    return h.hexdigest()


# ── TIRE ──────────────────────────────────────────────────────────────────────
def tire_published_split(n: int) -> List[str]:
    """Split procedure of the dataset authors' notebook (TIRE/JE_BERT_CRF.ipynb, cell 4):
    train_test_split(samples, test_size=0.25, random_state=42), then the 25% split 50/50
    into val and test (random_state=42). Sample-level, so identical sentences can land in
    different splits. Applied here to dnrti_aug_stix2_je.json (the notebook loads a file
    named dnrti_for_je.json)."""
    from sklearn.model_selection import train_test_split
    idx = list(range(n))
    train, temp = train_test_split(idx, test_size=0.25, random_state=42)
    val, test = train_test_split(temp, test_size=0.5, random_state=42)
    out = [""] * n
    for name, part in (("train", train), ("val", val), ("test", test)):
        for i in part:
            out[i] = name
    return out


def load_tire():
    import sys
    sys.path.insert(0, PHASE1)
    from features import iter_tire_instances, load_split_membership, text_key
    raw = json.load(open(TIRE_JSON, encoding="utf-8"))
    pub = tire_published_split(len(raw))
    grouped = {k: name for name, keys in load_split_membership().items() for k in keys}
    by_sample = defaultdict(list)
    for t in iter_tire_instances(raw):
        by_sample[t.sample_idx].append(Instance(t.head, t.head_type, t.tail, t.tail_type, t.label,
                                                key=t.key, extra={"head_span": t.head_span,
                                                                  "tail_span": t.tail_span}))
    docs = []
    for i, s in enumerate(raw):
        ents = [(e[2], e[3]) for e in s.get("entities", [])]
        docs.append({"doc_id": f"tire:{i}", "text": s["text"], "entities": ents,
                     "instances": by_sample.get(i, []), "published_split": pub[i],
                     "extra": {"grouped_split": grouped.get(text_key(s["text"])),
                               "raw_entities": s.get("entities", []),
                               "relations": s.get("relations", [])}})
    meta = {"name": "TIRE", "files": [TIRE_JSON], "sha256": sha256_file(TIRE_JSON),
            "source": "https://github.com/imouiche/TIRE (commit 5a048ab)",
            "license": "none stated (no LICENSE file in the repository or README)",
            "published_split": "reconstructed from the authors' notebook: random 75/12.5/12.5 by sample, seed 42",
            "has_negatives": True}
    return docs, meta


# ── AZERG ─────────────────────────────────────────────────────────────────────
_T3_RE = re.compile(r"### Source Entity:\n(.*?)\n### Target Entity: (.*?)\n(?:### Possible Relationship Labels:\n(.*?)\n)?### Text Passage:\n(.*)", re.S)


def _azerg_task(split: str, task: str) -> list:
    return json.load(open(os.path.join(AZERG_DIR, split, f"azerg_{task}_{split}.json"), encoding="utf-8"))


def load_azerg():
    """Consolidated passage records (positives) plus the T3 'NO' candidate pairs as
    noRelation negatives. Published split: train (AnnoCTRPlus 744 + AZERG 62 passages) /
    test (AZERG 108 passages). T4 'Possible Relationship Labels' (the label set the task
    offers for each pair) are kept in instance.extra['candidates']."""
    docs, n_unmatched, n_untyped, fixes = [], 0, 0, defaultdict(int)
    files = []
    for split in ("train", "test"):
        path = os.path.join(AZERG_DIR, "consolidated", f"{split}.json")
        files.append(path)
        recs = json.load(open(path, encoding="utf-8"))
        # candidate label lists from T4 (positives) and negatives from T3
        t4 = defaultdict(list)
        for ex in _azerg_task(split, "T4"):
            m = _T3_RE.match(ex["input"])
            if m:
                t4[(m.group(1).strip(), m.group(2).strip())].append(m.group(3))
        neg = []
        for ex in _azerg_task(split, "T3"):
            if "<related>NO" not in ex["output"]:
                continue
            m = _T3_RE.match(ex["input"])
            neg.append((m.group(1).strip(), m.group(2).strip(), m.group(4)))
        files += [os.path.join(AZERG_DIR, split, f"azerg_{t}_{split}.json") for t in ("T3", "T4")]
        rec_docs = []
        for r in recs:
            types = defaultdict(set)
            for e in r["entities"]:
                types[e["name"]].add(e["type"])
            ent_type = {k: sorted(v)[0] for k, v in types.items()}
            inst = []
            for j, x in enumerate(r["relations"]):
                lab = x["relationship_type"]
                if lab in AZERG_LABEL_FIXES:
                    fixes[lab] += 1
                    lab = AZERG_LABEL_FIXES[lab]
                h, t = x["source_ref"], x["target_ref"]
                if h not in ent_type or t not in ent_type:
                    n_untyped += 1
                    continue
                cands = t4.get((h, t), [None])[0]
                inst.append(Instance(h, ent_type[h], t, ent_type[t], lab, key=f"{r['record_id']}:{j}",
                                     extra={"candidates": cands}))
            d = {"doc_id": f"azerg:{r['record_id']}", "text": r["paragraph"],
                 "entities": [(e["name"], e["type"]) for e in r["entities"]], "instances": inst,
                 "published_split": split,
                 "extra": {"source_dataset": r["source_dataset"], "ent_type": ent_type}}
            rec_docs.append(d)
        # attach negatives: the passage in T3 contains the record paragraph
        for h, t, passage in neg:
            hits = [d for d in rec_docs if d["text"].strip() and d["text"].strip() in passage
                    and h in d["extra"]["ent_type"] and t in d["extra"]["ent_type"]]
            if not hits:
                n_unmatched += 1
                continue
            d = max(hits, key=lambda d: len(d["text"]))
            et = d["extra"]["ent_type"]
            d["instances"].append(Instance(h, et[h], t, et[t], NO_REL, key=f"{d['doc_id']}:neg:{h}|{t}"))
        docs += rec_docs
    meta = {"name": "AZERG", "files": files, "sha256": sha256_files(files),
            "source": "https://huggingface.co/datasets/QCRI/AZERG-Dataset (revision 7c2abf6)",
            "license": "Apache-2.0 (dataset card)",
            "published_split": "train / test as published (consolidated config)",
            "has_negatives": True,
            "notes": {"relations_with_untyped_endpoint_dropped": n_untyped,
                      "t3_negatives_not_matched_to_a_passage": n_unmatched,
                      "label_spelling_fixes": dict(fixes)}}
    return docs, meta


# ── CTINexus ──────────────────────────────────────────────────────────────────
def load_ctinexus():
    """149 annotated reports (explicit triplets, open relation vocabulary, no negatives).
    Published split: the repository's test/ folder (11 reports) vs demo/ (148, used as
    in-context examples); the two folders overlap (reported in the audit)."""
    files = sorted(glob.glob(os.path.join(CTINEXUS_DIR, "annotation", "*.json")))
    test_names = {os.path.basename(p) for p in glob.glob(os.path.join(CTINEXUS_DIR, "test", "*.json"))}
    docs, n_untyped = [], 0
    for p in files:
        d = json.load(open(p, encoding="utf-8"))
        name = os.path.basename(p)
        et = {e["entity_name"]: e["entity_type"] for e in d["entities"]}
        inst = []
        for j, t in enumerate(d["explicit_triplets"]):
            if t["subject"] not in et or t["object"] not in et:
                n_untyped += 1
                continue
            inst.append(Instance(t["subject"], et[t["subject"]], t["object"], et[t["object"]],
                                 t["relation"].strip().lower(), key=f"{name}:{j}"))
        docs.append({"doc_id": f"ctinexus:{name}", "text": d["text"],
                     "entities": [(e["entity_name"], e["entity_type"]) for e in d["entities"]],
                     "instances": inst, "published_split": "test" if name in test_names else "train",
                     "extra": {}})
    all_files = files + sorted(glob.glob(os.path.join(CTINEXUS_DIR, "test", "*.json")))
    meta = {"name": "CTINexus", "files": all_files, "sha256": sha256_files(all_files),
            "source": "https://github.com/peng-gao-lab/CTINexus (commit 0c68853), ctinexus/data",
            "license": "MIT (repository LICENSE.txt; no separate data license)",
            "published_split": "test/ folder (11 reports) vs the other annotation files",
            "has_negatives": False,
            "notes": {"triplets_with_untyped_endpoint_dropped": n_untyped,
                      "labels": "open vocabulary, lower-cased"}}
    return docs, meta


# ── CyberNER (sentences only, for overlap checks) ─────────────────────────────
def load_cyberner_sentences() -> Dict[str, List[str]]:
    """{source corpus: [sentence text]} from the harmonised CyberNER CSV."""
    sents = defaultdict(lambda: defaultdict(list))
    with open(CYBERNER_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sents[row["Source"]][row["Sentence_ID"]].append(row["Word"])
    return {src: [" ".join(w) for w in by_id.values()] for src, by_id in sents.items()}


LOADERS = {"TIRE": load_tire, "AZERG": load_azerg, "CTINexus": load_ctinexus}


# ── DNRTI-JE (TIJERE repository) ──────────────────────────────────────────────
DNRTI_JE_JSON = os.path.join(HERE, "data", "tijere", "dnrti-je.json")


def load_dnrti_je():
    """DNRTI-JE (github.com/imouiche/TIJERE, commit d32c93d): 6,579 samples, DNRTI entity
    labels (HackOrg, Org, Area, ...). Same record format as the TIRE file. Its published split is
    the authors' notebook procedure (TIJERE/TIRE JE_BERT_CRF.ipynb cell 4), which loads
    'dnrti_for_je.json' and prints 4,934 / 822 / 823 = 6,579 samples, the size of this file."""
    import sys
    sys.path.insert(0, PHASE1)
    from features import iter_tire_instances
    raw = json.load(open(DNRTI_JE_JSON, encoding="utf-8"))
    pub = tire_published_split(len(raw))
    by_sample = defaultdict(list)
    for t in iter_tire_instances(raw):
        by_sample[t.sample_idx].append(Instance(t.head, t.head_type, t.tail, t.tail_type, t.label,
                                                key=t.key, extra={"head_span": t.head_span,
                                                                  "tail_span": t.tail_span}))
    docs = [{"doc_id": f"dnrtije:{i}", "text": s["text"], "entities": [(e[2], e[3]) for e in s.get("entities", [])],
             "instances": by_sample.get(i, []), "published_split": pub[i],
             "extra": {"raw_entities": s.get("entities", []), "relations": s.get("relations", [])}}
            for i, s in enumerate(raw)]
    meta = {"name": "DNRTI-JE", "files": [DNRTI_JE_JSON], "sha256": sha256_file(DNRTI_JE_JSON),
            "source": "https://github.com/imouiche/TIJERE (commit d32c93d)",
            "license": "none stated (no LICENSE file; paper says the dataset is publicly available on GitHub)",
            "published_split": "authors' notebook: random 75/12.5/12.5 by sample, seed 42 (4,934/822/823)",
            "has_negatives": True}
    return docs, meta
