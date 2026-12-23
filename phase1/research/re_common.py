"""
research/re_common.py: experiment setups (dataset x split -> train / val / test instances)
shared by the TF-IDF, frozen-encoder and fine-tuned relation models.

Setups
  TIRE/authors    authors' notebook split (random by sample, 75/12.5/12.5, seed 42)
  TIRE/grouped    phase1 variant-grouped split (models/split_membership.json)
  AZERG/published published train / test; validation = 15% of train passages (seed 42)
Model selection uses `val` only; `test` is scored once per final configuration.
"""
import os
import random
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import datasets as D  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
AZERG_VAL_FRAC = 0.15


def _pairs(docs):
    """[(doc, instance)] in document order."""
    return [(d, i) for d in docs for i in d["instances"]]


def setups(names=("TIRE/authors", "TIRE/grouped", "AZERG/published")):
    out = {}
    cache = {}
    for name in names:
        ds, split = name.split("/")
        if ds not in cache:
            cache[ds] = D.LOADERS[ds]()[0]
        docs = cache[ds]
        parts = defaultdict(list)
        if ds == "TIRE" and split == "authors":
            for d in docs:
                parts[d["published_split"]].append(d)
        elif ds == "TIRE" and split == "grouped":
            for d in docs:
                parts[d["extra"]["grouped_split"]].append(d)
        elif ds == "AZERG":
            train = [d for d in docs if d["published_split"] == "train"]
            ids = sorted(d["doc_id"] for d in train)
            random.Random(42).shuffle(ids)
            val_ids = set(ids[:round(AZERG_VAL_FRAC * len(ids))])
            parts["train"] = [d for d in train if d["doc_id"] not in val_ids]
            parts["val"] = [d for d in train if d["doc_id"] in val_ids]
            parts["test"] = [d for d in docs if d["published_split"] == "test"]
        out[name] = {k: _pairs(parts[k]) for k in ("train", "val", "test")}   # docs with no split are left out
    return out
