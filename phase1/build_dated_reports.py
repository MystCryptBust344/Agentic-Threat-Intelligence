"""
Build a dated raw-text corpus for ingestion_pipeline.py --raw-text.

Each AnnoCTR report has a real publication date: the document creation time
(DCT) in its TimeML file (AnnoCTR/all/time/<doc>.tml). This script writes one
block per report:

    DATE: 2016-06-17
    <report text on one line>

Blocks are separated by a blank line, which is the raw-text format the pipeline
reads. Edges extracted from a dated block carry that date and
edge_time_simulated=False.

Default split is AnnoCTR 'test' (34 reports): not used to build the linking
dictionary (train only) or to pick the fuzzy threshold (dev).

AnnoCTR: Lange et al., LREC-COLING 2024, CC BY-SA 4.0 (attribution required).

    python build_dated_reports.py [--split test] [--out research/data/derived/annoctr_test_reports.txt]
"""
import argparse
import os
import re

_HERE = os.path.dirname(os.path.abspath(__file__))
ANNOCTR = os.path.join(_HERE, "research", "data", "annoctr", "AnnoCTR", "all")
_DCT = re.compile(r'<DCT>\s*<TIMEX3[^>]*value="([^"]+)"')


def report_date(doc_id: str) -> str:
    with open(os.path.join(ANNOCTR, "time", doc_id + ".tml"), encoding="utf-8") as f:
        m = _DCT.search(f.read())
    if not m:
        raise ValueError(f"no DCT in {doc_id}")
    return m.group(1)


def build(split: str, out: str) -> int:
    with open(os.path.join(ANNOCTR, "splits.tsv"), encoding="utf-8") as f:
        docs = [l.split("\t")[0] for l in f.read().splitlines() if l.endswith("\t" + split)]
    blocks = []
    for d in sorted(docs):
        with open(os.path.join(ANNOCTR, "text", d + ".txt"), encoding="utf-8") as f:
            text = " ".join(f.read().split())          # one line: no blank lines inside a block
        blocks.append(f"DATE: {report_date(d)}\n{text}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n\n".join(blocks) + "\n")
    return len(blocks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "dev", "test", "ext"])
    ap.add_argument("--out", default=os.path.join(_HERE, "research", "data", "derived",
                                                  "annoctr_test_reports.txt"))
    a = ap.parse_args()
    n = build(a.split, a.out)
    print(f"wrote {n} dated reports to {a.out}")
