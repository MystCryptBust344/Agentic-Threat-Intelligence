"""
research/re_inputs.py: the text every relation model sees, built the same way for all models.

Ablation variants (Stage 2):
  types+text    "HTYPE REL TTYPE | ... [E1] head [/E1] ... [E2] tail [/E2] ..."   (phase1 production input)
  text          same sentence and markers, no entity types (types hidden)
  masked+types  type prefix, entity mentions replaced by "[E1]" / "[E2]" (no names)
  masked        no types and no names: only the context words around [E1] / [E2]
  types         "HTYPE REL TTYPE" only
Mentions: TIRE has gold token spans; AZERG / CTINexus give names only, so the occurrence pair
closest together is marked (case-insensitive); a name not found in the text is not marked
(counted in `stats`). Long passages are cut to WINDOW words around the two mentions.
"""
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

VARIANTS = ["types+text", "text", "masked+types", "masked", "types"]
WINDOW = 40          # words kept on each side of the outermost marker
GAP_SPLIT = 60       # passages only: mentions further apart than this many words ...
SPLIT_WINDOW = 25    # ... are shown as two windows of this many words around each mention
stats = Counter()


def _token_char_spans(text: str) -> List[Tuple[int, int]]:
    out, pos = [], 0
    for tok in text.split():
        start = text.index(tok, pos)
        out.append((start, start + len(tok)))
        pos = start + len(tok)
    return out


def _tire_spans(doc, inst) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
    cs = _token_char_spans(doc["text"])
    res = []
    for s, e in (inst.extra["head_span"], inst.extra["tail_span"]):
        if 0 <= s < e <= len(cs):
            res.append((cs[s][0], cs[e - 1][1]))
        else:
            res.append(None)
    return res[0], res[1]


def _occurrences(text: str, name: str) -> List[Tuple[int, int]]:
    if not name:
        return []
    return [(m.start(), m.end()) for m in re.finditer(re.escape(name), text, flags=re.I)]


def _name_spans(doc, inst):
    text = doc["text"]
    h_occ, t_occ = _occurrences(text, inst.head), _occurrences(text, inst.tail)
    if not h_occ:
        stats["head_not_found"] += 1
    if not t_occ:
        stats["tail_not_found"] += 1
    if h_occ and t_occ:
        best = None
        for h in h_occ:
            for t in t_occ:
                if h[0] < t[1] and t[0] < h[1]:      # overlapping mentions: skip this pair
                    continue
                d = abs(h[0] - t[0])
                if best is None or d < best[0]:
                    best = (d, h, t)
        if best:
            return best[1], best[2]
        stats["mentions_overlap"] += 1
    return (h_occ[0] if h_occ else None), (t_occ[0] if t_occ else None)


def spans(doc, inst):
    return _tire_spans(doc, inst) if "head_span" in inst.extra else _name_spans(doc, inst)


def render(doc, inst, variant: str, window: int = WINDOW) -> str:
    prefix = f"{inst.head_type} REL {inst.tail_type}"
    if variant == "types":
        return prefix
    text = doc["text"]
    hs, ts = spans(doc, inst)
    masked = variant.startswith("masked")
    ins = []   # (pos, order, string, replace_end)
    edits = []
    for sp, tag in ((hs, "E1"), (ts, "E2")):
        if sp is None:
            continue
        if masked:
            edits.append((sp[0], sp[1], f" [{tag}] "))
        else:
            edits.append((sp[0], sp[1], f" [{tag}] {text[sp[0]:sp[1]]} [/{tag}] "))
    # apply right to left; drop an edit that overlaps an already applied one
    out, last = text, len(text) + 1
    for s, e, rep in sorted(edits, key=lambda x: -x[0]):
        if e > last:
            continue
        out = out[:s] + rep + out[e:]
        last = s
    words = out.split()
    marks = [k for k, w in enumerate(words) if w in ("[E1]", "[E2]", "[/E1]", "[/E2]")]
    passage = "head_span" not in inst.extra
    if passage and marks and marks[-1] - marks[0] > GAP_SPLIT:
        # mentions far apart in a passage: keep SPLIT_WINDOW words around each mention
        first = [k for k in marks if k <= marks[0] + 3]
        last = [k for k in marks if k >= marks[-1] - 3]
        a = words[max(0, first[0] - SPLIT_WINDOW): first[-1] + SPLIT_WINDOW + 1]
        b = words[max(0, last[0] - SPLIT_WINDOW): last[-1] + SPLIT_WINDOW + 1]
        words = a + ["..."] + b
        stats["passage_gap_split"] += 1
    elif marks and len(words) > 2 * window + (marks[-1] - marks[0]):
        words = words[max(0, marks[0] - window): marks[-1] + window + 1]
    body = " ".join(words)
    return f"{prefix} | {body}" if variant in ("types+text", "masked+types") else body
