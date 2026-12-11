"""
triplet_extractor.py  —  Phase 1 v2
=====================================
Fixed NER + real per-triplet model confidence.

Key v2 fixes:
  1. NER uses two tiers:
       Tier 1: Explicit entity lists (30+ APTs, 30+ malware) -> confidence cap 1.0
       Tier 2: Capitalized spans that co-occur with relation verbs (novel entities)
               -> labelled "Candidate-Entity", confidence capped at 0.65
       Stopword guard: "used", "against", "Government", etc. never tagged.
  2. extract_from_tire_sample() calls predict_proba() per triplet -> real varying c_NLP.
     v1 used TIRE_SOURCE_CONFIDENCE = 0.85 (constant) — removed entirely.
  3. Confidence diagnostics live in diagnostics.py (held-out split, shared features).
"""

import os
import pickle
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import logging

import numpy as np

from features import (build_feature_str, gold_probability, instance_feature,
                      iter_tire_instances)

logger = logging.getLogger("TripletExtractor")

# ── Paths ──────────────────────────────────────────────────────────────────────
_HERE           = os.path.dirname(os.path.abspath(__file__))
FAST_MODEL_PATH = os.path.join(_HERE, "models", "fast_extractor.pkl")
LABEL_MAP_FILE  = os.path.join(_HERE, "models", "label_map.json")
NER_MODEL_DIR   = os.path.join(_HERE, "models", "ner_cysecbert")   # train_ner_tagger.py


# ══════════════════════════════════════════════════════════════════════════════
#  NER  —  Conservative, two-tier entity recognition
# ══════════════════════════════════════════════════════════════════════════════

# ── Tier 1 explicit lists ──────────────────────────────────────────────────────
_KNOWN_APT = [
    "APT28", "APT29", "APT30", "APT32", "APT33", "APT34", "APT38", "APT41",
    "APT10", "APT15", "APT16", "APT17", "APT18", "APT19",
    "admin@338", "Lazarus Group", "Cozy Bear", "Fancy Bear", "Sandworm",
    "Kimsuky", "OceanLotus", "Turla", "Winnti", "MuddyWater", "Comment Crew",
    "menuPass", "Charming Kitten", "Equation Group", "The Shadow Brokers",
    "Gamaredon", "TA505", "FIN7", "FIN6", "FIN4", "Carbanak", "DarkHydrus",
    "Dragonfly", "Energetic Bear", "Machete", "Sidewinder", "Bitter",
    "Transparent Tribe", "Gorgon Group", "Cobalt Group",
]

_KNOWN_MALWARE = [
    "WannaCry", "NotPetya", "Emotet", "Stuxnet", "BlackEnergy", "Gh0stRAT",
    "PlugX", "Cobalt Strike", "Mimikatz", "Metasploit", "Poison Ivy",
    "DarkComet", "njRAT", "AsyncRAT", "QuasarRAT", "NanoCore", "NetWire",
    "AgentTesla", "FormBook", "Lokibot", "Remcos", "Ursnif", "Trickbot",
    "BazarLoader", "Ryuk", "Conti", "REvil", "DarkSide", "BlackMatter",
    "Dridex", "ZLoader", "IcedID", "SolarWinds", "SUNBURST", "TEARDROP",
    "Havoc", "Brute Ratel", "Sliver", "CobaltStrike", "Meterpreter",
    "PoisonIvy", "FinFisher", "Regin", "Duqu", "Flame",
    "Industroyer", "CRASHOVERRIDE", "Petya", "Bad Rabbit",
    "GandCrab", "Sodinokibi", "Mailto", "Snake",
]

_KNOWN_ATTACK_TECHNIQUES = [
    "spear phishing", "spearphishing", "credential dumping", "credential harvesting",
    "lateral movement", "privilege escalation", "command and control",
    "watering hole", "supply chain attack", "supply chain compromise",
    "man-in-the-middle", "SQL injection", "buffer overflow",
    "DDoS", "distributed denial of service", "brute force",
    "pass the hash", "golden ticket", "Kerberoasting",
    "living off the land", "fileless malware", "fileless attack",
    "drive-by download", "typosquatting", "domain spoofing",
    "phishing", "vishing", "smishing", "pretexting",
]

def _alt(*names: List[str]) -> str:
    """Build regex alternation from a list, longest-first to avoid prefix shadowing."""
    return "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))

_RE_APT       = re.compile(r"\b(?:" + _alt(*_KNOWN_APT) + r"|APT\s*\d+)\b", re.IGNORECASE)
_RE_MALWARE   = re.compile(r"\b(?:" + _alt(*_KNOWN_MALWARE) + r")\b", re.IGNORECASE)
_RE_TECHNIQUE = re.compile(
    r"\b(?:T\d{4}(?:\.\d{3})?|" + _alt(*_KNOWN_ATTACK_TECHNIQUES) + r")\b",
    re.IGNORECASE
)
_RE_CVE    = re.compile(r"\bCVE-\d{4}-\d{4,7}\b")
_RE_DOMAIN = re.compile(
    r"\b(?:https?://)?(?:[a-zA-Z0-9](?:[a-zA-Z0-9\-]{0,61}[a-zA-Z0-9])?\.)"
    r"+(?:com|net|org|io|gov|edu|mil|ru|cn|ir|kp|int)\b"
)
_RE_IDENTITY = re.compile(
    r"\b(?:(?:financial|healthcare|energy|defense|government|banking|retail|"
    r"aerospace|telecommunications|critical\s+infrastructure|media|research|"
    r"pharmaceutical)\s+(?:sector|industry|organization(?:s)?|company|companies|"
    r"agencies?|entities?))\b",
    re.IGNORECASE
)
_RE_SECTEAM = re.compile(
    r"\b(?:CERT|CSIRT|SOC|NOC|Red\s+Team|Blue\s+Team|Security\s+Operations|"
    r"Incident\s+Response)\b",
    re.IGNORECASE
)

# ── Tier 2: candidate entities from relation-verb context ──────────────────────
# Matches: "[relation verb] [Capitalized Multi-Word Span]"
# These are novel/emerging entities not in the explicit lists.
_RE_CANDIDATE = re.compile(
    r"(?:attributed\s+to|used\s+by|deployed\s+by|operated\s+by|"
    r"associated\s+with|linked\s+to|believed\s+to\s+be|identified\s+as|"
    r"tracked\s+(?:as|by)|known\s+as|dubbed|called|carried\s+out\s+by|"
    r"conducted\s+by)\s+([A-Z][a-zA-Z0-9\-]+(?:\s+[A-Z][a-zA-Z0-9\-]+){0,3})"
)

# ── Common English words that should NEVER be tagged as entities ───────────────
_STOPWORDS = frozenset({
    "the","a","an","and","or","but","in","on","at","to","for","of","with",
    "by","from","is","are","was","were","be","been","being","have","has",
    "had","do","does","did","will","would","could","should","may","might",
    "shall","can","not","no","nor","so","yet","both","either","neither",
    "also","just","as","than","if","then","because","since","while","when",
    "where","which","who","whom","what","that","these","those","this","it",
    "its","used","against","using","through","via","into","onto","about",
    "during","after","before","between","among","government","actor","access",
    "system","systems","network","networks","data","information","attack",
    "attacks","target","targets","threat","activity","activities","campaign",
    "campaigns","operation","operations","group","groups","organization",
    "organizations","company","companies","sector","industry","infrastructure",
    "malware","ransomware","backdoor","trojan","worm","exploit","vulnerability",
    "zero","day","code","execution","remote","local","privilege","escalation",
    "lateral","movement","persistence","discovery","collection","exfiltration",
})


def _is_valid_span(text: str) -> bool:
    """Return False if the span is a stopword or contains only stopwords."""
    words = text.lower().split()
    if not words:
        return False
    if all(w in _STOPWORDS for w in words):
        return False
    if len(text.strip()) <= 2:
        return False
    return True


def extract_entities_heuristic(text: str) -> List[Tuple[str, str, float]]:
    """
    Two-tier conservative NER.

    Returns list of (entity_text, entity_label, tier_confidence):
      - Tier 1 explicit matches: tier_confidence = 1.0
      - Tier 2 candidate matches: tier_confidence = 0.65
        These will cap c_NLP at 0.65 (FLAGGED at most) to reflect entity uncertainty.

    v2 fix: "used", "against", "Government", etc. are NEVER tagged.
    """
    results: List[Tuple[str, str, float]] = []
    seen: set = set()

    def _add(pattern: re.Pattern, label: str, conf: float, group: int = 0) -> None:
        for m in pattern.finditer(text):
            span = m.group(group).strip()
            key  = span.lower()
            if span and key not in seen and _is_valid_span(span):
                results.append((span, label, conf))
                seen.add(key)

    # Tier 1 — explicit lists
    _add(_RE_APT,       "Threat-Actor",    1.0)
    _add(_RE_MALWARE,   "Malware",         1.0)
    _add(_RE_TECHNIQUE, "Attack-Pattern",  1.0)
    _add(_RE_CVE,       "Vulnerability",   1.0)
    _add(_RE_DOMAIN,    "Domain",          1.0)
    _add(_RE_IDENTITY,  "Identity",        1.0)
    _add(_RE_SECTEAM,   "Security-Team",   1.0)

    # Tier 2 — candidate entities from relation-verb context
    for m in _RE_CANDIDATE.finditer(text):
        span = m.group(1).strip()
        key  = span.lower()
        if span and key not in seen and _is_valid_span(span):
            results.append((span, "Candidate-Entity", 0.65))
            seen.add(key)

    return results


# NER label -> TIRE entity type code (issue 6). The relation model was trained
# on TIRE type codes inside the feature string ("APT REL MAL | ..."), so raw-text
# entities must use the same codes, and nodes get the same ids as TIRE nodes.
# Candidate-Entity (Tier 2) has no known type: "UNK" (a token the model never saw).
NER_TO_TIRE: Dict[str, str] = {
    "Threat-Actor":     "APT",
    "Malware":          "MAL",
    "Attack-Pattern":   "ACT",
    "Vulnerability":    "VULID",
    "Domain":           "DOM",
    "Identity":         "IDTY",
    "Security-Team":    "SECTEAM",
    "Candidate-Entity": "UNK",
}


# ══════════════════════════════════════════════════════════════════════════════
#  NER  —  fine-tuned CySecBERT tagger (optional, --ner cysecbert)
# ══════════════════════════════════════════════════════════════════════════════
# Word tokens with character offsets. TIRE text is whitespace-tokenised with
# punctuation split off; this keeps names such as X-Agent, CVE-2017-0199 and
# evil.example.com whole and splits a sentence-final full stop.
_WORD_RE = re.compile(r"\w[\w\-.@/:]*\w|\w|[^\w\s]")


class TransformerNER:
    """Token classifier saved by train_ner_tagger.py. Labels are BIO over TIRE type
    codes, so no NER_TO_TIRE mapping is needed. Entity confidence is the mean, over
    the span's words, of the top softmax probability of the word's first word piece."""

    def __init__(self, model_dir: str = NER_MODEL_DIR, max_len: int = 256):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForTokenClassification.from_pretrained(model_dir).eval()
        self.id2lab = {int(k): v for k, v in self.model.config.id2label.items()}
        self.max_len = max_len
        self.model_dir = model_dir

    def entities(self, text: str) -> List[Tuple[int, str, str, float]]:
        """Return [(char_start, surface_text, tire_type, confidence)] in text order."""
        words = [(m.start(), m.end(), m.group()) for m in _WORD_RE.finditer(text)]
        if not words:
            return []
        enc = self.tok([w[2] for w in words], is_split_into_words=True, truncation=True,
                       max_length=self.max_len, return_tensors="pt")
        with self._torch.no_grad():
            probs = self._torch.softmax(self.model(**enc).logits[0], -1)
        tags, confs = ["O"] * len(words), [0.0] * len(words)
        prev = None
        for k, w in enumerate(enc.word_ids(0)):
            if w is not None and w != prev:
                c, i = probs[k].max(-1)
                tags[w], confs[w] = self.id2lab[int(i)], float(c)
            prev = w
        out, k = [], 0
        while k < len(words):
            t = tags[k]
            if t == "O" or "-" not in t:
                k += 1
                continue
            typ, e = t.split("-", 1)[1], k + 1      # a stray I- starts a span, as in seqeval
            while e < len(words) and tags[e] == f"I-{typ}":
                e += 1
            s_char, e_char = words[k][0], words[e - 1][1]
            out.append((s_char, text[s_char:e_char], typ, float(np.mean(confs[k:e]))))
            k = e
        return out


# ══════════════════════════════════════════════════════════════════════════════
#  Data class
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class ExtractedTriplet:
    subject:              str
    subject_label:        str
    relation:             str
    object_:              str
    object_label:         str
    c_nlp:                float   # RAW classifier confidence [0,1] — NOT weighted
    threshold_weight:     float   # Policy weight: 1.0 / raw_conf / 0.3 / 0.0
    effective_confidence: float   # After temporal decay — computed by TKG
    status:               str     # ACCEPTED | FLAGGED | REJECTED
    source_text:          str
    entity_confidence:    float = field(default=1.0)  # Tier confidence of involved entities


# ══════════════════════════════════════════════════════════════════════════════
#  TripletExtractor
# ══════════════════════════════════════════════════════════════════════════════
class TripletExtractor:
    """
    Phase 1 extractor.

    Model: TF-IDF + LogisticRegression loaded from fast_extractor.pkl.
    Features: features.build_feature_str (shared with training; E1 = subject).
    Raw text (extract):        c_nlp = min(max P(relation), T(e1), T(e2))
    Gold TIRE (extract_from_tire_sample):
                               c_nlp = P(gold relation), out-of-fold (issue 1, 3)
    """

    def __init__(self, model_path: str = FAST_MODEL_PATH,
                 label_map_path: str = LABEL_MAP_FILE,
                 ner: str = "rules", ner_model_dir: str = NER_MODEL_DIR):
        if ner not in ("rules", "cysecbert"):
            raise ValueError(f"ner must be 'rules' or 'cysecbert', not {ner!r}")
        self.ner = ner
        self._ner_model = TransformerNER(ner_model_dir) if ner == "cysecbert" else None
        self._pipeline   = None
        self._label_map: Dict[str, int] = {}
        self._classes:   List[str] = []
        self._model_loaded = False
        self.unseen_gold: Dict[str, int] = {}

        if os.path.exists(model_path):
            self._load_model(model_path)
        else:
            print(
                f"[TripletExtractor] No model at '{model_path}'.\n"
                f"  -> Run: python -X utf8 train_relation_extractor.py"
            )

    def _load_model(self, path: str) -> None:
        with open(path, "rb") as f:
            saved = pickle.load(f)
        self._pipeline   = saved["pipeline"]
        self._label_map  = saved["label_map"]
        # Always use the fitted model's own class order (issue 1)
        self._classes    = list(self._pipeline.classes_)
        self._model_loaded = True
        val_acc      = saved.get("val_acc", float("nan"))
        maj_acc      = saved.get("majority_acc", float("nan"))
        guard        = saved.get("guard", {})
        print(f"[TripletExtractor] Model loaded: {path}")
        print(f"  val_acc={val_acc:.4f}  majority_baseline={maj_acc:.4f}  "
              f"conf_std={guard.get('std', float('nan')):.4f}  "
              f"unique_confs={guard.get('unique', '?')}")

    # ── Inference ──────────────────────────────────────────────────────────────
    @staticmethod
    def _build_feature_str(text: str, e1: str, e1_type: str,
                           e2: str, e2_type: str) -> str:
        """Raw-text features (no gold spans); same function as training."""
        return build_feature_str(text, e1, e1_type, e2, e2_type)

    def _classify_relation(self, feature_str: str) -> Tuple[str, float]:
        """Returns (predicted_relation, P(predicted)) — for raw text with no gold label."""
        if not self._model_loaded:
            raise RuntimeError("No relation model loaded; run train_relation_extractor.py")
        proba    = self._pipeline.predict_proba([feature_str])[0]
        pred_idx = int(np.argmax(proba))
        return self._classes[pred_idx], float(proba[pred_idx])

    def score_gold(self, feature_str: str, gold: str) -> float:
        """
        Issue 1: probability of the GOLD relation (not of the argmax class),
        mapped through the model's class list. A gold label never seen in
        training gets c_nlp = 0.0 (rejected); every such case is counted in
        self.unseen_gold and logged.
        """
        if not self._model_loaded:
            raise RuntimeError("No relation model loaded; run train_relation_extractor.py")
        proba = self._pipeline.predict_proba([feature_str])[0]
        p = gold_probability(proba, self._classes, gold)
        if p is None:
            self.unseen_gold[gold] = self.unseen_gold.get(gold, 0) + 1
            logger.warning("gold label %r not in model classes %s -> c_nlp=0.0", gold, self._classes)
            return 0.0
        return p

    @staticmethod
    def _apply_threshold(c: float) -> Tuple[Optional[float], str]:
        if c >= 0.90: return 1.0,  "ACCEPTED"
        if c >= 0.70: return c,    "ACCEPTED"
        if c >= 0.50: return 0.3,  "FLAGGED"
        return None, "REJECTED"

    # ── Public API ─────────────────────────────────────────────────────────────
    def extract(self, text: str) -> List[ExtractedTriplet]:
        """Extract triplets from unstructured/live CTI text (issue 6).

        Entities: tiered NER (Tier 1 lists, Tier 2 candidates). NER labels are
        mapped to TIRE type codes (NER_TO_TIRE) before the feature string is
        built, because the classifier was trained on those codes.
        Confidence: P(predicted relation), capped at the entity tier
        confidence (Tier 2 -> at most 0.65, i.e. FLAGGED at most).
        """
        # Pair direction follows the TIRE annotation scheme: every entity pair is
        # annotated ONCE, with the earlier entity in the sentence as E1/head (all
        # 61,783 TIRE relations have head index < tail index, and entities are listed
        # in text order); the label carries direction (uses / usedBy, targets /
        # targetedBy). The classifier never saw a (later, earlier) pair, so scoring
        # both orders produced a second, inverse edge for every pair. Only
        # (earlier, later) pairs are scored now.
        if getattr(self, "_ner_model", None) is not None:
            # Fine-tuned tagger: TIRE type codes and per-span confidence (the same
            # cap as the rule tiers: c_nlp <= entity confidence).
            found = self._ner_model.entities(text)
        else:
            found = [(text.find(t), t, NER_TO_TIRE.get(lbl, "UNK"), c)
                     for t, lbl, c in extract_entities_heuristic(text)]
        entities = [(t, lbl, c) for pos, t, lbl, c in sorted(found, key=lambda x: (x[0], x[1]))]
        positions = sorted(pos for pos, *_ in found)
        triplets: List[ExtractedTriplet] = []
        for i, (e1_text, e1_label, e1_conf) in enumerate(entities):
            for j, (e2_text, e2_label, e2_conf) in enumerate(entities):
                if j <= i or positions[j] == positions[i]:
                    continue
                feat     = self._build_feature_str(text, e1_text, e1_label,
                                                    e2_text, e2_label)
                relation, c_nlp = self._classify_relation(feat)
                if relation in ("noRelation", "unknown"):
                    continue
                # Candidate-entity cap: if either entity is Tier 2, cap c_nlp at 0.65
                ent_conf = min(e1_conf, e2_conf)
                c_nlp    = min(c_nlp, ent_conf)
                weight, status = self._apply_threshold(c_nlp)
                triplets.append(ExtractedTriplet(
                    subject=e1_text, subject_label=e1_label,
                    relation=relation,
                    object_=e2_text, object_label=e2_label,
                    c_nlp=c_nlp,               # Store RAW confidence
                    threshold_weight=weight or 0.0,  # Policy weight separate
                    effective_confidence=0.0,
                    status=status,
                    source_text=text[:200],
                    entity_confidence=ent_conf,
                ))
        return triplets

    def extract_from_tire_sample(self, sample: Dict, sample_idx: Optional[int] = None,
                                 oof_scores: Optional[Dict[str, Dict]] = None
                                 ) -> List[ExtractedTriplet]:
        """
        Triples from a labelled TIRE sample (gold entities and gold relation).

        Direction (issue 2): subject = entities[rel[2]], object = entities[rel[1]].
        Confidence (issue 1): P(gold relation), never P(argmax class).
        Training-data scoring (issue 3): when oof_scores is given (production
        ingestion), c_nlp is the OUT-OF-FOLD probability for this exact relation
        (key "<sample_idx>:<rel_idx>"), so no sentence is scored by a model
        that was trained on it. Without oof_scores the in-sample model is used;
        that is only valid for sentences the model never trained on.
        """
        text = sample.get("text", "")
        triplets: List[ExtractedTriplet] = []
        for inst in iter_tire_instances([sample], include_no_relation=False):
            if oof_scores is not None:
                if sample_idx is None:
                    raise ValueError("sample_idx is required with oof_scores")
                key = f"{sample_idx}:{inst.rel_idx}"
                if key not in oof_scores:
                    raise KeyError(f"no out-of-fold score for TIRE relation {key}; "
                                   f"re-run train_relation_extractor.py")
                c_nlp = float(oof_scores[key]["p_gold"])
            else:
                c_nlp = self.score_gold(instance_feature(inst), inst.label)

            weight, status = self._apply_threshold(c_nlp)
            triplets.append(ExtractedTriplet(
                subject=inst.head, subject_label=inst.head_type,
                relation=inst.label,
                object_=inst.tail, object_label=inst.tail_type,
                c_nlp=c_nlp,               # Store RAW confidence (not raw * weight)
                threshold_weight=weight or 0.0,  # Policy weight separate
                effective_confidence=0.0,
                status=status,
                source_text=text[:200],
            ))
        return triplets
