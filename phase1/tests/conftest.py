"""Shared pytest setup for the Phase 1 test suite."""
import os
import sys
from pathlib import Path

PHASE1_DIR = Path(__file__).resolve().parent.parent
if str(PHASE1_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE1_DIR))
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

TIRE_JSON = PHASE1_DIR.parent / "TIRE" / "dnrti_aug_stix2_je.json"
MITRE_JSON = PHASE1_DIR.parent / "enterprise-attack.json"
MODEL_PKL = PHASE1_DIR / "models" / "fast_extractor.pkl"
