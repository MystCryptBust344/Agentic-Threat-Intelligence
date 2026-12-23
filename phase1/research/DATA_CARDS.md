# Data cards

Checked on 2026-12-05. Hashes are SHA-256 (for multi-file datasets: one digest over the sorted files,
computed by `research/datasets.py::sha256_files`). Downloaded data is in `research/data/` (git-ignored,
not redistributed). Counts are produced by `python -X utf8 research/stage1_audit.py`.

## Used

| Dataset | Source and version | License | SHA-256 | Size | Published split | Negatives |
|---|---|---|---|---|---|---|
| TIRE (`dnrti_aug_stix2_je.json`) | https://github.com/imouiche/TIRE, commit 5a048ab (2025-12-23); copy already in `../TIRE/` | **None stated** (no LICENSE file, README asks for citation). Already used by the project; not redistributed here | `cff6d03d...c47b69` | 7,947 samples, 5,863 distinct texts (5,398 variant groups after phase1 normalisation), 61,783 labelled pairs, 16 labels (incl. noRelation), 19 entity types | None published. The authors' notebook (`JE_BERT_CRF.ipynb`, cell 4) splits samples at random 75 / 12.5 / 12.5 with seed 42; reproduced in `datasets.tire_published_split` | Yes: every entity pair in a sample is labelled (24,185 noRelation) |
| DNRTI-JE (`dnrti-je.json`, Stage 1 audit only) | https://github.com/imouiche/TIJERE, commit d32c93d (2025-12-22) | **None stated** (no LICENSE file; the TIJERE paper says it is publicly available on GitHub). Same status as TIRE; used locally for the audit, not redistributed | `d6fb735c...6895ce` | 6,579 samples, 4,601 distinct texts, 40,965 labelled pairs, 16 labels, 12 DNRTI entity types (TIJERE paper says 6,592 sentences) | The authors' notebook split (random 75/12.5/12.5, seed 42) prints 4,934/822/823, which matches this file; reproduced exactly | Yes: every entity pair labelled (17,424 noRelation) |
| AZERG | https://huggingface.co/datasets/QCRI/AZERG-Dataset, revision 7c2abf6 (consolidated config + T3/T4 task files) | **Apache-2.0** (dataset card) | `0e0eff46...f17609` | 914 passages (train 806 = 744 AnnoCTRPlus + 62 AZERG; test 108 AZERG), 2,273 labelled pairs, 23 relation labels + noRelation, 11 STIX types | train / test as published | 277 pairs answered NO in task T3 (204 train, 73 test), attached as noRelation |
| CTINexus | https://github.com/peng-gao-lab/CTINexus, commit 0c68853, `ctinexus/data` | **MIT** (repository LICENSE.txt; no separate data license) | `5bfaec65...08558b` | 149 reports, 1,704 typed explicit triplets, 803 distinct relation strings (open vocabulary), 25 entity types | `test/` folder (11 reports) vs the rest | None |
| CyberNER (overlap checks and Stage 3 only) | https://github.com/ChammakhYasir/CyberNER (was yasirech-chammakhy), commit 043ed1a; copy in `../CyberNER/` | **None stated** on GitHub | `c07001f5...1510fd` (`cyberner_combined_stix.csv`) | 609,922 tokens; CyNER 4,372, DNRTI 6,582, APTNER 10,042, Attacker 2,481 sentences | n/a | n/a (NER only) |

Label changes made by the loaders (all documented in code):
- AZERG: `is attributed to` -> `attributed-to` (10 test pairs), `use` -> `uses` (2 test pairs): spelling
  variants of train labels. 79 relations whose endpoint name is not in the passage's entity list are dropped
  (no type available).
- CTINexus: relation strings lower-cased and stripped; 120 triplets whose endpoint is not in the entity
  list are dropped.
- TIRE: relation direction read as in `phase1/features.py` (tuple = [label, tail, head]).

## Considered and not used

| Dataset | Why not | Where checked |
|---|---|---|
| STIXnet | https://github.com/Mhackiori/STIXnet: annotations present, **no license** | GitHub API |
| CDTier | https://github.com/MuYu-z/CDTier: Chinese relation data, **no license** | GitHub API |
| STIX 2.1 + ATT&CK dataset (arXiv 2607.23312) | **Not released** ("will be made publicly available upon acceptance"); no license stated | arXiv HTML |
| AnnoCTR | CC-BY-SA-4.0 (https://github.com/boschresearch/anno-ctr-lrec-coling-2024); **no relation annotations**; reserved for Stage 4 (entity-linking gold) and Stage 6 (dates). Its passages are already part of AZERG train (AnnoCTRPlus) | GitHub API |
