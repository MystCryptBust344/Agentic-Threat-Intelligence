#!/bin/bash
# Full Phase 2 run. PY = python with torch + torch_geometric. Logs go to runs/logs/.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
mkdir -p runs/logs
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
date -u +"start %Y-%m-%dT%H:%M:%SZ" > runs/logs/timing.txt
$PY -W ignore train_tgn.py --seeds 0 1 2 --run-name main                        > runs/logs/main.log 2>&1 &
$PY -W ignore train_tgn.py --seeds 0 1 2 --run-name no_relations --no-relations > runs/logs/no_relations.log 2>&1 &
$PY -W ignore train_tgn.py --seeds 0 1 2 --run-name no_mitre --no-mitre         > runs/logs/no_mitre.log 2>&1 &
$PY -W ignore zero_day_test.py --seeds 0 1 2 --tier1-only                         > runs/logs/tier1.log 2>&1 &
wait
date -u +"training done %Y-%m-%dT%H:%M:%SZ" >> runs/logs/timing.txt
$PY -W ignore zero_day_test.py --seeds 0 1 2 --skip-tier1 > runs/logs/zero_day.log 2>&1
$PY -W ignore export_embeddings.py > runs/logs/export.log 2>&1
$PY -W ignore plot_phase2_results.py > runs/logs/plots.log 2>&1
$PY -m pytest tests -q -p no:cacheprovider -W ignore > runs/logs/pytest.log 2>&1 || true
date -u +"end %Y-%m-%dT%H:%M:%SZ" >> runs/logs/timing.txt
