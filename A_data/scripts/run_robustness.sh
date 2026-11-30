#!/bin/bash
# Robustness checks for the experiment-1 LightGBM matrix, run one after another (each uses all 8 cores).
#   seeds  : 200k rows, seeds 1 and 2 (seed 0 is the main run)  -> spread of R2 across row samples
#   size   : 100k and 400k rows, seed 0                          -> does R2 still change with more rows?
# Waits for any running exp1_baseline.py (e.g. the RF matrix) to finish first.
cd "$(dirname "$0")/.."
while pgrep -f "exp1_baseline.py" > /dev/null; do sleep 60; done
for args in "200000 1" "200000 2" "100000 0" "400000 0"; do
  set -- $args
  echo "=== lgbm n=$1 seed=$2 start $(date '+%H:%M') ==="
  python scripts/exp1_baseline.py lgbm "$1" "$2" > "logs/robust_lgbm_n$1_s$2.log" 2>&1; rc=$?
  echo "=== done $(date '+%H:%M') exit=$rc ==="
done
python scripts/summarise_robustness.py
