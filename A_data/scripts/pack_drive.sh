#!/bin/bash
# Pack the data teammates need into one zip for Google Drive (about 150 MB).
# Unzip it inside A_data/ to get the same folder layout as the README.
cd "$(dirname "$0")/.."
out="../A_data_for_drive_$(date +%Y%m%d).zip"
rm -f "$out"
echo "data package $(date +%Y-%m-%d); tables: $(ls processed/exp2_table | tr "\n" " ")" > VERSION
zip -r -q -X "$out" \
  processed/exp2_table processed/exp2_response processed/exp2_features processed/pretraining processed/exp1_dose processed/exp1_features \
  results README.md HANDOFF.md CONTRACT.md VERSION requirements.txt logs/exp2_counts.csv logs/exp2_overlap.csv logs/metric_audit.csv logs/exp1_counts.csv logs/exp2_exposure_groups.csv logs/pretraining_inventory_summary.json logs/pretraining_unmatched.csv \
  -x "*.DS_Store" -x "results/exp2_preds/*"
ls -lh "$out"
