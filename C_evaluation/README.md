# Four-study AAC evaluation and pairwise XGBoost

This directory contains the final **December 9 CTRPv2-corrected** summary tables and the scripts used to evaluate the fixed GDSC2 → CCLE, gCSI, CTRPv2 and PRISM tests. It supplements the [CCLE/gCSI evaluation guide](../scripts/C_AAC_REPRODUCTION.md). All nine models are evaluated on the same records and jointly eligible drugs. XGBoost produces ranking scores, not AAC-valued predictions.

## Inputs (from the separate team data/prediction handoff)

Create a local `inputs/` directory (not committed). Obtain:

- Harmonized `exp2_aac.csv.gz` and the frozen `candidate_aac/` manifest directory (source and four target split CSVs); see [data preparation](../A_data/README.md). GDSC2: 68,064 train and 16,400 validation records. Target tests: CCLE 9,948; gCSI 11,192; CTRPv2 338,638; PRISM 609,125.
- Features: `cell_lincs978_log2cpm.parquet` and `drug_morgan1024.parquet`, placed in `inputs/features/`.
- Prediction archives: `A_LightGBM_AAC_20261208.zip`, `A_LightGBM_drugblind_AAC_20261208.zip`, `A_CatBoost_AAC_20261208.zip`, and `B_AAC_overnight_20261208_for_C.zip`. The latter contains the five network prediction families. Use the original archive layout.
- The 49-combination `A_CTRPv2_combination_entries_20261208.csv` (contains `drug_id`) from the shared Drive **ECBM Project Drive > 2 Report > A_AAC_predictions_20261208**. The final published table was generated using a local list reconstructed from CTRPv2 drug names containing `mol/mol`; its counts and all 16 reported rounded scores agreed with the data lead's checks. The original Drive list was not independently compared ID by ID. To reproduce the exact local grouping, use `CTRPv2_combination_ids.csv` from the **C_AAC_final_20261209** handoff. SHA-256 of sorted IDs joined with a newline and a final newline: `9dd4a6bbc9e6a9c95958f86cf11e020ad7f53397bab94c1e8e47eef06e8bbb5a`. Verify 49 distinct IDs, 425 unseen single agents, and 49 unseen combinations.

## Run from repository root

Python 3.10+; dependencies: NumPy, pandas, pyarrow, XGBoost 3.4.1 (original ranker version). Use the saved source-split hash and selected boosting rounds in `ranker_config.json` to check the run.

```bash
python -m pip install numpy pandas pyarrow xgboost==3.4.1
python C_evaluation/train_ranker.py --data inputs/exp2_aac.csv.gz \
  --splits inputs/candidate_aac --features inputs/features \
  --studies CCLE gCSI CTRPv2 PRISM --output inputs/rank_predictions
python C_evaluation/score_unified.py --data inputs/exp2_aac.csv.gz \
  --splits inputs/candidate_aac --rank-predictions inputs/rank_predictions \
  --full inputs/A_LightGBM_AAC_20261208.zip \
  --drugblind inputs/A_LightGBM_drugblind_AAC_20261208.zip \
  --catboost inputs/A_CatBoost_AAC_20261208.zip \
  --overnight inputs/B_AAC_overnight_20261208_for_C.zip \
  --combinations inputs/CTRPv2_combination_ids.csv --output reproduced
python C_evaluation/compare_fingerprints.py --scores reproduced/per_drug.csv \
  --output reproduced/fingerprint_comparison.csv
```

The scorer verifies IDs, coverage and AAC endpoints. Bootstrap intervals use 5,000 paired drug resamples (seed 42). This full rerun computes subgroup MAEs where applicable. The committed historical `comparison.csv` intentionally leaves the newly separated CTRPv2 MAEs blank.

### Exact historical table regeneration without retraining

Extract the December 8 pre-correction **C_AAC_final_20261208** handoff into `previous/` (requires `comparison.csv`, `per_drug.csv`, `fingerprint_comparison.csv`), and use the historical combination list above. The reaggregation preserves all unaffected intervals and the original blank subgroup MAEs.

```bash
python C_evaluation/update_ctrpv2_tables.py previous \
  --combinations inputs/CTRPv2_combination_ids.csv --output reproduced
python C_evaluation/compare_fingerprints.py --scores reproduced/per_drug.csv \
  --previous previous/fingerprint_comparison.csv \
  --output reproduced/fingerprint_comparison.csv
```

The committed tables retain the 425 single-agent drugs (259,817 records) and 49 combinations (33,820 records). Complete combination entries were unseen in GDSC2; individual components may have been seen. The original test roster is unchanged.

Matched-budget training and top-10% screening are documented separately in [multisource](../B_txgemma/followups/extended_aac/multisource/README.md) and [top10](../B_txgemma/followups/extended_aac/top10/README.md). No original data, record-level predictions, trained weights or team archives are included in this directory.
