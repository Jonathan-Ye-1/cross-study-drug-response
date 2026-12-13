# Reproduce the GDSC2 → CCLE and gCSI AAC evaluation

Install NumPy and pandas. Obtain A's 2026-11-30 AAC table and TDC inventory, A's full-target LightGBM predictions for both studies, B's CCLE/gCSI two-model handoff, and B's two gCSI supplements from the team's shared storage. Extract the files into separate folders.

From the repository root, generate the frozen manifests with the original settings.

```sh
python scripts/prepare_a_manifest.py --data inputs/exp2_aac.csv.gz \
  --inventory inputs/tdc_gdsc_inventory.csv --seed 42 --source GDSC2 \
  --targets PRISM CTRPv2 CCLE gCSI --output candidate_aac
```

Score A and B with those manifests.

```sh
python scripts/score_aac.py --data inputs/exp2_aac.csv.gz --splits candidate_aac \
  --lightgbm-ccle inputs/a_ccle/predictions.csv --lightgbm-gcsi inputs/a_gcsi/predictions.csv \
  --txgemma inputs/b_predictions --gcsi-adaptation inputs/tuned_gcsi_adaptation.csv \
  --gcsi-target-lora inputs/target_lora_gcsi_test.csv --output c_results
```

The tables cover the same 9,948 CCLE and 11,192 gCSI held-out records across methods. The script requires one finite prediction per expected ID, reports out-of-range AAC values, and scores them without clipping. Both LightGBM and source-tuned TxGemma use an ordinary least squares slope and intercept fitted on their own predictions for the same target adaptation rows. The per-drug mean uses adaptation labels only and falls back to the pooled adaptation mean for any drug absent there. The actual two runs require zero fallback rows. Within-drug correlations are undefined when a drug gets a constant prediction.

The paired percentile bootstrap samples the drugs, with replacement, for which both models have defined within-drug Spearman. It uses 10,000 draws and seed 42. It estimates uncertainty over drugs conditional on the fixed splits and runs.

## Four-study extension

For the final four-study AAC comparison, pairwise XGBoost, and CTRPv2 single-agent/combination correction, see [the four-study reproduction guide](../C_evaluation/README.md). The corrected summary tables and evaluation scripts are in that directory.
