# XGBoost top-10% screening

This experiment fits XGBoost `rank:ndcg` to find the most sensitive cells for each drug. The training label marks cells in the top 10% of measured AAC for each drug, with all ties at the cutoff included. A 33-drug GDSC2 holdout selected 120 boosting rounds before refitting on all 68,064 GDSC2 training rows. The expression-only control uses the same training rows, labels, hyperparameters and 120 rounds, with the Morgan features set to zero.

The evaluation allocates `ceil(0.10 × number of cells)` slots per drug and measures the fraction of truly sensitive cells recovered. Ties at the prediction or measured cutoff receive fractional credit. Each drug has equal weight, and intervals resample drugs 10,000 times. These outputs are ranking scores. Report recovery and whole-list Spearman as separate metrics.

- [Model comparisons](full/top10_comparison.csv) include A's full and expression-only LightGBM, C's pairwise XGBoost, B's AAC regressors, and a random reference.
- [Matched fingerprint contrast](expression_only/top10_fingerprint_comparison.csv) compares both top-10% models directly. On PRISM unseen drugs, adding a fingerprint changed recovery by −0.23 percentage points (95% interval −0.37 to −0.08).
- Both tables split CTRPv2's unseen single agents and combinations using the final C handoff.

## Reproduce

Use the [common setup](../README.md#common-setup), plus XGBoost 3.4.1 and a compatible OpenMP library. macOS may need `DYLD_LIBRARY_PATH` pointing at the directory with `libomp.dylib`. The [recorded library provenance](full/openmp_provenance.json) lists the archive used locally.

Point `c_final` at C's corrected December 9 archive and `a_blind` at A's expression-only predictions ZIP. The main scorer uses `xgboost_rank_PRISM.csv.gz` and `CTRPv2_combination_ids.csv` from C's corrected archive, plus the other pairwise predictions from `C-XGBoost-ranking-handoff.zip`. Extract the encoder ablation handoff's `predictions/` directory under `$project/results/chemberta_night_20261208/` or regenerate those predictions using the [encoder guide](../encoders/README.md#generate-embeddings-and-train).

```bash
scripts="$suite/scripts"
c_final=/absolute/path/to/C_AAC_final_20261209.zip
a_blind=/absolute/path/to/A_LightGBM_drugblind_AAC_20261208.zip
full="$project/results/xgboost_top10_20261209"
blind="$project/results/xgboost_top10_drugblind_20261209"

python "$scripts/train_top10.py" --project "$project" --output "$full" \
  --studies PRISM CCLE gCSI CTRPv2
python "$scripts/train_top10.py" --project "$project" --output "$blind" \
  --cell-only --fixed-rounds 120 --studies PRISM CCLE gCSI CTRPv2

python "$scripts/score_top10.py" --project "$project" --run "$full" \
  --c-prism "$c_final" --a-drugblind "$a_blind" --studies PRISM CCLE gCSI CTRPv2
python "$scripts/score_top10_drugblind.py" --project "$project" --run "$blind" \
  --c-final "$c_final"
```

To rescore without training, use the team handoff packages to fill the two output folders with `run.json` and `xgboost_top10_<study>.csv.gz`, then run the last two commands.
