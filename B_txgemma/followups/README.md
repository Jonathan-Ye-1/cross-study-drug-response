# TxGemma AAC follow-up experiments

Use the [Apple Silicon environment and data layout](../README.md). The examples below assume the initial CCLE and gCSI runs have completed in `/path/to/drp-data`.

## gCSI target adaptation

C's manifest holds out 11,192 gCSI test records on 500 cell lines and sets aside 647 adaptation records on 27 separate cell lines. First generate source-tuned predictions on the adaptation records for linear calibration. Then continue the existing GDSC2 LoRA adapter for one epoch at a learning rate of `1e-5`, using the 647 adaptation labels. Decode the fixed test IDs greedily and reserve test labels for scoring.

```bash
caffeinate -i python -u B_txgemma/run_aac_gcsi_adaptation_predictions.py --project /path/to/drp-data
caffeinate -i python -u B_txgemma/run_aac_gcsi_adapt_lora.py --project /path/to/drp-data
```

Adaptation-set predictions go in `results/gdsc2-gcsi-aac/`. The continued adapter, test predictions and run record go in `results/gdsc2-gcsi-target-lora/`. [B's recorded comparison](gcsi_target_adaptation.json) includes coverage and aggregate and subgroup scores. Target LoRA improved overall Spearman from 0.308 to 0.416, while mean per-drug Spearman moved from 0.136 to 0.130. Linear calibration on the same adaptation set had the lowest MAE of the TxGemma variants in this comparison (0.1360).

## Source-validation pilots

The encoding pilot uses the same 1,000 source training IDs for both variants. It compares the original AAC integer format and a four-digit zero-padded format with greedy decoding. Both variants returned a single constant value on the 480 validation IDs across 30 drugs. See the [encoding pilot record](encoding_pilot.json).

The decoding pilot reuses the full GDSC2 adapter and those same validation IDs. It compares greedy decoding with the probability-weighted mean of valid candidates from a four-beam search, rounded to the same 0.001 AAC grid. Weighting reduced within-drug ties among pairs with different labels from 42.8% to 29.8%. Mean per-drug Spearman moved from 0.057 to 0.014. See the [decoding pilot record](decoding_pilot.json).

```bash
caffeinate -i python -u B_txgemma/run_aac_encoding_pilot.py --project /path/to/drp-data
caffeinate -i python -u B_txgemma/run_aac_decode_pilot.py --project /path/to/drp-data
```

The pilots write run records and validation predictions into `results/gdsc2-encoding-pilot/` and `results/gdsc2-decoding-pilot/`. Any undefined drug-level rank correlation from constant predictions is scored as zero for these paired source-validation pilots.

The [full-scale AAC model comparison](aac_model_comparison/README.md) covers direct numeric TxGemma and Qwen3-1.7B, with the frozen CCLE and gCSI results and reproduction commands.

The [extended AAC experiments](extended_aac/README.md) cover the encoder comparisons, multisource training controls, and XGBoost top-10% screening.
