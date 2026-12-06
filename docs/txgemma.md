# TxGemma workflow

The completed experiments use TxGemma-2B Predict on the shared AAC benchmark. B ran inference and LoRA training, and C supplied the fixed manifests and scored the predictions. See the [experiment protocol](protocol.md) for the split and evaluation design.

## Prepare inputs

Use the team AAC table at `data/exp2_aac.csv.gz` and C's manifests under `splits/candidate_aac/`. The target is area above the dose–response curve, on a 0–1 scale where higher values mean greater sensitivity. Each prompt uses a drug's SMILES and a cell-line description. The runners train the model to produce an integer from 0 to 1,000 and divide predictions by 1,000 to recover AAC.

The [Apple Silicon run guide](../B_txgemma/README.md) gives the tested Python and package versions, the pinned model revision, input checksums, and run commands. Accept the model terms and authenticate using the standard Hugging Face login. Keep credentials out of the repository.

## Reproduce source tuning and external inference

1. Run the [CCLE workflow](../B_txgemma/README.md#reproduce-the-run). It trains LoRA for one epoch on 68,064 GDSC2 pairs and uses 16,400 source validation pairs. Run original and tuned inference on the same 9,948 CCLE test IDs. Save tuned predictions on the 535 adaptation IDs for calibration.
2. Run the [gCSI workflow](../B_txgemma/README.md#evaluate-on-gcsi) using the same source adapter. Generate original and tuned predictions on the same 11,192 gCSI test IDs.
3. Follow the [gCSI adaptation and output-pilot guide](../B_txgemma/followups/README.md). Generate source-tuned predictions on the 647 gCSI adaptation IDs for linear calibration. Continue adapting the LoRA weights for one epoch on those same labels, then evaluate on the fixed gCSI test IDs. The two numeric-output pilots use source validation IDs.

## Evaluation handoff

Align outputs by `record_id` with one prediction per expected test ID. Retain the raw model output and parse status when available. Report finite-prediction coverage and out-of-range counts, then calculate MAE, pooled Spearman, and mean within-drug Spearman. Use the GDSC2 training manifest to define seen and unseen drug and cell-line groups. Report pretraining exposure separately where it can be audited.

Fit any calibration using the matched adaptation predictions and labels only. Hold out the external test labels for scoring. The [draft evaluation PR](https://github.com/Jonathan-Ye-1/cross-study-drug-response/pull/1) contains the AAC scoring script and its reproduction guide. Inputs and trained adapters are available through the team handoff.
