# Experiment protocol

## 1. Replication

Owner: A, with split review by C.

Reproduce the four-study portions of Xia et al. Tables 4 and 5. Keep the original dose-level growth task, expression representation, compound features, concentration transform, and response scaling where available. Record departures in dataset selection and model configuration.

Diagonal scores require five outer folds grouped by cell line. Every record for a cell belongs to the same outer fold. Aggregate fold metrics using the paper's convention. The initial split command creates a single holdout; it does not produce the full replication matrix. Non-diagonal entries require fitting a source model and evaluating each target study. If hyperparameters are selected, use source-only inner validation, then refit the selected model on the full source for the external test. Log sampled and full-data experiments separately.

The supplied baseline settings are starting values, not verified paper settings. Add exact settings and outer-fold runs after checking the original implementation.

## 2. External AAC benchmark

A prepared the harmonized data and LightGBM baselines, B ran TxGemma, and C fixed the shared record IDs before scoring.

The initial plan considered log-transformed IC50. The completed comparison uses area above the dose–response curve (AAC) because only about 28% of GDSC2 pairs had an IC50 within the tested dose range. AAC is a score from 0 to 1 with higher values indicating greater sensitivity. One record represents one study, cell line, and drug. Experiment 1 retains dose-level growth as a separate endpoint.

| Study | Role | Pairs |
| --- | --- | ---: |
| GDSC2 | Source training | 68,064 |
| GDSC2 | Cell-line-held-out source validation | 16,400 |
| CCLE | Adaptation / external test | 535 / 9,948 |
| gCSI | Adaptation / external test | 647 / 11,192 |

Compare LightGBM, the GDSC2 training-mean constant, and original and GDSC2-tuned TxGemma on identical test IDs within each target study. The complete LightGBM pipeline uses molecular fingerprints and gene expression. TxGemma uses SMILES and cell-line descriptions. A description-only LightGBM control retained molecular fingerprints and used the disease, subtype, tissue or lineage, and primary or metastatic fields in place of expression.

Source validation can inform checkpoint selection. Reserve external test labels for scoring. Report coverage, out-of-range predictions, MAE, pooled Spearman, and mean within-drug Spearman. Average within-drug correlations across drugs with defined scores. For paired comparisons, resample the shared drugs with replacement and report the interval as conditional on the fixed splits and training runs.

## 3. Generalization groups

Owner: C.

Report seen-cell/seen-drug, unseen-cell/seen-drug, seen-cell/unseen-drug, and unseen-cell/unseen-drug results. Count records, distinct cells, distinct drugs, and pairs. Record empty or low-variance groups. Add per-drug errors and correlations when there are enough observations.

For TxGemma, distinguish source fine-tuning exposure from known original training exposure. The original model includes GDSC tasks. Audit available cell, drug, and pair overlap and describe limits of the audit. Cross-study evaluation does not automatically imply a pretraining-independent test.

## 4. Target adaptation

The manifests used seed 42 and allocated about 5% of cell lines in each target study to adaptation. All eligible pairs for those cells went into the adaptation partition. The remaining cells were held out for testing.

Linear calibration fits a slope and intercept to the adaptation labels and predictions for each model. It was applied to source-tuned TxGemma and LightGBM on both target studies. The target adaptation drug-mean baseline uses the mean AAC for each drug in the adaptation set and falls back to the pooled adaptation mean for drugs absent there. It had no fallback rows in these two studies. This baseline has no within-drug ranking because each drug gets a single prediction.

Continued LoRA training used the 647 gCSI adaptation records for one epoch and scored the same 11,192 gCSI test IDs. Every drug in the gCSI subgroup absent from GDSC2 training appeared in the gCSI adaptation set. Those target-LoRA results therefore measure performance on held-out target cells for drugs represented during adaptation.

See the [TxGemma workflow](txgemma.md) and the [draft evaluation PR](https://github.com/Jonathan-Ye-1/cross-study-drug-response/pull/1) for reproduction steps.

## 5. Optional models and endpoints

MOLI requires expression, mutation, copy-number data, and a defined response classification task. Evaluate the original classification version separately. Label any regression or single-omics modification explicitly. NCI-60 GI50 can form a separate migration experiment when its endpoint cannot be aligned. UnoMT remains optional after the pretrained-model experiments.

## Run records

Save data checksums, version identifiers, split manifests, seed, endpoint, unit, feature list, model parameters, runtime environment, and predictions. Tree training writes most of these automatically. Add GPU memory, training time, model revision, and original-training overlap notes for TxGemma. Never publish access tokens, raw licensed data, or model weights without checking their terms.
