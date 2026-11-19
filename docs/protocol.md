# Experiment protocol

## 1. Replication

Owner: A, with split review by C.

Reproduce the four-study portions of Xia et al. Tables 4 and 5. Keep the original dose-level growth task, expression representation, compound features, concentration transform, and response scaling where available. Record departures in dataset selection and model configuration.

Diagonal scores require five outer folds grouped by cell line. Every record for a cell belongs to the same outer fold. Aggregate fold metrics using the paper's convention. The initial split command creates a single holdout; it does not produce the full replication matrix. Non-diagonal entries require fitting a source model and evaluating each target study. If hyperparameters are selected, use source-only inner validation, then refit the selected model on the full source for the external test. Log sampled and full-data experiments separately.

The supplied baseline settings are starting values, not verified paper settings. Add exact settings and outer-fold runs after checking the original implementation.

## 2. Modern-model comparison

Owners: A and B. C freezes evaluation IDs.

Use a separate compatible endpoint table, initially `ln_ic50`. Fit a new LightGBM baseline on this task. Compare it with TxGemma before and after source fine-tuning on identical target records. Keep the dose-level replication results in a separate table.

Tree models receive expression and molecular descriptors. The initial TxGemma prompts receive SMILES and cell descriptions. Differences between the models can reflect both architecture and input information. Add a metadata/compound-only tree baseline if time permits.

Validation labels may select checkpoints. Target test labels must not select prompts, hyperparameters, or checkpoints. Repeat main results with fixed recorded seeds after the first complete run.

## 3. Generalization groups

Owner: C.

Report seen-cell/seen-drug, unseen-cell/seen-drug, seen-cell/unseen-drug, and unseen-cell/unseen-drug results. Count records, distinct cells, distinct drugs, and pairs. Record empty or low-variance groups. Add per-drug errors and correlations when there are enough observations.

For TxGemma, distinguish source fine-tuning exposure from known original training exposure. The original model includes GDSC tasks. Audit available cell, drug, and pair overlap and describe limits of the audit. Cross-study evaluation does not automatically imply a pretraining-independent test.

## 4. Target adaptation

Owners: B and C.

Sample about 5% of target cells and retain all their eligible records as adaptation data. Hold out the remaining cells. Compare the unadapted source predictor, a linear output correction, and optional continued LoRA tuning on exactly the same target test rows. Use identical adaptation cell sets across methods and seeds. Log the actual cell and record budget.

The calibration command fits only the linear correction. It writes an adaptation manifest and paired before/after predictions. Continued LoRA training must use only the adaptation partition, with any checkpoint selection restricted to that budget or fixed in advance. Report whether source-unseen drugs occur in adaptation data.

## 5. Optional models and endpoints

MOLI requires expression, mutation, copy-number data, and a defined response classification task. Evaluate the original classification version separately. Label any regression or single-omics modification explicitly. NCI-60 GI50 can form a separate migration experiment when its endpoint cannot be aligned. UnoMT remains optional after the pretrained-model experiments.

## Run records

Save data checksums, version identifiers, split manifests, seed, endpoint, unit, feature list, model parameters, runtime environment, and predictions. Tree training writes most of these automatically. Add GPU memory, training time, model revision, and original-training overlap notes for TxGemma. Never publish access tokens, raw licensed data, or model weights without checking their terms.
