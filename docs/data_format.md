# Data format

## Prepared modeling table

One row represents one observation. Store compatible tasks in separate tables. All identifiers are strings. Required fields:

| Column | Meaning |
| --- | --- |
| `record_id` | Unique record key across the table |
| `dataset` | Screen and release identifier |
| `cell_id` | Harmonized cell-line identifier |
| `drug_id` | Harmonized compound identifier |
| `endpoint` | Exact task, such as `ln_ic50`, `gi50`, or `growth` |
| `unit` | Explicit scale, such as `ln(uM)` |
| `value` | Finite measured response or audited fitted value |

Optional fields include `smiles`, `cell_description`, `cancer_type`, `dose_log10_molar`, assay, original identifiers, fit quality, and censoring flags. For `growth`, `dose_log10_molar` is required and included as a model input.

Tree feature columns begin with `cell_feature_` or `drug_feature_`. They must be numeric. Missing numeric values can be imputed using medians learned from source training rows. Entirely missing feature columns are rejected. Do not encode outcomes in features or cell descriptions.

The table must contain only one endpoint and one unit. The program checks labels and numerical values, but cannot infer whether the biological definitions are truly compatible. Record that decision during the audit.

## Data preparation checklist

- Record the source URL, release, file checksum, response definition, and concentration unit.
- Map cell aliases and compound structures before splitting.
- Audit salt forms, stereochemistry, replicates, and screen versions.
- Keep biological replicates identifiable. Document any aggregation.
- Review failed fits and values outside the measured concentration range.
- Keep IC50 and GI50 separate unless a justified common endpoint is recomputed.
- Confirm expression normalization and gene mapping. Gene counts are not TPM.
- Exclude missing response labels. Do not impute them.
- Retain only metadata and files permitted by the source terms.

Read PharmacoSet objects in R with PharmacoGx and export the needed tables. The exact extraction depends on the object version and must be checked after download.

## Predictions

Prediction CSVs contain the record identifiers, endpoint, unit, `value`, `prediction`, `drug_seen`, and `cell_seen`. The seen flags refer to the source rows actually used to fit the saved model. They do not certify absence from foundation-model pretraining.

For externally generated predictions, compute the flags from the frozen source manifest and preserve the same fields. Never fill unknown flags with a guessed value.

## Prompt files

`drp prompts` writes `train.jsonl` and `validation.jsonl` with `record_id`, `prompt`, and `answer`. Answers use the numeric scale in the prepared table without per-test-set rescaling. The output is intended for the local training entry point. It is not a byte-for-byte copy of the upstream normalized-score prompt.
