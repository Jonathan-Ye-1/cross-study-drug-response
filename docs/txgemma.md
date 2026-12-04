# TxGemma workflow

Owner: B. C supplies frozen manifests.

The [Apple Silicon AAC workflow](../B_txgemma/README.md) documents the completed GDSC2 → CCLE and GDSC2 → gCSI runs and their reproducibility inputs.

The initial scripts use Hugging Face Transformers and PEFT. They have not been validated on a real GPU or downloaded model checkpoint in the initial framework. Run a small source-only pilot before a full experiment. The supplied one-epoch configuration is for that pilot.

## Inputs

Use the audited `ln_ic50` table and the same source manifest as the baseline. Store model access credentials in the local environment or standard Hugging Face login. Never add them to source control.

```bash
drp prompts --data data/processed/ic50.csv --split data/processed/source_split.csv --output data/processed/prompts
python scripts/train_txgemma.py --train data/processed/prompts/train.jsonl --validation data/processed/prompts/validation.jsonl --config configs/txgemma.json --output checkpoints/source
```

For external inference, create a manifest with target `record_id` values and `partition=test`, then use `drp prompts` with that manifest. Keep the response column for audit, but the inference script reads only the prompt. Fix the model revision with `--revision` for recorded runs.

```bash
python scripts/predict_txgemma.py --prompts data/processed/prompts/test.jsonl --output results/base_predictions.jsonl
python scripts/predict_txgemma.py --prompts data/processed/prompts/test.jsonl --adapter checkpoints/source/adapter --output results/tuned_predictions.jsonl
```

The training loss covers the answer tokens only. Long examples are rejected so the answer is not silently truncated. Record IDs are checked for overlap, while C must additionally audit the cell/drug grouping in the manifest. New target labels must not enter model selection.

## Evaluation handoff

Join predictions back to target rows using `record_id`, with one-to-one validation. Compute `cell_seen` and `drug_seen` from source training IDs. Report numeric output failures before evaluating the valid predictions. Use the same valid record intersection for paired model comparisons and report how many observations are excluded. A failure rate and conditional error describe different aspects of model performance.

The prompt requests ln(IC50) directly. The upstream implementation uses a normalized numeric score in some inputs. Verify label direction and scale when importing upstream data. Derive any transformation only from the allowed training data and invert it before scoring.

## Follow-up tasks

- Verify CUDA, model access, dependencies, and peak memory with a short run.
- Pin the tested dependency versions and checkpoint revision.
- Save data and manifest checksums with each run.
- Audit the original GDSC training exposure.
- Compare unchanged and source-tuned models before adding target adaptation.
- Add continued LoRA training on C's fixed adaptation cells after the core comparison works.
