# Team tasks

## A — Data and baselines

- Fill in `data/sources.csv` and maintain the data audit.
- Export PharmacoSet records and harmonize cell/compound IDs.
- Prepare feature tables and document expression and response transformations.
- Reproduce Random Forest and LightGBM benchmarks.
- Train LightGBM on the common endpoint used for the modern-model comparison.

First handoff: a small audited table with all required fields and a list of unmatched records.

## B — TxGemma

- Confirm model access and GPU availability.
- Review the prompt and run unchanged-model inference.
- Fine-tune with LoRA and save adapters and prediction files.
- Measure training time, memory, and numeric output failures.
- Run optional target adaptation using C's fixed cell manifest.

First handoff: a short training run and a prediction table on frozen test records.

## C — Evaluation

- Freeze train/validation/test and adaptation manifests.
- Check compound and cell alias overlap with A.
- Audit known foundation-model training exposure with B.
- Evaluate shared test IDs, four exposure groups, and per-drug performance.
- Fit linear calibration and compare it with B's adaptation runs.
- Maintain figures, result tables, and limitations.

First handoff: evaluation scripts checked on the synthetic example.

## Milestones

| Date | Deliverable |
| --- | --- |
| November 21 | Data audit and short TxGemma training run |
| November 27 | Baselines and one external fine-tuning comparison |
| December 2 | Subgroup evaluation and one target-adaptation experiment |
| December 6 | Frozen presentation results and reproducibility check |
| December 7 | Presentation |
| December 14 | Report and contribution statement |

Each member reviews one other member's output. Data definitions and evaluation claims are reviewed together.
