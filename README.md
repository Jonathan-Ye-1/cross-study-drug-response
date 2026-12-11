# Cross-Study Drug Response Prediction

ECBM E4060 course project on cancer cell lines, external validation, and pretrained model adaptation.

We study whether models trained on one pharmacogenomic screen transfer to another, how performance changes for unfamiliar drugs and cell lines, and whether a small target-study adaptation set improves predictions.

## Completed experiments

1. **Dose-level replication.** Random Forest and LightGBM reproduced the cross-study performance drop across CTRP, GDSC, CCLE, and gCSI. Mean within-study versus cross-study R² was 0.668 versus 0.170 for Random Forest and 0.661 versus 0.175 for LightGBM.
2. **External AAC benchmark.** Experiment 2 predicts area above the dose–response curve (AAC, 0–1, higher means more sensitive). Source-trained models used shared GDSC2 training and validation manifests. All models were scored on matched test IDs in CCLE (9,948 pairs) and gCSI (11,192 pairs).

| Method | CCLE test MAE | gCSI test MAE |
| --- | ---: | ---: |
| Original TxGemma | 0.4079 | 0.3671 |
| GDSC2 LoRA | 0.1533 | 0.1477 |
| GDSC2 training-mean constant | 0.1509 | 0.1366 |
| LightGBM | 0.1400 | 0.1366 |

The GDSC2 LoRA run improved mean within-drug Spearman on gCSI from 0.067 to 0.136. The paired mean gain was 0.069 (95% drug-bootstrap interval 0.017–0.124), with improved scores for 28 of 42 drugs. CCLE showed no clear gain. Further gCSI tuning raised pooled Spearman from 0.308 to 0.416, while mean within-drug Spearman moved from 0.136 to 0.130. LightGBM scored 0.327 on that within-drug measure.

The target adaptation drug-mean baseline had MAE of 0.0836 on CCLE and 0.0776 on gCSI. It assigns the same prediction to every cell line for a given drug, so its within-drug Spearman is undefined.

Two supplementary runs compared direct numeric TxGemma and Qwen3-1.7B on the same CCLE and gCSI tests. See the [results and reproduction guide](B_txgemma/followups/aac_model_comparison/README.md).

The [extended AAC experiments](B_txgemma/followups/extended_aac/README.md) document the ChemBERTa and MoLFormer comparisons, multisource training, and XGBoost top-10% screening.

## Work packages

| Member | Responsibility | Deliverables |
| --- | --- | --- |
| A | Data integration and tree baselines | Data manifest, harmonized tables, Random Forest and LightGBM results |
| B | TxGemma inference and LoRA fine-tuning | Prompt format, training runs, predictions, compute records |
| C | Evaluation and adaptation | Split manifests, overlap audit, subgroup scores, calibration comparisons |

## Quick start

```bash
python -m venv .venv
# Activate the environment for your operating system.
python -m pip install -e ".[dev]"
python scripts/run_demo.py
python -m pytest
```

The demo uses generated data and Random Forest. It downloads nothing and writes to `results/demo/`. Scores from this example only check the workflow.

If the required libraries are already installed, `python scripts/drp.py` provides the same commands without an editable package installation.

Install `.[trees]` for the generic LightGBM entry point. The completed TxGemma runs used a separate Apple Silicon environment described below.

## Repository layout

```text
configs/                 Experiment settings
data/                    Data manifest and local data directories
docs/                    Protocol, data format, and task assignments
scripts/                 Demo and optional model entry points
src/drp/                 Validation, splits, training, and evaluation
tests/                   Checks for split and evaluation errors
results/                 Local outputs, excluded from version control
```

## Reproduce the AAC benchmark

- Read the [experiment protocol](docs/protocol.md) for the source split, external test sets, and metrics.
- Obtain the harmonized AAC table, fixed split manifests, and any saved predictions from the team handoff. These files and trained weights are distributed separately from this repository.
- Use the [TxGemma workflow](docs/txgemma.md), the [Apple Silicon runners](B_txgemma/README.md), and the [gCSI adaptation and output pilots](B_txgemma/followups/README.md).
- The AAC manifest and scoring commands are documented in the [evaluation reproduction guide on the draft evaluation PR](https://github.com/Jonathan-Ye-1/cross-study-drug-response/pull/1). Scoring uses one finite prediction per expected test ID and reports coverage and out-of-range values.

See also the [data format](docs/data_format.md) and [team tasks](docs/team.md).

## Synthetic demo commands

After running the demo:

```bash
drp validate --data results/demo/prepared.csv
drp split --data results/demo/prepared.csv --source STUDY_A --group cell --output results/source_split.csv
drp train --data results/demo/prepared.csv --split results/source_split.csv --model random_forest --output results/rf
drp predict --data results/demo/prepared.csv --dataset STUDY_B --model results/rf/model.joblib --output results/predictions.csv
drp evaluate --predictions results/predictions.csv --output results/evaluation
drp calibrate --predictions results/predictions.csv --fraction 0.05 --seed 42 --output results/calibration
drp prompts --data results/demo/prepared.csv --split results/source_split.csv --output results/prompts
```

The initial commands run one source/target comparison. `docs/protocol.md` describes the additional outer folds needed to reproduce the published matrices. Model hyperparameters can be supplied as a JSON file with `--parameters`.

## References

- Xia et al. (2022), [A cross-study analysis of drug response prediction in cancer cell lines](https://doi.org/10.1093/bib/bbab356).
- Sada Del Real et al. (2026), [Foundation models and deep learning for cancer drug response prediction](https://pmc.ncbi.nlm.nih.gov/articles/PMC13184516/).
- Sharifi-Noghabi et al. (2019), [MOLI](https://doi.org/10.1093/bioinformatics/btz318).
- [TxGemma model card](https://developers.google.com/health-ai-developer-foundations/txgemma/model-card) and [drug response implementation](https://github.com/KatynaSada/TxGemma_DRP).
- [PharmacoDB](https://pharmacodb.ca/datasets) and [Zenodo data release](https://zenodo.org/records/21990477).
