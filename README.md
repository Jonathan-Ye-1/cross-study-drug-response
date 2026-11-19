# Cross-Study Drug Response Prediction

ECBM E4060 course project on cancer cell lines, external validation, and pretrained model adaptation.

We study whether models trained on one pharmacogenomic screen transfer to another, how performance changes for unfamiliar drugs and cell lines, and whether a small target-study adaptation set improves predictions.

## Project status

The initial framework includes a runnable synthetic example, grouped train/validation splits, tree baselines, subgroup evaluation, linear calibration, and TxGemma prompt preparation and LoRA training entry points. Real datasets and trained models are not included. Scientific results will be added after the data audit and experiments.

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

Install `.[trees]` for LightGBM. Install the matching CUDA build of PyTorch for your machine, then `.[txgemma]` for the optional model workflow. Hugging Face model access and a suitable GPU are needed for TxGemma.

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

## Working with real data

1. A audits dataset versions, identifiers, response definitions, and units using `data/sources.csv`.
2. C freezes source training/validation IDs and external evaluation groups.
3. A prepares one table per compatible response task and runs the tree baselines.
4. B uses the same record IDs and labels to prepare prompts and fine-tune TxGemma.
5. C compares models on identical test records and evaluates adaptation on held-out target cells.

See [the data format](docs/data_format.md), [the experiment protocol](docs/protocol.md), [the TxGemma workflow](docs/txgemma.md), and [team tasks](docs/team.md).

## Example commands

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
