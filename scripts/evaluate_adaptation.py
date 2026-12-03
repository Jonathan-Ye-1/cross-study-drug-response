"""Freeze target cells before prediction and compare methods on the same test IDs.

Run with --help for commands. Prepare separate input tables per endpoint/unit.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drp.workflow import KEYS, REQUIRED, evaluate, read_data, save_json

MANIFEST_KEYS = [*KEYS, "drug_seen", "cell_seen", "partition"]


def freeze(frame, source_split, target, seed, fraction, output):
    """Freeze a full target roster and report overlap against the source split."""
    if not 0 < fraction < 1:
        raise ValueError("Adaptation fraction must lie between zero and one.")
    if source_split.record_id.duplicated().any():
        raise ValueError("Source split has duplicate record IDs.")
    if not set(source_split.partition).issubset({"train", "validation", "excluded"}):
        raise ValueError("Source split contains unknown partitions.")
    source = frame.merge(source_split, on="record_id", validate="one_to_one")
    if len(source) != len(source_split) or source.dataset.nunique() != 1 or target in set(source.dataset):
        raise ValueError("Supply known split IDs from one source study distinct from the target.")
    train = source[source.partition == "train"]
    validation = source[source.partition == "validation"]
    if train.empty or validation.empty:
        raise ValueError("Source training and validation must both have records.")
    grouping = source_split.group.unique().tolist()
    if grouping not in (["cell"], ["drug"], ["both"]):
        raise ValueError("Source split must have one valid grouping rule.")
    groups = ["cell_id", "drug_id"] if grouping == ["both"] else [f"{grouping[0]}_id"]
    if any(set(train[key]) & set(validation[key]) for key in groups):
        raise ValueError("Source training and validation overlap on a grouped identifier.")

    roster = frame.loc[frame.dataset == target, KEYS].sort_values("record_id").copy()
    cells = sorted(roster.cell_id.unique())
    if len(cells) < 2:
        raise ValueError("Target study needs at least two eligible cells.")
    count = min(len(cells) - 1, int(np.ceil(len(cells) * fraction)))
    picked = np.random.default_rng(seed).choice(cells, size=count, replace=False)
    roster["partition"] = np.where(roster.cell_id.isin(picked), "adaptation", "test")
    roster["drug_seen"] = roster.drug_id.isin(train.drug_id)
    roster["cell_seen"] = roster.cell_id.isin(train.cell_id)

    test = roster[roster.partition == "test"]
    pair_columns = ["drug_id", "cell_id"]
    overlap = train[pair_columns].drop_duplicates().merge(
        test[pair_columns].drop_duplicates(), on=pair_columns
    )
    output.mkdir(parents=True, exist_ok=True)
    roster.to_csv(output / "target_split.csv", index=False)
    overlap.to_csv(output / "train_test_pair_overlap.csv", index=False)
    save_json({
        "seed": seed,
        "requested_fraction": fraction,
        "actual_cell_fraction": count / len(cells),
        "adaptation_cells": count,
        "test_cells": len(cells) - count,
        "adaptation_records": int((roster.partition == "adaptation").sum()),
        "test_records": len(test),
        "train_validation_cells_in_common": len(set(train.cell_id) & set(validation.cell_id)),
        "train_validation_drugs_in_common": len(set(train.drug_id) & set(validation.drug_id)),
        "train_test_pairs_in_common": len(overlap),
    }, output / "audit.json")
    return roster


def join_predictions(records, predictions, name):
    """Require a finite prediction for every expected ID and no extra IDs."""
    predictions = predictions[["record_id", "prediction"]].copy()
    predictions["prediction"] = pd.to_numeric(predictions.prediction, errors="raise")
    if set(records.record_id) != set(predictions.record_id):
        raise ValueError(f"{name}: prediction IDs differ from the frozen roster.")
    if predictions.record_id.duplicated().any() or not np.isfinite(predictions.prediction).all():
        raise ValueError(f"{name}: predictions must be unique and finite.")
    return records.merge(predictions, on="record_id", validate="one_to_one")


def compare(frame, manifest, baseline, output, lora=None):
    """Fit a linear correction on adaptation cells and score on held-out IDs."""
    if manifest.record_id.duplicated().any() or manifest.dataset.nunique() != 1:
        raise ValueError("Manifest must contain one study and unique IDs.")
    target = frame.loc[frame.dataset == manifest.dataset.iloc[0], REQUIRED]
    records = manifest[MANIFEST_KEYS].merge(target, on=KEYS, validate="one_to_one")
    if len(records) != len(manifest) or len(records) != len(target):
        raise ValueError("Manifest and prepared target records must match exactly.")
    if set(records.partition) != {"adaptation", "test"}:
        raise ValueError("Manifest must contain both adaptation and test records.")
    if records.groupby("cell_id").partition.nunique().gt(1).any():
        raise ValueError("A target cell cannot appear in both adaptation and test.")
    for flag in ("drug_seen", "cell_seen"):
        if not pd.api.types.is_bool_dtype(records[flag]) or records[flag].isna().any():
            raise ValueError(f"{flag} must contain only true/false values.")

    if set(KEYS).issubset(baseline.columns) and len(target.merge(baseline[KEYS], on=KEYS)) != len(baseline):
        raise ValueError("Baseline prediction metadata conflicts with the prepared data.")
    joined = join_predictions(records, baseline, "baseline")
    adaptation = joined[joined.partition == "adaptation"]
    test = joined[joined.partition == "test"].copy()
    if adaptation.prediction.nunique() < 2:
        raise ValueError("Calibration requires varying predictions on adaptation records.")
    correction = LinearRegression().fit(adaptation[["prediction"]], adaptation.value)
    test["linear"] = correction.predict(test[["prediction"]])
    if lora is not None:
        aligned = join_predictions(test.drop(columns="prediction"), lora, "LoRA")
        test = aligned.rename(columns={"prediction": "lora"}).merge(
            test[["record_id", "prediction"]], on="record_id", validate="one_to_one"
        )

    evaluate(test, output / "baseline")
    evaluate(test.assign(prediction=test.linear), output / "linear")
    if lora is not None:
        evaluate(test.assign(prediction=test.lora), output / "lora")
    test.to_csv(output / "paired_predictions.csv", index=False)
    return test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("freeze", help="Select target cells before prediction.")
    plan.add_argument("--source-split", type=Path, required=True)
    plan.add_argument("--target", required=True)
    plan.add_argument("--seed", type=int, default=42)
    plan.add_argument("--fraction", type=float, default=0.05)
    scores = commands.add_parser("compare", help="Fit and score using the frozen roster.")
    scores.add_argument("--manifest", type=Path, required=True)
    scores.add_argument("--baseline", type=Path, required=True, help="CSV covering all frozen target IDs.")
    scores.add_argument("--lora", type=Path, help="JSONL for the frozen test IDs only.")
    for command in (plan, scores):
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame = read_data(args.data)
    dtype = dict.fromkeys(KEYS, "string")
    if args.command == "freeze":
        split = pd.read_csv(args.source_split, dtype=dtype)
        freeze(frame, split, args.target, args.seed, args.fraction, args.output)
    else:
        manifest = pd.read_csv(args.manifest, dtype=dtype)
        baseline = pd.read_csv(args.baseline, dtype=dtype)
        lora = pd.read_json(args.lora, lines=True, dtype=dtype) if args.lora else None
        compare(frame, manifest, baseline, args.output, lora)


if __name__ == "__main__":
    main()
