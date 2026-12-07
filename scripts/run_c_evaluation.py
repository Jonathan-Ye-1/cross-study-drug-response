"""Prepare shared splits and produce C's comparison tables and figures.

From the repository root, run this script with --help. Use a separate output
directory for each endpoint, study pair and seed. Matplotlib is needed for score.
"""
import argparse
import hashlib
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drp.workflow import KEYS, evaluate, feature_columns, make_split, read_data, save_json, score
from evaluate_adaptation import compare, freeze, join_predictions


def prepare(args, data):
    data = data.sort_values("record_id")
    source_split = make_split(data, args.source, args.group, args.validation_fraction, args.seed)
    roster = freeze(data, source_split, args.target, args.seed, .05, args.output)
    source_split.to_csv(args.output / "source_split.csv", index=False)
    split = pd.concat([source_split, roster[["record_id", "partition"]]], ignore_index=True)
    selected = data.merge(split[["record_id", "partition"]], on="record_id", validate="one_to_one")
    optional = [name for name in ("smiles", "cell_description") if name in selected]
    shareable = [*KEYS, "partition", *feature_columns(data), *optional]
    selected[shareable].to_csv(args.output / "shared_split.csv", index=False)
    for partition in ("train", "validation", "adaptation"):
        selected.loc[selected.partition == partition, ["record_id", "value"]].to_csv(
            args.output / f"{partition}_labels.csv", index=False
        )
    save_json({
        "prepared_data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "source": args.source,
        "target": args.target,
        "endpoint": data.endpoint.iloc[0],
        "unit": data.unit.iloc[0],
        "source_group": args.group,
        "seed": args.seed,
        "counts": split.partition.value_counts().to_dict(),
    }, args.output / "experiment.json")


def audit_pretraining(args, data):
    """Count verified overlaps with a documented, possibly partial inventory."""
    manifest = pd.read_csv(args.manifest, dtype=dict.fromkeys(KEYS, "string"))
    target = manifest.loc[manifest.partition == "test", KEYS]
    if target.empty or target.record_id.duplicated().any():
        raise ValueError("Manifest needs unique held-out records.")
    if len(target.merge(data[KEYS], on=KEYS, validate="one_to_one")) != len(target):
        raise ValueError("Held-out records must match the prepared table.")
    pair = ["drug_id", "cell_id"]
    inventory = pd.read_csv(args.inventory, dtype=dict.fromkeys(pair, "string"))
    known = inventory[pair].dropna().drop_duplicates()
    if known.empty or known.apply(lambda column: column.str.strip().eq("")).any().any():
        raise ValueError("Provide documented drug and cell IDs in the project's ID system.")
    target = target.copy()
    for key in pair:
        target[f"{key}_documented"] = target[key].isin(known[key])
    result = target.merge(known.assign(pair_documented=True), on=pair, how="left", validate="many_to_one")
    result["pair_documented"] = result.pair_documented.eq(True)
    args.output.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output / "documented_pretraining_overlap.csv", index=False)
    save_json({
        "inventory_reference": args.inventory_reference,
        "interpretation": "Unmatched records have unknown pretraining exposure.",
        "test_records": len(result),
        "documented_pair_records": int(result.pair_documented.sum()),
        "documented_drugs": int(result.loc[result.drug_id_documented, "drug_id"].nunique()),
        "documented_cells": int(result.loc[result.cell_id_documented, "cell_id"].nunique()),
    }, args.output / "pretraining_summary.json")


def read_predictions(path):
    path = Path(path)
    dtype = dict.fromkeys(KEYS, "string")
    if path.suffix == ".jsonl":
        return pd.read_json(path, lines=True, dtype=dtype)
    return pd.read_csv(path, dtype=dtype)


def score_models(args, data):
    manifest = pd.read_csv(args.manifest, dtype=dict.fromkeys(KEYS, "string"))
    original = read_predictions(args.before)
    lora = read_predictions(args.lora) if args.lora else None
    held_out = manifest.loc[manifest.partition == "test"]
    models = {}
    for name, path in args.model:
        if not name.isidentifier() or name in {"baseline", "linear", "lora"} or name in models:
            raise ValueError(f"Choose a distinct model name: {name}")
        models[name] = join_predictions(
            held_out, read_predictions(path), name
        )[["record_id", "prediction"]]

    paired = compare(data, manifest, original, args.output, lora)
    columns = {"baseline": "prediction", "linear": "linear"}
    if lora is not None:
        columns["lora"] = "lora"
    for name, predictions in models.items():
        column = f"prediction_{name}"
        paired = paired.merge(predictions.rename(columns={"prediction": column}), on="record_id", validate="one_to_one")
        evaluate(paired.assign(prediction=paired[column]), args.output / name)
        columns[name] = column

    summary = pd.DataFrame([
        {"method": name, **score(paired, column)} for name, column in columns.items()
    ])
    summary.to_csv(args.output / "comparison.csv", index=False)
    paired.to_csv(args.output / "paired_predictions.csv", index=False)
    plot_scores(columns, args.output, data.endpoint.iloc[0], data.unit.iloc[0])


def plot_scores(methods, output, endpoint, unit):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = pd.concat([
        pd.read_csv(output / name / "subgroups.csv").assign(method=name)
        for name in methods
    ], ignore_index=True)
    groups["group"] = [
        f"{'Seen' if drug else 'Unseen'} drug\n{'Seen' if cell else 'Unseen'} cell\n(n={count})"
        for drug, cell, count in zip(groups.drug_seen, groups.cell_seen, groups.records)
    ]
    order = groups.group.drop_duplicates()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for axis, metric, label in zip(axes, ("mae", "r2"), (f"MAE ({unit})", "R²")):
        values = groups.pivot(index="group", columns="method", values=metric).reindex(index=order, columns=methods)
        values.plot.bar(ax=axis, rot=0, legend=False)
        axis.set(xlabel="", ylabel=label)
        axis.axhline(0, color="#555555", linewidth=.8)
    axes[1].legend(title="Method")
    fig.suptitle(f"{endpoint} · same held-out records")
    fig.savefig(output / "subgroup_comparison.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("prepare", help="Freeze source and target splits before training.")
    plan.add_argument("--source", required=True)
    plan.add_argument("--target", required=True)
    plan.add_argument("--group", choices=("cell", "drug", "both"), default="cell")
    plan.add_argument("--validation-fraction", type=float, default=.2)
    plan.add_argument("--seed", type=int, default=42)
    results = commands.add_parser("score", help="Compare models on identical held-out records.")
    results.add_argument("--manifest", type=Path, required=True)
    results.add_argument("--before", type=Path, required=True, help="Unadapted predictions for all target IDs.")
    results.add_argument("--lora", type=Path, help="Adapted predictions for held-out IDs.")
    results.add_argument("--model", nargs=2, action="append", default=[], metavar=("NAME", "FILE"),
                         help="Extra model predictions for held-out IDs. Can be repeated.")
    audit = commands.add_parser("audit-pretraining", help="Check a documented inventory of drug/cell pairs.")
    audit.add_argument("--manifest", type=Path, required=True)
    audit.add_argument("--inventory", type=Path, required=True, help="CSV with harmonized drug_id and cell_id.")
    audit.add_argument("--inventory-reference", required=True, help="Source and version of the inventory.")
    for command in (plan, results, audit):
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = read_data(args.data)
    if args.command == "prepare":
        prepare(args, data)
    elif args.command == "score":
        score_models(args, data)
    else:
        audit_pretraining(args, data)


if __name__ == "__main__":
    main()
