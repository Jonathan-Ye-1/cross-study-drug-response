"""Produce shared manifests from A's modeling table without exposing values."""
import argparse
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

KEYS = ["record_id", "dataset", "drug_id", "cell_id", "endpoint", "unit"]


def choose(values, fraction, seed):
    keys = sorted(set(values))
    if len(keys) < 2:
        raise ValueError("Every split needs at least two distinct identifiers.")
    return set(np.random.default_rng(seed).choice(
        keys, min(len(keys) - 1, int(np.ceil(fraction * len(keys)))), replace=False
    ))


def freeze(path, output, source, seed, targets, inventory_path=None):
    data = pd.read_csv(path, dtype=dict.fromkeys(KEYS, "string"))
    if data[KEYS].isna().any().any() or data.record_id.duplicated().any():
        raise ValueError("Missing keys or duplicate record_id in A's model table.")
    if data.endpoint.nunique() != 1 or data.unit.nunique() != 1:
        raise ValueError("Use exactly one endpoint and unit per run.")
    if data.endpoint.iloc[0] == "ln_ic50":
        data = data.loc[data.ic50_in_range.astype(str).str.lower().isin(["true", "1"])]
    source_rows = data.loc[data.dataset.eq(source), KEYS].sort_values("record_id").copy()
    if source_rows.empty:
        raise ValueError(f"Source study {source} not found.")
    val_cells = choose(source_rows.cell_id, .2, seed)
    source_rows["partition"] = np.where(source_rows.cell_id.isin(val_cells), "validation", "train")
    train = source_rows.query("partition == 'train'")
    source_pairs = pd.MultiIndex.from_frame(train[["drug_id", "cell_id"]].drop_duplicates())
    known_pairs = None
    if inventory_path:
        known = pd.read_csv(inventory_path, dtype="string", usecols=["drug_id", "cell_id"])
        known_pairs = pd.MultiIndex.from_frame(known[["drug_id", "cell_id"]].dropna().drop_duplicates())

    if source in targets or set(targets) - set(data.dataset):
        raise ValueError("All targets must be present and distinct from the source.")
    output.mkdir(parents=True, exist_ok=True)
    source_rows.to_csv(output / "source_split.csv", index=False)
    summary = []
    for target_name in targets:
        target = data.loc[data.dataset.eq(target_name), KEYS].sort_values("record_id").copy()
        adaptation_cells = choose(target.cell_id, .05, seed)
        target["partition"] = np.where(target.cell_id.isin(adaptation_cells), "adaptation", "test")
        target["drug_seen"] = target.drug_id.isin(train.drug_id)
        target["cell_seen"] = target.cell_id.isin(train.cell_id)
        index = pd.MultiIndex.from_frame(target[["drug_id", "cell_id"]])
        target["pair_seen_in_source_train"] = index.isin(source_pairs)
        if known_pairs is not None:
            target["tdc_pair_status"] = np.where(index.isin(known_pairs), "inventory_match", "unknown")
        target.to_csv(output / f"target_split_{target_name}.csv", index=False)
        held = target.query("partition == 'test'")
        for seen_drug in (True, False):
            for seen_cell in (True, False):
                group = held.loc[held.drug_seen.eq(seen_drug) & held.cell_seen.eq(seen_cell)]
                summary.append({
                    "dataset": target_name, "drug_seen": seen_drug, "cell_seen": seen_cell,
                    "records": len(group), "drugs": group.drug_id.nunique(), "cells": group.cell_id.nunique(),
                    "source_train_pair_records": int(group.pair_seen_in_source_train.sum()),
                    "tdc_inventory_matched_records": (
                        int(group.tdc_pair_status.eq("inventory_match").sum()) if known_pairs is not None else None
                    ),
                    "adaptation_cells_target_total": len(adaptation_cells),
                })
    pd.DataFrame(summary).to_csv(output / "test_group_counts.csv", index=False)
    sha256 = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha256.update(block)
    digest = sha256.hexdigest()
    (output / "run.json").write_text(json.dumps({
        "status": "candidate",
        "endpoint": data.endpoint.iloc[0],
        "unit": data.unit.iloc[0],
        "input_sha256": digest,
        "source": source,
        "targets": targets,
        "seed": seed,
        "source_validation_group": "cell_id",
        "source_train_records": len(train),
        "source_validation_records": len(source_rows) - len(train),
        "training_validation_cell_overlap": len(set(train.cell_id) & val_cells),
        "target_adaptation_fraction": .05,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", default="GDSC2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--targets", nargs="+", required=True)
    parser.add_argument("--inventory", type=Path)
    args = parser.parse_args()
    freeze(args.data, args.output, args.source, args.seed, args.targets, args.inventory)
