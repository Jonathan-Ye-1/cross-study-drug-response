"""Data checks, grouped splits, tree models, and evaluation."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline


REQUIRED = ["record_id", "dataset", "cell_id", "drug_id", "endpoint", "unit", "value"]
KEYS = REQUIRED[:-1]


def save_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def read_data(path):
    frame = pd.read_csv(path, dtype={key: "string" for key in KEYS})
    missing = set(REQUIRED) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    for key in KEYS:
        if frame[key].isna().any() or frame[key].str.strip().eq("").any():
            raise ValueError(f"Missing identifier or task field: {key}")
    if frame.empty or frame.record_id.duplicated().any():
        raise ValueError("Records must be nonempty and have unique record_id values.")
    for key in ["endpoint", "unit"]:
        if frame[key].nunique() != 1:
            raise ValueError(f"Use one {key} per modeling table.")
    frame["value"] = pd.to_numeric(frame.value, errors="raise")
    if not np.isfinite(frame.value).all():
        raise ValueError("Response values must be finite.")
    features = feature_columns(frame)
    for feature in features:
        frame[feature] = pd.to_numeric(frame[feature], errors="raise")
        if np.isinf(frame[feature].to_numpy(dtype=float)).any():
            raise ValueError(f"Infinite feature values: {feature}")
    if frame.endpoint.iloc[0] == "growth":
        if "dose_log10_molar" not in frame or frame.dose_log10_molar.isna().any():
            raise ValueError("Growth prediction requires a finite dose_log10_molar.")
    return frame


def feature_columns(frame):
    columns = [name for name in frame if name.startswith(("cell_feature_", "drug_feature_"))]
    if "endpoint" in frame and set(frame.endpoint.dropna()) == {"growth"}:
        if "dose_log10_molar" in frame:
            columns.append("dose_log10_molar")
    return sorted(columns)


def make_split(frame, source, group, fraction=0.2, seed=42):
    if not 0 < fraction < 1:
        raise ValueError("Validation fraction must be between zero and one.")
    source_rows = frame.loc[frame.dataset == source].copy()
    if source_rows.empty:
        raise ValueError(f"No rows for source {source}.")
    manifest = source_rows[["record_id"]].copy()
    manifest["partition"] = "train"
    if group == "both":
        rng = np.random.default_rng(seed)
        cell_ids = source_rows.cell_id.unique()
        drug_ids = source_rows.drug_id.unique()
        if len(cell_ids) < 2 or len(drug_ids) < 2:
            raise ValueError("Both-group split needs at least two cells and drugs.")
        cells = rng.choice(cell_ids, min(len(cell_ids) - 1, max(1, int(np.ceil(len(cell_ids) * fraction)))), replace=False)
        drugs = rng.choice(drug_ids, min(len(drug_ids) - 1, max(1, int(np.ceil(len(drug_ids) * fraction)))), replace=False)
        held_cell = source_rows.cell_id.isin(cells)
        held_drug = source_rows.drug_id.isin(drugs)
        manifest.loc[held_cell | held_drug, "partition"] = "excluded"
        manifest.loc[held_cell & held_drug, "partition"] = "validation"
    else:
        grouping = source_rows[f"{group}_id"]
        splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
        _, validation = next(splitter.split(source_rows, groups=grouping))
        manifest.iloc[validation, manifest.columns.get_loc("partition")] = "validation"
    if not {"train", "validation"}.issubset(set(manifest.partition)):
        raise ValueError("The selected split has an empty train or validation partition.")
    manifest["group"] = group
    return manifest


def score(frame, prediction="prediction"):
    values = frame.value.to_numpy(dtype=float)
    predicted = frame[prediction].to_numpy(dtype=float)
    if len(values) == 0 or not np.isfinite(predicted).all():
        raise ValueError("Scoring requires nonempty, finite predictions.")
    r2 = None
    if len(values) > 1 and np.var(values) > 0:
        r2 = float(r2_score(values, predicted))
    return {
        "records": len(frame),
        "cells": int(frame.cell_id.nunique()),
        "drugs": int(frame.drug_id.nunique()),
        "pairs": len(frame[["cell_id", "drug_id"]].drop_duplicates()),
        "mae": float(mean_absolute_error(values, predicted)),
        "r2": r2,
    }


def fit_tree(data_path, split_path, kind, output, seed=42, parameters=None):
    frame = read_data(data_path)
    manifest = pd.read_csv(split_path, dtype={"record_id": "string"})
    if not {"record_id", "partition", "group"}.issubset(manifest.columns):
        raise ValueError("Split manifest requires record_id, partition, and group.")
    if manifest.record_id.duplicated().any():
        raise ValueError("Split record IDs must be unique.")
    if not set(manifest.partition).issubset({"train", "validation", "excluded"}):
        raise ValueError("Unknown split partition.")
    if not set(manifest.record_id).issubset(set(frame.record_id)):
        raise ValueError("Split contains unknown record IDs.")
    selected = frame.merge(manifest, on="record_id", validate="one_to_one")
    if selected.dataset.nunique() != 1 or manifest.group.nunique() != 1:
        raise ValueError("Use one source and one grouping rule per fit.")
    train = selected.loc[selected.partition == "train"]
    validation = selected.loc[selected.partition == "validation"]
    if train.empty or validation.empty:
        raise ValueError("Train and validation partitions must be nonempty.")
    group = manifest.group.iloc[0]
    group_keys = ["cell_id", "drug_id"] if group == "both" else [f"{group}_id"]
    for key in group_keys:
        if set(train[key]) & set(validation[key]):
            raise ValueError(f"Train/validation overlap in {key}.")
    features = feature_columns(frame)
    if not features or train[features].isna().all().any():
        raise ValueError("Provide numeric features with observed source training values.")
    settings = dict(parameters or {})
    settings["random_state"] = seed
    if kind == "lightgbm":
        from lightgbm import LGBMRegressor

        estimator = LGBMRegressor(**settings)
    else:
        estimator = RandomForestRegressor(**settings)
    model = make_pipeline(SimpleImputer(strategy="median"), estimator)
    model.fit(train[features], train.value)
    validation = validation[REQUIRED].copy()
    validation["prediction"] = model.predict(selected.loc[selected.partition == "validation", features])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model": kind,
        "parameters": settings,
        "features": features,
        "endpoint": str(frame.endpoint.iloc[0]),
        "unit": str(frame.unit.iloc[0]),
        "source": str(train.dataset.iloc[0]),
        "cells": sorted(train.cell_id.unique().tolist()),
        "drugs": sorted(train.drug_id.unique().tolist()),
        "records": len(train),
        "data_sha256": hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
        "split_sha256": hashlib.sha256(Path(split_path).read_bytes()).hexdigest(),
    }
    joblib.dump({"pipeline": model, "metadata": metadata}, output / "model.joblib")
    save_json(metadata, output / "run.json")
    save_json(score(validation), output / "validation_metrics.json")
    validation.to_csv(output / "validation_predictions.csv", index=False)
    manifest.to_csv(output / "split.csv", index=False)


def predict(frame, artifact_path, dataset):
    artifact = joblib.load(artifact_path)
    metadata = artifact["metadata"]
    target = frame.loc[frame.dataset == dataset].copy()
    if target.empty:
        raise ValueError(f"No rows for target {dataset}.")
    if target.endpoint.iloc[0] != metadata["endpoint"] or target.unit.iloc[0] != metadata["unit"]:
        raise ValueError("Model and target endpoint/unit must match.")
    missing = set(metadata["features"]) - set(target.columns)
    if missing:
        raise ValueError(f"Missing target features: {sorted(missing)}")
    result = target[REQUIRED].copy()
    result["prediction"] = artifact["pipeline"].predict(target[metadata["features"]])
    result["cell_seen"] = target.cell_id.isin(metadata["cells"])
    result["drug_seen"] = target.drug_id.isin(metadata["drugs"])
    return result


def read_predictions(path):
    frame = read_data(path)
    if "prediction" not in frame:
        raise ValueError("Prediction column is required.")
    frame["prediction"] = pd.to_numeric(frame.prediction, errors="raise")
    if not np.isfinite(frame.prediction).all():
        raise ValueError("Predictions must be finite.")
    if frame.dataset.nunique() != 1:
        raise ValueError("Evaluate one target study at a time.")
    for key in ["cell_seen", "drug_seen"]:
        if key not in frame:
            raise ValueError(f"Missing source-exposure flag: {key}")
        flags = frame[key].astype(str).str.lower().map({"true": True, "false": False})
        if flags.isna().any():
            raise ValueError(f"Use explicit true/false values for {key}.")
        frame[key] = flags
    return frame


def evaluate(frame, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    save_json(score(frame), output / "overall.json")
    groups = []
    for cell_seen in [True, False]:
        for drug_seen in [True, False]:
            subset = frame.loc[(frame.cell_seen == cell_seen) & (frame.drug_seen == drug_seen)]
            metrics = {"records": 0, "cells": 0, "drugs": 0, "pairs": 0, "mae": None, "r2": None}
            if not subset.empty:
                metrics = score(subset)
            groups.append({"cell_seen": cell_seen, "drug_seen": drug_seen, **metrics})
    pd.DataFrame(groups).to_csv(output / "subgroups.csv", index=False)
    by_drug = []
    for drug, subset in frame.groupby("drug_id"):
        metrics = score(subset)
        correlation = None
        if len(subset) > 2 and subset.value.nunique() > 1 and subset.prediction.nunique() > 1:
            correlation = float(subset.value.corr(subset.prediction, method="spearman"))
        by_drug.append({"drug_id": drug, **metrics, "spearman": correlation})
    pd.DataFrame(by_drug).to_csv(output / "per_drug.csv", index=False)


def calibrate(frame, fraction, seed, output):
    if not 0 < fraction < 1:
        raise ValueError("Adaptation fraction must be between zero and one.")
    cells = frame.cell_id.unique()
    if len(cells) < 2:
        raise ValueError("Calibration requires at least two target cells.")
    count = min(len(cells) - 1, max(1, int(np.ceil(len(cells) * fraction))))
    selected = np.random.default_rng(seed).choice(cells, size=count, replace=False)
    mask = frame.cell_id.isin(selected)
    adaptation, test = frame.loc[mask].copy(), frame.loc[~mask].copy()
    if adaptation.prediction.nunique() < 2:
        raise ValueError("Calibration needs varying adaptation predictions.")
    correction = LinearRegression().fit(adaptation[["prediction"]], adaptation.value)
    test["calibrated_prediction"] = correction.predict(test[["prediction"]])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = frame[["record_id", "cell_id", "drug_id"]].copy()
    manifest["partition"] = np.where(mask, "adaptation", "test")
    manifest.to_csv(output / "adaptation_split.csv", index=False)
    test.to_csv(output / "paired_predictions.csv", index=False)
    save_json({
        "seed": seed,
        "requested_fraction": fraction,
        "adaptation_cells": count,
        "actual_cell_fraction": count / len(cells),
        "adaptation_records": len(adaptation),
        "adaptation_source_unseen_drugs": int(adaptation.loc[~adaptation.drug_seen, "drug_id"].nunique()),
        "slope": float(correction.coef_[0]),
        "intercept": float(correction.intercept_),
        "before": score(test),
        "after": score(test, "calibrated_prediction"),
    }, output / "comparison.json")
    return adaptation, test


def write_prompts(frame, manifest, output):
    if frame.endpoint.iloc[0] != "ln_ic50":
        raise ValueError("The initial prompt template supports ln_ic50 only.")
    for key in ["smiles", "cell_description"]:
        if key not in frame:
            raise ValueError(f"Prompt preparation requires {key}.")
    if manifest.record_id.duplicated().any() or not set(manifest.record_id).issubset(set(frame.record_id)):
        raise ValueError("Prompt manifest IDs must be unique and present in the data.")
    selected = frame.merge(manifest[["record_id", "partition"]], on="record_id", validate="one_to_one")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    allowed = {"train", "validation", "test", "adaptation", "excluded"}
    if not set(selected.partition).issubset(allowed):
        raise ValueError("Unknown prompt partition.")
    for partition in ["train", "validation", "test", "adaptation"]:
        records = selected.loc[selected.partition == partition]
        if records.empty:
            continue
        for key in ["smiles", "cell_description"]:
            if records[key].isna().any() or records[key].astype(str).str.strip().eq("").any():
                raise ValueError(f"Empty prompt input: {key}")
        with (output / f"{partition}.jsonl").open("w", encoding="utf-8") as stream:
            for row in records.itertuples():
                prompt = (
                    f"Predict ln(IC50) in {row.unit} for the following drug and cell line.\n"
                    f"Drug SMILES: {row.smiles}\n"
                    f"Cell line: {row.cell_id}\n"
                    f"Description: {row.cell_description}\n"
                    "Return one numeric value.\nAnswer:"
                )
                stream.write(json.dumps({"record_id": row.record_id, "prompt": prompt, "answer": f"{row.value:.6g}"}) + "\n")
