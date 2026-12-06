"""Reproduce C's AAC tables from the team's frozen split and prediction files.

Example from a directory with the extracted inputs:
    python score_aac.py --data exp2_aac.csv.gz --splits candidate_aac \
      --lightgbm-ccle a_ccle/predictions.csv --lightgbm-gcsi a_gcsi/predictions.csv \
      --txgemma b_predictions --gcsi-adaptation tuned_gcsi_adaptation.csv \
      --gcsi-target-lora target_lora_gcsi_test.csv --output c_results

Requires NumPy and pandas. Raw inputs stay in the team's shared storage.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def correlation(x, y):
    if len(x) < 2 or x.nunique() < 2 or y.nunique() < 2:
        return np.nan
    return x.rank().corr(y.rank())


def metrics(actual, prediction, drug):
    error = prediction - actual
    variance = ((actual - actual.mean()) ** 2).sum()
    by_drug = pd.DataFrame({"actual": actual, "prediction": prediction, "drug": drug})
    ranks = {
        key: correlation(group.actual, group.prediction) if len(group) >= 3 else np.nan
        for key, group in by_drug.groupby("drug")
    }
    defined = pd.Series(ranks, dtype=float).dropna()
    return {
        "mae": error.abs().mean(),
        "rmse": np.sqrt((error**2).mean()),
        "r2": 1 - (error**2).sum() / variance if variance > 0 else np.nan,
        "spearman": correlation(actual, prediction),
        "mean_per_drug_spearman": defined.mean(),
        "share_drugs_spearman_gt_0_5": defined.gt(.5).mean(),
        "drugs_with_defined_spearman": len(defined),
    }, ranks


def predictions(path, manifest):
    frame = pd.read_csv(path, dtype={"record_id": "string"}).set_index("record_id", verify_integrity=True)
    if frame.index.hasnans or set(frame.index) != set(manifest.index):
        raise ValueError(f"{path}: expected exactly the frozen record IDs.")
    frame = frame.reindex(manifest.index)
    for key in ("dataset", "cell_id", "drug_id", "endpoint", "unit"):
        if key in frame and not frame[key].eq(manifest[key]).fillna(False).all():
            raise ValueError(f"{path}: inconsistent {key}.")
    if "status" in frame and not frame.status.isin(["ok", "valid"]).all():
        raise ValueError(f"{path}: contains unsuccessful predictions.")
    values = pd.to_numeric(frame.prediction, errors="raise")
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(f"{path}: contains nonfinite predictions.")
    return values


def calibrate(adapt_predictions, adapt_labels, test_predictions):
    if adapt_predictions.nunique() < 2:
        raise ValueError("Adaptation predictions are constant.")
    slope, intercept = np.polyfit(adapt_predictions, adapt_labels, 1)
    return slope * test_predictions + intercept, slope, intercept


def compare(args):
    labels = pd.read_csv(args.data, usecols=["record_id", "value", "endpoint", "unit"])
    if not labels.endpoint.eq("aac").all() or not labels.unit.eq("fraction_0_1").all():
        raise ValueError("The input table must contain only AAC.")
    labels = labels.set_index("record_id", verify_integrity=True).value
    source = pd.read_csv(args.splits / "source_split.csv")
    train = source.query("partition == 'train'")
    if len(train) != 68064 or not train.dataset.eq("GDSC2").all() or not train.record_id.is_unique:
        raise ValueError("Expected the frozen GDSC2 source training split.")
    train_values = labels.reindex(train.record_id)
    if not train_values.between(0, 1).all():
        raise ValueError("Invalid source labels.")

    per_drug, fits, intervals = [], [], []
    args.output.mkdir(parents=True, exist_ok=True)
    for study, tree_file, counts in (
        ("CCLE", args.lightgbm_ccle, (9948, 535)),
        ("gCSI", args.lightgbm_gcsi, (11192, 647)),
    ):
        roster = pd.read_csv(args.splits / f"target_split_{study}.csv").set_index("record_id", verify_integrity=True)
        test = roster.query("partition == 'test'")
        adapt = roster.query("partition == 'adaptation'")
        if (len(test), len(adapt)) != counts or len(roster) != sum(counts) or set(test.cell_id) & set(adapt.cell_id):
            raise ValueError(f"{study}: unexpected or overlapping target split.")
        y_test, y_adapt = labels.reindex(test.index), labels.reindex(adapt.index)
        if not y_test.between(0, 1).all() or not y_adapt.between(0, 1).all():
            raise ValueError(f"{study}: invalid target labels.")

        tree = predictions(tree_file, roster)
        b_dir = args.txgemma / study
        tuned = predictions(b_dir / f"tuned_{study.lower()}_test.csv", test)
        adapt_file = b_dir / "tuned_ccle_adaptation.csv" if study == "CCLE" else args.gcsi_adaptation
        tuned_adapt = predictions(adapt_file, adapt)
        drug_means = adapt.assign(value=y_adapt).groupby("drug_id").value.mean()
        drug_mean_predictions = test.drug_id.map(drug_means)
        fallback_count = int(drug_mean_predictions.isna().sum())
        models = {
            "GDSC2 train mean (constant)": pd.Series(train_values.mean(), index=test.index),
            "Target adaptation drug mean": drug_mean_predictions.fillna(y_adapt.mean()),
            "LightGBM": tree.reindex(test.index),
            "TxGemma original": predictions(b_dir / f"base_{study.lower()}_test.csv", test),
            "TxGemma source LoRA": tuned,
        }
        for name, x, p in (("LightGBM", tree.reindex(adapt.index), models["LightGBM"]),
                            ("TxGemma source LoRA", tuned_adapt, tuned)):
            model_name = f"{name} + linear calibration"
            models[model_name], slope, intercept = calibrate(x, y_adapt, p)
            fits.append(dict(study=study, model=model_name, n=len(adapt), slope=slope, intercept=intercept))
        if study == "gCSI":
            models["TxGemma gCSI target LoRA"] = predictions(args.gcsi_target_lora, test)

        results = []
        ranks = {}
        groups = [("Overall", test)]
        for (drug, cell), group in test.groupby(["drug_seen", "cell_seen"]):
            groups.append((f"Drug {'seen' if drug else 'unseen'} / cell {'seen' if cell else 'unseen'}", group))
        for group_name, group in groups:
            for name, prediction in models.items():
                est = prediction.reindex(group.index)
                scores, drug_scores = metrics(y_test.reindex(group.index), est, group.drug_id)
                results.append(dict(study=study, group=group_name, model=name, n=len(group),
                                    cells=group.cell_id.nunique(), drugs=group.drug_id.nunique(),
                                    coverage=1.0, out_of_range=int((~est.between(0, 1)).sum()),
                                    fallback_n=int(drug_mean_predictions.reindex(group.index).isna().sum())
                                    if name == "Target adaptation drug mean" else 0, **scores))
                if group_name == "Overall":
                    ranks[name] = pd.Series(drug_scores)
                    counts_by_drug = group.drug_id.value_counts()
                    per_drug.extend(dict(study=study, model=name, drug_id=drug, n=counts_by_drug[drug], spearman=rho)
                                    for drug, rho in drug_scores.items())
        pd.DataFrame(results).to_csv(args.output / f"C-{study}-AAC-comparison.csv", index=False, float_format="%.8f")
        differences = (ranks["LightGBM"] - ranks["TxGemma source LoRA"]).dropna().to_numpy()
        rng = np.random.default_rng(42)
        draws = rng.choice(differences, size=(10000, len(differences)), replace=True).mean(axis=1)
        low, high = np.quantile(draws, [.025, .975])
        intervals.append(dict(study=study, drugs=len(differences), lightgbm_wins=int((differences > 0).sum()),
                              mean_difference=differences.mean(), ci_low=low, ci_high=high,
                              bootstrap_draws=10000, seed=42, drug_mean_fallback_n=fallback_count))
    for name, records in (("per-drug-Spearman", per_drug), ("calibration-fits", fits), ("paired-bootstrap", intervals)):
        pd.DataFrame(records).to_csv(args.output / f"C-AAC-{name}.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("data", "splits", "lightgbm-ccle", "lightgbm-gcsi", "txgemma", "gcsi-adaptation", "gcsi-target-lora", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    compare(parser.parse_args())
