"""Score the frozen AAC test cohorts using the shared prediction archives."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

STUDIES = {"CCLE": 9948, "gCSI": 11192, "CTRPv2": 338638, "PRISM": 609125}
B_MODELS = ("cell_only", "morgan", "morgan384", "chemberta", "molformer")
B_BUDGET = ("gdsc2_double_steps", "gdsc2_plus_ctrpv2_equal_steps")


def read_prediction(source, roster, test, exact, compression="infer"):
    prediction = pd.read_csv(source, compression=compression,
                             usecols=["record_id", "prediction"])
    values = prediction.set_index("record_id", verify_integrity=True).prediction
    permitted = test.index if exact else roster.index
    if values.index.hasnans or not values.index.isin(permitted).all():
        raise ValueError("Prediction includes IDs outside the allowed split.")
    if exact and len(values) != len(test):
        raise ValueError("Prediction count does not match the frozen test.")
    values = pd.to_numeric(values, errors="raise").reindex(test.index)
    if exact and not np.isfinite(values).all():
        raise ValueError("Test-only prediction contains missing or invalid scores.")
    return values.where(np.isfinite(values))


def score(study, test, predictions, reference, rank_model=None, combinations=None):
    names = list(predictions)
    test = test.join(pd.DataFrame(predictions))
    shared = test.dropna(subset=names)
    columns = ["value", *names]
    by_drug = shared.groupby("drug_id")
    ranked = by_drug[columns].rank(method="average")
    drug_key = shared.drug_id
    centered = ranked - ranked.groupby(drug_key).transform("mean")
    variances = centered.pow(2).groupby(drug_key).sum()
    counts = by_drug.size()
    eligible = counts.ge(3) & variances.gt(0).all(axis=1)
    covariance = centered[names].mul(centered.value, axis=0).groupby(drug_key).sum()
    rho = covariance.div(variances[names].mul(variances.value, axis=0).pow(0.5))
    rho = rho.loc[eligible]
    per_drug = rho.join(counts.rename("records")).join(by_drug.drug_seen.first())
    per_drug.insert(0, "study", study)
    result = []
    groups = {"all": pd.Series(True, index=test.index), "seen": test.drug_seen,
              "unseen": ~test.drug_seen}
    if combinations is not None:
        unseen = groups.pop("unseen")
        is_combo = test.drug_id.isin(combinations)
        if set(test.loc[unseen & is_combo, "drug_id"]) != combinations:
            raise ValueError("Combination IDs must all be in the CTRPv2 unseen test group.")
        if test.loc[unseen & ~is_combo, "drug_id"].nunique() != 425:
            raise ValueError("Expected 425 single-agent CTRPv2 unseen drugs.")
        groups["unseen_single_agent"] = unseen & ~is_combo
        groups["unseen_combination"] = unseen & is_combo
    per_drug["drug_group"] = np.where(per_drug.drug_seen, "seen", "unseen")
    if combinations is not None:
        per_drug.loc[~per_drug.drug_seen, "drug_group"] = np.where(
            per_drug.index[~per_drug.drug_seen].isin(combinations),
            "unseen_combination", "unseen_single_agent")
    for group, mask in groups.items():
        cohort = test.loc[mask]
        common = shared.loc[mask.reindex(shared.index)]
        group_drugs = per_drug.loc[per_drug.index.isin(cohort.drug_id)]
        scored = common.loc[common.drug_id.isin(group_drugs.index)]
        for name in names:
            result.append({
                "study": study, "drug_group": group, "model": name, "reference": reference,
                "test_records": len(cohort), "test_drugs": cohort.drug_id.nunique(),
                "valid_predictions": cohort[name].count(),
                "coverage": cohort[name].notna().mean(),
                "common_valid_records": len(common), "common_scored_records": len(scored),
                "common_scored_drugs": len(group_drugs),
                "mean_per_drug_spearman": group_drugs[name].mean(),
                "delta_vs_reference": (group_drugs[name] - group_drugs[reference]).mean(),
                "aac_mae_on_common_scored_records":
                    (scored[name] - scored.value).abs().mean() if name != rank_model else np.nan,
            })
    return pd.DataFrame(result), per_drug.reset_index()


def main(args):
    labels = pd.read_csv(args.data,
                         usecols=["record_id", "value"]).set_index("record_id", verify_integrity=True)
    combo_ids = pd.read_csv(args.combinations, usecols=["drug_id"]).drug_id
    if len(combo_ids) != 49 or combo_ids.isna().any() or not combo_ids.is_unique:
        raise ValueError("Expected 49 distinct CTRPv2 combination IDs.")
    tables = {"comparison": [], "per_drug": [], "budget_comparison": [], "budget_per_drug": []}
    with ExitStack() as stack:
        overnight = stack.enter_context(ZipFile(args.overnight))
        budget = stack.enter_context(ZipFile(args.budget)) if args.budget else None
        a_models = {name: stack.enter_context(ZipFile(archive)) for name, archive in (
            ("LightGBM_A", args.full), ("LightGBM_drugblind", args.drugblind), ("CatBoost", args.catboost))
                    if archive is not None}
        for study, expected in STUDIES.items():
            roster = pd.read_csv(args.splits / f"target_split_{study}.csv",
                                 usecols=["record_id", "drug_id", "endpoint", "unit",
                                          "partition", "drug_seen"]).set_index("record_id", verify_integrity=True)
            test = roster.loc[roster.partition.eq("test")].copy()
            test["value"] = labels.value.reindex(test.index)
            if (len(test) != expected or not test.value.between(0, 1).all()
                or not test.endpoint.eq("aac").all() or not test.unit.eq("fraction_0_1").all()
                or test.drug_seen.dtype != bool
                or test.groupby("drug_id").drug_seen.nunique().ne(1).any()):
                raise ValueError(f"{study}: unexpected test manifest or AAC labels.")
            reference = "LightGBM_A"
            predictions = {}
            for model, archive in a_models.items():
                member, = (name for name in archive.namelist()
                           if Path(name).parts[-2:] == (study, "predictions.csv")
                           and not name.startswith("__MACOSX/"))
                with archive.open(member) as handle:
                    predictions[model] = read_prediction(handle, roster, test, False, None)
                if predictions[model].isna().any():
                    raise ValueError(f"{study}: {model} does not cover the full frozen test.")
            predictions["XGBoost_rank"] = read_prediction(
                args.rank_predictions / f"xgboost_rank_{study}.csv", roster, test, True)
            for model in B_MODELS:
                with overnight.open(f"predictions/{model}/{study}_test.csv.gz") as handle:
                    predictions[model] = read_prediction(handle, roster, test, True, "gzip")
            overall, per_drug = score(
                study, test, predictions, reference, "XGBoost_rank",
                set(combo_ids) if study == "CTRPv2" else None)
            tables["comparison"].append(overall)
            tables["per_drug"].append(per_drug)
            if budget is not None and study != "CTRPv2":
                extra = {}
                for model in B_BUDGET:
                    with budget.open(f"predictions/{model}/{study}_test.csv.gz") as handle:
                        extra[model] = read_prediction(handle, roster, test, True, "gzip")
                overall, per_drug = score(study, test, extra, B_BUDGET[0])
                tables["budget_comparison"].append(overall)
                tables["budget_per_drug"].append(per_drug)
            print(f"{study}: checked {len(test):,} test IDs", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    for table, frames in tables.items():
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(args.output / f"{table}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("data", "splits", "rank-predictions", "overnight", "full", "drugblind", "catboost", "combinations", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--budget", type=Path, help="Optional matched-training-budget archive")
    main(parser.parse_args())
