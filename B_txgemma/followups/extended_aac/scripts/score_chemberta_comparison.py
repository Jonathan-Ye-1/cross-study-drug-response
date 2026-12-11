"""Compare frozen ChemBERTa and LightGBM on the same test IDs, by source drug exposure."""
import argparse
import io
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd


def read_predictions(stream, expected, allowed):
    pred = pd.read_csv(stream, dtype={"record_id": "string"}).set_index("record_id", verify_integrity=True)
    if len(expected.difference(pred.index)) or len(pred.index.difference(allowed)):
        raise ValueError("Prediction IDs do not match the frozen manifest.")
    values = pred.prediction.loc[expected]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite prediction.")
    return values


def evaluate(frame):
    per_drug = []
    for drug, group in frame.groupby("drug_id", sort=False):
        scores = {}
        if len(group) >= 3 and group.actual.nunique() > 1:
            actual = group.actual.rank()
            for model in ("LightGBM", "ChemBERTa_frozen"):
                pred = group[model]
                scores[model] = actual.corr(pred.rank()) if pred.nunique() > 1 else np.nan
        else:
            scores = {m: np.nan for m in ("LightGBM", "ChemBERTa_frozen")}
        per_drug.append({"drug_id": drug, "drug_seen": group.drug_seen.iloc[0], "test_records": len(group), **scores})
    drugs = pd.DataFrame(per_drug)
    summaries = []
    for group, chosen, chosen_drugs in [
        ("all", frame, drugs),
        ("seen", frame.loc[frame.drug_seen], drugs.loc[drugs.drug_seen]),
        ("unseen", frame.loc[~frame.drug_seen], drugs.loc[~drugs.drug_seen]),
    ]:
        matched = chosen_drugs.dropna(subset=["LightGBM", "ChemBERTa_frozen"])
        diff = matched.ChemBERTa_frozen.to_numpy() - matched.LightGBM.to_numpy()
        summary = {"drug_group": group, "test_records": len(chosen), "test_drugs": len(chosen_drugs),
                   "drugs_with_both_ranks": len(diff)}
        for model in ("LightGBM", "ChemBERTa_frozen"):
            summary[f"{model}_mae"] = (chosen[model] - chosen.actual).abs().mean()
            summary[f"{model}_within_drug_spearman"] = chosen_drugs[model].mean()
            summary[f"{model}_scored_drugs"] = chosen_drugs[model].notna().sum()
        if len(diff):
            rng = np.random.default_rng(42)
            boot = np.concatenate([rng.choice(diff, (500, len(diff)), replace=True).mean(axis=1) for _ in range(20)])
            summary.update({"paired_diff_chemberta_minus_lightgbm": diff.mean(),
                            "paired_ci_low": np.quantile(boot, .025), "paired_ci_high": np.quantile(boot, .975),
                            "drugs_improved": int(np.sum(diff > 0))})
        summaries.append(summary)
    return summaries, drugs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    manifests = args.project / "splits/candidate_aac"
    data = pd.read_csv(args.project / "data/exp2_aac.csv.gz", usecols=["record_id", "value"],
                       dtype={"record_id": "string"}).set_index("record_id", verify_integrity=True)
    a_root = args.project.parent
    outer_path = next(a_root.glob("A_LightGBM_AAC_predictions_20261208*.zip"))
    summaries, per_drug = [], []
    with ZipFile(outer_path) as outer:
        for study in ("CCLE", "gCSI", "CTRPv2", "PRISM"):
            manifest = pd.read_csv(manifests / f"target_split_{study}.csv", dtype={"record_id": "string"}) \
                .set_index("record_id", verify_integrity=True)
            frame = manifest.loc[manifest.partition.eq("test"), ["drug_id", "drug_seen"]].copy()
            frame["actual"] = data.value.loc[frame.index]
            with (args.run / f"chemberta_{study}_test.csv").open("rb") as pred:
                frame["ChemBERTa_frozen"] = read_predictions(pred, frame.index, frame.index)
            if study in ("CCLE", "gCSI"):
                baseline_path = next(a_root.glob(f"A_LightGBM_AAC_GDSC2to{study}_*.zip"))
            else:
                archive = next(n for n in outer.namelist() if f"to{study}_" in n)
                baseline_path = io.BytesIO(outer.read(archive))
            with ZipFile(baseline_path) as baseline, baseline.open("predictions.csv") as pred:
                frame["LightGBM"] = read_predictions(pred, frame.index, manifest.index)
            rows, drugs = evaluate(frame)
            summaries.extend({"study": study, **row} for row in rows)
            per_drug.append(drugs.assign(study=study))
    scored = pd.DataFrame(summaries)
    scored.to_csv(args.run / "comparison_vs_lightgbm.csv", index=False, float_format="%.8f")
    pd.concat(per_drug, ignore_index=True).to_csv(args.run / "per_drug_spearman.csv", index=False, float_format="%.8f")
    cols = ["study", "drug_group", "test_records", "test_drugs", "LightGBM_within_drug_spearman",
            "ChemBERTa_frozen_within_drug_spearman", "paired_ci_low", "paired_ci_high"]
    print(scored[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
