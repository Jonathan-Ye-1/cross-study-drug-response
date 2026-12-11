"""Compare the same top-10% XGBoost with and without a drug fingerprint."""
import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from train_top10 import STUDIES, top_recall


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--c-final", type=Path, required=True)
    a = ap.parse_args()
    base = a.project / "results/xgboost_top10_20261209"
    old = json.loads((base / "run.json").read_text())
    new = json.loads((a.run / "run.json").read_text())
    for key in ("xgboost_version", "params", "source_split_sha256", "selected_rounds", "train_rows",
                "training_high_sensitivity_labels"):
        if old[key] != new[key]:
            raise ValueError(f"The models differ in {key}.")
    if not new["cell_only"]:
        raise ValueError("Expected the new run to use only expression.")
    sys.path.insert(0, str((a.project / "results/chemberta_night_20261208").resolve()))
    from run_ablation import Study
    truth = pd.read_csv(a.project / "data/exp2_aac.csv.gz", usecols=["record_id","value"]).set_index("record_id",verify_integrity=True).value
    with ZipFile(a.c_final) as z:
        combinations = pd.read_csv(z.open("CTRPv2_combination_ids.csv")).drug_id
    results, per_drug = [], []
    for study in STUDIES:
        m = pd.read_csv(a.project/"splits/candidate_aac"/f"target_split_{study}.csv")
        m = m.query('partition == "test"').reset_index(drop=True)
        inputs = Study(m, truth)
        groups = m.groupby("drug_id", sort=True).indices
        scores = []
        for folder in (base, a.run):
            p = pd.read_csv(folder/f"xgboost_top10_{study}.csv.gz")
            if not p.record_id.equals(m.record_id) or not np.isfinite(p.prediction).all():
                raise ValueError(f"{study}: invalid predictions or wrong IDs.")
            scores.append(p.prediction.to_numpy())
        if (m.assign(score=scores[1]).groupby("cell_id").score.nunique() > 1).any():
            raise ValueError("The expression-only model gives different scores for the same cell.")
        by_drug = pd.DataFrame({"drug_id": inputs.drug_ids,"seen":inputs.seen,"records":inputs.counts,
                                "full_recall":top_recall(list(groups.values()),inputs.y,scores[0]),
                                "cell_only_recall":top_recall(list(groups.values()),inputs.y,scores[1]),
                                "full_rho":inputs.score(scores[0]),"cell_only_rho":inputs.score(scores[1])})
        unseen = by_drug.loc[~by_drug.seen]
        grouping = [("all", by_drug), ("seen", by_drug.loc[by_drug.seen])]
        if study == "CTRPv2":
            is_combo = unseen.drug_id.isin(combinations)
            if int(is_combo.sum()) != 49:
                raise ValueError("Unexpected CTRPv2 combination count.")
            grouping.extend([("unseen_single_agent", unseen.loc[~is_combo]), ("unseen_combination", unseen.loc[is_combo])])
        else:
            grouping.append(("unseen", unseen))
        for group, part in grouping:
            rng = np.random.default_rng(42)
            diffs = (part.full_recall-part.cell_only_recall).to_numpy()
            b = np.concatenate([rng.choice(diffs,(500,len(diffs)),replace=True).mean(1) for _ in range(20)])
            lo, hi = np.quantile(b,[.025,.975])
            results.append({"study":study,"drug_group":group,"test_records":part.records.sum(),"test_drugs":len(part),
                            "full_top10_recall":part.full_recall.mean(),"cell_only_top10_recall":part.cell_only_recall.mean(),
                            "fingerprint_gain":diffs.mean(),"ci_low":lo,"ci_high":hi,
                            "full_within_drug_spearman":part.full_rho.mean(),
                            "cell_only_within_drug_spearman":part.cell_only_rho.mean()})
        per_drug.append(by_drug.assign(study=study))
    r = pd.DataFrame(results)
    r.to_csv(a.run/"top10_fingerprint_comparison.csv",index=False,float_format="%.8f")
    pd.concat(per_drug,ignore_index=True).to_csv(a.run/"top10_fingerprint_per_drug.csv",index=False,float_format="%.8f")
    print(r.round(5).to_string(index=False))


if __name__=="__main__":
    main()
