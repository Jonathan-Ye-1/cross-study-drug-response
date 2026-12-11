"""Score top-10% recovery and whole-list Spearman on the frozen external records."""
import argparse
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from train_top10 import STUDIES, top_recall


def exact_scores(frame, ids, expected_ids=None):
    p = frame.set_index("record_id", verify_integrity=True).prediction
    expected = ids if expected_ids is None else expected_ids
    if set(p.index) != set(expected) or not np.isfinite(p).all():
        raise ValueError("Predictions differ from expected IDs or contain invalid scores.")
    return p.loc[ids].to_numpy()


def interval(delta):
    rng = np.random.default_rng(42)
    b = np.concatenate([rng.choice(delta, (500, len(delta)), replace=True).mean(1) for _ in range(20)])
    return tuple(np.quantile(b,[.025,.975]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--c-prism", required=True, type=Path)
    parser.add_argument("--a-drugblind", required=True, type=Path)
    parser.add_argument("--studies", nargs="+", default=["PRISM"], choices=STUDIES)
    args = parser.parse_args()
    project = args.project.resolve()
    b = project / "results/chemberta_night_20261208"
    sys.path.insert(0, str(b))
    from run_ablation import Study, read_baseline
    truth = pd.read_csv(project/"data/exp2_aac.csv.gz",usecols=["record_id","value"]).set_index("record_id",verify_integrity=True).value
    manifests = {s:pd.read_csv(project/"splits/candidate_aac"/f"target_split_{s}.csv") for s in args.studies}
    external = {s:Study(x.query('partition=="test"').reset_index(drop=True),truth) for s,x in manifests.items()}
    lgbm = read_baseline(project,external)
    totals, per_drug = [], []
    for study, view in external.items():
        rows = view.frame.copy()
        ids = rows.record_id
        prefix = "xgboost_rank"
        with ZipFile(args.c_prism if study=="PRISM" else project.parent/"C-XGBoost-ranking-handoff.zip") as z:
            path = f"{prefix}_{study}.csv"+(".gz" if study=="PRISM" else "")
            pred = pd.read_csv(z.open(path),compression="gzip" if study=="PRISM" else None)
        c_rank = exact_scores(pred,ids)
        with ZipFile(args.a_drugblind) as z:
            path = next(f for f in z.namelist() if f.lower().endswith(f"{study.lower()}/predictions.csv"))
            blind = exact_scores(pd.read_csv(z.open(path)),ids,manifests[study].record_id)
        systems = {"random":None,"LightGBM":lgbm[study],"LightGBM_cell_only":blind,"XGBoost_pairwise":c_rank}
        for model in ("cell_only","morgan"):
            systems[f"B_{model}"] = exact_scores(pd.read_csv(b/"predictions"/model/f"{study}_test.csv.gz"),ids)
        systems["XGBoost_top10"] = exact_scores(pd.read_csv(args.run/f"xgboost_top10_{study}.csv.gz"),ids)
        groups = rows.groupby("drug_id",sort=True).indices
        k = np.array([np.ceil(len(x)*0.10)/len(x) for x in groups.values()])
        details = pd.DataFrame({"drug_id":list(groups),"drug_seen":view.seen,"test_records":view.counts})
        if list(groups)!=list(view.drug_ids):
            raise ValueError("Unexpected order for drug groups.")
        for name, value in systems.items():
            details[f"{name}_recall"] = k if value is None else top_recall(list(groups.values()),view.y,value)
            details[f"{name}_rho"] = np.nan if value is None else view.score(value)
        unseen = details.loc[~details.drug_seen]
        subgroups = [("all", details), ("seen", details.loc[details.drug_seen])]
        if study == "CTRPv2":
            with ZipFile(args.c_prism) as z:
                combo = pd.read_csv(z.open("CTRPv2_combination_ids.csv")).drug_id
            paired = unseen.drug_id.isin(combo)
            if int(paired.sum()) != 49:
                raise ValueError("CTRPv2 combination count changed.")
            subgroups.extend([("unseen_single_agent", unseen.loc[~paired]), ("unseen_combination", unseen.loc[paired])])
        else:
            subgroups.append(("unseen", unseen))
        for label, part in subgroups:
            for method in systems:
                rho = part[f"{method}_rho"]
                ref = part[f"{method}_recall"]
                difference = (part["XGBoost_top10_recall"]-ref).to_numpy()
                lo,hi=interval(difference)
                totals.append({"study":study,"group":label,"model":method,"test_drugs":len(part),
                               "test_records":part.test_records.sum(),"top10_recall":ref.mean(),
                               "within_drug_spearman":rho.mean(),"top10_ranker_minus_model":difference.mean(),
                               "ci_low":lo,"ci_high":hi})
        per_drug.append(details.assign(study=study))
    result = pd.DataFrame(totals)
    result.to_csv(args.run/"top10_comparison.csv",index=False,float_format="%.8f")
    pd.concat(per_drug,ignore_index=True).to_csv(args.run/"top10_per_drug.csv",index=False,float_format="%.8f")
    print(result.loc[result.group.str.startswith("unseen")].round(5).to_string(index=False),flush=True)

if __name__=="__main__":
    main()
