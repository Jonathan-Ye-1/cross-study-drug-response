"""Score matched external test rows and drugs unseen in both source pools."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def bootstrap(delta):
    if len(delta) < 2:
        return np.nan, np.nan
    gen = np.random.default_rng(42)
    samples = np.concatenate([gen.choice(delta, (400, len(delta)), replace=True).mean(axis=1)
                              for _ in range(25)])
    return np.quantile(samples, [.025, .975])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--extra-runs", nargs="*", type=Path, default=[])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    project = args.project.resolve()
    sys.path.insert(0, str(project / "results/chemberta_night_20261208"))
    from run_ablation import Study, read_baseline
    m = project / "splits/candidate_aac"
    cols = ["record_id", "drug_id", "cell_id", "partition"]
    gdsc = pd.read_csv(m/"source_split.csv", usecols=cols).query('partition == "train"')
    ctrp = pd.read_csv(m/"target_split_CTRPv2.csv", usecols=cols)
    joint = pd.concat([gdsc, ctrp], ignore_index=True)
    known_drugs = pd.Index(joint.drug_id.unique())
    known_pairs = pd.MultiIndex.from_frame(joint[["drug_id", "cell_id"]].drop_duplicates())
    labels = pd.read_csv(project/"data/exp2_aac.csv.gz", usecols=["record_id", "value"]).set_index("record_id", verify_integrity=True).value
    external = {}
    for study in ("CCLE", "gCSI", "PRISM"):
        rows = pd.read_csv(m/f"target_split_{study}.csv", usecols=cols).query('partition == "test"').reset_index(drop=True)
        rows["drug_seen"] = rows.drug_id.isin(known_drugs)
        external[study] = Study(rows, labels)
    light = read_baseline(project, external)
    models = {d.name: d for root in (args.run, *args.extra_runs) for d in sorted(root.iterdir())
              if d.is_dir() and (d/"run.json").exists()}
    all_metrics, comparisons, per_drug = [], [], []
    for name, study in external.items():
        original = study.frame
        enrolled = {
            "all": np.ones(len(original), dtype=bool),
            "unseen_drugs_in_both_sources": ~original.drug_seen.to_numpy(),
            "unseen_exact_pairs_in_both_sources": ~pd.MultiIndex.from_frame(original[["drug_id", "cell_id"]]).isin(known_pairs),
        }
        preds = {"lightgbm_full": light[name]}
        seed_preds = {}
        for model, directory in models.items():
            f = pd.read_csv(directory/f"{name}_test.csv.gz")
            if not f.record_id.equals(original.record_id) or not f.prediction.between(0, 1).all():
                raise ValueError(f"{model} {name}: wrong IDs or invalid predictions.")
            preds[model] = f.prediction.to_numpy()
            with np.load(directory/f"{name}_seeds.npz", allow_pickle=False) as data:
                seed_preds[model] = data["predictions"]
            if not np.allclose(seed_preds[model].mean(axis=0, dtype=np.float64), preds[model], rtol=0, atol=1e-12):
                raise ValueError("Ensemble mismatch.")
        for group, mask in enrolled.items():
            sub = Study(original.loc[mask].reset_index(drop=True), labels)
            values = {method: sub.score(pred[mask]) for method, pred in preds.items()}
            pair_tbl = pd.DataFrame({"drug_id": sub.drug_ids, "test_drug_records": sub.counts, **values})
            per_drug.append(pair_tbl.assign(study=name, group=group))
            for method, pred in preds.items():
                score = values[method]
                eligible = np.isfinite(score)
                if method in seed_preds:
                    seed_rhos = [float(np.nanmean(sub.score(x[mask]))) for x in seed_preds[method]]
                else:
                    seed_rhos = [np.nan]*3
                all_metrics.append({"study": name, "group": group, "model": method, "records": int(mask.sum()),
                                    "test_drugs": len(score), "scored_drugs": int(eligible.sum()),
                                    "within_drug_spearman": np.nanmean(score),
                                    "mae": np.abs(pred[mask] - sub.y).mean(),
                                    **{f"rho_seed_{seed}": v for seed, v in zip((42, 43, 44), seed_rhos, strict=True)}})
            pairs = [(x, "gdsc2_morgan") for x in models if x != "gdsc2_morgan"]
            pairs += [(x, "lightgbm_full") for x in models]
            pairs += [("balanced_morgan", "balanced_cell_only"), ("balanced_morgan", "pooled_morgan"),
                      ("balanced_morgan", "ctrpv2_morgan")]
            if "balanced_rank_morgan" in models:
                pairs += [("balanced_rank_morgan", "balanced_morgan"), ("balanced_rank_morgan", "balanced_cell_only")]
            if "pooled_rank_morgan" in models:
                pairs += [("pooled_rank_morgan", "pooled_morgan"), ("pooled_rank_morgan", "balanced_cell_only")]
            for model, comparator in pairs:
                a, b = values[model], values[comparator]
                keep = np.isfinite(a) & np.isfinite(b)
                delta = a[keep] - b[keep]
                low, high = bootstrap(delta)
                comparisons.append({"study": name, "group": group, "model": model, "comparator": comparator,
                                    "paired_drugs": int(keep.sum()), "model_rho": np.mean(a[keep]),
                                    "comparator_rho": np.mean(b[keep]), "diff": np.mean(delta), "ci_low": low,
                                    "ci_high": high, "drugs_improved": int((delta > 0).sum())})
        print(f"{name}: {len(original):,} all, {enrolled['unseen_drugs_in_both_sources'].sum():,} on common unseen drugs.", flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    stats = pd.DataFrame(all_metrics)
    stats.to_csv(args.out/"metrics.csv", index=False, float_format="%.8g")
    pd.DataFrame(comparisons).to_csv(args.out/"paired_comparison.csv", index=False, float_format="%.8g")
    pd.concat(per_drug, ignore_index=True).to_csv(args.out/"per_drug.csv", index=False, float_format="%.8g")
    report = stats.pivot(index=["group","study"], columns="model", values="within_drug_spearman")
    print(report.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
