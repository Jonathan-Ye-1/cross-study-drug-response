"""Summarize paired improvements and unseen-drug chemical similarity."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def interval(delta):
    if len(delta) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(42)
    bootstrap = np.concatenate([rng.choice(delta, size=(500, len(delta)), replace=True).mean(1)
                                for _ in range(20)])
    return np.quantile(bootstrap, [.025, .975])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--optional", nargs="*", type=Path, default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frames = [pd.read_csv(args.core / "per_drug.csv")]
    for optional in args.optional:
        late = pd.read_csv(optional / "per_drug.csv")
        frames.append(late.query('model != "lightgbm_full"'))
    scores = pd.concat(frames, ignore_index=True)
    aligned = scores.loc[scores.run.isin(["ensemble", "baseline"])].pivot(
        index=["study", "drug_id", "drug_seen", "test_records"], columns="model", values="spearman").reset_index()
    args.output.mkdir(exist_ok=True, parents=True)
    comparisons = [("chemberta", "cell_only"), ("morgan", "cell_only"), ("chemberta", "morgan"),
                   ("chemberta", "lightgbm_full"), ("morgan", "lightgbm_full"),
                   ("cell_only", "lightgbm_full")]
    if "molformer" in aligned.columns:
        comparisons += [("molformer", x) for x in ("chemberta", "morgan", "cell_only", "lightgbm_full")]

    if "morgan384" in aligned.columns:
        comparisons += [("morgan384", x) for x in ("chemberta", "morgan", "cell_only", "lightgbm_full")]

    records = []
    for study, group in aligned.groupby("study"):
        for label, selection in (("all", group), ("seen", group.loc[group.drug_seen]),
                                 ("unseen", group.loc[~group.drug_seen])):
            for model, comparator in comparisons:
                paired = selection[[model, comparator]].dropna()
                delta = (paired[model] - paired[comparator]).to_numpy()
                lo, hi = interval(delta)
                records.append({"study": study, "drug_group": label, "model": model, "comparator": comparator,
                                "test_records": selection.test_records.sum(), "n_paired_drugs": len(delta),
                                "model_spearman": paired[model].mean(), "comparator_spearman": paired[comparator].mean(),
                                "paired_mean_diff": delta.mean(), "ci_low": lo, "ci_high": hi,
                                "drugs_improved": int(np.sum(delta > 0))})
    report = pd.DataFrame(records)
    report.to_csv(args.output / "paired_comparison.csv", index=False, float_format="%.8f")
    scores.to_csv(args.output / "per_drug_all_runs.csv", index=False, float_format="%.8f")

    # Similarity is computed solely from drug structures and the original train IDs.
    src = pd.read_csv(args.project / "splits/candidate_aac/source_split.csv").query('partition == "train"')
    fp = pd.read_parquet(args.project / "data/a_exp2_features_20261208/drug_morgan1024.parquet")
    new = aligned.loc[~aligned.drug_seen].copy()
    ids = pd.Index(new.drug_id.unique())
    unseen = fp.loc[ids].to_numpy(dtype=np.float32)
    known = fp.loc[pd.unique(src.drug_id)].to_numpy(dtype=np.float32)
    counts = unseen @ known.T
    union = unseen.sum(1, keepdims=True) + known.sum(1)[None, :] - counts
    similarity = np.divide(counts, union, out=np.zeros_like(counts), where=union > 0).max(axis=1)
    new["max_morgan_tanimoto_to_train"] = new.drug_id.map(pd.Series(similarity, index=ids))
    new["similarity_tertile"] = new.groupby("study").max_morgan_tanimoto_to_train.transform(
        lambda v: pd.qcut(v.rank(method="first"), 3, labels=["low", "mid", "high"])
    )
    new.to_csv(args.output / "unseen_similarity_by_drug.csv", index=False, float_format="%.8f")
    group_metrics = []
    for (study, tier), rows in new.groupby(["study", "similarity_tertile"], observed=True):
        for model in ("chemberta", "morgan", "morgan384", "molformer"):
            if model not in rows:
                continue
            paired = rows[[model, "cell_only"]].dropna()
            diff = (paired[model] - paired.cell_only).to_numpy()
            lo, hi = interval(diff)
            group_metrics.append({"study": study, "similarity_tier_within_study": tier, "model": model,
                                  "drugs": len(diff), "median_max_similarity": rows.max_morgan_tanimoto_to_train.median(),
                                  "mean_difference_vs_cell_only": diff.mean(), "ci_low": lo, "ci_high": hi})
    pd.DataFrame(group_metrics).to_csv(args.output / "unseen_similarity_summary.csv", index=False, float_format="%.8f")

    print(report.query('drug_group == "unseen" and comparator in ["cell_only","lightgbm_full"]').round(5)
          .loc[:, ["study", "model", "comparator", "n_paired_drugs", "model_spearman", "comparator_spearman",
                   "paired_mean_diff", "ci_low", "ci_high"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
