"""Train a GDSC2 XGBoost ranker focused on high-sensitivity cells."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import xgboost as xgb

STUDIES = ("PRISM", "CCLE", "gCSI", "CTRPv2")
ROUNDS = (30, 60, 120, 240, 480)
RATIO = 0.10


def cutoff(values, k):
    return np.partition(values, len(values) - k)[len(values) - k]


def top_weights(values, k):
    boundary = cutoff(values, k)
    above, tied = values > boundary, values == boundary
    return above.astype(float) + tied * ((k - above.sum()) / tied.sum())


def top_recall(groups, actual, predicted):
    result = []
    for idx in groups:
        k = int(np.ceil(RATIO * len(idx)))
        result.append(np.dot(top_weights(actual[idx], k), top_weights(predicted[idx], k)) / k)
    return np.asarray(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="Use a completed model to predict extra studies.")
    parser.add_argument("--studies", nargs="+", choices=STUDIES, default=["PRISM"])
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--cell-only", action="store_true")
    parser.add_argument("--fixed-rounds", type=int)
    args = parser.parse_args()
    if args.threads < 1 or (args.fixed_rounds is not None and args.fixed_rounds < 1) or len(set(args.studies)) != len(args.studies):
        parser.error("Threads must be positive and studies must be unique.")
    started = perf_counter()
    project = args.project.resolve()
    manifests = project / "splits/candidate_aac"
    cols = ["record_id", "drug_id", "cell_id", "partition"]
    source_path = manifests / "source_split.csv"
    source = pd.read_csv(source_path, usecols=cols).query('partition == "train"').reset_index(drop=True)
    if len(source) != 68064 or not source.record_id.is_unique:
        raise ValueError("Unexpected frozen GDSC2 train roster.")
    targets = {s: pd.read_csv(manifests / f"target_split_{s}.csv", usecols=cols)
               .query('partition == "test"').reset_index(drop=True) for s in args.studies}
    if any(not rows.record_id.is_unique for rows in targets.values()):
        raise ValueError("Duplicate external test records.")

    feature_dir = project / "data/a_exp2_features_20261208"
    cell_table = pd.read_parquet(feature_dir / "cell_lincs978_log2cpm.parquet")
    drug_table = pd.read_parquet(feature_dir / "drug_morgan1024.parquet")
    needed = pd.Index(pd.unique(pd.concat([source.drug_id, *(x.drug_id for x in targets.values())])))
    drug_table = drug_table.loc[needed]
    if not cell_table.index.is_unique or not drug_table.index.is_unique:
        raise ValueError("Duplicate feature IDs.")
    expression = cell_table.to_numpy(dtype=np.float32)
    fingerprint = drug_table.to_numpy(dtype=np.float32)
    if args.cell_only:
        fingerprint = np.zeros_like(fingerprint)
    if not np.isfinite(expression).all() or not np.isfinite(fingerprint).all():
        raise ValueError("Invalid input feature.")

    def matrix(frame):
        cells = cell_table.index.get_indexer(frame.cell_id)
        drugs = drug_table.index.get_indexer(frame.drug_id)
        if (cells < 0).any() or (drugs < 0).any():
            raise ValueError("Missing expression or fingerprint.")
        return np.concatenate((expression[cells], fingerprint[drugs]), axis=1, dtype=np.float32)

    params = {"objective": "rank:ndcg", "tree_method": "hist", "max_depth": 5, "max_bin": 128,
              "eta": .06, "subsample": .8, "colsample_bytree": .3, "seed": 42,
              "nthread": args.threads, "lambdarank_pair_method": "mean", "lambdarank_num_pair_per_sample": 8,
              "disable_default_eval_metric": True}
    validation = []
    if args.model:
        model = xgb.Booster(params={"nthread": args.threads})
        model.load_model(args.model)
    else:
        aac_path = project / "data/exp2_aac.csv.gz"
        labels = pd.read_csv(aac_path, usecols=["record_id", "value"]).set_index("record_id", verify_integrity=True)
        source["value"] = labels.value.loc[source.record_id].to_numpy()
        if not source.value.between(0, 1).all():
            raise ValueError("Invalid source AAC.")
        rng = np.random.default_rng(42)
        ids = sorted(source.drug_id.unique())
        heldout = sorted(rng.choice(ids, size=int(np.ceil(len(ids) * 0.2)), replace=False).tolist())
        train = source.loc[~source.drug_id.isin(heldout)]
        val = source.loc[source.drug_id.isin(heldout)].reset_index(drop=True)
        if set(train.drug_id) & set(val.drug_id):
            raise ValueError("Source validation drug leaked into training.")
        val_groups = list(val.groupby("drug_id").indices.values())
        y_val = val.value.to_numpy()

        def training_matrix(frame):
            ordered = frame.sort_values(["drug_id", "record_id"]).reset_index(drop=True)
            y = ordered.value.to_numpy()
            relevance = np.zeros(len(y), dtype=np.float32)
            for index in ordered.groupby("drug_id", sort=False).indices.values():
                relevant = y[index] >= cutoff(y[index], int(np.ceil(RATIO * len(index))))
                relevance[index] = relevant
            qid = pd.factorize(ordered.drug_id, sort=False)[0]
            features = matrix(ordered)
            return xgb.QuantileDMatrix(features, label=relevance, qid=qid, max_bin=params["max_bin"], nthread=args.threads)

        print(f"Whole-drug holdout: {train.drug_id.nunique()} fit drugs, {val.drug_id.nunique()} validation drugs.", flush=True)
        if args.fixed_rounds is None:
            dtrain = training_matrix(train)
            features_val = matrix(val)
            model = None
            previous = 0
            for until in ROUNDS:
                t = perf_counter()
                model = xgb.train(params, dtrain, num_boost_round=until-previous,xgb_model=model)
                score = float(top_recall(val_groups, y_val, model.inplace_predict(features_val)).mean())
                row = {"rounds": until, "validation_top10_recall": score, "seconds": round(perf_counter()-t, 2)}
                validation.append(row)
                previous = until
                print(row, flush=True)
            selected = max(validation, key=lambda row: (row["validation_top10_recall"], -row["rounds"]))["rounds"]
            del dtrain, features_val
        else:
            selected = args.fixed_rounds
        print(f"Refitting {selected} rounds on all {len(source):,} source training rows.", flush=True)
        model = xgb.train(params, training_matrix(source), num_boost_round=selected)

    args.output.mkdir(parents=True, exist_ok=False)
    if not args.model:
        model.save_model(args.output / "top10_xgboost.ubj")
    for study, rows in targets.items():
        scores = np.concatenate([model.inplace_predict(matrix(rows.iloc[i:i+4096])) for i in range(0,len(rows),4096)])
        if not np.isfinite(scores).all():
            raise ValueError(f"{study}: nonfinite ranking score.")
        rows[["record_id"]].assign(prediction=scores).to_csv(args.output/f"xgboost_top10_{study}.csv.gz",index=False,
            compression={"method": "gzip", "compresslevel": 3, "mtime": 1})
        print(study, len(rows), "predictions exported.", flush=True)
    report = {"xgboost_version": xgb.__version__, "params": params, "test_records": {s:len(v) for s,v in targets.items()},
              "source_split_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
              "prediction_type": "ranking_score", "cell_only": args.cell_only, "fixed_rounds": args.fixed_rounds, "seconds": round(perf_counter()-started,2)}
    if not args.model:
        report.update({"validation": validation, "heldout_drug_ids": heldout,
                       "selected_rounds": selected, "train_rows": len(source),
                       "training_high_sensitivity_labels": "top 10 percent AAC within each training drug; all cutoff ties relevant"})
    (args.output/"run.json").write_text(json.dumps(report,indent=2)+"\n")
    print(f"Time: {report['seconds']} seconds.", flush=True)

if __name__ == "__main__":
    main()
