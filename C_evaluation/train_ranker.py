"""Train an AAC pairwise ranker and export record_id,prediction by study."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb


def load_inputs(data_path, split_dir, feature_dir, studies):
    labels = pd.read_csv(data_path, usecols=["record_id", "dataset", "cell_id", "drug_id", "endpoint", "unit", "value"])
    keys = ["record_id", "dataset", "cell_id", "drug_id", "endpoint", "unit"]
    if not labels.record_id.is_unique or not labels.endpoint.eq("aac").all() or not labels.unit.eq("fraction_0_1").all():
        raise ValueError("Expected unique AAC label IDs and fraction_0_1 units.")
    def attach(path):
        split = pd.read_csv(path)
        result = split.merge(labels, on=keys, validate="one_to_one")
        if len(result) != len(split) or not result.value.between(0, 1).all():
            raise ValueError(f"Missing or invalid labels in {path}")
        return result
    source = attach(split_dir / "source_split.csv")
    frames = {"train": source.query("partition == 'train'"), "validation": source.query("partition == 'validation'")}
    for study in studies:
        frames[study] = attach(split_dir / f"target_split_{study}.csv").query("partition == 'test'")
    if tuple(len(frames[key]) for key in ("train","validation")) != (68064,16400):
        raise ValueError("Unexpected source partition sizes.")
    if set(frames["train"].cell_id) & set(frames["validation"].cell_id):
        raise ValueError("Source train/validation cell overlap.")
    cells = pd.read_parquet(feature_dir / "cell_lincs978_log2cpm.parquet")
    drugs = pd.read_parquet(feature_dir / "drug_morgan1024.parquet")
    if not cells.index.is_unique or not drugs.index.is_unique:
        raise ValueError("Duplicate feature IDs.")
    audit = []
    for name, frame in frames.items():
        present = frame.cell_id.isin(cells.index) & frame.drug_id.isin(drugs.index)
        audit.append(dict(partition=name, records=len(frame), feature_matches=int(present.sum()),
                          drugs=frame.drug_id.nunique(), cells=frame.cell_id.nunique()))
    return frames, cells, drugs, pd.DataFrame(audit)


def matrix(frame, cells, drugs):
    c = cells.index.get_indexer(frame.cell_id)
    d = drugs.index.get_indexer(frame.drug_id)
    if (c < 0).any() or (d < 0).any():
        raise ValueError("Missing feature IDs.")
    return np.concatenate((cells.to_numpy(dtype=np.float32)[c], drugs.to_numpy(dtype=np.float32)[d]), axis=1)


def mean_drug_spearman(frame, prediction):
    ranked = frame.assign(prediction=prediction)
    scores = [g.value.rank().corr(g.prediction.rank()) for _, g in ranked.groupby("drug_id")
              if len(g) >= 3 and g.value.nunique() > 1 and g.prediction.nunique() > 1]
    return float(np.mean(scores)) if scores else np.nan


def run(args):
    frames, cells, drugs, audit = load_inputs(args.data, args.splits, args.features, args.studies)
    args.output.mkdir(parents=True, exist_ok=True)
    audit.to_csv(args.output / "feature_coverage.csv", index=False)
    print(audit.to_string(index=False), flush=True)
    if args.audit_only:
        return
    train = frames["train"].sort_values(["drug_id","record_id"])
    val = frames["validation"]
    X_train, X_val = matrix(train,cells,drugs), matrix(val,cells,drugs)
    qid = pd.factorize(train.drug_id, sort=False)[0]
    config = dict(objective="rank:pairwise", tree_method="hist", max_depth=5, max_bin=128,
                  eta=.06, subsample=.8, colsample_bytree=.3, seed=42, nthread=6,
                  lambdarank_pair_method="mean", lambdarank_num_pair_per_sample=8,
                  disable_default_eval_metric=True)
    train_matrix = xgb.DMatrix(X_train,label=train.value.to_numpy(),qid=qid,nthread=6)
    val_matrix = xgb.DMatrix(X_val,nthread=6)
    rounds = (30, 60, 120, 240, 480)
    # Train cumulatively and choose the round using source validation only.
    model = None
    best = None
    validation = []
    previous = 0
    for stop in rounds:
        model = xgb.train(config,train_matrix,num_boost_round=stop-previous,xgb_model=model)
        metric = mean_drug_spearman(val,model.predict(val_matrix))
        if not np.isfinite(metric):
            raise ValueError("Undefined validation Spearman.")
        validation.append(dict(rounds=stop,mean_per_drug_spearman=metric))
        if best is None or metric > best[0]:
            best = (metric, stop)
        previous = stop
        print(validation[-1],flush=True)
    for study in args.studies:
        rows = frames[study]
        prediction = np.concatenate([
            model.inplace_predict(matrix(rows.iloc[i:i+8192],cells,drugs),iteration_range=(0,best[1]))
            for i in range(0,len(rows),8192)
        ])
        if not np.isfinite(prediction).all():
            raise ValueError(f"{study}: nonfinite ranking score.")
        rows[["record_id"]].assign(prediction=prediction).to_csv(args.output/f"xgboost_rank_{study}.csv",index=False)
    with (args.output/"ranker_config.json").open("w") as f:
        json.dump(dict(xgboost_version=xgb.__version__, params=config, source="GDSC2",
                       features=["cell_lincs978_log2cpm","drug_morgan1024"],
                       source_split_sha256=hashlib.sha256((args.splits/"source_split.csv").read_bytes()).hexdigest(),
                       validation=validation, selected_rounds=best[1], prediction_type="ranking_score"),f,indent=2)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("data","splits","features","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--studies",nargs="+",default=["CCLE","gCSI"])
    parser.add_argument("--audit-only",action="store_true")
    run(parser.parse_args())
