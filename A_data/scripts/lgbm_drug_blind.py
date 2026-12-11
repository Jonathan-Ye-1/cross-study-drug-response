"""Drug-blind LightGBM control on the team's frozen split (the split is frozen by C; this script only reads it).

The model gets the cell line's gene expression and nothing about the drug, so it gives every drug the same
ranking of cell lines. It measures how much of a within-drug ranking comes from general cell-line sensitivity:
a model that uses drug information should rank better than this control.

Input : --data          modeling table from export_table.py (record_id, dataset, cell_id, drug_id, endpoint, unit, value)
        --source-split  CSV with record_id and partition for the source study; rows with --train-label are used for
                        training, rows with --val-label for early stopping, anything else is ignored
        --target-split  one or more CSVs with record_id for every target-study record to predict
Model : 978 LINCS genes log2(CPM+1) only, joined by cell_id from processed/exp2_features. No drug features.
        Settings are those of lgbm_on_manifest.py.
Output: <out>/<dataset>/predictions.csv  record_id, dataset, cell_id, drug_id, endpoint, unit, prediction; <out>/run.json
Usage : python lgbm_drug_blind.py --data processed/exp2_table/exp2_aac.csv.gz --source-split <source split csv> \
            --target-split <target split csv> [<target split csv> ...] --out <dir>
"""
import argparse, json, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--source-split", type=Path, required=True); ap.add_argument("--target-split", type=Path, nargs="+", required=True)
ap.add_argument("--train-label", default="train"); ap.add_argument("--val-label", default="validation")
ap.add_argument("--out", type=Path, required=True); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n-jobs", type=int, default=8)
A = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]; F = ROOT / "processed/exp2_features"
KEYS = ["record_id", "dataset", "cell_id", "drug_id", "endpoint", "unit"]

data = pd.read_csv(A.data, dtype={k: "string" for k in KEYS})
src = pd.read_csv(A.source_split, dtype={"record_id": "string"})
s = data.merge(src[["record_id", "partition"]], on="record_id", validate="one_to_one")
assert len(s) == len(src), "split IDs not found in the data table"

expr = pd.read_parquet(F / "cell_lincs978_log2cpm.parquet").astype(np.float32)
ci = {c: i for i, c in enumerate(expr.index)}
def X(d): return expr.values[d.cell_id.map(ci).values]

tr, va = s[s.partition == A.train_label], s[s.partition == A.val_label]
assert len(tr) and len(va), "no training or validation rows: check --train-label / --val-label"
params = dict(n_estimators=3000, learning_rate=0.03, num_leaves=63, min_child_samples=20, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.3, random_state=A.seed, n_jobs=A.n_jobs, verbose=-1)
t0 = time.time()
m = lgb.LGBMRegressor(**params).fit(X(tr), tr.value.values, eval_set=[(X(va), va.value.values)],
                                    callbacks=[lgb.early_stopping(100, verbose=False)])
n_pred = {}
for path in A.target_split:
    tgt = pd.read_csv(path, dtype={"record_id": "string"})
    t = data.merge(tgt[["record_id"]], on="record_id", validate="one_to_one")
    assert len(t) == len(tgt), f"split IDs not found in the data table: {path}"
    name = str(t.dataset.iloc[0]); assert t.dataset.eq(name).all(), f"more than one study in {path}"
    pred = np.concatenate([m.predict(X(t.iloc[i:i + 200_000])) for i in range(0, len(t), 200_000)])
    out = t[KEYS].assign(prediction=pred)
    assert out.record_id.is_unique and np.isfinite(out.prediction).all()
    (A.out / name).mkdir(parents=True, exist_ok=True)
    out.to_csv(A.out / name / "predictions.csv", index=False); n_pred[name] = len(out)
    print(f"{name}: predicted {len(out):,} -> {A.out / name}")
json.dump({**params, "best_iteration": int(m.best_iteration_), "n_train": len(tr), "n_validation": len(va),
           "n_predicted": n_pred, "endpoint": str(data.endpoint.iloc[0]), "features": "lincs978_log2cpm only (no drug features)",
           "data_sha256": hashlib.sha256(A.data.read_bytes()).hexdigest(), "seconds": round(time.time() - t0)},
          open(A.out / "run.json", "w"), indent=1)
print(f"train {len(tr):,} | validation {len(va):,} | best iteration {m.best_iteration_}")
