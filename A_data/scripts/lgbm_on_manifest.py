"""LightGBM baseline on the team's frozen split (the split is frozen by C; this script only reads it).

Input : --data          modeling table from export_table.py (record_id, dataset, cell_id, drug_id, endpoint, unit, value)
        --source-split  CSV with record_id and partition for the source study; rows with --train-label are used for
                        training, rows with --val-label for early stopping, anything else is ignored
        --target-split  CSV with record_id for every target-study record to predict (all of them are predicted,
                        so a correction can later be fitted on the adaptation cells)
Model : 978 LINCS genes log2(CPM+1) + 1,024-bit Morgan fingerprint, joined by cell_id / drug_id from
        processed/exp2_features (features are not repeated per pair).
Output: <out>/predictions.csv  record_id, dataset, cell_id, drug_id, endpoint, unit, prediction; <out>/run.json
Usage : python lgbm_on_manifest.py --data processed/exp2_table/exp2_aac.csv.gz \
            --source-split <source split csv> --target-split <target split csv> --out <dir>
"""
import argparse, json, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--source-split", type=Path, required=True); ap.add_argument("--target-split", type=Path, required=True)
ap.add_argument("--train-label", default="train"); ap.add_argument("--val-label", default="validation")
ap.add_argument("--out", type=Path, required=True); ap.add_argument("--seed", type=int, default=0)
A = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]; F = ROOT / "processed/exp2_features"
KEYS = ["record_id", "dataset", "cell_id", "drug_id", "endpoint", "unit"]

data = pd.read_csv(A.data, dtype={k: "string" for k in KEYS})
src = pd.read_csv(A.source_split, dtype={"record_id": "string"})
tgt = pd.read_csv(A.target_split, dtype={"record_id": "string"})
s = data.merge(src[["record_id", "partition"]], on="record_id", validate="one_to_one")
t = data.merge(tgt[["record_id"]], on="record_id", validate="one_to_one")
assert len(s) == len(src) and len(t) == len(tgt), "split IDs not found in the data table"

expr = pd.read_parquet(F / "cell_lincs978_log2cpm.parquet").astype(np.float32)
fp = pd.read_parquet(F / "drug_morgan1024.parquet")
used = sorted(set(s.drug_id) | set(t.drug_id)); fp = fp.loc[used].astype(np.float32)
ci = {c: i for i, c in enumerate(expr.index)}; di = {d: i for i, d in enumerate(fp.index)}
def X(d): return np.hstack([expr.values[d.cell_id.map(ci).values], fp.values[d.drug_id.map(di).values]])

tr, va = s[s.partition == A.train_label], s[s.partition == A.val_label]
assert len(tr) and len(va), "no training or validation rows: check --train-label / --val-label"
params = dict(n_estimators=3000, learning_rate=0.03, num_leaves=63, min_child_samples=20, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.3, random_state=A.seed, n_jobs=8, verbose=-1)
t0 = time.time()
m = lgb.LGBMRegressor(**params).fit(X(tr), tr.value.values, eval_set=[(X(va), va.value.values)],
                                    callbacks=[lgb.early_stopping(100, verbose=False)])
pred = np.concatenate([m.predict(X(t.iloc[i:i + 200_000])) for i in range(0, len(t), 200_000)])
A.out.mkdir(parents=True, exist_ok=True)
out = t[KEYS].assign(prediction=pred)
assert out.record_id.is_unique and np.isfinite(out.prediction).all()
out.to_csv(A.out / "predictions.csv", index=False)
json.dump({**params, "best_iteration": int(m.best_iteration_), "n_train": len(tr), "n_validation": len(va),
           "n_predicted": len(out), "endpoint": str(data.endpoint.iloc[0]), "features": "lincs978_log2cpm + morgan1024",
           "data_sha256": hashlib.sha256(A.data.read_bytes()).hexdigest(), "seconds": round(time.time() - t0)},
          open(A.out / "run.json", "w"), indent=1)
print(f"train {len(tr):,} | validation {len(va):,} | best iteration {m.best_iteration_} | predicted {len(out):,} -> {A.out}")
