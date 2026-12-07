"""Control for the LightGBM baseline: same split, same settings, but the cell line is described only by the
fields the TxGemma prompt description is built from (no gene expression, no cell-line name or ID).

Question: is TxGemma behind LightGBM because it has no expression input, or because of the model itself?

Input : --data          modeling table from export_table.py (record_id, dataset, cell_id, drug_id, endpoint, unit, value)
        --source-split  CSV with record_id and partition for the source study (train / validation)
        --target-split  one or more CSVs with record_id for the target-study records to predict
Model : one-hot of primary_disease, Subtype, lineage, primary_or_metastasis (processed/exp2_features/cells.parquet)
        + 1,024-bit Morgan fingerprint. Parameters are those of lgbm_on_manifest.py.
Output: <out>/pred_<dataset>.csv for every target split, <out>/pred_<source>_validation.csv, <out>/run.json
Usage : python lgbm_description_control.py --data processed/exp2_table/exp2_aac.csv.gz \
            --source-split candidate_aac/source_split.csv \
            --target-split candidate_aac/target_split_CCLE.csv candidate_aac/target_split_gCSI.csv --out <dir>
"""
import argparse, json, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--source-split", type=Path, required=True)
ap.add_argument("--target-split", type=Path, nargs="+", required=True)
ap.add_argument("--features", type=Path, default=Path(__file__).resolve().parents[1] / "processed/exp2_features")
ap.add_argument("--out", type=Path, required=True); ap.add_argument("--seed", type=int, default=0)
A = ap.parse_args()
KEYS = ["record_id", "dataset", "cell_id", "drug_id", "endpoint", "unit"]
FIELDS = ["primary_disease", "Subtype", "lineage", "primary_or_metastasis"]

data = pd.read_csv(A.data, dtype={k: "string" for k in KEYS}, usecols=KEYS + ["value"])
src = pd.read_csv(A.source_split, dtype={"record_id": "string"})
s = data.merge(src[["record_id", "partition"]], on="record_id", validate="one_to_one")
assert len(s) == len(src), "source split IDs not found in the data table"
targets = {}
for f in A.target_split:
    t = data.merge(pd.read_csv(f, dtype={"record_id": "string"})[["record_id"]], on="record_id", validate="one_to_one")
    assert t.dataset.nunique() == 1, f"{f}: expected one target study per file"
    targets[str(t.dataset.iloc[0])] = t

cells = pd.read_parquet(A.features / "cells.parquet")
oh = pd.get_dummies(cells[FIELDS].fillna("missing").astype(str), prefix=FIELDS).astype(np.float32)
fp = pd.read_parquet(A.features / "drug_morgan1024.parquet")
used = sorted(set(s.drug_id).union(*(set(t.drug_id) for t in targets.values()))); fp = fp.loc[used].astype(np.float32)
ci = {c: i for i, c in enumerate(oh.index)}; di = {d: i for i, d in enumerate(fp.index)}
assert set(s.cell_id) <= set(ci) and all(set(t.cell_id) <= set(ci) for t in targets.values()), "cell line without description"
def X(d): return np.hstack([oh.values[d.cell_id.map(ci).values], fp.values[d.drug_id.map(di).values]])

tr, va = s[s.partition == "train"], s[s.partition == "validation"]
params = dict(n_estimators=3000, learning_rate=0.03, num_leaves=63, min_child_samples=20, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.3, random_state=A.seed, n_jobs=8, verbose=-1)
t0 = time.time()
m = lgb.LGBMRegressor(**params).fit(X(tr), tr.value.values, eval_set=[(X(va), va.value.values)],
                                    callbacks=[lgb.early_stopping(100, verbose=False)])
A.out.mkdir(parents=True, exist_ok=True)
va[KEYS].assign(prediction=m.predict(X(va))).to_csv(A.out / f"pred_{va.dataset.iloc[0]}_validation.csv", index=False)
for name, t in targets.items():
    t[KEYS].assign(prediction=m.predict(X(t))).to_csv(A.out / f"pred_{name}.csv", index=False)
json.dump({**params, "best_iteration": int(m.best_iteration_), "n_train": len(tr), "n_validation": len(va),
           "cell_features": FIELDS, "n_cell_feature_columns": int(oh.shape[1]), "drug_features": "morgan1024",
           "data_sha256": hashlib.sha256(A.data.read_bytes()).hexdigest(), "seconds": round(time.time() - t0)},
          open(A.out / "run.json", "w"), indent=1)
print(f"train {len(tr):,} | validation {len(va):,} | description columns {oh.shape[1]} | best iteration {m.best_iteration_} | "
      f"predicted {', '.join(f'{k} {len(v):,}' for k, v in targets.items())} -> {A.out}")
