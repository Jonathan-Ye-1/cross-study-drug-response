"""Experiment 2 LightGBM on A's internal check split (preliminary run). The team's run uses lgbm_on_manifest.py.

Target : AAC (0-1, higher = more sensitive).
Features: 978 LINCS genes, log2(CPM+1) (DepMap) + 1,024-bit Morgan fingerprint (radius 2).
Train  : SPLIT == train of the training study; early stopping on val_cell (cell-blind validation).
Predict: every non-train row of the split file, incl. CALIB rows (scored separately / excluded by evaluate.py).
Output : results/exp2_preds/lgbm_<split_version>.parquet, read by evaluate.py.
Usage  : python exp2_lgbm.py [split_file]
"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]; P = ROOT / "processed"; OUT = ROOT / "results/exp2_preds"; OUT.mkdir(parents=True, exist_ok=True)
SPLIT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "splits/exp2_split_gdsc2_v2.parquet"
sp = pd.read_parquet(SPLIT); ver = sp.SPLIT_VERSION.iloc[0]
y = pd.concat([pd.read_parquet(P / f"exp2_response/{s}.parquet", columns=["STUDY", "MODEL_ID", "DRUG_KEY", "AAC"]) for s in sp.STUDY.unique()])
sp = sp.merge(y, on=["STUDY", "MODEL_ID", "DRUG_KEY"], how="left"); assert sp.AAC.notna().all()

expr = pd.read_parquet(P / "exp2_features/cell_lincs978_log2cpm.parquet").astype(np.float32)
fp = pd.read_parquet(P / "exp2_features/drug_morgan1024.parquet")
fp = fp.loc[sorted(set(sp.DRUG_KEY))].astype(np.float32)
ci = {c: i for i, c in enumerate(expr.index)}; di = {d: i for i, d in enumerate(fp.index)}
E, F = expr.values, fp.values
def X(d): return np.hstack([E[d.MODEL_ID.map(ci).values], F[d.DRUG_KEY.map(di).values]])

tr, va = sp[sp.SPLIT == "train"], sp[sp.SPLIT == "val_cell"]
params = dict(n_estimators=3000, learning_rate=0.03, num_leaves=63, min_child_samples=20, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.3, random_state=0, n_jobs=8, verbose=-1)
t0 = time.time()
m = lgb.LGBMRegressor(**params).fit(X(tr), tr.AAC.values, eval_set=[(X(va), va.AAC.values)],
                                    callbacks=[lgb.early_stopping(100, verbose=False)])
print(f"trained on {len(tr):,} pairs, best iteration {m.best_iteration_}, {time.time() - t0:.0f} s", flush=True)

rest = sp[sp.SPLIT != "train"].reset_index(drop=True); pred = np.empty(len(rest), np.float32)
for i in range(0, len(rest), 200_000):                       # chunks keep memory under ~2 GB
    pred[i:i + 200_000] = m.predict(X(rest.iloc[i:i + 200_000]))
out = pd.DataFrame({"STUDY": rest.STUDY, "MODEL_ID": rest.MODEL_ID, "DRUG_KEY": rest.DRUG_KEY, "SPLIT_VERSION": ver,
                    "MODEL_NAME": "lightgbm", "Y_TRUE": rest.AAC.astype(np.float32), "Y_PRED": np.clip(pred, 0, 1), "PARSE_OK": True})
f = OUT / f"lgbm_{ver}.parquet"; out.to_parquet(f, index=False)
json.dump({**params, "best_iteration": int(m.best_iteration_), "n_train": len(tr), "split": SPLIT.name,
           "seconds": round(time.time() - t0)}, open(OUT / f"lgbm_{ver}.json", "w"), indent=1)
print("->", f, len(out), "rows")
