"""Does the RF gap vs Xia Table 4 come from our RF settings? Small, fast check on gCSI (the smallest study).

The full rfdefault run (all features at every split, leaves of 1 sample) did not finish one 5-fold CV in 6 h on
this laptop, so the check uses 20k gCSI rows and 30 trees, and compares four settings on the same rows and folds:
  ours      max_features=0.33, min_samples_leaf=5  (main run)
  default   max_features=1.0,  min_samples_leaf=1  (sklearn 0.22 default, as in Xia)
  and the two mixed settings, to see which of the two changes matters.
Metric: diagonal R2 (5-fold GroupKFold by cell line) and gCSI -> CCLE R2 (train on all 20k rows).
Output: results/rf_param_check.csv
"""
import time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[1]; P = ROOT / "processed"
rna = pd.read_parquet(P / "exp1_features/cell_lincs1000.parquet"); pfp = pd.read_parquet(P / "exp1_features/drug_pfp1024.parquet")
ci = {c: i for i, c in enumerate(rna.index)}; di = {d: i for i, d in enumerate(pfp.index)}
RNA, PFP = rna.values.astype(np.float32), pfp.values.astype(np.float32)
X_of = lambda d: np.hstack([RNA[d.CELL_ID.map(ci).values], PFP[d.DRUG_ID.map(di).values], d.LOG_CONC.values[:, None].astype(np.float32)])

src = pd.read_parquet(P / "exp1_dose/gCSI.parquet").sample(20_000, random_state=0).reset_index(drop=True)
tgt = pd.read_parquet(P / "exp1_dose/CCLE.parquet").sample(20_000, random_state=0).reset_index(drop=True)
Xs, ys, Xt, yt = X_of(src), src.GROWTH.values, X_of(tgt), tgt.GROWTH.values
folds = list(GroupKFold(n_splits=5).split(Xs, ys, src.CELL_ID.values))

rows = []
for name, mf, leaf in [("ours", 0.33, 5), ("features_only", 1.0, 5), ("leaf_only", 0.33, 1), ("default", 1.0, 1)]:
    mk = lambda: RandomForestRegressor(n_estimators=30, max_features=mf, min_samples_leaf=leaf, n_jobs=8, random_state=0)
    t0 = time.time(); pred = np.zeros(len(ys))
    for tr, te in folds: pred[te] = mk().fit(Xs[tr], ys[tr]).predict(Xs[te])
    m = mk().fit(Xs, ys)
    rows.append(dict(setting=name, max_features=mf, min_samples_leaf=leaf, r2_gCSI_cv=round(r2_score(ys, pred), 3),
                     r2_gCSI_to_CCLE=round(r2_score(yt, m.predict(Xt)), 3), seconds=round(time.time() - t0)))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(ROOT / "results/rf_param_check.csv", index=False)
