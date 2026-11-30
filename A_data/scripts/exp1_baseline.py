"""Experiment 1: replicate the Xia et al. 2022 cross-study matrix (Table 5 LightGBM, Table 4 Random Forest).

Input  : processed/exp1_dose/<STUDY>.parquet + processed/exp1_features/{cell_lincs1000,drug_pfp1024}.parquet
Features: 942 LINCS genes (ComBat) + 1,024-bit PFP fingerprint + log10 concentration. Target: GROWTH (-100..300).
Design : diagonal = 5-fold GroupKFold by cell line on the source study; off-diagonal = train on all source rows, test on target.
Rows   : each study is subsampled to at most N_ROWS rows (seed 0) to fit in 16 GB RAM; the fraction is written to the log.
Output : results/exp1_<model>_matrix.csv (R2, MAE per cell) and results/exp1_preds/<model>_<src>_to_<tgt>.parquet
         (per-row predictions with CELL_ID / DRUG_ID, for C's seen/unseen and 5% calibration analysis).
Usage  : python exp1_baseline.py lgbm|rf [N_ROWS] [SEED]
         main run = default N_ROWS and seed 0 (writes results/ + predictions); any other N/seed is a robustness run
         and writes only results/robust/exp1_<model>_n<N>_s<seed>_matrix.csv
"""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "processed"; RES = ROOT / "results"; (RES / "exp1_preds").mkdir(parents=True, exist_ok=True)
STUDIES = ["CTRP", "GDSC", "CCLE", "gCSI"]
MODEL = sys.argv[1]; DEFAULT_N = 200_000 if MODEL == "lgbm" else 100_000   # lgbm | rf | rfdefault (sklearn defaults, as in Xia)
N_ROWS = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_N
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0          # robustness runs: seed changes the row sample and the model
TRAIN_ON = sys.argv[4].split(",") if len(sys.argv) > 4 else STUDIES   # optional: only these training rows of the matrix
MAIN_RUN = (N_ROWS == DEFAULT_N and SEED == 0 and MODEL != "rfdefault" and TRAIN_ON == STUDIES)  # only main runs write predictions
TAG = "" if MAIN_RUN else f"_n{N_ROWS}_s{SEED}" + ("" if TRAIN_ON == STUDIES else "_train" + "-".join(TRAIN_ON))              # robustness runs: results/robust/exp1_<model>_n<N>_s<seed>_matrix.csv
OUT = RES if MAIN_RUN else RES / "robust"; OUT.mkdir(exist_ok=True)
XIA = {  # Xia et al. 2022 Table 5 (LightGBM) and Table 4 (RF) R2, rows = train, cols = test
    "lgbm": {"CTRP": [0.67, 0.25, 0.56, 0.54], "GDSC": [0.19, 0.55, 0.41, 0.58],
             "CCLE": [-0.01, -0.03, 0.60, 0.26], "gCSI": [-0.02, -0.03, 0.22, 0.50]},
    "rf":   {"CTRP": [0.30, 0.15, 0.45, 0.17], "GDSC": [0.14, 0.13, 0.17, 0.08],
             "CCLE": [-0.03, -0.11, 0.17, 0.32], "gCSI": [-0.51, -0.59, -0.09, 0.25]},
}
# Values read from the table images in Europe PMC (PMC8769697, bbab356fx1/fx2.jpg); NCI60 row/column not used here.

rna = pd.read_parquet(PROC / "exp1_features/cell_lincs1000.parquet")
pfp = pd.read_parquet(PROC / "exp1_features/drug_pfp1024.parquet")
cell_idx = {c: i for i, c in enumerate(rna.index)}; drug_idx = {d: i for i, d in enumerate(pfp.index)}
RNA = rna.values.astype(np.float32); PFP = pfp.values.astype(np.float32)

def load(study):
    d = pd.read_parquet(PROC / f"exp1_dose/{study}.parquet")
    n_all = len(d)
    if len(d) > N_ROWS: d = d.sample(N_ROWS, random_state=SEED)
    return d.reset_index(drop=True), n_all

def X_of(d):
    ci = d.CELL_ID.map(cell_idx).values; di = d.DRUG_ID.map(drug_idx).values
    return np.hstack([RNA[ci], PFP[di], d.LOG_CONC.values[:, None].astype(np.float32)])

def make_model(src_n_drugs):
    if MODEL == "lgbm":
        import lightgbm as lgb
        n_trees = int(min(400, 4 * src_n_drugs))   # Xia: number of trees scales with the number of drugs
        return lgb.LGBMRegressor(n_estimators=n_trees, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
                                 colsample_bytree=0.5, random_state=SEED, n_jobs=8, verbose=-1), {"n_estimators": n_trees}
    from sklearn.ensemble import RandomForestRegressor
    if MODEL == "rfdefault":   # Xia: sklearn 0.22 defaults = 100 trees, all features at every split, leaves down to 1 sample
        return RandomForestRegressor(n_estimators=100, max_features=1.0, min_samples_leaf=1, n_jobs=8, random_state=SEED), {}
    # main RF: max_features=0.33 for runtime, min_samples_leaf=5; compared with the defaults in results/robust/exp1_rfdefault_*
    return RandomForestRegressor(n_estimators=100, max_features=0.33, min_samples_leaf=5, n_jobs=8, random_state=SEED), {}

def save_pred(src, tgt, d, pred, fold=None):
    if not MAIN_RUN: return
    out = d[["CELL_ID", "DRUG_ID", "LOG_CONC", "GROWTH"]].copy(); out["PRED"] = pred.astype(np.float32)
    if fold is not None: out["FOLD"] = fold
    out.to_parquet(RES / f"exp1_preds/{MODEL}_{src}_to_{tgt}.parquet")

data = {}; log = {"model": MODEL, "n_rows_cap": N_ROWS, "seed": SEED, "studies": {}}
for s in STUDIES:
    d, n_all = load(s); data[s] = d
    log["studies"][s] = {"rows_total": n_all, "rows_used": len(d), "frac": round(len(d) / n_all, 4),
                         "cells": d.CELL_ID.nunique(), "drugs": d.DRUG_ID.nunique()}
print(json.dumps(log, indent=1), flush=True)

rows = []
for src in TRAIN_ON:
    ds = data[src]; Xs = X_of(ds); ys = ds.GROWTH.values; nd = ds.DRUG_ID.nunique()
    # diagonal: GroupKFold by cell line
    t0 = time.time(); pred = np.zeros(len(ds)); fold = np.zeros(len(ds), dtype=np.int8)
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(Xs, ys, ds.CELL_ID.values)):
        m, hp = make_model(nd); m.fit(Xs[tr], ys[tr]); pred[te] = m.predict(Xs[te]); fold[te] = k
    save_pred(src, src, ds, pred, fold)
    rows.append(dict(train=src, test=src, r2=r2_score(ys, pred), mae=mean_absolute_error(ys, pred), n_test=len(ds),
                     seconds=round(time.time() - t0), **hp)); print(rows[-1], flush=True)
    # off-diagonal: fit once on all source rows
    t0 = time.time(); m, hp = make_model(nd); m.fit(Xs, ys); fit_s = time.time() - t0
    for tgt in STUDIES:
        if tgt == src: continue
        dt = data[tgt]; p = m.predict(X_of(dt)); save_pred(src, tgt, dt, p)
        rows.append(dict(train=src, test=tgt, r2=r2_score(dt.GROWTH.values, p), mae=mean_absolute_error(dt.GROWTH.values, p),
                         n_test=len(dt), seconds=round(fit_s), **hp)); print(rows[-1], flush=True)
    del Xs

res = pd.DataFrame(rows)
XK = "rf" if MODEL == "rfdefault" else MODEL
if XK in XIA:
    res["xia_r2"] = [XIA[XK][r.train][STUDIES.index(r.test)] for r in res.itertuples()]
    res["diff"] = (res.r2 - res.xia_r2).round(3)
res.to_csv(OUT / f"exp1_{MODEL}{TAG}_matrix.csv", index=False)
json.dump(log, open(OUT / f"exp1_{MODEL}{TAG}_run.json", "w"), indent=1)
print(res.pivot(index="train", columns="test", values="r2").loc[TRAIN_ON, STUDIES].round(2))
