"""A's internal preliminary evaluation for experiment 2 (on A's own check split, not the team's frozen split).
The metric functions per_drug() and share_above() follow the review and can be reused on any prediction table.

Input : a parquet with STUDY, MODEL_ID, DRUG_KEY, SPLIT_VERSION, MODEL_NAME, Y_TRUE, Y_PRED, PARSE_OK
        (written by exp2_lgbm.py) plus A's check split. Rows are scored per evaluation group:
          training study : val, val_cell, test_cell, test_drug, test_both
          test studies   : seen_both, new_cell, new_drug, new_both (CALIB cell lines excluded)
Metrics per group: n, global R2, Pearson, Spearman, and per-drug Spearman / Pearson as in the review
        (ai4clinic.metrics.corr4drug: mean over drugs with >= 2 pairs, NaN correlations counted as 0),
        plus the share of drugs with per-drug Spearman > 0.5 (drugs with >= 10 pairs).
Rows with PARSE_OK == False are dropped and counted (n_parse_fail).
Usage : python evaluate.py <pred.parquet> [<pred2.parquet> ...]   -> results/exp2_metrics.csv (appended per model)
        python evaluate.py --baselines                           -> drug-mean and global-mean baselines
"""
import sys, io, contextlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[1]; RES = ROOT / "results"
SPLIT = ROOT / "splits/exp2_split_gdsc2_v2.parquet"
TRAIN_GROUPS = ["val", "val_cell", "test_cell", "test_drug", "test_both"]
CROSS_GROUPS = ["seen_both", "new_cell", "new_drug", "new_both"]

def groups(sp):
    g = np.where(sp.SPLIT != "cross_study", sp.SPLIT,
                 np.select([sp.CALIB, sp.SEEN_CELL & sp.SEEN_DRUG, sp.SEEN_DRUG, sp.SEEN_CELL],
                           ["calib", "seen_both", "new_cell", "new_drug"], "new_both"))
    return sp.assign(GROUP=g)

def per_drug(y, p, d, kind):
    from ai4clinic.metrics import corr4drug
    with contextlib.redirect_stdout(io.StringIO()):     # corr4drug prints one line per drug
        return float(corr4drug(p, y, list(d), corr_type=kind))

def share_above(y, p, d, thr=0.5, min_n=10):
    df = pd.DataFrame({"y": y, "p": p, "d": d}); v = []
    for _, g in df.groupby("d"):
        if len(g) < min_n or g.y.nunique() < 2: continue
        v.append(spearmanr(g.y, g.p)[0] if g.p.nunique() > 1 else 0.0)   # constant prediction = no skill, as ai4clinic
    return (np.mean(np.array(v) > thr), len(v)) if v else (np.nan, 0)

def score(df, model):
    rows = []
    for (study, grp), g in df.groupby(["STUDY", "GROUP"]):
        if grp == "calib" or grp == "train": continue
        ok = g[g.PARSE_OK]; y, p = ok.Y_TRUE.values, ok.Y_PRED.values
        const = len(ok) < 3 or np.std(p) == 0
        sh, nd = share_above(y, p, ok.DRUG_KEY.values)
        rows.append(dict(model=model, study=study, group=grp, n=len(g), n_parse_fail=int((~g.PARSE_OK).sum()),
                         r2=r2_score(y, p) if len(ok) > 1 else np.nan,
                         pearson=np.nan if const else pearsonr(y, p)[0], spearman=np.nan if const else spearmanr(y, p)[0],
                         drug_spearman=per_drug(y, p, ok.DRUG_KEY.values, "spearman"),
                         drug_pearson=per_drug(y, p, ok.DRUG_KEY.values, "pearson"),
                         share_drugs_spearman_gt_0_5=sh, n_drugs_scored=nd))
    return pd.DataFrame(rows)

def load_truth():
    sp = groups(pd.read_parquet(SPLIT))
    y = pd.concat([pd.read_parquet(ROOT / f"processed/exp2_response/{s}.parquet", columns=["STUDY", "MODEL_ID", "DRUG_KEY", "AAC"])
                   for s in sp.STUDY.unique()])
    return sp.merge(y, on=["STUDY", "MODEL_ID", "DRUG_KEY"], how="left")

def baselines():
    t = load_truth(); tr = t[t.SPLIT == "train"]
    gm = tr.AAC.mean(); dm = tr.groupby("DRUG_KEY").AAC.mean()
    out = []
    for name, pred in [("global_mean", pd.Series(gm, index=t.index)),
                       ("drug_mean", t.DRUG_KEY.map(dm).fillna(gm))]:   # unseen drug -> global mean (no information)
        df = t.assign(Y_TRUE=t.AAC, Y_PRED=pred.values, PARSE_OK=True)
        out.append(score(df, name))
    return pd.concat(out)

if __name__ == "__main__":
    if sys.argv[1:] == ["--baselines"]:
        res = baselines(); f = RES / "exp2_baselines.csv"
    else:
        t = load_truth()[["STUDY", "MODEL_ID", "DRUG_KEY", "GROUP", "SPLIT"]]; res = []
        for pf in sys.argv[1:]:
            pr = pd.read_parquet(pf); assert pr.SPLIT_VERSION.nunique() == 1, "one split version per file"
            df = t.merge(pr, on=["STUDY", "MODEL_ID", "DRUG_KEY"], how="inner")
            res.append(score(df, pr.MODEL_NAME.iloc[0]))
        res = pd.concat(res); f = RES / "exp2_metrics.csv"
    res.to_csv(f, index=False)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False)); print("->", f)
