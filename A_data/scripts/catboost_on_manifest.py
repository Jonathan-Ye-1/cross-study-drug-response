"""CatBoost on the team's frozen split (the split is frozen by C; this script only reads it).

Same information as lgbm_on_manifest.py (978 LINCS genes + 1,024-bit Morgan fingerprint, AAC as the target), with a
different tree model. It answers: with the inputs unchanged, does another boosted-tree model rank cell lines better?

Input : --data          modeling table from export_table.py (record_id, dataset, cell_id, drug_id, endpoint, unit, value)
        --source-split  CSV with record_id and partition for the source study; rows with --train-label are used for
                        training, rows with --val-label for early stopping and for choosing the depth
        --target-split  one or more CSVs with record_id for every target-study record to predict
Model : CatBoostRegressor, RMSE loss. One model is trained per --depth value with early stopping on the validation
        rows; the depth with the lowest validation RMSE is kept. Target-study labels are never read for this choice.
Output: <out>/<dataset>/predictions.csv  record_id, dataset, cell_id, drug_id, endpoint, unit, prediction; <out>/run.json
Usage : python catboost_on_manifest.py --data processed/exp2_table/exp2_aac.csv.gz --source-split <source split csv> \
            --target-split <target split csv> [<target split csv> ...] --out <dir>
"""
import argparse, json, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd, catboost as cb

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--source-split", type=Path, required=True); ap.add_argument("--target-split", type=Path, nargs="+", required=True)
ap.add_argument("--train-label", default="train"); ap.add_argument("--val-label", default="validation")
ap.add_argument("--out", type=Path, required=True); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--depth", type=int, nargs="+", default=[6, 8]); ap.add_argument("--learning-rate", type=float, default=0.05)
ap.add_argument("--iterations", type=int, default=3000); ap.add_argument("--threads", type=int, default=8)
A = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]; F = ROOT / "processed/exp2_features"
KEYS = ["record_id", "dataset", "cell_id", "drug_id", "endpoint", "unit"]

data = pd.read_csv(A.data, dtype={k: "string" for k in KEYS})
src = pd.read_csv(A.source_split, dtype={"record_id": "string"})
s = data.merge(src[["record_id", "partition"]], on="record_id", validate="one_to_one")
assert len(s) == len(src), "split IDs not found in the data table"

expr = pd.read_parquet(F / "cell_lincs978_log2cpm.parquet").astype(np.float32)
fp = pd.read_parquet(F / "drug_morgan1024.parquet").astype(np.float32)
ci = {c: i for i, c in enumerate(expr.index)}; di = {d: i for i, d in enumerate(fp.index)}
def X(d): return np.hstack([expr.values[d.cell_id.map(ci).values], fp.values[d.drug_id.map(di).values]])

def drug_spearman(d, pred):
    """Mean per-drug Spearman, same rule as C's scoring: at least 3 records, labels and predictions not constant."""
    d = d.assign(p=pred)
    r = [g.value.rank().corr(g.p.rank()) for _, g in d.groupby("drug_id") if len(g) >= 3 and g.value.nunique() > 1 and g.p.nunique() > 1]
    return float(np.mean(r)) if r else float("nan")

tr, va = s[s.partition == A.train_label], s[s.partition == A.val_label]
assert len(tr) and len(va), "no training or validation rows: check --train-label / --val-label"
ptr, pva = cb.Pool(X(tr), tr.value.values), cb.Pool(X(va), va.value.values)
base = dict(loss_function="RMSE", iterations=A.iterations, learning_rate=A.learning_rate, rsm=0.3, bootstrap_type="Bernoulli",
            subsample=0.8, random_seed=A.seed, thread_count=A.threads, od_type="Iter", od_wait=100, use_best_model=True,
            allow_writing_files=False, verbose=False)
t0 = time.time(); tried = []; best = None
for depth in A.depth:
    m = cb.CatBoostRegressor(depth=depth, **base).fit(ptr, eval_set=pva)
    pv = m.predict(pva); rmse = float(np.sqrt(np.mean((pv - va.value.values) ** 2)))
    tried.append(dict(depth=depth, best_iteration=int(m.get_best_iteration()), validation_rmse=rmse,
                      validation_mean_per_drug_spearman=drug_spearman(va, pv), seconds=round(time.time() - t0)))
    print(tried[-1], flush=True)
    if best is None or rmse < best[0]: best = (rmse, depth, m)
_, depth, m = best
n_pred = {}
for path in A.target_split:
    tgt = pd.read_csv(path, dtype={"record_id": "string"})
    t = data.merge(tgt[["record_id"]], on="record_id", validate="one_to_one")
    assert len(t) == len(tgt), f"split IDs not found in the data table: {path}"
    name = str(t.dataset.iloc[0]); assert t.dataset.eq(name).all(), f"more than one study in {path}"
    pred = np.concatenate([m.predict(X(t.iloc[i:i + 100_000])) for i in range(0, len(t), 100_000)])
    out = t[KEYS].assign(prediction=pred)
    assert out.record_id.is_unique and np.isfinite(out.prediction).all()
    (A.out / name).mkdir(parents=True, exist_ok=True)
    out.to_csv(A.out / name / "predictions.csv", index=False); n_pred[name] = len(out)
    print(f"{name}: predicted {len(out):,} -> {A.out / name}", flush=True)
json.dump({**{k: v for k, v in base.items() if k not in ("allow_writing_files", "verbose")}, "catboost_version": cb.__version__,
           "depth_tried": tried, "selected_depth": depth, "selection_rule": "lowest validation RMSE",
           "n_train": len(tr), "n_validation": len(va), "n_predicted": n_pred, "endpoint": str(data.endpoint.iloc[0]),
           "features": "lincs978_log2cpm + morgan1024", "data_sha256": hashlib.sha256(A.data.read_bytes()).hexdigest(),
           "seconds": round(time.time() - t0)}, open(A.out / "run.json", "w"), indent=1)
print(f"train {len(tr):,} | validation {len(va):,} | selected depth {depth}")
