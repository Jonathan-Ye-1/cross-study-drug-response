"""Summary table for the description-only control and the matched-pair reference.

Rows (mean within-drug Spearman against the measured AAC of the evaluation set):
  1. <target> test, all pairs: TxGemma GDSC2 LoRA, LightGBM with description fields, LightGBM with expression.
  2. <target> test, matched subset: test pairs that GDSC2 also measured and whose cell line was not in GDSC2
     training. Adds the reference "GDSC2 measurement vs target measurement" (agreement between the two labs).
     Only drugs with at least --min-pairs matched pairs are used, and the same drugs for every column.
  3. GDSC2 validation (held-out cell lines of the source study): the two LightGBM variants.

Input : --data       modeling table (record_id, dataset, cell_id, drug_id, value)
        --splits     folder with source_split.csv and target_split_<target>.csv (C's frozen manifests)
        --lightgbm   <target>=<predictions.csv> from lgbm_on_manifest.py, one per target
        --control    folder written by lgbm_description_control.py (pred_<target>.csv, pred_GDSC2_validation.csv)
        --txgemma    <target>=<csv with record_id, prediction> from B's GDSC2 LoRA test run, one per target
        --lightgbm-source  optional: lgbm_on_manifest.py predictions for the source records (use source_split.csv
                     as its --target-split); only validation rows are read
Output: --out csv
Usage : python control_summary.py --data processed/exp2_table/exp2_aac.csv.gz --splits candidate_aac \
            --lightgbm gCSI=out/lgbm_gcsi/predictions.csv CCLE=out/lgbm_ccle/predictions.csv --control out/control \
            --txgemma gCSI=tuned_gcsi_test.csv CCLE=tuned_ccle_test.csv --lightgbm-source out/lgbm_gdsc2/predictions.csv \
            --out results/control_description_only_within_drug_spearman.csv
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True); ap.add_argument("--splits", type=Path, required=True)
ap.add_argument("--lightgbm", nargs="+", required=True); ap.add_argument("--txgemma", nargs="+", required=True)
ap.add_argument("--control", type=Path, required=True); ap.add_argument("--lightgbm-source", type=Path)
ap.add_argument("--source", default="GDSC2"); ap.add_argument("--min-pairs", type=int, default=10)
ap.add_argument("--out", type=Path, required=True)
A = ap.parse_args()
lgbm = dict(x.split("=", 1) for x in A.lightgbm); txg = dict(x.split("=", 1) for x in A.txgemma)
assert set(lgbm) == set(txg), "give the same targets to --lightgbm and --txgemma"

t = pd.read_csv(A.data, usecols=["record_id", "dataset", "cell_id", "drug_id", "value"])
src = pd.read_csv(A.splits / "source_split.csv")
train_cells = set(src[src.partition == "train"].cell_id)
source = t[t.dataset == A.source][["cell_id", "drug_id", "value"]].rename(columns={"value": "source_value"})

def pred(path, name):
    return pd.read_csv(path)[["record_id", "prediction"]].rename(columns={"prediction": name})

def per_drug(d, a, b, min_pairs=1):
    return pd.Series({k: spearmanr(g[a], g[b])[0] for k, g in d.groupby("drug_id")
                      if len(g) >= min_pairs and g[a].nunique() > 1 and g[b].nunique() > 1})

rows = []
for tg in lgbm:
    m = pd.read_csv(A.splits / f"target_split_{tg}.csv")
    te = m[m.partition == "test"][["record_id", "drug_id", "cell_id"]].merge(t[["record_id", "value"]], on="record_id")
    n = len(te)
    te = (te.merge(pred(lgbm[tg], "full"), on="record_id").merge(pred(A.control / f"pred_{tg}.csv", "desc"), on="record_id")
            .merge(pred(txg[tg], "txg"), on="record_id"))
    assert len(te) == n, f"{tg}: a prediction file does not cover every test record"
    rows.append(dict(evaluation_set=f"{tg} test, all pairs", pairs=n, drugs=te.drug_id.nunique(),
                     txgemma_gdsc2_lora=per_drug(te, "txg", "value").mean(),
                     lightgbm_description_fields=per_drug(te, "desc", "value").mean(),
                     lightgbm_expression=per_drug(te, "full", "value").mean(), gdsc2_vs_target_measurement=np.nan))
    sh = te.merge(source, on=["cell_id", "drug_id"]); sh = sh[~sh.cell_id.isin(train_cells)]
    lab = per_drug(sh, "source_value", "value", A.min_pairs); drugs = lab.index
    rows.append(dict(evaluation_set=f"{tg} test, pairs also measured in {A.source} whose cell line was not in {A.source} training",
                     pairs=len(sh), drugs=len(drugs),
                     txgemma_gdsc2_lora=per_drug(sh, "txg", "value", A.min_pairs).reindex(drugs).mean(),
                     lightgbm_description_fields=per_drug(sh, "desc", "value", A.min_pairs).reindex(drugs).mean(),
                     lightgbm_expression=per_drug(sh, "full", "value", A.min_pairs).reindex(drugs).mean(),
                     gdsc2_vs_target_measurement=lab.mean()))

va = src[src.partition == "validation"][["record_id", "drug_id"]].merge(t[["record_id", "value"]], on="record_id")
va = va.merge(pred(A.control / f"pred_{A.source}_validation.csv", "desc"), on="record_id")
full = np.nan
if A.lightgbm_source:
    va = va.merge(pred(A.lightgbm_source, "full"), on="record_id"); full = per_drug(va, "full", "value").mean()
rows.append(dict(evaluation_set=f"{A.source} validation, held-out cell lines in the source study", pairs=len(va),
                 drugs=va.drug_id.nunique(), txgemma_gdsc2_lora=np.nan,
                 lightgbm_description_fields=per_drug(va, "desc", "value").mean(), lightgbm_expression=full,
                 gdsc2_vs_target_measurement=np.nan))
out = pd.DataFrame(rows).round(3); out.insert(1, "metric", "mean within-drug Spearman")
A.out.parent.mkdir(parents=True, exist_ok=True); out.to_csv(A.out, index=False)
print(out.to_string(index=False))
