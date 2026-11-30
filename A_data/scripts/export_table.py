"""Export experiment-2 data as one prepared modeling table per endpoint (one endpoint and one unit per table).

  exp2_aac.csv.gz      endpoint aac,     unit fraction_0_1   (AAC, higher = more sensitive), every pair
  exp2_ln_ic50.csv.gz  endpoint ln_ic50, unit ln(uM)          finite IC50 only; ic50_in_range marks extrapolations
Studies: GDSC2 (source) + CTRPv2, PRISM, gCSI, CCLE (targets). NCI60 (2.4 M pairs) can be added as a separate file.
Columns: record_id, dataset, cell_id, drug_id, endpoint, unit, value  (required)
         smiles, cell_description, cancer_type, drug_name, n_rep, ic50_in_range  (optional)
record_id = <dataset>:<cell_id>:<drug_id>. Unique (one row per study x cell x drug after replicate medians) and stable:
rebuilding the data gives the same IDs. All IDs are strings.
No per-pair feature columns: 2,002 features per row would make GDSC2 + PRISM about 8 GB. Tree features stay in two
small tables keyed by cell_id / drug_id (processed/exp2_features/).
Also writes logs/exp2_exposure_groups.csv: size of the four seen/unseen groups per target, GDSC2 as source.
"""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; P = ROOT / "processed"; OUT = P / "exp2_table"; OUT.mkdir(exist_ok=True)
STUDIES = ["GDSC2", "CTRPv2", "PRISM", "gCSI", "CCLE"]
cells = pd.read_parquet(P / "exp2_features/cells.parquet"); drugs = pd.read_parquet(P / "exp2_features/drugs.parquet")
r = pd.concat([pd.read_parquet(P / f"exp2_response/{s}.parquet") for s in STUDIES], ignore_index=True)
base = pd.DataFrame({"record_id": r.STUDY + ":" + r.MODEL_ID + ":" + r.DRUG_KEY, "dataset": r.STUDY,
                     "cell_id": r.MODEL_ID, "drug_id": r.DRUG_KEY})
opt = pd.DataFrame({"smiles": r.DRUG_KEY.map(drugs.SMILES), "cell_description": r.MODEL_ID.map(cells.DESCRIPTION),
                    "cancer_type": r.MODEL_ID.map(cells.lineage), "drug_name": r.DRUG_KEY.map(drugs.NAME),
                    "n_rep": r.N_REP, "ic50_in_range": r.IC50_IN_RANGE})
assert base.record_id.is_unique and opt.smiles.notna().all() and opt.cell_description.notna().all()

def write(endpoint, unit, value, keep, name):
    t = pd.concat([base, pd.DataFrame({"endpoint": endpoint, "unit": unit, "value": value}), opt], axis=1)[keep]
    t = t[["record_id", "dataset", "cell_id", "drug_id", "endpoint", "unit", "value",
           "smiles", "cell_description", "cancer_type", "drug_name", "n_rep", "ic50_in_range"]]
    t.sort_values("record_id").to_csv(OUT / name, index=False, float_format="%.6g")
    print(name, len(t), t.dataset.value_counts().to_dict())

write("aac", "fraction_0_1", r.AAC.astype(float), np.ones(len(r), bool), "exp2_aac.csv.gz")
ic = r.LN_IC50_UM.astype(float)
write("ln_ic50", "ln(uM)", ic, np.isfinite(ic).values, "exp2_ln_ic50.csv.gz")

g = r[r.STUDY == "GDSC2"]; gc, gd = set(g.MODEL_ID), set(g.DRUG_KEY); rows = []
for s in STUDIES[1:]:
    d = r[r.STUDY == s]; c, k = d.MODEL_ID.isin(gc), d.DRUG_KEY.isin(gd)
    for name, m in [("seen drug, seen cell", k & c), ("seen drug, new cell", k & ~c),
                    ("new drug, seen cell", ~k & c), ("new drug, new cell", ~k & ~c)]:
        rows.append(dict(target=s, group=name, records=int(m.sum()), share=round(m.mean(), 4),
                         cells=d.MODEL_ID[m].nunique(), drugs=d.DRUG_KEY[m].nunique()))
pd.DataFrame(rows).to_csv(ROOT / "logs/exp2_exposure_groups.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
