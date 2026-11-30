"""Stage 2 of experiment-2 data: aggregate replicates, write response tables, drug table + Morgan fingerprints, cell table,
cross-study overlap counts. Reads processed/_exp2_stage1.pkl written by build_exp2.py.
"""
from pathlib import Path
import pickle, json
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
OUT_R = ROOT / "processed/exp2_response"; OUT_F = ROOT / "processed/exp2_features"; LOG = ROOT / "logs"
D, resp_all, counts, cell_rows = pickle.load(open(ROOT / "processed/_exp2_stage1.pkl", "rb"))
Z = ROOT / "raw/zenodo"
si = pd.read_csv(Z / "sample_info.csv").set_index("DepMap_ID")
expr_ids = set(pd.read_parquet(OUT_F / "cell_lincs978_log2cpm.parquet").index)

local2key = {(a, b): k for a, b, k in zip(D.STUDY, D.LOCAL, D.DRUG_KEY)}
smiles_ok = D.dropna(subset=["SMILES_CANON"]).groupby("DRUG_KEY").SMILES_CANON.first()

cnt = {c["study"]: c for c in counts}
for s, r in resp_all.items():
    r = r.copy(); r["DRUG_KEY"] = [local2key[(s, x)] for x in r.DRUG_KEY_LOCAL]
    n_mapped = len(r)
    r = r[r.DRUG_KEY.isin(smiles_ok.index)]; n_smiles = len(r)
    r = r[r.MODEL_ID.isin(expr_ids)]; n_expr = len(r)
    agg = {"AAC": "median", "LN_IC50_UM": "median", "IC50_IN_RANGE": "mean"}
    if "LN_GI50_UM" in r.columns: agg["LN_GI50_UM"] = "median"
    g = r.groupby(["MODEL_ID", "DRUG_KEY"]).agg(agg)
    g["N_REP"] = r.groupby(["MODEL_ID", "DRUG_KEY"]).size()
    g["IC50_IN_RANGE"] = g.IC50_IN_RANGE >= 0.5        # majority of replicates inside the tested range
    g = g.reset_index(); g.insert(0, "STUDY", s)
    g = g[g.AAC.notna()]
    g["LN_IC50_UM"] = g.LN_IC50_UM.replace([np.inf, -np.inf], np.nan)   # PRISM / CCLE / GDSC2 curve fits give +-inf
    for c in ["AAC", "LN_IC50_UM"] + (["LN_GI50_UM"] if "LN_GI50_UM" in g else []): g[c] = g[c].astype("float32")
    g.to_parquet(OUT_R / f"{s}.parquet", index=False)
    cnt[s].update(rows_drug_has_smiles=n_smiles, rows_cell_has_expression=n_expr, pairs_after_replicate_median=len(g),
                  cells_final=g.MODEL_ID.nunique(), drugs_final=g.DRUG_KEY.nunique(),
                  pairs_with_ic50_in_range=int(g.IC50_IN_RANGE.sum()), pairs_with_replicates=int((g.N_REP > 1).sum()))
    print(s, {k: v for k, v in cnt[s].items() if k != "study"}, flush=True)
pd.DataFrame(cnt.values()).to_csv(LOG / "exp2_counts.csv", index=False)

# drug table (one row per DRUG_KEY that survived) + Morgan fingerprints
finals = {s: pd.read_parquet(OUT_R / f"{s}.parquet") for s in resp_all}
drug_sets = {s: set(f.DRUG_KEY) for s, f in finals.items()}      # computed once (was rebuilt per key: very slow)
cell_sets = {s: set(f.MODEL_ID) for s, f in finals.items()}
used_keys = sorted(set().union(*drug_sets.values()))
dt = D[D.DRUG_KEY.isin(used_keys)].groupby("DRUG_KEY").agg(
    NAME=("NAME", "first"), SMILES=("SMILES_CANON", "first"), INCHIKEY=("INCHIKEY", lambda x: next((v for v in x if isinstance(v, str) and len(v) == 27), None)),
    LOCAL_IDS=("LOCAL", lambda x: "; ".join(sorted(set(map(str, x)))[:10])),
    N_DISTINCT_SMILES=("SMILES_CANON", "nunique"))   # > 1: stereoisomers / salts merged by InChIKey[:14] (e.g. doxorubicin + epirubicin)
dt["STUDIES"] = [",".join(s for s in finals if k in drug_sets[s]) for k in dt.index]
dt.to_parquet(OUT_F / "drugs.parquet")
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
fp = np.zeros((len(dt), 1024), dtype=np.uint8)
for i, smi in enumerate(dt.SMILES): fp[i] = gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(smi))
pd.DataFrame(fp, index=dt.index, columns=[f"MG_{i}" for i in range(1024)]).to_parquet(OUT_F / "drug_morgan1024.parquet")

# cell table with a short text description (used by the TxGemma prompt)
cells = sorted(set().union(*cell_sets.values()))
ct = si.reindex(cells)[["cell_line_name", "lineage", "lineage_subtype", "primary_disease", "Subtype", "sex", "primary_or_metastasis", "Cellosaurus_NCIt_disease"]
                       if "Cellosaurus_NCIt_disease" in si.columns else ["cell_line_name", "lineage", "lineage_subtype", "primary_disease", "Subtype", "sex", "primary_or_metastasis"]]
ct.index.name = "MODEL_ID"
ct["STUDIES"] = [",".join(s for s in finals if m in cell_sets[s]) for m in ct.index]
def desc(r):
    name = r.cell_line_name if isinstance(r.cell_line_name, str) and r.cell_line_name.strip() else r.Index   # 3 lines have no name
    kind = "a non-cancerous cell line" if isinstance(r.primary_disease, str) and r.primary_disease.lower().startswith("non-cancer") else "a cancer cell line"
    parts = [f"{name} is {kind}"]
    if isinstance(r.primary_disease, str) and kind == "a cancer cell line": parts.append(f"from {r.primary_disease.lower()}")
    if isinstance(r.Subtype, str): parts.append(f"(subtype: {r.Subtype})")
    if isinstance(r.lineage, str): parts.append(f"of {r.lineage.replace('_', ' ')} lineage")
    if isinstance(r.primary_or_metastasis, str): parts.append(f"derived from a {r.primary_or_metastasis.lower()} site")
    return " ".join(parts) + "."
ct["DESCRIPTION"] = [desc(r) for r in ct.itertuples()]
ct.to_parquet(OUT_F / "cells.parquet")

# cross-study overlap of cells and drugs
S = list(finals); ov = []
pair_sets = {s: set(zip(f.MODEL_ID, f.DRUG_KEY)) for s, f in finals.items()}
for a in S:
    for b in S:
        ov.append(dict(a=a, b=b, shared_cells=len(cell_sets[a] & cell_sets[b]),
                       shared_drugs=len(drug_sets[a] & drug_sets[b]),
                       shared_pairs=len(pair_sets[a] & pair_sets[b])))
pd.DataFrame(ov).to_csv(LOG / "exp2_overlap.csv", index=False)
print(pd.DataFrame(ov).pivot(index="a", columns="b", values="shared_drugs"))
print(pd.DataFrame(ov).pivot(index="a", columns="b", values="shared_cells"))
print("drugs:", len(dt), "cells:", len(ct))
