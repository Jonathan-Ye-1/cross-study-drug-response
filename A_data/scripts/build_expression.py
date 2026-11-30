"""Experiment 2 cell features: DepMap RNA-seq counts -> LINCS 978 landmark genes, log2(CPM + 1), one row per DepMap ModelID.

Input : raw/zenodo/OmicsExpressionRNASeQCGeneCountProfile.csv (rows = ProfileID, cols = "SYMBOL (ENSG...)", raw counts)
        raw/zenodo/OmicsProfiles.csv (ProfileID -> ModelID), GSE92742_..._landmark.csv (978 LINCS genes)
Steps : CPM normalisation uses the total counts over ALL genes (library size), then keep the landmark genes and log2(x+1).
        If a ModelID has several RNA profiles, they are averaged (count logged in logs/expression_summary.json).
Output: processed/exp2_features/cell_lincs978_log2cpm.parquet (index = DepMap ModelID, e.g. ACH-000001)
"""
from pathlib import Path
import json, re
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; Z = ROOT / "raw/zenodo"; OUT = ROOT / "processed/exp2_features"
OUT.mkdir(parents=True, exist_ok=True)

lm = pd.read_csv(Z / "GSE92742_Broad_LINCS_gene_info_delta_landmark.csv", encoding="utf-8-sig")
# LINCS (2017) symbols renamed in current HGNC -> name used in the DepMap matrix
ALIAS = {"ADCK3": "COQ8A", "DFNB31": "WHRN", "FAM63A": "MINDY1", "HDGFRP3": "HDGFL3", "HN1L": "JPT2", "IKBKAP": "ELP1",
         "KIAA0196": "WASHC5", "KIAA0907": "KHDC4", "KIAA0922": "TMEM131L", "KIAA1033": "WASHC4", "LRRC16A": "CARMIL1",
         "NARFL": "CIAO3", "PAPD7": "TENT4A", "PRUNE": "PRUNE1", "SQRDL": "SQOR", "TMEM110": "STIMATE", "TMEM2": "CEMIP2",
         "TMEM5": "RXYLT1", "TOMM70A": "TOMM70"}
lm_syms = set(ALIAS.get(g, g) for g in lm.pr_gene_symbol)
header = pd.read_csv(Z / "OmicsExpressionRNASeQCGeneCountProfile.csv", nrows=0).columns
sym = [re.sub(r"\s*\(.*\)$", "", c) for c in header[1:]]
keep_cols = [header[0]] + [c for c, s in zip(header[1:], sym) if s in lm_syms]

# library size needs every gene: read in chunks of rows, sum all columns, keep only landmark columns
lib, parts = [], []
dt = {c: np.float32 for c in header[1:]}; dt[header[0]] = str
for ch in pd.read_csv(Z / "OmicsExpressionRNASeQCGeneCountProfile.csv", index_col=0, chunksize=100, dtype=dt):
    lib.append(ch.sum(axis=1)); parts.append(ch[keep_cols[1:]])
lib = pd.concat(lib); X = pd.concat(parts)
X.columns = [re.sub(r"\s*\(.*\)$", "", c) for c in X.columns]
X = X.T.groupby(level=0).sum().T          # same symbol on two Ensembl IDs -> sum counts
cpm = X.div(lib, axis=0) * 1e6
logx = np.log2(cpm + 1).astype(np.float32)

prof = pd.read_csv(Z / "OmicsProfiles.csv"); prof = prof[prof.Datatype == "rna"].set_index("ProfileID")
logx = logx[logx.index.isin(prof.index)]
logx.insert(0, "ModelID", prof.loc[logx.index, "ModelID"].values)
dup = int(logx.ModelID.duplicated().sum())
byModel = logx.groupby("ModelID").mean(numeric_only=True)
byModel.index.name = "ModelID"
byModel.to_parquet(OUT / "cell_lincs978_log2cpm.parquet")

missing = sorted(lm_syms - set(byModel.columns))
summary = dict(profiles=int(len(logx)), models=int(len(byModel)), duplicate_profiles_averaged=dup,
               landmark_genes_total=len(lm_syms), landmark_genes_found=int(byModel.shape[1]),
               landmark_genes_missing=missing, library_size_median=float(lib.median()))
json.dump(summary, open(ROOT / "logs/expression_summary.json", "w"), indent=1)
print({k: v for k, v in summary.items() if k != "landmark_genes_missing"}, "missing:", missing[:20])
