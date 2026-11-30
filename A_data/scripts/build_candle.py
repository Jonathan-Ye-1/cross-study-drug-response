"""Experiment 1 data (Xia et al. 2022 replication): build one parquet per study from the CANDLE files.

Output, per study S in {CTRP, GDSC, CCLE, gCSI}:
  processed/exp1_dose/S.parquet   rows = (cell, drug, log10 concentration) -> GROWTH  (rescaled -100..300)
Shared feature tables (not duplicated inside each study table, join on ID):
  processed/exp1_features/cell_lincs1000.parquet   942 LINCS genes, ComBat-corrected (author's file)
  processed/exp1_features/drug_pfp1024.parquet     1,024-bit path fingerprint (Dragon 7 PFP)
  processed/exp1_features/drug_dragon7.parquet     Dragon 7 descriptors (optional, large)
Also writes logs/exp1_counts.csv (row counts before/after each filter, vs. Xia Table 1).
"""
from pathlib import Path
import pandas as pd, numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw/candle"; OUT = ROOT / "processed"; LOG = ROOT / "logs"
STUDIES = ["CTRP", "GDSC", "CCLE", "gCSI"]
XIA_TABLE1_DOSE_ROWS = {"CTRP": 6171005, "GDSC": 1894212, "CCLE": 93251, "gCSI": 58094}
XIA_TABLE1_PAIRS = {"CTRP": 395263, "GDSC": 225480, "CCLE": 11670, "gCSI": 6455, "NCI60": 3780148}

def main():
    (OUT / "exp1_dose").mkdir(parents=True, exist_ok=True)
    (OUT / "exp1_features").mkdir(parents=True, exist_ok=True)

    rna = pd.read_csv(RAW / "combined_rnaseq_data_lincs1000_combat", sep="\t", index_col=0)
    rna.index.name = "CELL_ID"; rna = rna.astype("float32")
    rna.to_parquet(OUT / "exp1_features/cell_lincs1000.parquet")

    pfp = pd.read_csv(RAW / "pan_drugs_dragon7_PFP.tsv", sep="\t", header=None, skiprows=1, index_col=0)
    pfp.index.name = "DRUG_ID"; pfp.columns = [f"PFP_{i}" for i in range(pfp.shape[1])]
    pfp = pfp.astype("uint8"); pfp.to_parquet(OUT / "exp1_features/drug_pfp1024.parquet")

    desc = pd.read_csv(RAW / "pan_drugs_dragon7_descriptors.tsv", sep="\t", index_col=0, low_memory=False)
    desc.index.name = "DRUG_ID"
    desc = desc.apply(pd.to_numeric, errors="coerce").astype("float32")
    desc.columns = [f"DD_{c}" for c in desc.columns]
    desc.to_parquet(OUT / "exp1_features/drug_dragon7.parquet")

    print("features: cells", rna.shape, "| PFP", pfp.shape, "| dragon7", desc.shape)

    agg = pd.read_csv(RAW / "combined_single_response_agg", sep="\t", usecols=["SOURCE"])
    pair_counts = agg.SOURCE.value_counts()

    counts = []
    cols = ["SOURCE", "DRUG_ID", "CELLNAME", "LOG_CONCENTRATION", "GROWTH"]
    reader = pd.read_csv(RAW / "rescaled_combined_single_drug_growth", sep="\t", usecols=cols,
                         chunksize=2_000_000, dtype={"SOURCE": "category"})
    parts = {s: [] for s in STUDIES}; raw_n = {s: 0 for s in STUDIES}
    for ch in reader:
        for s in STUDIES:
            sub = ch[ch.SOURCE == s]
            if len(sub): parts[s].append(sub.drop(columns="SOURCE")); raw_n[s] += len(sub)

    for s in STUDIES:
        d = pd.concat(parts[s], ignore_index=True).rename(columns={"CELLNAME": "CELL_ID", "LOG_CONCENTRATION": "LOG_CONC"})
        n0 = len(d)
        d = d.dropna(subset=["GROWTH", "LOG_CONC"]); n1 = len(d)
        d = d[d.CELL_ID.isin(rna.index)]; n2 = len(d)
        d = d[d.DRUG_ID.isin(pfp.index)]; n3 = len(d)
        d["STUDY"] = s
        d = d[["STUDY", "CELL_ID", "DRUG_ID", "LOG_CONC", "GROWTH"]].reset_index(drop=True)
        d["LOG_CONC"] = d.LOG_CONC.astype("float32"); d["GROWTH"] = d.GROWTH.astype("float32")
        d.to_parquet(OUT / f"exp1_dose/{s}.parquet")
        counts.append(dict(study=s, xia_table1_dose_rows=XIA_TABLE1_DOSE_ROWS[s], raw_dose_rows=n0,
                           match_table1=(n0 == XIA_TABLE1_DOSE_ROWS[s]),
                           after_dropna=n1, after_has_expression=n2, after_has_drug_fp=n3,
                           n_cells=d.CELL_ID.nunique(), n_drugs=d.DRUG_ID.nunique(),
                           xia_table1_pairs=XIA_TABLE1_PAIRS[s], agg_pairs=int(pair_counts.get(s, 0))))
        print(counts[-1])
    pd.DataFrame(counts).to_csv(LOG / "exp1_counts.csv", index=False)

if __name__ == "__main__":
    main()
