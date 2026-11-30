"""Inventory of drug / cell-line pairs in TDC's GDSC drug-response tasks, mapped to the project's IDs.

TxGemma was trained on Therapeutics Data Commons (TDC) tasks, which include drug response on GDSC1 and GDSC2
(TDC single_pred / multi_pred "DrugRes", files gdsc1.pkl / gdsc2.pkl on Harvard Dataverse, file IDs 4165726 / 4165727).
The exact TxGemma training subset is not published per record, so this inventory is the documented upper bound:
every pair in those two TDC files. A test record that matches it MAY have been seen in pretraining; a record that does
not match has unknown exposure (it is not proven unseen).

Mapping (same rules as build_exp2.py):
  drug  : InChIKey[:14] from the TDC SMILES (RDKit) -> DRUG_KEY "IK_<14>"; else cleaned name -> drugs.NAME / LOCAL_IDS
  cell  : cleaned name -> the project's own mapping (cell keys of the six studies, which used Cellosaurus / DepMap IDs),
          else sample_info.stripped_cell_line_name -> DepMap ModelID
Output: processed/pretraining/tdc_gdsc_inventory.csv  drug_id, cell_id (for the pretraining-overlap check)
        logs/pretraining_inventory_summary.json, logs/pretraining_unmatched.csv
"""
import json, re
from pathlib import Path
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]; T = ROOT / "raw/tdc"; OUT = ROOT / "processed/pretraining"; OUT.mkdir(parents=True, exist_ok=True)
clean = lambda s: re.sub(r"[^A-Z0-9]", "", str(s).upper())
SALTS = r"\b(MESYLATE|HYDROCHLORIDE|HCL|DIHYDROCHLORIDE|SODIUM|POTASSIUM|TOSYLATE|MALEATE|CITRATE|SULFATE|TARTRATE|PHOSPHATE|FREE BASE|ACETATE)\b"
strip_salt = lambda s: clean(re.sub(SALTS, "", str(s).upper()))
si = pd.read_csv(ROOT / "raw/zenodo/sample_info.csv")
name2model = si.assign(k=si.stripped_cell_line_name.map(clean)).drop_duplicates("k").set_index("k").DepMap_ID
import pickle
_, _, _, cell_rows = pickle.load(open(ROOT / "processed/_exp2_stage1.pkl", "rb"))
cr = pd.concat(cell_rows).dropna(subset=["MODEL_ID"])
project = {}
for k, n, m in zip(cr.CELL_KEY, cr.CELL_NAME, cr.MODEL_ID):
    for x in (k, n): project.setdefault(clean(x), m)
# GDSC spellings that differ from DepMap's stripped names (checked by hand against sample_info.csv)
ALIAS = {"OVCAR3": "NIHOVCAR3", "U251": "U251MG", "U266": "U266B1", "EOL1CELL": "EOL1"}
drugs = pd.read_parquet(ROOT / "processed/exp2_features/drugs.parquet")
name2key = {}
for k, r in drugs.iterrows():
    for n in [r.NAME, *str(r.LOCAL_IDS).split("; ")]:
        c = clean(n)
        if len(c) >= 4: name2key.setdefault(c, k)

rows, summary = [], {}
for f in ["gdsc1", "gdsc2"]:
    d = pd.read_pickle(T / f"{f}.pkl")[["ID1", "ID2", "X1"]].rename(columns={"ID1": "drug_name", "ID2": "cell_name", "X1": "smiles"})
    u = d.drop_duplicates("smiles").copy()
    def ik(s):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        return "IK_" + Chem.MolToInchiKey(m)[:14] if m is not None else None
    u["by_structure"] = u.smiles.map(ik)
    d = d.merge(u[["smiles", "by_structure"]], on="smiles", how="left")
    by_name = d.drug_name.map(clean).map(name2key).fillna(d.drug_name.map(strip_salt).map(name2key))
    d["drug_id"] = d.by_structure.where(d.by_structure.isin(drugs.index), by_name)   # structure first, then name (salts stripped)
    key = d.cell_name.map(clean)
    d["cell_id"] = key.map(project).fillna(key.replace(ALIAS).map(name2model))
    d["tdc_task"] = f
    rows.append(d)
    summary[f] = dict(pairs=len(d), drugs=d.drug_name.nunique(), cells=d.cell_name.nunique(),
                      drugs_mapped=int(d.dropna(subset=["drug_id"]).drug_name.nunique()),
                      cells_mapped=int(d.dropna(subset=["cell_id"]).cell_name.nunique()),
                      pairs_mapped=int((d.drug_id.notna() & d.cell_id.notna()).sum()))
a = pd.concat(rows, ignore_index=True)
inv = a.dropna(subset=["drug_id", "cell_id"])[["drug_id", "cell_id"]].drop_duplicates().sort_values(["drug_id", "cell_id"])
inv.to_csv(OUT / "tdc_gdsc_inventory.csv", index=False)
um = pd.concat([a[a.drug_id.isna()][["tdc_task", "drug_name"]].drop_duplicates().assign(kind="drug").rename(columns={"drug_name": "name"}),
                a[a.cell_id.isna()][["tdc_task", "cell_name"]].drop_duplicates().assign(kind="cell").rename(columns={"cell_name": "name"})])
um.to_csv(ROOT / "logs/pretraining_unmatched.csv", index=False)
summary["inventory_unique_pairs"] = len(inv)
summary["reference"] = "TDC DrugRes GDSC1 + GDSC2 (Harvard Dataverse file IDs 4165726, 4165727), all pairs; upper bound of TxGemma exposure"
json.dump(summary, open(ROOT / "logs/pretraining_inventory_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
