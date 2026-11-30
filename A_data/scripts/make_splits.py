"""A's internal check split for experiment 2 (not published: the team's split is frozen by C).

Training study (default GDSC2): hold out FRAC of its cell lines (stratified by lineage) and FRAC of its drugs.
Every training-study pair falls in one group (column SPLIT):
  train        seen cell  x seen drug
  val          seen cell  x seen drug, random VAL_FRAC of those pairs          (kept as a reference)
  val_cell     VAL_CELL_FRAC of the training cell lines, all their seen-drug pairs: cell-blind validation for tuning
  test_cell    unseen cell x seen drug
  test_drug    seen cell  x unseen drug
  test_both    unseen cell x unseen drug
"Seen" = the cell / drug appears in SPLIT == train. Cells in val_cell are not seen.
Test studies are SPLIT = cross_study. SEEN_CELL / SEEN_DRUG say whether the cell / drug is in train.
CALIB: CALIB_FRAC of each test study's CELL LINES (as in the proposal: "about 5% of the target-study cell lines");
all pairs of those cell lines are the adaptation set, the other cell lines are evaluated. No calibration cell line
appears in that study's evaluation pairs.

Usage : python make_splits.py [--train GDSC2] [--test CTRPv2,PRISM,gCSI,CCLE] [--frac 0.2] [--val-frac 0.1]
                              [--val-cell-frac 0.1] [--calib-frac 0.05] [--seed 0] [--version v2]
Output: splits/exp2_split_<train>_<version>.parquet  STUDY, MODEL_ID, DRUG_KEY, SPLIT, SEEN_CELL, SEEN_DRUG, CALIB, SPLIT_VERSION
        splits/<version>_heldout_cells.txt, _heldout_drugs.txt, _val_cells.txt, _calib_cells.txt, _summary.csv, _params.json
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--train", default="GDSC2"); ap.add_argument("--test", default="CTRPv2,PRISM,gCSI,CCLE")
ap.add_argument("--frac", type=float, default=0.20); ap.add_argument("--val-frac", type=float, default=0.10)
ap.add_argument("--val-cell-frac", type=float, default=0.10); ap.add_argument("--calib-frac", type=float, default=0.05)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--version", default="v2")
A = ap.parse_args()

ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "processed/exp2_response"; OUT = ROOT / "splits"; OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(A.seed)
g = pd.read_parquet(R / f"{A.train}.parquet")
cells = pd.read_parquet(ROOT / "processed/exp2_features/cells.parquet")

def stratified(ids, frac):
    """frac of ids within each lineage; lineages with < 5 ids give at most 1, chosen at random."""
    cl = cells.reindex(sorted(ids))[["lineage"]].fillna("unknown"); out = []
    for _, sub in cl.groupby("lineage"):
        k = int(round(frac * len(sub))) if len(sub) >= 5 else int(rng.random() < frac * len(sub))
        out += list(rng.choice(sub.index.values, size=k, replace=False))
    return set(out)

held_cells = stratified(g.MODEL_ID.unique(), A.frac)
drugs = np.array(sorted(g.DRUG_KEY.unique()))
held_drugs = set(rng.choice(drugs, size=int(round(A.frac * len(drugs))), replace=False))
val_cells = stratified(sorted(set(g.MODEL_ID) - held_cells), A.val_cell_frac)

uc, ud, vc = g.MODEL_ID.isin(held_cells), g.DRUG_KEY.isin(held_drugs), g.MODEL_ID.isin(val_cells)
split = np.select([uc & ud, uc, ud, vc], ["test_both", "test_cell", "test_drug", "val_cell"], "train").astype(object)
seen = np.flatnonzero(split == "train")
split[rng.choice(seen, size=int(round(A.val_frac * len(seen))), replace=False)] = "val"
g = g.assign(SPLIT=split)
tr = g[g.SPLIT == "train"]; train_cells, train_drugs = set(tr.MODEL_ID), set(tr.DRUG_KEY)
g = g.assign(SEEN_CELL=g.MODEL_ID.isin(train_cells), SEEN_DRUG=g.DRUG_KEY.isin(train_drugs), CALIB=False)
# val_cell rows with a held-out drug do not exist (held-out drugs go to test_drug / test_both first)

parts, calib_cells = [g], {}
for s in A.test.split(","):
    d = pd.read_parquet(R / f"{s}.parquet")
    ids = np.array(sorted(d.MODEL_ID.unique()))
    cc = set(rng.choice(ids, size=max(1, int(round(A.calib_frac * len(ids)))), replace=False)); calib_cells[s] = sorted(cc)
    parts.append(d.assign(SPLIT="cross_study", SEEN_CELL=d.MODEL_ID.isin(train_cells),
                          SEEN_DRUG=d.DRUG_KEY.isin(train_drugs), CALIB=d.MODEL_ID.isin(cc)))
sp = pd.concat(parts, ignore_index=True)[["STUDY", "MODEL_ID", "DRUG_KEY", "SPLIT", "SEEN_CELL", "SEEN_DRUG", "CALIB"]]
sp["SPLIT_VERSION"] = A.version
f = OUT / f"exp2_split_{A.train.lower()}_{A.version}.parquet"; sp.to_parquet(f, index=False)

pre = OUT / A.version
(Path(f"{pre}_heldout_cells.txt")).write_text("\n".join(sorted(held_cells)) + "\n")
(Path(f"{pre}_heldout_drugs.txt")).write_text("\n".join(sorted(held_drugs)) + "\n")
(Path(f"{pre}_val_cells.txt")).write_text("\n".join(sorted(val_cells)) + "\n")
(Path(f"{pre}_calib_cells.txt")).write_text("".join(f"{s}\t{c}\n" for s, cs in calib_cells.items() for c in cs))

sp["GROUP"] = np.where(sp.SPLIT != "cross_study", sp.SPLIT,
                       np.select([sp.CALIB, sp.SEEN_CELL & sp.SEEN_DRUG, sp.SEEN_DRUG, sp.SEEN_CELL],
                                 ["calib", "seen_both", "new_cell", "new_drug"], "new_both"))
summ = sp.groupby(["STUDY", "GROUP"]).agg(pairs=("DRUG_KEY", "size"), cells=("MODEL_ID", "nunique"), drugs=("DRUG_KEY", "nunique")).reset_index()
summ.to_csv(f"{pre}_summary.csv", index=False)
md5 = hashlib.md5(pd.util.hash_pandas_object(sp.drop(columns="GROUP"), index=False).values.tobytes()).hexdigest()
json.dump({**vars(A), "file": f.name, "rows": len(sp), "content_md5": md5, "held_cells": len(held_cells),
           "held_drugs": len(held_drugs), "val_cells": len(val_cells)},
          open(f"{pre}_params.json", "w"), indent=1)
print(summ.to_string(index=False))
print(f"held-out cells {len(held_cells)} | held-out drugs {len(held_drugs)} | val cells {len(val_cells)} | file {f.name} | md5 {md5[:12]}")
