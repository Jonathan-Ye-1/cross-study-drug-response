"""Experiment 2 data: harmonise the PharmacoSet exports into one schema.

For every study in processed/pset_csv/<STUDY>_{response,cells,drugs}.csv:
  cells : map to DepMap ModelID (direct depmap_id column, else Cellosaurus accession -> sample_info.RRID,
          else stripped cell line name -> sample_info.stripped_cell_line_name)
  drugs : SMILES + InChIKey (from the PSet annotation; InChIKey computed with RDKit when missing);
          global DRUG_KEY by union-find over InChIKey[:14] (connectivity block) OR cleaned name, across all studies
  resp  : AAC rescaled to 0-1; ln(IC50 in uM); flag whether IC50 lies inside the tested dose range;
          replicate experiments of the same (ModelID, DRUG_KEY) are summarised by the median (N_REP kept)
Output : processed/_exp2_stage1.pkl (drug table with DRUG_KEY, mapped response rows, counts) for build_exp2_stage2.py,
         which writes exp2_response/<STUDY>.parquet, exp2_features/{drugs,drug_morgan1024,cells}.parquet,
         logs/exp2_counts.csv and logs/exp2_overlap.csv (column lists in README.md).
"""
from pathlib import Path
import re, sys
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "processed/pset_csv"; Z = ROOT / "raw/zenodo"
OUT_R = ROOT / "processed/exp2_response"; OUT_F = ROOT / "processed/exp2_features"
for d in (OUT_R, OUT_F): d.mkdir(parents=True, exist_ok=True)
STUDIES = [s for s in ["PRISM", "CTRPv2", "NCI60", "GDSC2", "gCSI", "CCLE"] if (P / f"{s}_response.csv").exists()]

def clean(s):
    return re.sub(r"[^A-Z0-9]", "", str(s).upper()) if pd.notna(s) else ""

def first_col(df, names):
    """Row-wise coalesce: first non-missing value among the listed columns."""
    out = pd.Series([np.nan] * len(df), index=df.index, dtype=object)
    for n in names:
        if n in df.columns:
            v = df[n].where(df[n].astype(str).str.strip().ne("") & df[n].notna())
            out = out.where(out.notna(), v)
    return out

# ---------- DepMap cell line reference ----------
si = pd.read_csv(Z / "sample_info.csv")
rrid2model = si.dropna(subset=["RRID"]).drop_duplicates("RRID").set_index("RRID").DepMap_ID
name2model = si.assign(k=si.stripped_cell_line_name.map(clean)).drop_duplicates("k").set_index("k").DepMap_ID
expr = pd.read_parquet(OUT_F / "cell_lincs978_log2cpm.parquet")
has_expr = set(expr.index)

def read_any(f):
    """UTF-8 first; the CCLE annotation contains a few Latin-1 bytes."""
    try: return pd.read_csv(f, low_memory=False)
    except UnicodeDecodeError: return pd.read_csv(f, low_memory=False, encoding="latin1")

# ---------- per-study adapters: unify column names and units ----------
def load_study(s):
    r = pd.read_csv(P / f"{s}_response.csv", low_memory=False)
    r = r.drop_duplicates()   # CCLE's assay repeats the fitted summary once per dose point; true replicates differ in value
    c = read_any(P / f"{s}_cells.csv"); d = read_any(P / f"{s}_drugs.csv")
    # cell key used in the response table -> annotation column that matches it best (CCLE: cellosaurus.cellLineName)
    sid = set(r.sampleid.astype(str))
    ckey = max([k for k in ["sampleid_rn", "sampleid", "cellosaurus.cellLineName", "cellid"] if k in c.columns],
               key=lambda k: len(sid & set(c[k].astype(str))))
    c["_key"] = c[ckey].astype(str)
    c["_depmap"] = first_col(c, ["depmap_id", "DepMap_ID", "ModelID", "CCLE.depMapID"])
    c["_rrid"] = first_col(c, ["Cellosaurus.Accession", "Cellosaurus.Accession.id", "cellosaurus.accession", "AnnotationDB.Cellosaurus.Accession", "AnnotationGx.Cellosaurus.Accession"])
    c["_name"] = first_col(c, ["CELL_NAME", "Cellosaurus.cell.line.name", "cellosaurus.cellLineName", "AnnotationDB.CellLine.Name", "cellid", "sampleid"]).astype(str)
    # the response table's treatmentid matches Compound.Name (CTRPv2), drugid (PRISM) or treatmentid (NCI60)
    rid = set(r.treatmentid.astype(str))
    dkey = max([k for k in ["Compound.Name", "drugid", "treatmentid", "treatmentid_rn", "CCLE.treatmentid"] if k in d.columns],
               key=lambda k: len(rid & set(d[k].astype(str))))
    d["_key"] = d[dkey].astype(str)
    d["_smiles"] = first_col(d, ["AnnotationDB.Canonical.SMILES", "smiles", "SMILES", "AnnotationGx.Canonical.SMILES", "AnnotationDB.Connectivity.SMILES", "pubchem.ConnectivitySMILES"])
    d["_inchikey"] = first_col(d, ["inchikey", "AnnotationDB.InChIKey", "AnnotationGx.InChIKey", "pubchem.InChIKey"])
    d["_name"] = first_col(d, ["Compound.Name", "AnnotationDB.Mapped.Name", "DRUG_NAME", "CCLE.treatmentid", "drugid", "treatmentid"]).astype(str)

    out = pd.DataFrame({"STUDY": s, "CELL_KEY": r.sampleid.astype(str), "DRUG_KEY_LOCAL": r.treatmentid.astype(str)})
    aac = pd.to_numeric(r.aac_recomputed, errors="coerce")
    out["AAC"] = aac / 100.0 if aac.max() > 1.5 else aac           # CTRPv2 / NCI60 report 0-100, PRISM 0-1
    ic = pd.to_numeric(r.ic50_recomputed, errors="coerce")
    if s == "NCI60":                                                 # log10(M) -> uM; only rows measured in molar units
        molar = r.CONCENTRATION_UNIT.eq("M")
        ic_um = np.where(molar, 10 ** (ic + 6), np.nan)
        lo, hi = 10 ** (r.dose_min_logM + 6), 10 ** (r.dose_max_logM + 6)
        g = pd.to_numeric(r.GI50, errors="coerce")
        out["LN_GI50_UM"] = np.where(molar & (g > r.dose_min_logM) & (g < r.dose_max_logM), np.log(10 ** (g + 6)), np.nan)
        out.loc[~molar, "AAC"] = np.nan
    elif s == "PRISM":                                               # uM; PRISM secondary screen: 8 doses up to 10 uM
        ic_um = ic.values; lo, hi = 0.0006, 10.0
    elif s == "CCLE" and "dose_min_umol" not in r.columns:           # CCLE (Barretina 2012): 8 doses, 0.0025-8 uM
        ic_um = ic.values; lo, hi = 0.0025, 8.0
    else:                                                            # uM with per-experiment dose range
        ic_um = ic.values; lo, hi = r.get("dose_min_umol", np.nan), r.get("dose_max_umol", np.nan)
    ic_um = pd.Series(ic_um, index=r.index)
    inr = (ic_um >= lo) & (ic_um <= hi) & np.isfinite(ic_um) & (ic_um > 0)
    out["LN_IC50_UM"] = np.where(ic_um > 0, np.log(ic_um.where(ic_um > 0)), np.nan)
    out["IC50_IN_RANGE"] = inr.values
    return out, c, d

# ---------- union-find over drugs (InChIKey connectivity block OR cleaned name) ----------
class UF:
    def __init__(s): s.p = {}
    def f(s, x):
        s.p.setdefault(x, x)
        while s.p[x] != x: s.p[x] = s.p[s.p[x]]; x = s.p[x]
        return x
    def u(s, a, b): s.p[s.f(a)] = s.f(b)

def main():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    counts, resp_all, drug_rows, cell_rows = [], {}, [], []
    for s in STUDIES:
        r, c, d = load_study(s)
        n0 = len(r)
        # cells -> ModelID
        cm = c.sort_values("_depmap", na_position="last").drop_duplicates("_key").set_index("_key")   # CCLE repeats some names
        dep = r.CELL_KEY.map(cm["_depmap"]) if cm["_depmap"].notna().any() else pd.Series(np.nan, index=r.index)
        via_rrid = r.CELL_KEY.map(cm["_rrid"]).map(rrid2model)
        # name fallback; NCI-60 keys without annotation look like "NCI60_MDA_MB_231_ATCC" -> "MDAMB231"
        via_name = r.CELL_KEY.map(cm["_name"]).map(clean).str.replace(r"^NCI60|ATCC$", "", regex=True).map(name2model)
        r["MODEL_ID"] = dep.where(dep.notna(), via_rrid).where(lambda x: x.notna(), via_name)
        n_cell = int(r.MODEL_ID.notna().sum())
        cmap = r.drop_duplicates("CELL_KEY").set_index("CELL_KEY").MODEL_ID
        cell_rows.append(pd.DataFrame({"STUDY": s, "CELL_KEY": cmap.index, "MODEL_ID": cmap.values,
                                       "CELL_NAME": cmap.index.map(lambda k: cm["_name"].get(k, k))}))
        # drugs used in this study
        dm = d.drop_duplicates("_key").set_index("_key")
        print(s, "drug key column matched:", len(set(r.DRUG_KEY_LOCAL) & set(dm.index)), "of", r.DRUG_KEY_LOCAL.nunique(), flush=True)
        used = pd.Index(r.DRUG_KEY_LOCAL.unique())
        dd = pd.DataFrame({"STUDY": s, "LOCAL": used, "NAME": used.map(lambda k: dm["_name"].get(k, k)),
                           "SMILES": used.map(lambda k: dm["_smiles"].get(k, np.nan)),
                           "INCHIKEY": used.map(lambda k: dm["_inchikey"].get(k, np.nan))})
        drug_rows.append(dd)
        r = r.dropna(subset=["MODEL_ID"])
        counts.append(dict(study=s, raw_rows=n0, rows_cell_mapped=n_cell, cells_raw=c.shape[0],
                           cells_in_response=int(pd.Series(r.CELL_KEY).nunique()), drugs_in_response=len(used)))
        resp_all[s] = r
        print(counts[-1], flush=True)

    D = pd.concat(drug_rows, ignore_index=True)
    # fill missing InChIKey from SMILES; canonicalise SMILES
    def canon(smi):
        if not isinstance(smi, str) or not smi.strip(): return None, None
        parts = [x for x in re.split(r"[,\s]+", smi.strip()) if x]
        if not parts: return None, None
        m = Chem.MolFromSmiles(parts[0])
        return (Chem.MolToSmiles(m), Chem.MolToInchiKey(m)) if m is not None else (None, None)
    cs = D.SMILES.map(canon)
    D["SMILES_CANON"] = cs.map(lambda t: t[0]); ik = cs.map(lambda t: t[1])
    D["INCHIKEY"] = D.INCHIKEY.where(D.INCHIKEY.astype(str).str.len() == 27, ik)
    # a name is only used as a link if it is unambiguous: names shared by compounds with different structures
    # (e.g. NCI-60's "ROCHE KINASE SET", a library label on 215 different compounds) would merge unrelated drugs
    D["_nm"] = D.NAME.map(clean); D["_ik14"] = D.INCHIKEY.where(D.INCHIKEY.astype(str).str.len() == 27).str[:14]
    n_struct = D.dropna(subset=["_ik14"]).groupby("_nm")._ik14.nunique()
    ambiguous = set(n_struct[n_struct > 2].index)   # 2 structures = usually salt vs free base of one drug (gemcitabine, oxaliplatin); keep those
    print("ambiguous names not used for matching:", len(ambiguous), sorted(ambiguous, key=lambda k: -n_struct[k])[:8], flush=True)
    uf = UF()
    for i, row in D.iterrows():
        node = f"{row.STUDY}|{row.LOCAL}"; uf.f(node)
        if isinstance(row._ik14, str): uf.u(node, "IK|" + row._ik14)
        nm = row._nm
        if len(nm) >= 4 and not nm.startswith("NSC") and nm not in ambiguous: uf.u(node, "NM|" + nm)
    D["ROOT"] = [uf.f(f"{a}|{b}") for a, b in zip(D.STUDY, D.LOCAL)]
    # stable readable key: first InChIKey in the group, else first cleaned name
    grp = D.groupby("ROOT")
    keymap = {}
    for root, g in grp:
        iks = g.INCHIKEY.dropna(); iks = iks[iks.astype(str).str.len() == 27]
        keymap[root] = ("IK_" + iks.iloc[0][:14]) if len(iks) else ("NM_" + clean(g.NAME.iloc[0]))
    D["DRUG_KEY"] = D.ROOT.map(keymap)
    return D, resp_all, counts, cell_rows

if __name__ == "__main__":
    D, resp_all, counts, cell_rows = main()
    import pickle; pickle.dump((D, resp_all, counts, cell_rows), open(ROOT / "processed/_exp2_stage1.pkl", "wb"))
    print(D.groupby("STUDY").agg(drugs=("LOCAL", "size"), with_smiles=("SMILES_CANON", lambda x: x.notna().sum())))
