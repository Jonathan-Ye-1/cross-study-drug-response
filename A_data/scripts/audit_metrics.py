"""Audit response metrics in the exported PSets: coverage of AAC / IC50 / GI50, and how often IC50 lies inside the tested dose range.
Writes logs/metric_audit.csv and prints a summary. An IC50 outside the tested range is an extrapolation and is not comparable across studies.
"""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "processed/pset_csv"; LOG = ROOT / "logs"
rows = []

def add(study, metric, v, inrange=None, note=""):
    v = pd.to_numeric(v, errors="coerce"); fin = np.isfinite(v)
    r = dict(study=study, metric=metric, n=len(v), finite_pct=round(100 * fin.mean(), 1),
             median=float(np.nanmedian(v[fin])) if fin.any() else np.nan, note=note)
    if inrange is not None: r["in_tested_range_pct"] = round(100 * inrange.mean(), 1)
    rows.append(r)

# CTRPv2.1: IC50 in uM; tested range per experiment = dose_min_umol .. dose_max_umol
c = pd.read_csv(P / "CTRPv2_response.csv", usecols=["sampleid", "treatmentid", "aac_recomputed", "ic50_recomputed",
                                                    "dose_min_umol", "dose_max_umol", "recomputed_fit_status"])
ic = c.ic50_recomputed
add("CTRPv2", "AAC (0-100)", c.aac_recomputed)
add("CTRPv2", "IC50 recomputed (uM)", ic, (ic >= c.dose_min_umol) & (ic <= c.dose_max_umol), "range = per-experiment tested doses")
fs = c.recomputed_fit_status.value_counts(normalize=True).round(3).to_dict()

# PRISM: IC50 in uM; PRISM secondary screen tests 8 doses, top dose ~10 uM (61 nM .. 10 uM, 4-fold dilutions)
pr = pd.read_csv(P / "PRISM_response.csv", usecols=["sampleid", "treatmentid", "aac_recomputed", "ic50_recomputed", "ic50_published"])
ic = pr.ic50_recomputed
add("PRISM", "AAC (0-1)", pr.aac_recomputed)
add("PRISM", "IC50 recomputed (uM)", ic, (ic >= 0.0006) & (ic <= 10.0), "range assumed 0.0006-10 uM (PRISM secondary design)")
add("PRISM", "IC50 published (uM)", pr.ic50_published, (pr.ic50_published >= 0.0006) & (pr.ic50_published <= 10.0))

# NCI-60: log10(M); tested range per experiment = dose_min_logM .. dose_max_logM
n = pd.read_csv(P / "NCI60_response.csv", usecols=["sampleid", "treatmentid", "aac_recomputed", "ic50_recomputed", "GI50",
                                                   "dose_min_logM", "dose_max_logM"])
add("NCI60", "AAC (0-100)", n.aac_recomputed)
ic = n.ic50_recomputed
add("NCI60", "IC50 recomputed (log10 M)", ic, (ic >= n.dose_min_logM) & (ic <= n.dose_max_logM))
g = n.GI50
add("NCI60", "GI50 (log10 M)", g, (g > n.dose_min_logM) & (g < n.dose_max_logM), "GI50 = 50% growth inhibition (SRB), not IC50")

out = pd.DataFrame(rows); out.to_csv(LOG / "metric_audit.csv", index=False)
pd.set_option("display.width", 200); print(out.to_string(index=False))
print("\nCTRPv2 fit status:", fs)
for name, d in [("CTRPv2", c), ("PRISM", pr), ("NCI60", n)]:
    print(f"{name}: {d.sampleid.nunique()} cell lines, {d.treatmentid.nunique()} drugs, {len(d):,} cell-drug experiments")
