"""Cross-study consistency of AAC (as in the review's Fig. 5): for every pair of studies, Spearman correlation of AAC
over the cell-drug pairs both studies measured, and the median per-drug Spearman (drugs with >= 10 shared pairs).
Includes NCI60. This is the ceiling a model trained on one study can reach on another.
Output: results/exp2_consistency.csv, figures/fig4_consistency.png
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
S = ["GDSC2", "CTRPv2", "PRISM", "gCSI", "CCLE", "NCI60"]
R = {s: pd.read_parquet(ROOT / f"processed/exp2_response/{s}.parquet", columns=["MODEL_ID", "DRUG_KEY", "AAC"]) for s in S}
rows = []
for i, a in enumerate(S):
    for b in S[i + 1:]:
        m = R[a].merge(R[b], on=["MODEL_ID", "DRUG_KEY"], suffixes=("_a", "_b"))
        rho = spearmanr(m.AAC_a, m.AAC_b)[0] if len(m) > 2 else np.nan
        per = [spearmanr(g.AAC_a, g.AAC_b)[0] for _, g in m.groupby("DRUG_KEY")
               if len(g) >= 10 and g.AAC_a.nunique() > 1 and g.AAC_b.nunique() > 1]
        rows.append(dict(a=a, b=b, shared_pairs=len(m), spearman=rho,
                         drug_spearman_median=np.median(per) if per else np.nan, n_drugs=len(per)))
df = pd.DataFrame(rows); df.to_csv(ROOT / "results/exp2_consistency.csv", index=False)
print(df.round(3).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, col, title in zip(axes, ["spearman", "drug_spearman_median"], ["All shared pairs", "Per drug (median)"]):
    M = np.full((6, 6), np.nan); N = np.zeros((6, 6), int)
    for r in df.itertuples():
        i, j = S.index(r.a), S.index(r.b); M[i, j] = M[j, i] = getattr(r, col); N[i, j] = N[j, i] = r.shared_pairs
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            if i != j and not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}\n({N[i, j]:,})", ha="center", va="center", fontsize=7.5,
                        color="black" if M[i, j] > 0.6 else "white")
    ax.set_xticks(range(6), S, rotation=30); ax.set_yticks(range(6), S); ax.set_title(f"AAC Spearman: {title}")
fig.colorbar(im, ax=axes, shrink=0.8)
fig.suptitle("Agreement of AAC between studies on shared cell-drug pairs (number of shared pairs in brackets)", y=0.98)
fig.savefig(ROOT / "figures/fig4_consistency.png", bbox_inches="tight", dpi=150)
