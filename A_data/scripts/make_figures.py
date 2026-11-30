"""Figures for member A's slides (experiment 1 baselines + experiment 2 data).
Output: figures/fig1_r2_vs_xia.png   ours vs Xia R2 heatmaps, LightGBM and RF (number = ours, (Xia) below)
        figures/fig2_sample_size.png  R2 vs rows per study, CTRP- and GDSC-trained models
        figures/fig3_exp2_overlap.png shared drugs / cell lines between the six experiment-2 studies
(figures/fig4_consistency.png is made by consistency.py)
"""
from pathlib import Path
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; RES = ROOT / "results"; FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
S = ["CTRP", "GDSC", "CCLE", "gCSI"]
plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "figure.dpi": 150})

# ---------- fig 1: ours vs Xia ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"wspace": 0.35})
for ax, model, title in zip(axes, ["lgbm", "rf"], ["LightGBM (Xia Table 5)", "Random Forest (Xia Table 4)"]):
    m = pd.read_csv(RES / f"exp1_{model}_matrix.csv")
    ours = m.pivot(index="train", columns="test", values="r2").loc[S, S].values
    xia = m.pivot(index="train", columns="test", values="xia_r2").loc[S, S].values
    im = ax.imshow(ours, cmap="RdYlGn", vmin=-0.4, vmax=0.8)
    for i in range(4):
        for j in range(4):
            ax.text(j, i - 0.12, f"{ours[i, j]:.2f}", ha="center", va="center", fontsize=12, fontweight="bold")
            ax.text(j, i + 0.22, f"({xia[i, j]:.2f})", ha="center", va="center", fontsize=9, color="#333")
    ax.set_xticks(range(4), S); ax.set_yticks(range(4), S)
    ax.set_xlabel("Test study"); ax.set_ylabel("Train study"); ax.set_title(title)
fig.colorbar(im, ax=axes, shrink=0.8, label="R² (ours)")
fig.suptitle("Cross-study R²: ours (bold) vs Xia et al. 2022 (in brackets)", y=0.98)
fig.savefig(FIG / "fig1_r2_vs_xia.png", bbox_inches="tight"); plt.close(fig)

# ---------- fig 2: sample size ----------
rb = pd.read_csv(RES / "exp1_lgbm_robustness.csv")
sd = rb[rb.n_rows == 200000].groupby(["train", "test"]).r2.std()
sz = rb[rb.seed == 0]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True, gridspec_kw={"wspace": 0.45})
for ax, src in zip(axes, ["CTRP", "GDSC"]):
    for tgt, c in zip(S, ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]):
        d = sz[(sz.train == src) & (sz.test == tgt)].sort_values("n_rows")
        ax.plot(d.n_rows / 1000, d.r2, "o-", color=c, label=f"→ {tgt}" + (" (CV)" if tgt == src else ""))
        e = sd.get((src, tgt), np.nan)   # SD across 3 seeds at 200k
        ax.errorbar([200], d[d.n_rows == 200000].r2, yerr=e, color=c, capsize=4, lw=0)
    ax.set_xticks([100, 200, 400]); ax.set_xlabel("Training rows per study (thousands)")
    ax.set_title(f"LightGBM trained on {src}"); ax.grid(alpha=0.3); ax.legend(fontsize=9, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
axes[0].set_ylabel("R²")
fig.suptitle("Doubling the rows (200k → 400k) changes R² by ≤ 0.03; error bars = SD over 3 seeds", y=1.0)
fig.savefig(FIG / "fig2_sample_size.png", bbox_inches="tight"); plt.close(fig)

# ---------- fig 3: experiment-2 overlap ----------
ov = pd.read_csv(ROOT / "logs/exp2_overlap.csv")
E = ["GDSC2", "CTRPv2", "PRISM", "CCLE", "gCSI", "NCI60"]
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, col, title in zip(axes, ["shared_drugs", "shared_cells"], ["Shared drugs", "Shared cell lines"]):
    M = ov.pivot(index="a", columns="b", values=col).loc[E, E].values
    ax.imshow(np.log10(M + 1), cmap="Blues")
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{M[i, j]:,}", ha="center", va="center", fontsize=9,
                    color="white" if np.log10(M[i, j] + 1) > 0.7 * np.log10(M.max() + 1) else "black")
    ax.set_xticks(range(6), E, rotation=30); ax.set_yticks(range(6), E); ax.set_title(title)
fig.suptitle("Experiment 2: six studies mapped to shared DepMap cell IDs and drug keys (diagonal = study size)", y=0.98)
fig.savefig(FIG / "fig3_exp2_overlap.png", bbox_inches="tight"); plt.close(fig)
print("written:", sorted(p.name for p in FIG.glob("*.png")))
