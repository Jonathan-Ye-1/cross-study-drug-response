"""Summarise the experiment-1 LightGBM robustness runs.
seeds : main run (200k, seed 0) + results/robust/exp1_lgbm_n200000_s{1,2} -> mean and SD of R2 per train->test cell
size  : 100k / 200k (main) / 400k rows, seed 0 -> R2 per cell
Output: results/exp1_lgbm_robustness.csv, printed tables
"""
from pathlib import Path
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"; ROB = RES / "robust"
S = ["CTRP", "GDSC", "CCLE", "gCSI"]

def load(f, **tag):
    if not f.exists(): return None
    return pd.read_csv(f)[["train", "test", "r2", "mae"]].assign(**tag)

runs = [load(RES / "exp1_lgbm_matrix.csv", n_rows=200000, seed=0)]
runs += [load(ROB / f"exp1_lgbm_n200000_s{s}_matrix.csv", n_rows=200000, seed=s) for s in (1, 2)]
runs += [load(ROB / f"exp1_lgbm_n{n}_s0_matrix.csv", n_rows=n, seed=0) for n in (100000, 400000)]
df = pd.concat([r for r in runs if r is not None], ignore_index=True)
df.to_csv(RES / "exp1_lgbm_robustness.csv", index=False)

seeds = df[df.n_rows == 200000].groupby(["train", "test"]).r2.agg(["mean", "std", "count"])
print("R2 across seeds (200k rows): mean ± SD")
print(seeds.apply(lambda r: f"{r['mean']:.2f} ± {r['std']:.3f} (n={int(r['count'])})", axis=1).unstack().loc[S, S])
print("\nlargest SD across cells:", round(seeds["std"].max(), 3))

size = df[df.seed == 0].pivot_table(index=["train", "test"], columns="n_rows", values="r2")
print("\nR2 by rows per study (seed 0)")
print(size.round(3).loc[[(a, b) for a in S for b in S if (a, b) in size.index]])
