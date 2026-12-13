"""Summarize same-model fingerprint comparisons on paired drugs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--scores", type=Path, required=True, help="Path to per_drug.csv")
parser.add_argument("--output", type=Path, required=True, help="Output fingerprint comparison CSV")
parser.add_argument("--previous", type=Path, help="Previous fingerprint table to preserve unaffected intervals")
args = parser.parse_args()
scores = pd.read_csv(args.scores)
rng = np.random.default_rng(42)
results = []
for study, study_scores in scores.groupby("study", sort=False):
    groups = {"all": study_scores}
    groups.update({name: rows for name, rows in study_scores.groupby("drug_group", sort=True)})
    for group, drug_scores in groups.items():
        for model, full, expression in (
            ("LightGBM", "LightGBM_A", "LightGBM_drugblind"),
            ("B_small_network", "morgan", "cell_only"),
        ):
            differences = (drug_scores[full] - drug_scores[expression]).to_numpy()
            bootstrap = rng.choice(differences, size=(5000, len(differences))).mean(axis=1)
            low, high = np.quantile(bootstrap, [0.025, 0.975])
            results.append({
                "study": study, "drug_group": group, "model_family": model,
                "paired_drugs": len(differences),
                "expression_only": drug_scores[expression].mean(),
                "expression_plus_fingerprint": drug_scores[full].mean(),
                "paired_mean_difference": differences.mean(),
                "bootstrap_95_low": low, "bootstrap_95_high": high,
            })
result = pd.DataFrame(results)
if args.previous:
    previous = pd.read_csv(args.previous)
    affected = previous.study.eq("CTRPv2") & previous.drug_group.eq("unseen")
    indices = previous.index[affected]
    result = pd.concat([previous.loc[:indices[0] - 1],
                        result.loc[result.drug_group.str.startswith("unseen_")],
                        previous.loc[indices[-1] + 1:]], ignore_index=True)
args.output.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(args.output, index=False)
