"""Update the two CTRPv2 unseen rows from the previous verified per-drug scores."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("previous", type=Path, help="Directory containing previous final tables")
parser.add_argument("--combinations", type=Path, required=True, help="CSV with 49 combination drug_id values")
parser.add_argument("--output", type=Path, required=True, help="Directory for corrected summary and per-drug scores")
args = parser.parse_args()
folder = args.output
folder.mkdir(parents=True, exist_ok=True)
scores = pd.read_csv(args.previous / "per_drug.csv")
comparison = pd.read_csv(args.previous / "comparison.csv")
combos = pd.read_csv(args.combinations, usecols=["drug_id"]).drug_id
if len(combos) != 49 or combos.isna().any() or not combos.is_unique:
    raise ValueError("Expected 49 distinct combination IDs.")
combo_ids = set(combos)
unseen = scores.study.eq("CTRPv2") & ~scores.drug_seen
combo = unseen & scores.drug_id.isin(combo_ids)
assert len(combo_ids) == combo.sum() == 49 and (unseen & ~combo).sum() == 425

scores["drug_group"] = np.where(scores.drug_seen, "seen", "unseen")
scores.loc[unseen & ~combo, "drug_group"] = "unseen_single_agent"
scores.loc[combo, "drug_group"] = "unseen_combination"
scores.to_csv(folder / "per_drug.csv", index=False)

affected = comparison.study.eq("CTRPv2") & comparison.drug_group.eq("unseen")
original = comparison.loc[affected]
assert original.coverage.eq(1).all() and original.common_scored_drugs.eq(474).all()
assert original.test_records.eq(scores.loc[unseen, "records"].sum()).all()
replacement = []
for group, subset in scores.loc[unseen].groupby("drug_group", sort=False):
    n_records = subset.records.sum()
    means = subset[original.model.tolist()].mean()
    replacement.append(original.assign(
        drug_group=group, test_records=n_records, test_drugs=len(subset),
        valid_predictions=n_records, common_valid_records=n_records,
        common_scored_records=n_records, common_scored_drugs=len(subset),
        mean_per_drug_spearman=original.model.map(means),
        delta_vs_reference=original.model.map(means) - means["LightGBM_A"],
        aac_mae_on_common_scored_records=np.nan,
    ))
i = original.index[0]
pd.concat([comparison.loc[:i-1], *replacement, comparison.loc[original.index[-1]+1:]],
          ignore_index=True).to_csv(folder / "comparison.csv", index=False)
