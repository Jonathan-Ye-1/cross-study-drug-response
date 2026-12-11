"""Within-drug ranking by drug exposure: each model against the drug-blind control, on C's frozen test records.

For every target study the test records are split by `drug_seen` from C's manifest (True = the drug has GDSC2 training
records). Per drug, the Spearman correlation between measured AAC and the prediction is computed over the test cell
lines; the table reports the mean over drugs for every model and for the drug-blind control, and the paired difference
(model minus control) with a 95% bootstrap interval over drugs.

Combination entries: some CTRPv2 "drugs" are fixed-ratio mixtures of two compounds (their names give the ratio as
"(k:m mol/mol)"). Most contain a GDSC2 training drug, so they are not new drugs in the usual sense. Drugs without GDSC2
training records are therefore also reported in two parts, single agents and combination entries, in every study that
has such entries. A drug is a combination entry when its drug_name contains --combination-pattern.

Scoring rule (same as C's score_models.py): records with a finite prediction from every model; a drug counts when at
least 3 such records remain and the labels and every model's predictions vary. All models share the same drugs.

Input : --data     modeling table (record_id, drug_id, drug_name, value, ...)
        --splits   folder with target_split_<STUDY>.csv (record_id, drug_id, partition, drug_seen)
        --blind    prediction file pattern for the drug-blind control, with {study} in it
        --model    NAME=PATTERN, repeatable; PATTERN has {study} in it. A model without a file for a study is left out there.
        Prediction files need the columns record_id, prediction (AAC values or ranking scores).
Output: --out CSV, one row per study x drug group x model
Usage : python drug_blind_summary.py --data processed/exp2_table/exp2_aac.csv.gz --splits <manifest dir> \
            --studies CCLE gCSI CTRPv2 PRISM --blind "<dir>/{study}/predictions.csv" \
            --model "LightGBM=<dir>/{study}.csv" --model "CatBoost=<dir>/{study}/predictions.csv" \
            --out results/control_drug_blind_within_drug_spearman.csv
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True); ap.add_argument("--splits", type=Path, required=True)
ap.add_argument("--studies", nargs="+", default=["CCLE", "gCSI", "CTRPv2", "PRISM"])
ap.add_argument("--blind", required=True); ap.add_argument("--model", action="append", default=[], metavar="NAME=PATTERN")
ap.add_argument("--out", type=Path, required=True); ap.add_argument("--draws", type=int, default=10000); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--combination-pattern", default="mol/mol", help="text in drug_name that marks a fixed-ratio combination entry")
A = ap.parse_args()
BLIND = "LightGBM drug-blind"
patterns = {BLIND: A.blind, **dict(m.split("=", 1) for m in A.model)}
table = pd.read_csv(A.data, usecols=["record_id", "drug_id", "drug_name", "value"], dtype={"record_id": "string"})
labels = table.set_index("record_id").value
combination_ids = set(table.drug_id[table.drug_name.astype("string").str.contains(A.combination_pattern, regex=False, na=False)])
rng = np.random.default_rng(A.seed); rows = []

for study in A.studies:
    man = pd.read_csv(A.splits / f"target_split_{study}.csv", dtype={"record_id": "string"})
    test = man[man.partition == "test"].set_index("record_id")[["drug_id", "drug_seen"]]
    test["value"] = labels.reindex(test.index); assert test.value.notna().all(), f"{study}: missing labels"
    models = []
    for name, pattern in patterns.items():
        path = Path(pattern.format(study=study))
        if not path.exists():
            assert name != BLIND, f"{study}: no drug-blind predictions at {path}"
            continue
        p = pd.read_csv(path, usecols=["record_id", "prediction"], dtype={"record_id": "string"}).set_index("record_id").prediction
        test[name] = pd.to_numeric(p, errors="coerce").where(lambda v: np.isfinite(v)).reindex(test.index); models.append(name)
    d = test.dropna(subset=models)
    per = {}
    for drug, g in d.groupby("drug_id"):
        if len(g) >= 3 and g.value.nunique() > 1 and not g[models].nunique().lt(2).any():
            per[drug] = g[models].rank().corrwith(g.value.rank())
    per = pd.DataFrame(per).T; per["seen"] = d.groupby("drug_id").drug_seen.first().reindex(per.index).astype(bool)
    groups = [("all drugs", per), ("drug in GDSC2 training", per[per.seen]), ("drug not in GDSC2 training", per[~per.seen])]
    combo = per.index.isin(combination_ids) & ~per.seen
    if combo.any():
        groups += [("drug not in GDSC2 training, single agent", per[~per.seen & ~combo]),
                   ("drug not in GDSC2 training, combination entry", per[combo])]
    for group, g in groups:
        for name in models:
            row = dict(study=study, drug_group=group, model=name, test_records=len(test), scored_records=int(d.drug_id.isin(g.index).sum()),
                       drugs=len(g), mean_within_drug_spearman=g[name].mean())
            if name != BLIND and len(g):
                diff = (g[name] - g[BLIND]).values
                boot = rng.choice(diff, size=(A.draws, len(diff)), replace=True).mean(axis=1)
                row.update(difference_vs_drug_blind=diff.mean(), ci95_low=np.percentile(boot, 2.5), ci95_high=np.percentile(boot, 97.5),
                           drugs_above_drug_blind=int((diff > 0).sum()))
            rows.append(row)
out = pd.DataFrame(rows); A.out.parent.mkdir(parents=True, exist_ok=True); out.to_csv(A.out, index=False)
print(out.round(3).to_string(index=False))
