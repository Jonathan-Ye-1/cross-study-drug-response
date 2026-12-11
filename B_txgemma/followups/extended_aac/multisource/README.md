# Multisource AAC training

The network uses 978 expression features and Morgan fingerprints. The [fixed-budget runs](fixed_budget/tables/metrics.csv) use six epochs of 68,064 rows, with 1,596 updates per seed. The six arms include GDSC2 only, CTRPv2 only, pooled sampling, balanced sampling, balanced with expression only, and balanced with an added within-study, within-drug ranking loss. See the [paired comparisons](fixed_budget/tables/paired_comparison.csv) and [recorded run settings](fixed_budget/run/).

The [matched-step comparison](matched_steps/tables/paired_comparison.csv) separates exposure to a second study from extra updates. It compares 12 epochs of GDSC2 against six epochs of GDSC2 plus an equal number of CTRPv2 rows each epoch. Both use 3,192 updates per seed. A six-epoch GDSC2 run provides the original reference. The [metrics](matched_steps/tables/metrics.csv) include MAE and whole-list within-drug Spearman.

CCLE, gCSI and PRISM are fixed external tests. Results cover all test records, drugs absent from both candidate training pools, and exact drug–cell pairs absent from both pools. The common unseen-drug subgroup has only four CCLE drugs and two gCSI drugs, so its estimates are noisy. CTRPv2 is a training source here, including the 49 combination entries in the candidate pool. The matched-step results do not measure the effect of removing those entries.

## Reproduce

Use the [common setup](../README.md#common-setup), including the [encoder feature checksums](../encoders/frozen/feature_inputs.json). These runs reuse the neural-network implementation from the encoder experiments. They require the recorded feature metadata and the Morgan and expression inputs. Generating ChemBERTa embeddings is unnecessary for these runs.

```bash
scripts="$suite/scripts"
fixed="$project/results/multisource_20261208"
matched="$project/results/multisource_matched_budget_20261208"
mkdir -p "$fixed" "$matched" "$project/results/chemberta_frozen_20261208"
cp "$suite/encoders/frozen/feature_inputs.json" "$project/results/chemberta_frozen_20261208/"

python "$scripts/run_multisource.py" --project "$project" --output "$fixed/run"
python "$scripts/score_multisource.py" --project "$project" \
  --run "$fixed/run" --out "$fixed/tables"

python "$scripts/run_matched_budget.py" --project "$project" --output "$matched/run"
# Reuse only the six-epoch GDSC2 arm in the matched-step comparison.
mkdir -p "$fixed/gdsc2_reference"
ln -s "$fixed/run/gdsc2_morgan" "$fixed/gdsc2_reference/gdsc2_morgan"
python "$scripts/score_matched_budget.py" --project "$project" --run "$matched/run" \
  --extra-runs "$fixed/gdsc2_reference" --out "$matched/tables"
```

The scorers use both the ensemble CSV and the saved per-seed NPZ for each arm. If the per-seed files are unavailable in the team handoff, rerun training to regenerate them. The aggregate rows can appear in a different order when arms are supplied as extra runs.
