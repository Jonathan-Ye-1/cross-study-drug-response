# ChemBERTa and MoLFormer

The frozen ChemBERTa regression, final-layer fine-tuning, pairwise ranking objective, and same-parameter-count conditioning test are separate pilots with their own selection procedures. Their [frozen](frozen/comparison_vs_lightgbm.csv), [fine-tuned](finetuned/comparison_finetuned.csv), [ranking](ranking/comparison_ranking.csv), and [conditioning](interaction/conditioned/comparison_conditioned.csv) summaries give the relevant comparisons under each procedure.

For the main representation comparison, all five variants use 978 cell-expression features and a small AAC predictor. Drug inputs are a zero vector, Morgan fingerprints, Morgan projected to 384 dimensions, frozen 384-dimensional ChemBERTa, or frozen 768-dimensional MoLFormer. The run selects epochs using three whole-drug holdout folds within the original GDSC2 training set, then refits on all 68,064 original training records with seeds 42, 43, and 44. Report the mean of the three predictions per record. The full settings and chosen epochs are recorded under [ablation](ablation/).

The [paired scores](ablation/tables/paired_comparison.csv) compare performance on matched drugs. The [seed scores](ablation/tables/model_metrics_by_seed.csv) and [source validation](ablation/tables/inner_validation.csv) document training variability and selection. For the final CTRPv2 groups, use the [corrected single-agent and combination table](ablation/tables/ctrpv2_final_unseen_groups.csv). The [similarity summary](ablation/tables/unseen_similarity_summary.csv) groups each study's unseen drugs by maximum Morgan Tanimoto similarity to a GDSC2 training drug. The exploratory PRISM Morgan-minus-expression gain was largest in the highest-similarity third (+0.011 Spearman).

## Generate embeddings and train

Use the [common setup](../README.md#common-setup). Use saved embeddings from the team if available, or regenerate them from the pinned checkpoints recorded in [ChemBERTa metadata](frozen/embeddings/run.json) and [MoLFormer metadata](ablation/molformer_embeddings/run.json). Use the full pinned local snapshot for MoLFormer because the encoder loads the model implementation shipped with that revision.

```bash
scripts="$suite/scripts"
frozen="$project/results/chemberta_frozen_20261208"
ablation="$project/results/chemberta_night_20261208"
chem_revision=ed8a5374f2024ec8da53760af91a33fb8f6a15ff
mol_revision=7b12d946c181a37f6012b9dc3b002275de070314

chem_snapshot=$(hf download DeepChem/ChemBERTa-77M-MLM --revision "$chem_revision" \
  --include '*.json' 'pytorch_model.bin' 'merges.txt')
mol_snapshot=$(hf download ibm-research/MoLFormer-XL-both-10pct --revision "$mol_revision" \
  --include '*.json' '*.py' 'model.safetensors')
mkdir -p "$frozen" "$ablation" "$project/results/chemberta_prepared"
cp "$suite/encoders/frozen/feature_inputs.json" "$frozen/"
ln -s "$chem_snapshot" "$project/results/chemberta_prepared/model_snapshot"
python - "$mol_revision" "$mol_snapshot" "$ablation/molformer_snapshot.json" <<'PY'
import json
from pathlib import Path
import sys

revision, snapshot, output = sys.argv[1:]
Path(output).write_text(json.dumps({
    "model": "ibm-research/MoLFormer-XL-both-10pct",
    "revision": revision,
    "snapshot": snapshot,
}) + "\n")
PY
python "$scripts/prepare_chemberta_drugs.py" --project "$project" --snapshot "$chem_snapshot" \
  --output "$frozen/embeddings" --targets CCLE gCSI CTRPv2 PRISM
python "$scripts/prepare_molformer.py" --project "$project" \
  --snapshot-info "$ablation/molformer_snapshot.json" --output "$ablation/molformer_embeddings"

features="$project/data/a_exp2_features_20261208/cell_lincs978_log2cpm.parquet"
repeat="$project/results/chemberta_frozen_repeat"
python "$scripts/train_chemberta_regressor.py" --project "$project" \
  --embeddings "$frozen/embeddings/chemberta_drug_embeddings.npz" --cell-features "$features" \
  --targets CCLE gCSI CTRPv2 PRISM --output "$repeat"
cp "$repeat/"*.pt "$repeat/"*.csv "$repeat/run.json" "$frozen/"
python "$scripts/score_chemberta_comparison.py" --project "$project" --run "$frozen"

python "$scripts/run_ablation.py" --project "$project" --output "$ablation/core"
python "$scripts/run_ablation.py" --project "$project" --models morgan384 --output "$ablation/morgan384"
python "$scripts/run_ablation.py" --project "$project" --models molformer \
  --molformer-cache "$ablation/molformer_embeddings/molformer_embeddings.npz" --output "$ablation/molformer"
python "$scripts/summarize_ablation.py" --project "$project" --core "$ablation/core" \
  --optional "$ablation/morgan384" "$ablation/molformer" --output "$ablation/tables"
mkdir -p "$ablation/predictions"
ln -s "$ablation/core/cell_only" "$ablation/predictions/cell_only"
ln -s "$ablation/core/morgan" "$ablation/predictions/morgan"
```

The last two links make the core predictions available to the top-10% scorer using the team handoff layout. A fresh workspace avoids replacing completed runs.

## Reproduce the ChemBERTa pilots

Use the frozen regressor saved by the preceding commands. Each variant trains in a fresh output directory. Score each pilot under its own model-selection procedure.

```bash
tuned="$project/results/chemberta_finetuned_repeat"
python "$scripts/finetune_chemberta.py" --project "$project" --output "$tuned" --epochs 3
python "$scripts/score_finetuned.py" --project "$project" --run "$tuned"

ranked="$project/results/chemberta_ranking_repeat"
python "$scripts/train_chemberta_ranking.py" --project "$project" \
  --embeddings "$frozen/embeddings/chemberta_drug_embeddings.npz" --cell-features "$features" \
  --targets CCLE gCSI CTRPv2 PRISM --output "$ranked"
python "$scripts/score_ranking.py" --project "$project" --run "$ranked"

concat="$project/results/chemberta_concat_repeat"
conditioned="$project/results/chemberta_conditioned_repeat"
python "$scripts/train_chemberta_interaction.py" --project "$project" --architecture concat --output "$concat"
python "$scripts/train_chemberta_interaction.py" --project "$project" --architecture conditioned --output "$conditioned"
python "$scripts/score_interaction.py" --project "$project" --run "$conditioned" --concat "$concat"
```
