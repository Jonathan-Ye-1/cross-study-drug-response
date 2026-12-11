# Extended AAC experiments

These follow-ups use the team's fixed AAC benchmark. The first two experiments use GDSC2 as the source study and CCLE, gCSI, CTRPv2 and PRISM as external tests. The multisource experiment uses CTRPv2 in the training pool and evaluates on CCLE, gCSI and PRISM. The test labels are used only for scoring.

## Results for the report

| Experiment | Main result | Results and reproduction |
| --- | --- | --- |
| ChemBERTa and MoLFormer | Under the matched three-seed protocol, PRISM unseen-drug Spearman was 0.103 with Morgan, 0.099 with expression alone, 0.090 with ChemBERTa, and 0.080 with MoLFormer. | [Encoder studies](encoders/README.md) |
| Multisource training | At equal optimizer steps, adding CTRPv2 moved mean within-drug Spearman by +0.017 on CCLE, −0.008 on gCSI, and −0.015 on PRISM. The paired interval was below zero for PRISM and included zero for CCLE and gCSI. | [Multisource and step-budget comparisons](multisource/README.md) |
| XGBoost top-10% screening | On the 1,331 PRISM unseen drugs, top-10% recovery was 14.53% with fingerprints, 14.75% with expression alone, and 13.32% for full LightGBM. Full LightGBM had higher whole-list Spearman than either top-10% ranker. | [Top-10% screening and fingerprint control](top10/README.md) |

Use the [final split CTRPv2 summary](encoders/ablation/tables/ctrpv2_final_unseen_groups.csv) when reporting novel single-agent or combination results. Its rows come from C's `C_AAC_final_20261209.zip` comparison table. Earlier ablation tables retain their original grouping, which combined 425 single agents and 49 combinations under unseen. Some combinations contain a drug the source training set had seen. Use the structure-similarity result as exploratory evidence for PRISM. These experiments reused external test cohorts analysed earlier, so the results are exploratory.

## Common setup

From the repository root, set `suite` to the absolute path of this directory and `project` to a separate team-data workspace with the layout below. These scripts share helpers in `scripts/` and use the historical output directory names for some inputs. Run the examples in the same shell after setting these variables.

```bash
suite="$PWD/B_txgemma/followups/extended_aac"
project=/absolute/path/to/team-data-workspace
export PYTHONPATH="$suite/scripts${PYTHONPATH:+:$PYTHONPATH}"
```

The runs used Python 3.13.18, NumPy 2.5.5, pandas 2.3.3 and PyArrow 26.0.1. The encoder and neural-network runs also used PyTorch 2.10.0 and Transformers 4.57.6. The screening runs used XGBoost 3.4.1 and OpenMP. The neural-network runners select Apple MPS when available and otherwise use CPU.

```text
<workspace parent>/
  A_LightGBM_AAC_GDSC2toCCLE_*.zip
  A_LightGBM_AAC_GDSC2togCSI_*.zip
  A_LightGBM_AAC_predictions_20261208*.zip
  C-XGBoost-ranking-handoff.zip
  <team-data-workspace>/
    data/exp2_aac.csv.gz
    data/a_exp2_features_20261208/cell_lincs978_log2cpm.parquet
    data/a_exp2_features_20261208/drug_morgan1024.parquet
    splits/candidate_aac/source_split.csv
    splits/candidate_aac/target_split_{CCLE,gCSI,CTRPv2,PRISM}.csv
    results/
```

The A archives above preserve the nested baseline layout read by the scorers. The older CCLE and gCSI ZIPs each contain `predictions.csv`. The outer December 8 archive contains the CTRPv2 and PRISM ZIPs, each with the same member name. The team also has a later consolidated LightGBM handoff. Scoring commands for XGBoost additionally take explicit paths to the corrected C package and A's expression-only LightGBM package.

The [feature checksums](encoders/frozen/feature_inputs.json) identify A's exact Parquet files. Dataset, manifests, individual predictions, encoder caches, weights and holdout ID lists are supplied by the team handoff. The scripts regenerate the holdouts using the recorded seeds. The tables published here contain aggregate scores.
