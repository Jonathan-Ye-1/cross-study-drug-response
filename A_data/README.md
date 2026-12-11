# Member A: data and tree-model baselines

Everything here can be rebuilt from scratch with the commands in "Rebuild". Large data files (`processed/`, `results/exp1_preds/`) are shared through Google Drive, not Git; `raw/` is downloaded again with the commands below. What A hands over and the open team decisions: `CONTRACT.md`. Python packages: `requirements.txt`.

## Folder layout

```
A_data/
  raw/candle/      Xia et al. 2022 processed data (ANL CANDLE FTP, Pilot1/combo)
  raw/zenodo/      PharmacoSets + DepMap files (Zenodo record 21990477, CC-BY-4.0)
  raw/tdc/         TDC drug-response files gdsc1.pkl, gdsc2.pkl (Harvard Dataverse 4165726, 4165727)
  processed/
    exp1_dose/       experiment 1: one parquet per study (dose-level growth)
    exp1_features/   experiment 1: cell / drug feature tables (author's files)
    pset_csv/        raw CSV exports of each PharmacoSet (from R)
    exp2_response/   experiment 2: one parquet per study (cell-drug pair level)
    exp2_features/   experiment 2: expression, drug table, fingerprints, cell table
    exp2_table/      experiment 2: modeling tables handed to C (one per endpoint)
    pretraining/     TDC GDSC drug / cell pairs in project IDs
  results/         experiment 1 baselines, experiment 2 preliminary check, consistency
  logs/            row counts at every step, metric audit, overlap tables, download checks
  scripts/         all code (Python 3.13, R 4.6.2 + PharmacoGx 3.16.0)
  figures/         slide figures
```

Python packages: `requirements.txt` (pandas 2.3.2, numpy 2.2.6, pyarrow 24.0.0, scikit-learn 1.6.1, lightgbm 4.7.0, catboost 1.2.10, rdkit 2026.09.2, matplotlib 3.11.0, ai4clinic 0.1.2).
Only pandas + pyarrow are needed to read the data files.

## Experiment 1: Xia et al. 2022 replication (dose-level growth)

**`processed/exp1_dose/<STUDY>.parquet`**, STUDY in CTRP, GDSC, CCLE, gCSI

| column | meaning |
|---|---|
| STUDY | source study |
| CELL_ID | cell line ID used by the authors (e.g. `CCLE.22RV1`), joins `cell_lincs1000.parquet` |
| DRUG_ID | drug ID used by the authors (e.g. `CTRP.1`), joins `drug_pfp1024.parquet` / `drug_dragon7.parquet` |
| LOG_CONC | log10 molar concentration |
| GROWTH | rescaled growth, -100 to 300 (100 = no effect, < 0 = cell killing). **Prediction target.** |

**`processed/exp1_features/`**
- `cell_lincs1000.parquet`: 15,198 samples × 942 LINCS genes, ComBat batch-corrected (author's file).
- `drug_pfp1024.parquet`: 1,801 drugs × 1,024-bit path fingerprint (Dragon 7).
- `drug_dragon7.parquet`: 1,801 drugs × 5,270 Dragon 7 descriptors (optional; contains NaN).

Row counts match Xia Table 1 exactly (`logs/exp1_counts.csv`).

## Experiment 2: new studies, shared IDs (cell-drug pair level)

**`processed/exp2_response/<STUDY>.parquet`**, STUDY in PRISM, CTRPv2, NCI60, GDSC2, gCSI, CCLE

| study | cell-drug pairs | cells | drugs | pairs with IC50 inside tested range |
|---|---|---|---|---|
| PRISM | 642,321 | 476 | 1,432 | 382,551 (59.6%) |
| CTRPv2 | 357,125 | 821 | 543 | 304,234 (85.2%) |
| NCI60 | 2,408,549 | 69 | 57,174 | 1,207,906 (50.2%) |
| GDSC2 | 84,464 | 615 | 163 | 23,962 (28.4%) |
| gCSI | 11,839 | 527 | 42 | 5,968 (50.4%) |
| CCLE | 10,483 | 473 | 23 | 3,479 (33.2%) |

Totals: 58,328 drugs, 969 cell lines. Shared drugs / cells between every pair of studies: `logs/exp2_overlap.csv` (e.g. GDSC2 ∩ CTRPv2 = 69 drugs, 497 cells; GDSC2 ∩ PRISM = 101 drugs, 308 cells).

Study notes:
- GDSC2: 36 of 190 drugs have no SMILES in the PSet (mostly coded compounds such as `ERK_2440`). 9 of them (e.g. Talazoparib, Alpelisib, Dinaciclib) share a name with another study and get its structure through DRUG_KEY; the other 27 are dropped (163 drugs kept). Only 615 of 808 cell lines have DepMap RNA-seq.
- CCLE: the PSet repeats each fitted curve once per dose point; exact duplicate rows are removed, so N_REP = 1. The tested range is taken from the CCLE design (8 doses, 0.0025-8 µM) because the PSet has no per-experiment doses.
- NCI60: only rows measured in molar units are kept (0.9% of rows use other units and are dropped). Only 69 of the 163 NCI-60 cell keys reach the final table: many are non-human or retired lines (P388, CHO, the `_H_Fine` glioma series), and 11 well-known lines (e.g. COLO 205, DU 145, MOLT-4) map to DepMap but have no RNA-seq in this DepMap release.
- Drug matching ignores 17 names that label more than two different structures (library labels such as NCI-60's "ROCHE KINASE SET", 210 compounds); before this fix those compounds were merged into one PRISM drug.

| column | meaning |
|---|---|
| STUDY | source study |
| MODEL_ID | DepMap ModelID (e.g. `ACH-000001`), shared across studies, joins expression and `cells.parquet` |
| DRUG_KEY | shared drug ID across studies (`IK_` + InChIKey first 14 chars, or `NM_` + cleaned name) |
| AAC | area above the dose-response curve, PharmacoGx recomputed, **rescaled to 0-1** in every study (higher = more sensitive) |
| LN_IC50_UM | natural log of PharmacoGx recomputed IC50 in µM (±inf from failed fits set to NaN) |
| IC50_IN_RANGE | True if that IC50 lies inside the tested dose range (otherwise it is an extrapolation) |
| LN_GI50_UM | NCI-60 only: ln(GI50 in µM), set only when GI50 is inside the tested range |
| N_REP | number of replicate experiments merged (median) |

**`processed/exp2_features/`**
- `cell_lincs978_log2cpm.parquet`: 1,478 DepMap cell lines × 978 LINCS landmark genes, log2(CPM + 1). CPM uses the full library size; 19 old LINCS symbols were mapped to current HGNC names; 16 cell lines with two RNA profiles were averaged.
- `drugs.parquet`: DRUG_KEY, NAME, canonical SMILES (RDKit), InChIKey, LOCAL_IDS (IDs in each study), STUDIES, N_DISTINCT_SMILES (> 1 when stereoisomers or salts were merged by the InChIKey block, e.g. doxorubicin + epirubicin; only one SMILES is kept).
- `drug_morgan1024.parquet`: 1,024-bit Morgan fingerprint, radius 2, per DRUG_KEY.
- `cells.parquet`: MODEL_ID, name, lineage, disease, subtype, STUDIES, **DESCRIPTION** (one-sentence text for the TxGemma prompt).

## Experiment-2 modeling tables (handed to C) and pretraining inventory

`scripts/export_table.py` writes one prepared table per endpoint to `processed/exp2_table/`:

| file | records | endpoint / unit |
|---|---|---|
| `exp2_aac.csv.gz` | 1,106,232 | `aac` / `fraction_0_1` (higher = more sensitive) |
| `exp2_ln_ic50.csv.gz` | 840,302 | `ln_ic50` / `ln(uM)`, finite IC50 only, `ic50_in_range` flag |

Required columns `record_id, dataset, cell_id, drug_id, endpoint, unit, value`; optional `smiles, cell_description, cancer_type, drug_name, n_rep, ic50_in_range`. `record_id = <dataset>:<cell_id>:<drug_id>` is unique and stable across rebuilds. Studies: GDSC2 (source) + CTRPv2, PRISM, gCSI, CCLE. Features are not repeated per pair (that would be about 8 GB); `scripts/lgbm_on_manifest.py` joins them by ID, trains on C's frozen source split and predicts every frozen target ID. Group sizes per target: `logs/exp2_exposure_groups.csv`.

`scripts/build_pretraining_inventory.py` maps every drug / cell pair in TDC's GDSC1 and GDSC2 drug-response files (Harvard Dataverse 4165726, 4165727) to project IDs: `processed/pretraining/tdc_gdsc_inventory.csv` (191,206 pairs; summary and unmatched names in `logs/`). It is an upper bound of what TxGemma may have seen; unmatched records have unknown exposure.

The split is frozen by C. `scripts/make_splits.py`, `scripts/exp2_lgbm.py` and `scripts/evaluate.py` are A's internal preliminary check (results in `results/exp2_metrics.csv`, `results/exp2_baselines.csv`); their split is not part of the handoff. `evaluate.py` adds per-drug metrics (`ai4clinic.metrics.corr4drug`, as in the review) and `drug_mean` / `global_mean` baselines. Cross-study AAC agreement (incl. NCI60): `scripts/consistency.py` → `results/exp2_consistency.csv`, `figures/fig4_consistency.png`.

## How IDs were matched

- **Cell lines → DepMap ModelID**: PRISM has `depmap_id`, CCLE has `CCLE.depMapID`. CTRPv2, NCI-60, GDSC2 and gCSI use the Cellosaurus accession, matched to `sample_info.csv` RRID; if missing, the stripped cell line name is used.
- **Drugs → DRUG_KEY**: union-find over two rules, applied across all studies. Same InChIKey connectivity block (first 14 characters, ignores salts/stereo), **or** same cleaned name (upper case, letters and digits only; names shorter than 4 characters and NSC numbers are not used). When an InChIKey is missing it is computed from the SMILES with RDKit.
- Pairs whose drug has no parsable SMILES or whose cell line has no RNA-seq are removed; counts at every step are in `logs/exp2_counts.csv`.

## Response metric: why the team chose AAC

How often IC50 lies inside the tested dose range (CTRPv2, PRISM, NCI-60 rows: raw-row audit in `logs/metric_audit.csv`; GDSC2, gCSI, CCLE rows: pair level, from `IC50_IN_RANGE` in `logs/exp2_counts.csv`):

| study | IC50 finite | IC50 inside tested range | AAC finite |
|---|---|---|---|
| CTRPv2 | 97.5% | 84.9% | 100% |
| PRISM | 64.9% | ~57% (range assumed 0.0006-10 µM) | 100% |
| NCI-60 | 70.7% | 55.0% | 99% |
| GDSC2 | 49.0% | 28.4% (pair level) | 99.6% |
| gCSI | 64.2% | 50.4% (pair level) | 99.9% |
| CCLE | 48.3% | 33.2% (pair level) | 100% |

Suggestion: use **AAC** for cross-study experiments. **GDSC2 ln(IC50) is inside the tested range for only 28% of pairs**; if ln(IC50) is kept as the TxGemma target, either train on `IC50_IN_RANGE == True` only or report both. Of the other GDSC2 pairs, 25% have an IC50 outside the tested range (extrapolated from the fitted curve, median about 24 µM) and 46% have no IC50 at all (the curve never reaches 50%). The in-range pairs are the more sensitive ones (median AAC 0.24 vs 0.08 overall), so training only on them biases the model.

## Experiment 1 baseline results

`results/exp1_lgbm_matrix.csv`, `results/exp1_rf_matrix.csv`: R², MAE for every train → test cell, plus Xia's value and the difference.
`results/exp1_preds/<model>_<train>_to_<test>.parquet`: per-row predictions (CELL_ID, DRUG_ID, LOG_CONC, GROWTH, PRED, FOLD for the diagonal). The IDs carry a study prefix (`CTRP.xxx`, `GDSC.xxx`), so they never match across studies: do not use these files for seen/unseen analysis, use experiment 2 instead.

R², ours (Xia), rows = train, columns = test:

| LightGBM | CTRP | GDSC | CCLE | gCSI |
|---|---|---|---|---|
| CTRP | .65 (.67) | .22 (.25) | .55 (.56) | .49 (.54) |
| GDSC | .20 (.19) | .56 (.55) | .43 (.41) | .47 (.58) |
| CCLE | -.10 (-.01) | -.20 (-.03) | .70 (.60) | .31 (.26) |
| gCSI | -.21 (-.02) | -.23 (-.03) | .17 (.22) | .74 (.50) |

| Random Forest | CTRP | GDSC | CCLE | gCSI |
|---|---|---|---|---|
| CTRP | .64 (.30) | .22 (.15) | .56 (.45) | .42 (.17) |
| GDSC | .21 (.14) | .54 (.13) | .38 (.17) | .45 (.08) |
| CCLE | -.04 (-.03) | -.12 (-.11) | .71 (.17) | .36 (.32) |
| gCSI | -.27 (-.51) | -.25 (-.59) | .13 (-.09) | .79 (.25) |

- LightGBM reproduces Xia Table 5 closely (mean |difference| 0.03 on the CTRP and GDSC rows, 0.08 over all 16 cells).
- Our RF is clearly better than Xia's RF (Table 4; mean +0.16 off the diagonal) and on average equal to our LightGBM (mean difference -0.002). The pattern is the same as in the paper: models trained on the small studies (CCLE, gCSI) do not transfer to CTRP / GDSC, and the CCLE row matches Xia within 0.04.
- Settings check (`scripts/rf_param_check.py`, `results/rf_param_check.csv`; gCSI, 20k rows, 30 trees, same rows and folds for every setting). Xia used sklearn 0.22 defaults (all features at every split, leaves down to 1 sample); we use `max_features=0.33, min_samples_leaf=5`.

| setting | max_features | min_samples_leaf | gCSI 5-fold R² | gCSI → CCLE R² |
|---|---|---|---|---|
| ours | 0.33 | 5 | 0.767 | 0.154 |
| only leaf changed | 0.33 | 1 | 0.773 | 0.146 |
| only features changed | 1.0 | 5 | 0.763 | -0.098 |
| sklearn default (Xia) | 1.0 | 1 | 0.765 | -0.150 |

  Using all features at every split lowers the cross-study R² from 0.15 to -0.15 (Xia: -0.09), so `max_features` explains most of the off-diagonal gap. It does not change the within-study R² (0.77 in every setting), so the diagonal gap (ours 0.79 vs Xia 0.25 for gCSI) has another cause, possibly a different data version. This is one study at reduced size, not the full matrix.
- Xia's tables are images in the paper; values were read from Europe PMC (PMC8769697, files bbab356fx1/fx2.jpg). NCI60 rows/columns are not used.

**Robustness (LightGBM, `results/exp1_lgbm_robustness.csv`)**
- Seeds 0, 1, 2 at 200k rows (seed changes both the row sample and the model): the largest SD over the 16 cells is 0.048; for the CTRP and GDSC rows every SD is ≤ 0.03. The CCLE and gCSI rows vary more because those models see only 24 and 16 drugs.
- Rows per study (seed 0), CTRP and GDSC rows (CCLE and gCSI always use all their rows):

| train → test | 100k | 200k | 400k |
|---|---|---|---|
| CTRP → CTRP | .636 | .649 | .655 |
| CTRP → GDSC | .219 | .222 | .233 |
| CTRP → CCLE | .546 | .547 | .562 |
| CTRP → gCSI | .471 | .491 | .518 |
| GDSC → CTRP | .195 | .200 | .196 |
| GDSC → GDSC | .545 | .555 | .561 |
| GDSC → CCLE | .425 | .433 | .437 |
| GDSC → gCSI | .456 | .472 | .466 |

  Doubling the rows from 200k to 400k changes R² by at most +0.03 (CTRP → gCSI); every cell keeps its sign and ranking, so the 200k subsample does not change the conclusions. Using all 5.08M CTRP rows might add a few hundredths more for CTRP-trained models.

Settings: features = 942 genes + 1,024 PFP bits + LOG_CONC; each study subsampled to ≤ 200,000 rows (LightGBM) / ≤ 100,000 rows (RF), seed 0; diagonal = 5-fold GroupKFold by cell line; LightGBM trees = min(400, 4 × number of training drugs).

## Experiment 2 controls on the frozen split (2026-12-05)

Both run on C's frozen manifests (`candidate_aac/`), with the settings of `scripts/lgbm_on_manifest.py`.

- **Description-only control** (`scripts/lgbm_description_control.py`): LightGBM with the cell line described only by the four fields the TxGemma prompt description is built from (primary_disease, Subtype, lineage, primary_or_metastasis; 178 one-hot columns) plus the Morgan fingerprint. No gene expression, no cell-line name or ID. Best iteration 953.
- **Matched-pair reference** (`scripts/control_summary.py`): on test pairs that GDSC2 also measured and whose cell line was not in GDSC2 training, GDSC2's own AAC is scored against the target study's AAC, next to the models on the same pairs. Only drugs with at least 10 such pairs are used. This is a subset of the test set, not the whole of it.

`results/control_description_only_within_drug_spearman.csv` (mean within-drug Spearman):

| evaluation set | pairs | drugs | TxGemma GDSC2 LoRA | LightGBM, description fields | LightGBM, expression | GDSC2 vs target measurement |
|---|---|---|---|---|---|---|
| gCSI test, all pairs | 11,192 | 42 | 0.136 | 0.225 | 0.327 | |
| gCSI test, matched subset | 828 | 22 | 0.033 | 0.176 | 0.235 | 0.364 |
| CCLE test, all pairs | 9,948 | 23 | 0.046 | 0.193 | 0.263 | |
| CCLE test, matched subset | 724 | 12 | 0.034 | 0.160 | 0.241 | 0.321 |
| GDSC2 validation, held-out cell lines | 16,400 | 163 | | 0.234 | 0.241 | |

TxGemma columns use B's GDSC2 LoRA test predictions (`tuned_ccle_test.csv`, `tuned_gcsi_test.csv`).

## Experiment 2 extension: four target studies, drug-blind control, CatBoost (2026-12-08)

After the presentation the frozen-split comparison was extended to CTRPv2 and PRISM and to more models. Everything reads C's `candidate_aac/` manifests and trains on the same 68,064 GDSC2 records (16,400 validation records). Every test record of the four target studies has an expression row and a fingerprint row, so no record is dropped.

- **LightGBM on CTRPv2 and PRISM** (`scripts/lgbm_on_manifest.py`, unchanged): the GDSC2 model of the CCLE and gCSI deliveries, now predicting all four target studies. Refitting it gives the delivered CCLE and gCSI predictions back to within 1e-16 (best iteration 2983).
- **Drug-blind control** (`scripts/lgbm_drug_blind.py`): LightGBM with the same settings, trained on the 978 expression genes only. It gets no drug features, so it gives every drug the same ranking of cell lines. It measures how much of a within-drug ranking comes from general cell-line sensitivity. Best iteration 163.
- **CatBoost** (`scripts/catboost_on_manifest.py`): same inputs as LightGBM, RMSE loss, learning rate 0.05, `rsm` 0.3, Bernoulli subsample 0.8. Depth 6 and depth 8 were trained with early stopping on the validation records; depth 8 had the lower validation RMSE (0.0820 against 0.0827) and was kept. Both were still improving at the 3,000-iteration limit, so the model is not fully converged. No target-study label was used for any choice.
- **Summary** (`scripts/drug_blind_summary.py`): test records are grouped by `drug_seen` from C's manifest (whether the drug has GDSC2 training records). In CTRPv2, 49 of the 474 drugs without GDSC2 training records are fixed-ratio mixtures of two compounds (the name gives the ratio, e.g. "(1:1 mol/mol)"); at least 40 of them contain a GDSC2 training drug. They are not new drugs in the usual sense, so this group is also reported as 425 single agents and 49 combination entries. The other three studies have no such entries. Scoring rule as in C's `score_models.py`: a drug counts with at least 3 records and varying labels and predictions. The difference is model minus drug-blind control, with a 95% paired bootstrap interval over drugs (10,000 draws).

`results/control_drug_blind_within_drug_spearman.csv` (mean within-drug Spearman on the test records):

| study | drug group | drugs | test records | drug-blind | LightGBM | LightGBM − drug-blind | CatBoost | CatBoost − drug-blind |
|---|---|---|---|---|---|---|---|---|
| CCLE | all drugs | 23 | 9,948 | 0.187 | 0.263 | +0.076 (+0.017 to +0.146) | 0.269 | +0.082 (+0.021 to +0.154) |
| CCLE | drug in GDSC2 training | 12 | 5,069 | 0.220 | 0.346 | +0.126 (+0.021 to +0.246) | 0.365 | +0.145 (+0.040 to +0.265) |
| CCLE | drug not in GDSC2 training | 11 | 4,879 | 0.150 | 0.172 | +0.022 (−0.014 to +0.064) | 0.164 | +0.014 (−0.024 to +0.056) |
| gCSI | all drugs | 42 | 11,192 | 0.201 | 0.327 | +0.126 (+0.073 to +0.183) | 0.321 | +0.120 (+0.068 to +0.177) |
| gCSI | drug in GDSC2 training | 26 | 7,143 | 0.199 | 0.384 | +0.185 (+0.118 to +0.257) | 0.374 | +0.175 (+0.108 to +0.248) |
| gCSI | drug not in GDSC2 training | 16 | 4,049 | 0.204 | 0.233 | +0.030 (−0.035 to +0.104) | 0.235 | +0.032 (−0.026 to +0.097) |
| CTRPv2 | all drugs | 543 | 338,638 | 0.199 | 0.208 | +0.009 (−0.002 to +0.021) | 0.214 | +0.015 (+0.004 to +0.026) |
| CTRPv2 | drug in GDSC2 training | 69 | 45,001 | 0.256 | 0.372 | +0.116 (+0.078 to +0.158) | 0.376 | +0.120 (+0.081 to +0.160) |
| CTRPv2 | drug not in GDSC2 training | 474 | 293,637 | 0.190 | 0.184 | −0.006 (−0.016 to +0.005) | 0.190 | −0.000 (−0.010 to +0.010) |
| CTRPv2 | drug not in GDSC2 training, single agent | 425 | 259,817 | 0.185 | 0.158 | −0.027 (−0.035 to −0.019) | 0.165 | −0.019 (−0.027 to −0.012) |
| CTRPv2 | drug not in GDSC2 training, combination entry | 49 | 33,820 | 0.241 | 0.413 | +0.172 (+0.126 to +0.220) | 0.407 | +0.166 (+0.118 to +0.216) |
| PRISM | all drugs | 1,432 | 609,125 | 0.087 | 0.089 | +0.002 (−0.003 to +0.006) | 0.092 | +0.005 (+0.001 to +0.010) |
| PRISM | drug in GDSC2 training | 101 | 44,520 | 0.128 | 0.244 | +0.116 (+0.087 to +0.147) | 0.243 | +0.115 (+0.085 to +0.146) |
| PRISM | drug not in GDSC2 training | 1,331 | 564,605 | 0.084 | 0.077 | −0.007 (−0.011 to −0.003) | 0.081 | −0.003 (−0.007 to +0.001) |

- For drugs with GDSC2 training records, both models rank cell lines better than the drug-blind control in all four studies (about +0.12 to +0.19, every interval above zero).
- For drugs without GDSC2 training records, neither model is better than the control once the CTRPv2 combination entries are set apart: on the 425 CTRPv2 single agents and the 1,331 PRISM drugs both models are slightly below it, and in CCLE and gCSI the intervals include zero.
- The 49 CTRPv2 combination entries behave like drugs seen in training (about +0.17), as expected when one component is a training drug. Left in the new-drug group they hide the negative difference of the single agents (−0.006 for all 474).
- CatBoost and LightGBM are within 0.02 of each other in every row.
- The "all drugs" rows of CTRPv2 and PRISM are low because 87% and 93% of their test records belong to drugs without GDSC2 training records; report the two drug groups separately.
- One fixed split and one seed per model.

## Rebuild

```bash
cd A_data
scripts/dl_candle.sh drug_info combined_cl_metadata pan_drugs_dragon7_PFP.tsv pan_drugs_dragon7_descriptors.tsv combined_rnaseq_data_lincs1000_combat combined_single_response_agg rescaled_combined_single_drug_growth
scripts/dl_zenodo.sh GSE92742_Broad_LINCS_gene_info_delta_landmark.csv sample_info.csv OmicsProfiles.csv OmicsExpressionRNASeQCGeneCountProfile.csv PSet_PRISM.rds CTRPv2.1_PSet.rds NCI60-2026_PSet.rds GDSC2.rds PSet_gCSI2019.rds CCLE_PharmacoSet.RDS
scripts/install_r_pkgs.sh                       # R + PharmacoGx; macOS + Homebrew paths. Elsewhere: Rscript scripts/install_r_pkgs.R
python scripts/build_candle.py                  # experiment 1 tables
for s in PRISM:PSet_PRISM.rds CTRPv2:CTRPv2.1_PSet.rds NCI60:NCI60-2026_PSet.rds GDSC2:GDSC2.rds gCSI:PSet_gCSI2019.rds CCLE:CCLE_PharmacoSet.RDS; do
  Rscript scripts/export_pset.R raw/zenodo/${s#*:} processed/pset_csv/${s%%:*}; done
python scripts/audit_metrics.py
python scripts/build_expression.py
python scripts/build_exp2.py && python scripts/build_exp2_stage2.py
python scripts/exp1_baseline.py lgbm 200000
python scripts/exp1_baseline.py rf 100000
scripts/run_robustness.sh                       # LightGBM seeds 1-2 and 100k / 400k rows -> results/exp1_lgbm_robustness.csv
python scripts/make_figures.py                  # figures/fig1_r2_vs_xia, fig2_sample_size, fig3_exp2_overlap (.png)
python scripts/rf_param_check.py                # RF settings check on gCSI -> results/rf_param_check.csv
python scripts/consistency.py                   # cross-study AAC agreement -> fig4
python scripts/export_table.py                  # modeling tables -> processed/exp2_table/
mkdir -p raw/tdc && for p in gdsc1:4165726 gdsc2:4165727; do curl -sL "https://dataverse.harvard.edu/api/access/datafile/${p#*:}" -o raw/tdc/${p%%:*}.pkl; done
python scripts/build_pretraining_inventory.py   # -> processed/pretraining/tdc_gdsc_inventory.csv
python scripts/lgbm_on_manifest.py --data processed/exp2_table/exp2_aac.csv.gz --source-split <csv> --target-split <csv> --out <dir>
python scripts/lgbm_description_control.py --data processed/exp2_table/exp2_aac.csv.gz --source-split <source csv> --target-split <ccle csv> <gcsi csv> --out <control dir>
python scripts/control_summary.py --data processed/exp2_table/exp2_aac.csv.gz --splits <manifest dir> --lightgbm gCSI=<csv> CCLE=<csv> --control <control dir> \
    --txgemma gCSI=<csv> CCLE=<csv> --lightgbm-source <csv> --out results/control_description_only_within_drug_spearman.csv
# --lightgbm-source: run lgbm_on_manifest.py with the source split as --target-split; only its validation rows are read
python scripts/lgbm_drug_blind.py --data processed/exp2_table/exp2_aac.csv.gz --source-split <source csv> --target-split <ccle csv> <gcsi csv> <ctrpv2 csv> <prism csv> --out <blind dir>
python scripts/catboost_on_manifest.py --data processed/exp2_table/exp2_aac.csv.gz --source-split <source csv> --target-split <ccle csv> <gcsi csv> <ctrpv2 csv> <prism csv> --out <catboost dir>
python scripts/drug_blind_summary.py --data processed/exp2_table/exp2_aac.csv.gz --splits <manifest dir> --blind "<blind dir>/{study}/predictions.csv" \
    --model "LightGBM=<dir>/{study}.csv" --model "CatBoost=<catboost dir>/{study}/predictions.csv" --out results/control_drug_blind_within_drug_spearman.csv
# internal check only: make_splits.py --version v2, exp2_lgbm.py, evaluate.py --baselines, evaluate.py <preds>
# scripts/audit_metrics.py needs processed/pset_csv/ (902 MB, not in the Drive package): run the export_pset.R loop first
```
