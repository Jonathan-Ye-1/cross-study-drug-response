# Experiment contract: what A hands over and the points still to agree

Status: draft, 2026-11-29. The split, the prediction format and the scoring belong to C's evaluation workflow; this file only records what A delivers into it and the open decisions. Items marked ⏳ need the whole team.

## 1. Prediction target ⏳ (whole team)

- A delivers two tables, so either choice works: `exp2_aac.csv.gz` (endpoint `aac`, unit `fraction_0_1`) and `exp2_ln_ic50.csv.gz` (endpoint `ln_ic50`, unit `ln(uM)`).
- A's suggestion is **AAC**. Range 0-1, **higher = more sensitive** (area *above* the dose-response curve). The review and the reference implementation use AUDRC (area *under* the curve): AUDRC = 1 − AAC on the same scale, so its direction is opposite. Write the direction into every table and figure.
- Why: only 28% of GDSC2 pairs have an IC50 inside the tested dose range, 25% are extrapolations and 46% have no IC50, and whether IC50 is missing depends on the response itself (insensitive pairs have none). Cost: no cell-by-cell comparison with the review's GDSC1 ln(IC50) table, only a qualitative one.

## 2. What A delivers

| file | content |
|---|---|
| `processed/exp2_table/exp2_aac.csv.gz` | 1,106,232 records (GDSC2, CTRPv2, PRISM, gCSI, CCLE) |
| `processed/exp2_table/exp2_ln_ic50.csv.gz` | 840,302 records with a finite IC50; column `ic50_in_range` |
| `processed/exp2_features/cell_lincs978_log2cpm.parquet`, `drug_morgan1024.parquet` | tree-model features, keyed by `cell_id` / `drug_id` |
| `processed/pretraining/tdc_gdsc_inventory.csv` | TDC GDSC1 + GDSC2 drug / cell pairs in project IDs, 191,206 pairs (see 4) |
| `logs/exp2_exposure_groups.csv` | size of the four seen / unseen groups per target study, GDSC2 as source |

Rules for the tables:
- `record_id` = `<dataset>:<cell_id>:<drug_id>`, unique and stable across rebuilds. `cell_id` = DepMap ModelID, `drug_id` = DRUG_KEY.
- One row per study × cell × drug (replicates merged by median, count in `n_rep`). Missing responses are excluded, never imputed. ±inf IC50 fits are excluded from the ln(IC50) table; 1,821 extrapolated values above 1 mol/L are kept as they are (filter with `ic50_in_range`).
- Optional columns: `smiles`, `cell_description` (one sentence; uses MODEL_ID when the name is missing; about 40% contain commas, so quote them in any CSV-like prompt file), `cancer_type` (lineage), `drug_name`, `n_rep`, `ic50_in_range`.
- No per-pair feature columns: at 2,002 features per row, GDSC2 + PRISM alone would be about 8 GB. Tree features are joined by ID.

## 3. Split and scoring

- One split for everybody, frozen by C before any prediction. A does not publish its own split; `splits/` in this folder is A's internal check only and is not part of the handoff.
- A's LightGBM reads C's frozen split and predicts every frozen target ID (`scripts/lgbm_on_manifest.py`).
- Group sizes are very uneven (`logs/exp2_exposure_groups.csv`, computed with all GDSC2 cells and drugs as "seen"; the final split holds some out, so shares shift slightly): new-drug records are 87% of CTRPv2 and 93% of PRISM, while small groups exist (CCLE "seen drug, new cell" 1,629 records; NCI60 952, if NCI60 is added). Report n with every score; groups below about 1,000 records get descriptive statistics only.
- Suggested additions to the scoring, from the review: mean per-drug Spearman and the share of drugs with per-drug Spearman > 0.5, and a `drug_mean` baseline (training-set mean of the drug). `scripts/evaluate.py` computes them and can be reused.

## 4. Pretraining exposure

- TxGemma was trained on TDC tasks, including drug response on GDSC1 and GDSC2. Per-record training membership is not published, so the inventory lists **every** pair in TDC's two GDSC files (Harvard Dataverse file IDs 4165726, 4165727): an upper bound.
- Mapping: drugs by structure first (InChIKey block), then by name; cell lines by the project's own mapping first, then by name. 164 of 208 GDSC1 drugs and 134 of 137 GDSC2 drugs; 952 of 958 and 802 of 805 cell lines. 191,206 unique pairs. Unmatched names: `logs/pretraining_unmatched.csv` (mostly coded compounds without a public structure, and Cetuximab, an antibody).
- A matched record may have been seen in pretraining; an unmatched record has **unknown** exposure, not "unseen".
- Documented share of pairs per study: GDSC2 77%, gCSI 55%, CCLE 42%, CTRPv2 13%, PRISM 7%.

## 5. Open points ⏳

| point | options |
|---|---|
| target | AAC (suggested) or ln(IC50) |
| TxGemma outputs that cannot be parsed | (a) drop those records for every model, (b) retry a fixed number of times, then drop, (c) allow missing predictions in scoring and report the count. Whatever is chosen, report the failure rate per run and compare models on the same records |
| 5% adaptation cells | select them once, with one function, before any prediction, so the linear correction and LoRA adaptation use the same cells |
| metrics for the 5% adaptation experiment | a global linear correction y = a·pred + b cannot change any Spearman (global or per drug), only MAE and R². In A's check, adding a per-drug offset raised global Spearman from 0.12-0.23 to 0.65-0.79 but left per-drug Spearman unchanged. Decide which metrics the adaptation results are reported with, whether a per-drug correction is a second baseline, and whether the comparison table gets per-drug metrics and the drug-mean baseline |
