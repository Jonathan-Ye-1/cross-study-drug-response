# TxGemma AAC on Apple Silicon

This is the workflow used to compare the original and GDSC2 LoRA-tuned TxGemma-2B Predict on CCLE and gCSI. Both models use the same 9,948 CCLE test IDs and the same 11,192 gCSI test IDs. The tuned model also predicts 535 CCLE adaptation records. Training uses all 68,064 GDSC2 training records for one epoch, with 16,400 source validation records.

## Reproduce the run

Use native Python 3.13, the dependency versions in `requirements.txt`, and an Apple Silicon Mac with PyTorch MPS. Accept the model terms and authenticate once with Hugging Face.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r B_txgemma/requirements.txt
hf auth login
hf download google/txgemma-2b-predict \
  --revision 6b0eb81135ad9e73c9c18409c03e315a5a23a18f \
  --include '*.safetensors' '*.json' 'tokenizer.model'
```

Point `--project` at the directory containing the team-provided AAC table at `data/exp2_aac.csv.gz` and C's manifest files at `splits/candidate_aac/`. The manifest directory contains `run.json`, `source_split.csv`, and `target_split_CCLE.csv`. The [recorded run configuration](ccle_run_config.json) provides SHA-256 hashes for the exact input versions.

```bash
python B_txgemma/run_aac_ccle.py --project /path/to/drp-data --check
caffeinate -i python -u B_txgemma/run_aac_ccle.py --project /path/to/drp-data
```

The runner stores a checkpoint every 250 optimizer steps and resumes from the last complete checkpoint when restarted with the same inputs and configuration. It reads CCLE prompt features for inference and reserves the response labels for evaluation. TxGemma generates an integer from 0 to 1,000, which the runner divides by 1,000 to recover AAC. The pilot notebook uses the same encoding.

## Evaluate on gCSI

Use `splits/candidate_aac/target_split_gCSI.csv` and the GDSC2 adapter and run metadata from the completed CCLE workflow. The gCSI entry point checks that the data release, source split and model revision match that run. It applies both models to gCSI prompt features only and performs no training.

```bash
python B_txgemma/run_aac_gcsi.py --project /path/to/drp-data --check
caffeinate -i python -u B_txgemma/run_aac_gcsi.py --project /path/to/drp-data
```

The output directory `results/gdsc2-gcsi-aac/` contains both gCSI test prediction files and `run.json`. The [recorded gCSI run](gcsi_run.json) includes the target manifest and adapter checksums. Both prediction files contain 11,192 valid rows matched to the same test IDs.

The [follow-up experiments](followups/README.md) cover gCSI calibration inputs and target LoRA, plus small source-validation comparisons of target encoding and decoding.

## Score the predictions

The output directory `results/gdsc2-ccle-aac-full/` contains the original-model test predictions, the LoRA-model test and adaptation predictions, `run.json`, and the LoRA adapter. The private team handoff includes the five prediction files for CCLE and gCSI as CSVs with `record_id`, `prediction`, `status`, and `raw_output`, plus the run metadata.

Follow the [evaluation handoff](../docs/txgemma.md#evaluation-handoff) for one-to-one joins and common test IDs. Report coverage, out-of-range counts, overall and per-drug Spearman, and the four source-training exposure groups. Fit any CCLE calibration using only the 535 adaptation rows. Use the 9,948 test rows for scoring.
