# Direct numeric TxGemma and Qwen AAC comparison

These two supplementary runs used the same 68,064 GDSC2 training pairs, 16,400 source validation pairs, and frozen external test sets as the original GDSC2 LoRA generation run. Each prompt provided the drug SMILES and a cell-line description. All three models returned valid AAC predictions for all 9,948 CCLE and 11,192 gCSI test pairs. Higher AAC indicates greater sensitivity.

- **Direct numeric TxGemma** starts from TxGemma-2B Predict and trains LoRA alongside a sigmoid regression head using mean squared error on AAC. It reads the last nonpadding prompt token and outputs a number between zero and one.
- **Qwen3-1.7B** starts from Qwen and trains LoRA with the original AAC integer-text task. The raw prompt is passed without a chat or thinking template. At inference, greedy decoding generates the integer and the runner divides it by 1,000.

Both runs use one epoch (8,508 optimizer steps), seed 42, a microbatch of two, effective batch size eight, learning rate 5 × 10⁻⁵, and LoRA rank eight. The [TxGemma config](txgemma_scalar_config.json) and [Qwen config](qwen_config.json) record pinned model revisions and input SHA-256 hashes.

## Report results

| Study | Model | MAE ↓ | Mean within-drug Spearman ↑ | Top 10% recovery ↑ | Within-drug tie rate ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| CCLE | Original GDSC2-tuned TxGemma generation | 0.1533 | 0.0464 | 17.9% | 42.1% |
| CCLE | Direct numeric TxGemma | 0.1486 | 0.0997 | 22.2% | 0.0% |
| CCLE | Qwen generation | 0.1528 | 0.0341 | 14.6% | 83.7% |
| gCSI | Original GDSC2-tuned TxGemma generation | 0.1477 | 0.1358 | 20.1% | 41.9% |
| gCSI | Direct numeric TxGemma | 0.1355 | 0.0984 | 21.0% | 0.0% |
| gCSI | Qwen generation | 0.1485 | 0.0965 | 15.0% | 70.5% |

The direct numeric variant essentially eliminated ties. On CCLE it improved within-drug Spearman by 0.053 (95% drug-bootstrap interval 0.013 to 0.097) and top 10% recovery by 4.2 percentage points (0.7 to 7.8). On gCSI, both ranking differences had intervals that included zero. Record-level MAE was lower in both studies. The numeric run changes the training objective and output together, so the comparison does not isolate either change.

Qwen had lower ranking and recovery point estimates in both studies. The paired gCSI intervals for those two metrics were below zero. Qwen predicted a constant within 3 of 23 CCLE drugs and 11 of 42 gCSI drugs, which are excluded from its mean Spearman. The paired Spearman intervals use only drugs with defined ranks for both models.

The [summary CSV](comparison.csv) lists coverage and the number of drugs included in each mean. The [paired differences](paired_differences.csv) compare each new run to the original GDSC2-tuned generation run using 10,000 bootstrap resamples of drugs. Summary MAE weights records equally, while the paired MAE difference weights drugs equally. The tie rate counts equally predicted cell pairs among pairs with different measured AAC for the same drug. For top 10% recovery, the scorer selects the ceiling of 10% of the cells for each drug and assigns fractional credit at a tied cutoff.

## Reproduce training and scoring

Run from the repository root on an Apple Silicon Mac with PyTorch MPS. Follow the [original environment and TxGemma download instructions](../../README.md#reproduce-the-run). The numeric runner reads the pinned TxGemma snapshot from the standard `~/.cache/huggingface/hub` path. The runs used Python 3.13.18, NumPy 2.5.5, pandas 2.3.3, PyTorch 2.10.0, Transformers 4.57.6, PEFT 0.18.1, Accelerate 1.12.0, and Hugging Face Hub 0.36.2.

Set `project` to the absolute path of the team data workspace. It needs `data/exp2_aac.csv.gz` and the candidate AAC manifests under `splits/candidate_aac/`. The Qwen runner also reads `results/gdsc2-ccle-aac-full/run.json` to validate the frozen input release. Use the completed original run from the team handoff, or reproduce it using the linked guide. The two held-out studies are used for prediction and scoring only.

```bash
project=/absolute/path/to/team-workspace
suite=B_txgemma/followups/aac_model_comparison
export PYTHONPATH="$PWD/B_txgemma"

qwen_snapshot=$(hf download Qwen/Qwen3-1.7B \
  --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
  --include '*.safetensors' '*.json' 'merges.txt')

caffeinate -i python -u "$suite/run_scalar_aac.py" --project "$project" \
  --output "$project/results/txgemma_scalar_aac_20261209" \
  --batch-size 2 --prediction-batch-size 4

caffeinate -i python -u "$suite/run_qwen_aac.py" --project "$project" \
  --output "$project/results/qwen3_1p7b_aac_generation" \
  --snapshot "$qwen_snapshot" --batch-size 2
```

To recompute the tables without retraining, put the team handoff predictions in the following locations. The numeric and Qwen packages each contain `CCLE_predictions.csv` and `gCSI_predictions.csv`. Copy those files to the corresponding output names below. For Qwen, also copy the package's `run_config.json` to `run.json` in the Qwen output directory.

| Run | Files under `$project/results/` |
| --- | --- |
| Original TxGemma generation | `gdsc2-ccle-aac-full/tuned_ccle_test.jsonl`, `gdsc2-gcsi-aac/tuned_gcsi_test.jsonl` |
| Direct numeric TxGemma | `txgemma_scalar_aac_20261209/scalar_CCLE_test.csv`, `txgemma_scalar_aac_20261209/scalar_gCSI_test.csv` |
| Qwen generation | `qwen3_1p7b_aac_generation/qwen_CCLE_test.csv`, `qwen3_1p7b_aac_generation/qwen_gCSI_test.csv`, `qwen3_1p7b_aac_generation/run.json` |

Use a fresh directory for `--output`. The scorer checks exact test IDs and compares the models on shared valid predictions.

```bash
python "$suite/score_aac_outputs.py" --project "$project" \
  --qwen "$project/results/qwen3_1p7b_aac_generation" \
  --output "$project/results/aac_model_comparison_reproduced"
```
