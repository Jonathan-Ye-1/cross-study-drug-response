"""Compare standard and four-digit AAC targets on a matched source-only pilot."""

import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path

from huggingface_hub import snapshot_download
import numpy as np
import pandas as pd
from peft import LoraConfig, PeftModel, get_peft_model
import torch
from transformers import AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed

from run_aac_ccle import (
    AAC_SCALE, ACCUMULATION_STEPS, INFERENCE_BATCH, LORA_TARGETS, MAX_LENGTH,
    MAX_NEW_TOKENS, MODEL, REVISION, SEED, load_model, load_partitions,
    parse_prediction, prompt, save_json, sha256,
)


TRAIN_ROWS = 1000
VALIDATION_DRUGS = 30
VALIDATION_ROWS_PER_DRUG = 16
VARIANTS = ("standard", "four_digit")


def examples_for_pilot(source):
    train = source.loc[source.partition.eq("train")].sample(n=TRAIN_ROWS, random_state=SEED)
    validation = source.loc[source.partition.eq("validation")]
    eligible = validation.drug_id.value_counts().loc[lambda counts: counts >= VALIDATION_ROWS_PER_DRUG]
    drugs = eligible.sort_index().sample(n=VALIDATION_DRUGS, random_state=SEED).index
    validation = validation.loc[validation.drug_id.isin(drugs)].groupby("drug_id", sort=True).sample(
        n=VALIDATION_ROWS_PER_DRUG, random_state=SEED
    )
    return train, validation


def model_prompt(row, variant):
    text = prompt(row)
    if variant == "four_digit":
        text = text.removesuffix("\nAnswer:") + " Use exactly four digits, including leading zeros.\nAnswer:"
    return text


def encode(frame, tokenizer, variant):
    rows = list(frame.itertuples(index=False))
    values = [round(row.value * AAC_SCALE) for row in rows]
    targets = [f" {value:04d}" if variant == "four_digit" else f" {value}" for value in values]
    prefixes = tokenizer([model_prompt(row, variant) for row in rows]).input_ids
    answers = tokenizer(targets, add_special_tokens=False).input_ids
    examples = []
    for row, prefix, answer in zip(rows, prefixes, answers, strict=True):
        answer.append(tokenizer.eos_token_id)
        tokens = prefix + answer
        if len(tokens) > MAX_LENGTH:
            raise ValueError(f"{row.record_id} is over the token budget ({len(tokens)}).")
        examples.append({"input_ids": tokens, "attention_mask": [1] * len(tokens), "labels": [-100] * len(prefix) + answer})
    return examples


def train_variant(examples, tokenizer, snapshot, folder):
    adapter = folder / "adapter"
    if (adapter / "adapter_model.safetensors").is_file():
        return adapter
    tokenizer.padding_side = "right"
    set_seed(SEED)
    model = load_model(snapshot)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.05, target_modules=LORA_TARGETS,
    ), revision=REVISION)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(folder / "trainer"), learning_rate=5e-5, num_train_epochs=1,
            per_device_train_batch_size=1, gradient_accumulation_steps=ACCUMULATION_STEPS,
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            optim="adamw_torch", save_strategy="no", label_names=["labels"],
            logging_steps=25, logging_first_step=True, report_to="none", seed=SEED,
            dataloader_pin_memory=False, disable_tqdm=True,
        ),
        train_dataset=examples,
        data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100, pad_to_multiple_of=16),
    )
    if trainer.args.device.type != "mps":
        raise RuntimeError(f"Trainer selected {trainer.args.device} instead of MPS.")
    trainer.train()
    torch.mps.synchronize()
    expected_steps = len(examples) // ACCUMULATION_STEPS
    if trainer.state.global_step != expected_steps:
        raise RuntimeError(f"Expected {expected_steps} optimizer steps.")
    if not any(torch.count_nonzero(p.detach()).item() for name, p in model.named_parameters() if ".lora_B." in name):
        raise RuntimeError("LoRA weights did not update.")
    staging = folder / "adapter.pending"
    trainer.save_model(str(staging))
    save_json(folder / "training.json", {"optimizer_steps": trainer.state.global_step, "trainer_log": trainer.state.log_history})
    staging.rename(adapter)
    return adapter


@torch.inference_mode()
def predict_validation(validation, tokenizer, snapshot, adapter, variant, path):
    if path.exists():
        existing = pd.read_json(path, lines=True, dtype={"raw_output": str})
        if existing.record_id.tolist() != validation.record_id.tolist():
            raise ValueError(f"Saved {variant} predictions do not match the validation IDs.")
        return existing
    tokenizer.padding_side = "left"
    model = PeftModel.from_pretrained(load_model(snapshot), adapter, is_trainable=False).eval()
    rows = list(validation.itertuples(index=False))
    predictions = []
    for start in range(0, len(rows), INFERENCE_BATCH):
        batch = rows[start:start + INFERENCE_BATCH]
        inputs = tokenizer([model_prompt(row, variant) for row in batch], padding=True, return_tensors="pt").to("mps")
        outputs = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        suffix = tokenizer.batch_decode(outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        for row, raw in zip(batch, suffix, strict=True):
            value, status = parse_prediction(raw)
            predictions.append({"record_id": row.record_id, "prediction": value, "status": status, "raw_output": raw})
        if (start + len(batch)) % 120 == 0:
            print(f"{variant}: predicted {start + len(batch)}/{len(rows)} validation rows.", flush=True)
    staging = path.with_suffix(".jsonl.tmp")
    staging.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in predictions))
    staging.replace(path)
    return pd.DataFrame(predictions)


def pair_count(counts):
    return int((counts * (counts - 1) // 2).sum())


def compare(validation, predictions):
    scores = {}
    frame = validation.set_index("record_id")[["drug_id", "value"]].copy()
    for variant, prediction in predictions.items():
        rows = prediction.set_index("record_id", verify_integrity=True).reindex(frame.index)
        valid = rows.status.eq("valid")
        scores[variant] = {
            "coverage": dict(Counter(rows.status)),
            "valid_four_digit_outputs": int((valid & rows.raw_output.str.strip().str.fullmatch(r"[0-9]{4}")).sum()),
        }
        frame[variant] = rows.prediction.where(valid)

    paired = frame.dropna(subset=list(VARIANTS))
    if paired.empty:
        return {"paired_records": 0, "results": scores}
    drugs = [(drug, rows) for drug, rows in paired.groupby("drug_id") if rows.value.nunique() > 1]
    different_truth_pairs = pair_count(paired.groupby("drug_id").size()) - pair_count(paired.groupby(["drug_id", "value"]).size())
    correlations = {}
    for variant in VARIANTS:
        rank_correlations = [0.0 if group[variant].nunique() == 1 else float(group[variant].rank().corr(group.value.rank())) for _, group in drugs]
        correlations[variant] = np.array(rank_correlations)
        tied_pairs = pair_count(paired.groupby(["drug_id", variant]).size()) - pair_count(paired.groupby(["drug_id", variant, "value"]).size())
        error = paired[variant] - paired.value
        scores[variant].update({
            "mae": float(error.abs().mean()),
            "rmse": float(error.pow(2).mean() ** 0.5),
            "mean_per_drug_spearman": float(np.mean(rank_correlations)) if drugs else None,
            "same_drug_tie_rate_when_labels_differ": tied_pairs / different_truth_pairs if different_truth_pairs else None,
            "top_five_value_share": float(paired[variant].value_counts(normalize=True).head(5).sum()),
            "unique_values": int(paired[variant].nunique()),
            "drugs_with_constant_predictions": sum(group[variant].nunique() == 1 for _, group in drugs),
        })
    result = {"paired_records": len(paired), "paired_drugs": len(drugs), "results": scores}
    if drugs:
        drug_deltas = correlations["four_digit"] - correlations["standard"]
        sampled = np.random.default_rng(SEED).choice(drug_deltas, size=(3000, len(drugs)), replace=True).mean(axis=1)
        result["per_drug_spearman_delta_four_digit_minus_standard"] = float(drug_deltas.mean())
        result["descriptive_drug_bootstrap_interval_95"] = np.percentile(sampled, [2.5, 97.5]).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--check", action="store_true", help="Verify the fixed samples and tokenizer only.")
    args = parser.parse_args()
    project = args.project.resolve()
    source, _, spec = load_partitions(project)
    train, validation = examples_for_pilot(source)
    if set(train.cell_id) & set(validation.cell_id):
        raise ValueError("Source training and validation must hold out separate cell lines.")
    snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    examples = {variant: encode(train, tokenizer, variant) for variant in VARIANTS}
    validation_examples = {variant: encode(validation, tokenizer, variant) for variant in VARIANTS}
    maximums = {variant: max(len(row["input_ids"]) for row in examples[variant] + validation_examples[variant]) for variant in VARIANTS}
    print(f"Fixed samples: {len(train)} training, {len(validation)} validation, {validation.drug_id.nunique()} validation drugs. Maximum lengths: {maximums}", flush=True)
    if args.check:
        return
    if not torch.backends.mps.is_available():
        raise RuntimeError("An Apple MPS device is required.")

    output = project / "results/gdsc2-encoding-pilot"
    output.mkdir(parents=True, exist_ok=True)
    config = {
        "runner_sha256": sha256(Path(__file__)), "data_sha256": spec["table_sha256"],
        "source_manifest_sha256": spec["source_manifest_sha256"], "model": MODEL, "revision": REVISION,
        "seed": SEED, "train_rows": len(train), "validation_rows": len(validation), "validation_drugs": validation.drug_id.nunique(),
        "validation_rows_per_drug": VALIDATION_ROWS_PER_DRUG, "epochs": 1, "learning_rate": 5e-5,
        "generation": "greedy", "variants": list(VARIANTS),
    }
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = output / "run_config.json"
        if config_path.exists() and json.loads(config_path.read_text()) != config:
            raise ValueError("The encoding pilot configuration has changed.")
        save_json(config_path, config)
        for name, frame in (("training", train), ("validation", validation)):
            frame[["record_id", "drug_id", "cell_id"]].to_csv(output / f"{name}_ids.csv", index=False)
        predictions = {}
        for variant in VARIANTS:
            folder = output / variant
            folder.mkdir(exist_ok=True)
            print(f"Running {variant} training and validation.", flush=True)
            adapter = train_variant(examples[variant], tokenizer, snapshot, folder)
            torch.mps.empty_cache()
            predictions[variant] = predict_validation(validation, tokenizer, snapshot, adapter, variant, folder / "validation_predictions.jsonl")
            torch.mps.empty_cache()
        result = compare(validation, predictions)
        save_json(output / "metrics.json", result)
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
