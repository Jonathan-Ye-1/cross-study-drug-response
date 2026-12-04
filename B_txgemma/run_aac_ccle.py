"""Run the full GDSC2 to CCLE AAC comparison on Apple Silicon."""

import argparse
import fcntl
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from huggingface_hub import snapshot_download
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)


MODEL = "google/txgemma-2b-predict"
REVISION = "6b0eb81135ad9e73c9c18409c03e315a5a23a18f"
SEED = 42
AAC_SCALE = 1000
MAX_LENGTH = 768
MAX_NEW_TOKENS = 24
ACCUMULATION_STEPS = 8
INFERENCE_BATCH = 4
KEYS = ["record_id", "dataset", "cell_id", "drug_id", "endpoint", "unit"]
FEATURES = ["smiles", "cell_description"]
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
INTEGER = re.compile(r"[+-]?[0-9]+")


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_partitions(root):
    table = root / "data/exp2_aac.csv.gz"
    splits = root / "splits/candidate_aac"
    declaration = json.loads((splits / "run.json").read_text())
    table_hash = sha256(table)
    if declaration["input_sha256"] != table_hash:
        raise ValueError("The AAC table does not match the selected split release.")

    source_path = splits / "source_split.csv"
    target_path = splits / "target_split_CCLE.csv"
    source = pd.read_csv(source_path, dtype={key: "string" for key in KEYS})
    target = pd.read_csv(target_path, dtype={key: "string" for key in KEYS})
    for manifest, dataset, expected in (
        (source, "GDSC2", {"train": 68064, "validation": 16400}),
        (target, "CCLE", {"adaptation": 535, "test": 9948}),
    ):
        if manifest["partition"].value_counts().to_dict() != expected:
            raise ValueError(f"Unexpected partition sizes in {dataset}.")
        if manifest[KEYS + ["partition"]].isna().any().any() or not manifest.record_id.is_unique:
            raise ValueError(f"Invalid or duplicate manifest records in {dataset}.")
        if set(manifest.dataset) != {dataset} or set(manifest.endpoint) != {"aac"} or set(manifest.unit) != {"fraction_0_1"}:
            raise ValueError(f"Unexpected dataset, endpoint or unit in {dataset}.")
        if manifest.groupby("cell_id")["partition"].nunique().max() != 1:
            raise ValueError(f"A cell line overlaps partitions within {dataset}.")

    def load_records(manifest, dataset, columns):
        chunks = pd.read_csv(table, usecols=columns, chunksize=100_000)
        records = pd.concat([chunk.loc[chunk.dataset.eq(dataset)] for chunk in chunks], ignore_index=True)
        joined = manifest.merge(records, on=KEYS, validate="one_to_one", sort=False)
        if len(joined) != len(records) or len(joined) != len(manifest):
            raise ValueError(f"The {dataset} manifest does not match the data release.")
        if any(joined[column].fillna("").str.strip().eq("").any() for column in FEATURES):
            raise ValueError(f"Missing prompt inputs in {dataset}.")
        return joined

    source = load_records(source, "GDSC2", KEYS + FEATURES + ["value"])
    if not source.value.between(0, 1).all():
        raise ValueError("GDSC2 AAC labels must be between zero and one.")
    target = load_records(target, "CCLE", KEYS + FEATURES)
    metadata = {
        "source": "GDSC2",
        "target": "CCLE",
        "endpoint": "aac",
        "unit": "fraction_0_1",
        "model": MODEL,
        "revision": REVISION,
        "runner_sha256": sha256(Path(__file__)),
        "table_sha256": table_hash,
        "source_manifest_sha256": sha256(source_path),
        "target_manifest_sha256": sha256(target_path),
        "source_partitions": source.partition.value_counts().to_dict(),
        "target_partitions": target.partition.value_counts().to_dict(),
        "seed": SEED,
        "epochs": 1,
        "gradient_accumulation_steps": ACCUMULATION_STEPS,
        "max_length": MAX_LENGTH,
        "max_new_tokens": MAX_NEW_TOKENS,
        "learning_rate": 5e-5,
        "aac_integer_scale": AAC_SCALE,
        "inference_batch": INFERENCE_BATCH,
        "device": "mps",
        "torch_version": torch.__version__,
    }
    return source, target, metadata


def prompt(row):
    return (
        "Predict the area above the dose-response curve (AAC) for this drug and cell line.\n"
        "AAC is a fraction from 0 to 1. Higher AAC means greater drug sensitivity.\n"
        f"Drug SMILES: {row.smiles}\n"
        f"Cell line: {row.cell_id}\n"
        f"Description: {row.cell_description}\n"
        f"Return only the integer obtained by multiplying AAC by {AAC_SCALE} "
        f"and rounding to the nearest integer (0 to {AAC_SCALE}).\nAnswer:"
    )


def encode_source(frame, tokenizer):
    examples = []
    rows = list(frame.itertuples(index=False))
    for start in range(0, len(rows), 512):
        batch = rows[start:start + 512]
        prefixes = tokenizer([prompt(row) for row in batch]).input_ids
        answers = tokenizer([f" {round(row.value * AAC_SCALE)}" for row in batch], add_special_tokens=False).input_ids
        for row, prefix, answer in zip(batch, prefixes, answers, strict=True):
            answer.append(tokenizer.eos_token_id)
            tokens = prefix + answer
            if len(tokens) > MAX_LENGTH:
                raise ValueError(f"{row.record_id} uses {len(tokens)} tokens, over the {MAX_LENGTH} limit.")
            examples.append({"input_ids": tokens, "attention_mask": [1] * len(tokens), "labels": [-100] * len(prefix) + answer})
    return examples


def load_model(snapshot):
    return AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="eager", use_safetensors=True, low_cpu_mem_usage=True,
    ).to("mps")


def latest_checkpoint(folder):
    checkpoints = sorted(folder.glob("checkpoint-*"), key=lambda path: int(path.name.rsplit("-", 1)[1]), reverse=True)
    needed = ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth")
    return next((str(path) for path in checkpoints if all((path / file).is_file() for file in needed)), None)


def train(source, tokenizer, output, snapshot):
    adapter = output / "adapter"
    if (adapter / "adapter_model.safetensors").is_file():
        return
    tokenizer.padding_side = "right"
    training = encode_source(source.loc[source.partition.eq("train")], tokenizer)
    validation = encode_source(source.loc[source.partition.eq("validation")], tokenizer)
    print(f"Encoded {len(training):,} training and {len(validation):,} source-validation rows.")

    set_seed(SEED)
    base = load_model(snapshot)
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(
        task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.05, target_modules=LORA_TARGETS,
    ), revision=REVISION)
    model.print_trainable_parameters()
    checkpoints = output / "checkpoints"
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(checkpoints), learning_rate=5e-5, num_train_epochs=1,
            per_device_train_batch_size=1, per_device_eval_batch_size=1,
            gradient_accumulation_steps=ACCUMULATION_STEPS, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            optim="adamw_torch", prediction_loss_only=True, eval_strategy="epoch",
            save_strategy="steps", save_steps=250, save_total_limit=3, label_names=["labels"],
            logging_steps=50, logging_first_step=True, report_to="none", seed=SEED,
            dataloader_pin_memory=False, disable_tqdm=True,
        ),
        train_dataset=training, eval_dataset=validation,
        data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100, pad_to_multiple_of=16),
    )
    if trainer.args.device.type != "mps":
        raise RuntimeError(f"Trainer selected {trainer.args.device} instead of MPS.")
    checkpoint = latest_checkpoint(checkpoints)
    print(f"Starting LoRA with {len(training):,} rows. Resume point: {checkpoint or 'none'}.")
    started = perf_counter()
    trainer.train(resume_from_checkpoint=checkpoint)
    torch.mps.synchronize()
    if not any(torch.count_nonzero(parameter.detach()).item() for name, parameter in model.named_parameters() if ".lora_B." in name):
        raise RuntimeError("Training ended without updating LoRA weights.")

    staging = output / "adapter.pending"
    trainer.save_model(str(staging))
    tokenizer.save_pretrained(staging)
    save_json(output / "training.json", {
        "optimizer_steps": trainer.state.global_step,
        "elapsed_seconds_this_session": round(perf_counter() - started, 2),
        "resumed_from": checkpoint,
        "mps_driver_gib_after_training": round(torch.mps.driver_allocated_memory() / 2**30, 3),
        "trainer_log": trainer.state.log_history,
    })
    staging.rename(adapter)


def parse_prediction(raw):
    text = raw.strip()
    if not INTEGER.fullmatch(text):
        return None, "non_numeric"
    encoded = int(text)
    return encoded / AAC_SCALE, "valid" if 0 <= encoded <= AAC_SCALE else "out_of_range"


def read_predictions(path, expected, *, repair_tail=False):
    if not path.exists():
        return Counter(), 0
    counts = Counter()
    n = 0
    with path.open("rb+" if repair_tail else "rb") as stream:
        while line := stream.readline():
            if not line.endswith(b"\n") and repair_tail:
                stream.truncate(stream.tell() - len(line))
                break
            prediction = json.loads(line)
            if n >= len(expected) or prediction["record_id"] != expected[n]:
                raise ValueError(f"Prediction IDs do not match the manifest in {path}.")
            counts[prediction["status"]] += 1
            n += 1
    return counts, n


@torch.inference_mode()
def predict(model, tokenizer, frame, path):
    expected = frame.record_id.tolist()
    if path.exists():
        counts, n = read_predictions(path, expected)
        if n != len(expected):
            raise ValueError(f"Completed predictions are missing rows in {path}.")
        return dict(counts)

    partial = path.with_suffix(".jsonl.partial")
    counts, n = read_predictions(partial, expected, repair_tail=True)
    rows = list(frame.itertuples(index=False))
    print(f"Predicting {path.name} ({n:,}/{len(rows):,} already saved).")
    with partial.open("a", encoding="utf-8") as stream:
        for start in range(n, len(rows), INFERENCE_BATCH):
            batch = rows[start:start + INFERENCE_BATCH]
            inputs = tokenizer([prompt(row) for row in batch], padding=True, return_tensors="pt").to("mps")
            if inputs.input_ids.shape[1] > MAX_LENGTH:
                raise ValueError(f"A prompt exceeds the token budget near {batch[0].record_id}.")
            result = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tokenizer.pad_token_id)
            outputs = tokenizer.batch_decode(result[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            for row, raw in zip(batch, outputs, strict=True):
                value, status = parse_prediction(raw)
                counts[status] += 1
                stream.write(json.dumps({"record_id": row.record_id, "prediction": value, "raw_output": raw, "status": status}, allow_nan=False) + "\n")
            stream.flush()
            if (start + len(batch)) // 500 > start // 500:
                print(f"{path.name}: {start + len(batch):,}/{len(rows):,}")
    partial.replace(path)
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--check", action="store_true", help="Check all inputs and token lengths without training.")
    args = parser.parse_args()
    source, target, metadata = load_partitions(args.project.resolve())
    snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if args.check:
        examples = encode_source(source, tokenizer)
        longest_source = max(len(row["input_ids"]) for row in examples)
        rows = [prompt(row) for row in target.itertuples(index=False)]
        longest_target = max(max(map(len, tokenizer(rows[i:i + 512]).input_ids)) for i in range(0, len(rows), 512))
        if longest_target > MAX_LENGTH:
            raise ValueError(f"A target prompt uses {longest_target} tokens, over the {MAX_LENGTH} limit.")
        print(f"Verified all IDs and token lengths. Longest GDSC2 sequence: {longest_source}; longest CCLE prompt: {longest_target}.")
        print(json.dumps(metadata, indent=2))
        return

    if not torch.backends.mps.is_available():
        raise RuntimeError("An Apple MPS device is required.")
    torch.ones((2, 2), device="mps", dtype=torch.bfloat16).sum().item()
    output = args.project.resolve() / "results/gdsc2-ccle-aac-full"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = output / "run_config.json"
        if spec.exists() and json.loads(spec.read_text()) != metadata:
            raise RuntimeError("The run configuration has changed. Use a separate output directory for a different run.")
        save_json(spec, metadata)
        print(f"Formal run started. Results: {output}")
        train(source, tokenizer, output, snapshot)
        torch.mps.empty_cache()

        coverage = {}
        tokenizer.padding_side = "left"
        test = target.loc[target.partition.eq("test")]
        adapt = target.loc[target.partition.eq("adaptation")]
        coverage["base_test"] = predict(load_model(snapshot).eval(), tokenizer, test, output / "base_ccle_test.jsonl")
        torch.mps.empty_cache()
        tuned = PeftModel.from_pretrained(load_model(snapshot), output / "adapter", is_trainable=False).eval()
        coverage["tuned_test"] = predict(tuned, tokenizer, test, output / "tuned_ccle_test.jsonl")
        coverage["tuned_adaptation"] = predict(tuned, tokenizer, adapt, output / "tuned_ccle_adaptation.jsonl")
        save_json(output / "run.json", {**metadata, "training": json.loads((output / "training.json").read_text()), "prediction_coverage": coverage})
        print(f"Formal run complete. Results: {output}")


if __name__ == "__main__":
    main()
