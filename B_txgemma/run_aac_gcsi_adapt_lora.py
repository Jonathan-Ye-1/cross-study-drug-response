"""Continue the GDSC2 LoRA adapter on C's gCSI adaptation cells."""

import argparse
import fcntl
import json
import math
from pathlib import Path

from huggingface_hub import snapshot_download
import pandas as pd
from peft import PeftModel
import torch
from transformers import AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed

from run_aac_ccle import (
    ACCUMULATION_STEPS, FEATURES, KEYS, MODEL, REVISION, SEED,
    encode_source, load_model, predict, save_json, sha256,
)
from run_aac_gcsi import load_test


LEARNING_RATE = 1e-5


def load_experiment(project):
    test, source_adapter, metadata = load_test(project)
    reference = project / "results/gdsc2-gcsi-aac"
    for name in ("run.json", "adaptation_run.json"):
        previous = json.loads((reference / name).read_text())
        if any(previous.get(key) != value for key, value in metadata.items()):
            raise ValueError(f"The current adapter, model inputs or split differ from {name}.")

    manifest_path = project / "splits/candidate_aac/target_split_gCSI.csv"
    manifest = pd.read_csv(manifest_path, dtype={key: "string" for key in KEYS})
    adaptation = manifest.loc[manifest.partition.eq("adaptation")]
    if len(adaptation) != 647 or adaptation.cell_id.nunique() != 27:
        raise ValueError("Expected 647 adaptation rows across 27 gCSI cell lines.")
    if set(adaptation.cell_id) & set(test.cell_id):
        raise ValueError("Adaptation and test cells must be disjoint.")

    # Retain labels only for the adaptation IDs. The test frame carries features only.
    table = project / "data/exp2_aac.csv.gz"
    chunks = pd.read_csv(table, usecols=KEYS + FEATURES + ["value"], chunksize=100_000)
    records = pd.concat([chunk.loc[chunk.record_id.isin(adaptation.record_id)] for chunk in chunks], ignore_index=True)
    training = adaptation.merge(records, on=KEYS, validate="one_to_one", sort=False)
    if training.record_id.tolist() != adaptation.record_id.tolist() or len(records) != len(adaptation):
        raise ValueError("Adaptation records do not match C's list.")
    if not training.value.between(0, 1).all():
        raise ValueError("Adaptation AAC must be in the 0–1 range.")
    if any(training[col].fillna("").str.strip().eq("").any() for col in FEATURES):
        raise ValueError("A gCSI adaptation record is missing a prompt feature.")
    if "value" in test.columns:
        raise ValueError("The test frame must not contain target labels.")

    config = {
        **metadata,
        "experiment": "gcsi_target_lora_from_gdsc2_adapter",
        "runner_sha256": sha256(Path(__file__)),
        "source_adapter_sha256": metadata["adapter_sha256"],
        "target_adaptation_records": len(training),
        "target_adaptation_cells": int(training.cell_id.nunique()),
        "target_test_cells": int(test.cell_id.nunique()),
        "adaptation_epochs": 1,
        "adaptation_learning_rate": LEARNING_RATE,
        "gradient_accumulation_steps": ACCUMULATION_STEPS,
        "generation": "greedy",
    }
    return training, test, source_adapter, config


def adapt(examples, tokenizer, snapshot, source_adapter, output):
    adapter = output / "adapter"
    if (adapter / "adapter_model.safetensors").is_file():
        return adapter
    tokenizer.padding_side = "right"
    set_seed(SEED)
    base = load_model(snapshot)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, source_adapter, is_trainable=True)
    weights = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}
    if not weights or any(".lora_" not in name for name in weights):
        raise RuntimeError("Only the existing LoRA weights should be trainable.")
    model.print_trainable_parameters()
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(output / "trainer"), learning_rate=LEARNING_RATE, num_train_epochs=1,
            per_device_train_batch_size=1, gradient_accumulation_steps=ACCUMULATION_STEPS,
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            optim="adamw_torch", save_strategy="no", label_names=["labels"], logging_first_step=True,
            logging_steps=20, report_to="none", seed=SEED, dataloader_pin_memory=False, disable_tqdm=True,
        ),
        train_dataset=examples,
        data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100, pad_to_multiple_of=16),
    )
    if trainer.args.device.type != "mps":
        raise RuntimeError(f"Trainer selected {trainer.args.device} instead of MPS.")
    trainer.train()
    torch.mps.synchronize()
    if trainer.state.global_step != math.ceil(len(examples) / ACCUMULATION_STEPS):
        raise RuntimeError("The adapter did not complete the expected optimizer steps.")
    if not any(not torch.equal(weights[name], p.detach().cpu()) for name, p in model.named_parameters() if name in weights):
        raise RuntimeError("Adapter weights did not change during target adaptation.")

    staging = output / "adapter.pending"
    trainer.save_model(str(staging))
    tokenizer.save_pretrained(staging)
    save_json(output / "training.json", {
        "optimizer_steps": trainer.state.global_step,
        "mps_driver_gib_after_training": round(torch.mps.driver_allocated_memory() / 2**30, 3),
        "trainer_log": trainer.state.log_history,
    })
    staging.rename(adapter)
    return adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--check", action="store_true", help="Check data lineage and tokenize adaptation prompts.")
    args = parser.parse_args()
    project = args.project.resolve()
    training, test, source_adapter, config = load_experiment(project)
    snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    examples = encode_source(training, tokenizer)
    print(f"Verified {len(training)} labeled adaptation records on {training.cell_id.nunique()} cells, "
          f"and {len(test):,} held-out test IDs. Longest training sequence: {max(len(row['input_ids']) for row in examples)}.", flush=True)
    if args.check:
        return
    if not torch.backends.mps.is_available():
        raise RuntimeError("An Apple MPS device is required.")

    output = project / "results/gdsc2-gcsi-target-lora"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = output / "run_config.json"
        if spec.exists() and json.loads(spec.read_text()) != config:
            raise ValueError("The adaptation configuration or source adapter has changed.")
        save_json(spec, config)
        training[["record_id", "cell_id", "drug_id"]].to_csv(output / "adaptation_ids.csv", index=False)
        print(f"Adapting the existing LoRA weights for one epoch at learning rate {LEARNING_RATE}.", flush=True)
        adapter = adapt(examples, tokenizer, snapshot, source_adapter, output)
        if sha256(source_adapter / "adapter_model.safetensors") != config["source_adapter_sha256"]:
            raise RuntimeError("The source adapter changed during target adaptation.")
        torch.mps.empty_cache()
        tokenizer.padding_side = "left"
        model = PeftModel.from_pretrained(load_model(snapshot), adapter, is_trainable=False).eval()
        counts = predict(model, tokenizer, test, output / "target_lora_gcsi_test.jsonl")
        save_json(output / "run.json", {**config,
            "target_adapter_sha256": sha256(adapter / "adapter_model.safetensors"),
            "training": json.loads((output / "training.json").read_text()),
            "prediction_coverage": {"target_lora_test": counts},
        })
        print(f"gCSI target adaptation and prediction complete: {counts}.", flush=True)


if __name__ == "__main__":
    main()
