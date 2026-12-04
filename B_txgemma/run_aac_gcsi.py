"""Run inference on the gCSI AAC test split with the existing GDSC2 models."""

import argparse
import fcntl
import json
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoTokenizer

from run_aac_ccle import (
    AAC_SCALE,
    FEATURES,
    INFERENCE_BATCH,
    KEYS,
    MAX_LENGTH,
    MAX_NEW_TOKENS,
    MODEL,
    REVISION,
    load_model,
    predict,
    prompt,
    save_json,
    sha256,
)


def load_test(project):
    splits = project / "splits/candidate_aac"
    formal = project / "results/gdsc2-ccle-aac-full"
    source_run = json.loads((formal / "run.json").read_text())
    table = project / "data/exp2_aac.csv.gz"
    table_hash = sha256(table)
    source_hash = sha256(splits / "source_split.csv")
    if (source_run["source"], source_run["model"], source_run["revision"]) != ("GDSC2", MODEL, REVISION):
        raise ValueError("The recorded GDSC2 adapter does not match the configured model revision.")
    if (source_run["table_sha256"], source_run["source_manifest_sha256"]) != (table_hash, source_hash):
        raise ValueError("The data release and source split must match the existing GDSC2 run.")

    target_path = splits / "target_split_gCSI.csv"
    manifest = pd.read_csv(target_path, dtype={key: "string" for key in KEYS})
    if manifest["partition"].value_counts().to_dict() != {"test": 11192, "adaptation": 647}:
        raise ValueError("Unexpected gCSI partition sizes.")
    if not manifest.record_id.is_unique or manifest[KEYS + ["partition"]].isna().any().any():
        raise ValueError("Missing or duplicate gCSI manifest IDs.")
    if set(manifest.dataset) != {"gCSI"} or set(manifest.endpoint) != {"aac"} or set(manifest.unit) != {"fraction_0_1"}:
        raise ValueError("The target manifest must contain gCSI AAC records.")
    if manifest.groupby("cell_id")["partition"].nunique().max() != 1:
        raise ValueError("A gCSI cell line overlaps the adaptation and test partitions.")

    chunks = pd.read_csv(table, usecols=KEYS + FEATURES, chunksize=100_000)
    records = pd.concat([chunk.loc[chunk.dataset.eq("gCSI")] for chunk in chunks], ignore_index=True)
    joined = manifest.merge(records, on=KEYS, validate="one_to_one", sort=False)
    if len(joined) != len(manifest) or len(joined) != len(records):
        raise ValueError("The gCSI IDs and metadata do not match the AAC table.")
    test = joined.loc[joined.partition.eq("test")]
    if any(test[column].fillna("").str.strip().eq("").any() for column in FEATURES):
        raise ValueError("A gCSI test record is missing a prompt feature.")

    adapter = formal / "adapter"
    metadata = {
        "source": "GDSC2",
        "target": "gCSI",
        "endpoint": "aac",
        "unit": "fraction_0_1",
        "model": MODEL,
        "revision": REVISION,
        "source_manifest_sha256": source_hash,
        "target_manifest_sha256": sha256(target_path),
        "table_sha256": table_hash,
        "adapter_sha256": sha256(adapter / "adapter_model.safetensors"),
        "source_training_run_sha256": sha256(formal / "training.json"),
        "source_train_records": source_run["source_partitions"]["train"],
        "target_test_records": len(test),
        "aac_integer_scale": AAC_SCALE,
        "inference_batch": INFERENCE_BATCH,
        "max_new_tokens": MAX_NEW_TOKENS,
        "device": "mps",
    }
    return test, adapter, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--check", action="store_true", help="Verify manifests and prompt lengths only.")
    args = parser.parse_args()
    project = args.project.resolve()
    test, adapter, metadata = load_test(project)
    snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    if args.check:
        prompts = [prompt(row) for row in test.itertuples(index=False)]
        longest = max(max(map(len, tokenizer(prompts[i:i + 512]).input_ids)) for i in range(0, len(prompts), 512))
        if longest > MAX_LENGTH:
            raise ValueError(f"gCSI has prompts with {longest} tokens, over the {MAX_LENGTH} token budget.")
        print(f"Verified {len(test):,} test IDs, adapter and input hashes. Longest prompt: {longest} tokens.")
        return

    if not torch.backends.mps.is_available():
        raise RuntimeError("An Apple MPS device is required.")
    output = project / "results/gdsc2-gcsi-aac"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = output / "run_config.json"
        if spec.exists() and json.loads(spec.read_text()) != metadata:
            raise RuntimeError("The data, adapter or configuration has changed since starting gCSI.")
        save_json(spec, metadata)
        print(f"Starting gCSI inference on {len(test):,} test records with the existing GDSC2 models.")
        base = predict(load_model(snapshot).eval(), tokenizer, test, output / "base_gcsi_test.jsonl")
        torch.mps.empty_cache()
        model = PeftModel.from_pretrained(load_model(snapshot), adapter, is_trainable=False).eval()
        tuned = predict(model, tokenizer, test, output / "tuned_gcsi_test.jsonl")
        save_json(output / "run.json", {**metadata, "prediction_coverage": {"base_test": base, "tuned_test": tuned}})
        print(f"gCSI inference complete. Results: {output}")


if __name__ == "__main__":
    main()
