"""Generate source-tuned TxGemma predictions for C's gCSI calibration cells."""

import argparse
import fcntl
import json
from pathlib import Path

from huggingface_hub import snapshot_download
import pandas as pd
from peft import PeftModel
import torch
from transformers import AutoTokenizer

from run_aac_ccle import FEATURES, KEYS, MAX_LENGTH, MODEL, REVISION, load_model, predict, prompt, save_json
from run_aac_gcsi import load_test


def load_adaptation(project):
    _, source_adapter, metadata = load_test(project)
    output = project / "results/gdsc2-gcsi-aac"
    test_run = json.loads((output / "run.json").read_text())
    if any(test_run.get(key) != value for key, value in metadata.items()):
        raise ValueError("The source adapter and inputs must match the gCSI test run.")

    split = project / "splits/candidate_aac/target_split_gCSI.csv"
    manifest = pd.read_csv(split, dtype={key: "string" for key in KEYS})
    adaptation = manifest.loc[manifest.partition.eq("adaptation")]
    table = project / "data/exp2_aac.csv.gz"
    chunks = pd.read_csv(table, usecols=KEYS + FEATURES, chunksize=100_000)
    records = pd.concat([chunk.loc[chunk.record_id.isin(adaptation.record_id)] for chunk in chunks], ignore_index=True)
    joined = adaptation.merge(records, on=KEYS, validate="one_to_one", sort=False)
    if len(joined) != 647 or len(records) != len(joined) or joined.record_id.tolist() != adaptation.record_id.tolist():
        raise ValueError("The 647 adaptation records must match C's manifest.")
    if any(joined[column].fillna("").str.strip().eq("").any() for column in FEATURES):
        raise ValueError("An adaptation record is missing a prompt feature.")
    return joined, source_adapter, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--check", action="store_true", help="Verify input provenance and prompt lengths only.")
    args = parser.parse_args()
    project = args.project.resolve()
    adaptation, adapter, metadata = load_adaptation(project)
    snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    if args.check:
        lengths = tokenizer([prompt(row) for row in adaptation.itertuples(index=False)]).input_ids
        longest = max(map(len, lengths))
        if longest > MAX_LENGTH:
            raise ValueError(f"An adaptation prompt uses {longest} tokens, over the {MAX_LENGTH} token budget.")
        print(f"Verified {len(adaptation)} adaptation IDs and the source adapter. Longest prompt: {longest} tokens.")
        return
    if not torch.backends.mps.is_available():
        raise RuntimeError("An Apple MPS device is required.")

    output = project / "results/gdsc2-gcsi-aac"
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        model = PeftModel.from_pretrained(load_model(snapshot), adapter, is_trainable=False).eval()
        counts = predict(model, tokenizer, adaptation, output / "tuned_gcsi_adaptation.jsonl")
        save_json(output / "adaptation_run.json", {**metadata, "partition": "adaptation",
            "target_adaptation_records": len(adaptation), "prediction_coverage": {"tuned_adaptation": counts},
        })
        print(f"gCSI adaptation predictions complete: {counts}.")


if __name__ == "__main__":
    main()
