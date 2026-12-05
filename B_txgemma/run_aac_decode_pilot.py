"""Compare greedy and probability-weighted decoding with one GDSC2 adapter."""

import argparse
import fcntl
import json
from pathlib import Path

from huggingface_hub import snapshot_download
import numpy as np
import pandas as pd
from peft import PeftModel
import torch
from transformers import AutoTokenizer

from run_aac_ccle import (
    AAC_SCALE, INFERENCE_BATCH, MAX_LENGTH, MAX_NEW_TOKENS, MODEL, REVISION,
    SEED, load_model, load_partitions, parse_prediction, prompt, save_json, sha256,
)


BEAMS = 4
METHODS = ("greedy", "weighted_beams")


def load_validation(project):
    source, _, metadata = load_partitions(project)
    full_run = project / "results/gdsc2-ccle-aac-full"
    run = json.loads((full_run / "run.json").read_text())
    if (run["model"], run["revision"], run["training"]["optimizer_steps"]) != (MODEL, REVISION, 8508):
        raise ValueError("The pilot requires the recorded full GDSC2 LoRA run.")
    if any(run[key] != metadata[key] for key in ("table_sha256", "source_manifest_sha256")):
        raise ValueError("The source data and split must match the adapter training run.")
    adapter = full_run / "adapter"
    adapter_hash = sha256(adapter / "adapter_model.safetensors")
    external_run = json.loads((project / "results/gdsc2-gcsi-aac/run.json").read_text())
    if external_run["adapter_sha256"] != adapter_hash:
        raise ValueError("The adapter differs from the one used for gCSI.")

    ids_file = project / "results/gdsc2-encoding-pilot/validation_ids.csv"
    ids = pd.read_csv(ids_file).set_index("record_id", verify_integrity=True)
    validation = source.loc[source.partition.eq("validation")].set_index("record_id", verify_integrity=True).loc[ids.index]
    if len(validation) != 480 or validation.drug_id.nunique() != 30:
        raise ValueError("The pilot requires 480 held-out source rows across 30 drugs.")
    if any(ids[column].tolist() != validation[column].tolist() for column in ("cell_id", "drug_id")):
        raise ValueError("The validation IDs and features do not match the encoding pilot.")
    return validation.reset_index(), adapter, {
        "runner_sha256": sha256(Path(__file__)), "model": MODEL, "revision": REVISION,
        "adapter_sha256": adapter_hash, "table_sha256": metadata["table_sha256"],
        "source_manifest_sha256": metadata["source_manifest_sha256"], "validation_ids_sha256": sha256(ids_file),
        "validation_records": len(validation), "validation_drugs": int(validation.drug_id.nunique()),
        "beams": BEAMS, "max_new_tokens": MAX_NEW_TOKENS, "length_penalty": 0,
        "aac_quantization": AAC_SCALE, "seed": SEED,
    }


def weighted_prediction(texts, scores):
    candidates = []
    for raw, score in zip(texts, scores, strict=True):
        value, status = parse_prediction(raw)
        candidates.append({"raw_output": raw, "prediction": value, "status": status, "score": float(score) if np.isfinite(score) else None})
    valid = [row for row in candidates if row["status"] == "valid" and row["score"] is not None]
    if not valid:
        return {"prediction": None, "status": "no_valid_candidate", "candidates": candidates}
    logits = np.array([row["score"] for row in valid])
    weights = np.exp(logits - logits.max())
    mean = float(np.average([row["prediction"] for row in valid], weights=weights))
    return {"prediction": round(mean * AAC_SCALE) / AAC_SCALE, "status": "valid", "unrounded_prediction": mean, "candidates": candidates}


@torch.inference_mode()
def decode(model, tokenizer, validation, path):
    rows = list(validation.itertuples(index=False))
    partial = path.with_suffix(".jsonl.partial")
    predictions = []
    if partial.exists():
        with partial.open("rb+") as stream:
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    stream.truncate(stream.tell() - len(line))
                    break
                predictions.append(json.loads(line))
    if [row["record_id"] for row in predictions] != validation.record_id.iloc[:len(predictions)].tolist():
        raise ValueError("Partial predictions do not match the validation order.")

    with partial.open("a", encoding="utf-8") as stream:
        for start in range(len(predictions), len(rows), INFERENCE_BATCH):
            batch = rows[start:start + INFERENCE_BATCH]
            inputs = tokenizer([prompt(row) for row in batch], padding=True, return_tensors="pt").to("mps")
            prefix_length = inputs.input_ids.shape[1]
            if prefix_length > MAX_LENGTH:
                raise ValueError("A validation prompt exceeds the token budget.")
            kwargs = dict(max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tokenizer.pad_token_id)
            greedy_tokens = model.generate(**inputs, **kwargs)
            greedy = tokenizer.batch_decode(greedy_tokens[:, prefix_length:], skip_special_tokens=True)
            beams = model.generate(
                **inputs, **kwargs, num_beams=BEAMS, num_return_sequences=BEAMS,
                length_penalty=0.0, early_stopping=True, renormalize_logits=True,
                return_dict_in_generate=True, output_scores=True,
            )
            beam_text = tokenizer.batch_decode(beams.sequences[:, prefix_length:], skip_special_tokens=True)
            beam_scores = beams.sequences_scores.float().cpu().tolist()
            del beams
            if len(beam_text) != BEAMS * len(batch) or len(beam_scores) != len(beam_text):
                raise ValueError("Beam outputs do not match the input batch size.")
            for i, (row, text) in enumerate(zip(batch, greedy, strict=True)):
                value, status = parse_prediction(text)
                first = BEAMS * i
                record = {"record_id": row.record_id, "greedy": {"prediction": value, "status": status, "raw_output": text},
                          "weighted_beams": weighted_prediction(beam_text[first:first + BEAMS], beam_scores[first:first + BEAMS])}
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                predictions.append(record)
            stream.flush()
            if len(predictions) == len(batch) or len(predictions) % 120 == 0 or len(predictions) == len(rows):
                print(f"Decoded {len(predictions)}/{len(rows)} held-out GDSC2 records.", flush=True)
    partial.replace(path)
    return predictions


def pair_count(counts):
    return int((counts * (counts - 1) // 2).sum())


def evaluate(validation, predictions):
    frame = validation.set_index("record_id")[["value", "drug_id"]].copy()
    if [row["record_id"] for row in predictions] != frame.index.tolist():
        raise ValueError("Decoded rows do not align to the validation set.")
    summaries = {}
    for method in METHODS:
        values = pd.DataFrame([row[method] for row in predictions], index=frame.index)
        summaries[method] = {"coverage": values.status.value_counts().to_dict()}
        frame[method] = values.prediction.where(values.status.eq("valid"))
    paired = frame.dropna(subset=list(METHODS))
    groups = [group for _, group in paired.groupby("drug_id") if group.value.nunique() > 1]
    if not groups:
        return {"paired_records": len(paired), "paired_drugs": 0, "results": summaries}

    compared_pairs = pair_count(paired.groupby("drug_id").size()) - pair_count(paired.groupby(["drug_id", "value"]).size())
    correlations = {}
    for method in METHODS:
        values = paired[method]
        residual = values - paired.value
        correlations[method] = np.array([
            0.0 if group[method].nunique() == 1 else group[method].rank().corr(group.value.rank()) for group in groups
        ])
        ties = pair_count(paired.groupby(["drug_id", method]).size()) - pair_count(paired.groupby(["drug_id", method, "value"]).size())
        summaries[method].update({
            "mae": float(residual.abs().mean()), "rmse": float(residual.pow(2).mean() ** 0.5),
            "overall_spearman": float(values.rank().corr(paired.value.rank())) if values.nunique() > 1 else None,
            "mean_per_drug_spearman": float(correlations[method].mean()),
            "same_drug_tie_rate_when_labels_differ": ties / compared_pairs,
            "unique_values": int(values.nunique()),
        })
    delta = correlations["weighted_beams"] - correlations["greedy"]
    samples = np.random.default_rng(SEED).choice(delta, size=(3000, len(groups)), replace=True).mean(axis=1)
    return {
        "paired_records": len(paired), "paired_drugs": len(groups), "results": summaries,
        "per_drug_spearman_delta": float(delta.mean()), "descriptive_drug_bootstrap_interval_95": np.percentile(samples, [2.5, 97.5]).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    project = args.project.resolve()
    validation, adapter, config = load_validation(project)
    if not torch.backends.mps.is_available():
        raise RuntimeError("An Apple MPS device is required.")
    print("Verified 480 held-out GDSC2 validation IDs and the full-run adapter.", flush=True)
    snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    output = project / "results/gdsc2-decoding-pilot"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = output / "run_config.json"
        if spec.exists() and json.loads(spec.read_text()) != config:
            raise ValueError("The validation IDs, adapter or decoding settings have changed.")
        save_json(spec, config)
        path = output / "validation_predictions.jsonl"
        if path.exists():
            predictions = [json.loads(line) for line in path.read_text().splitlines()]
        else:
            model = PeftModel.from_pretrained(load_model(snapshot), adapter, is_trainable=False).eval()
            predictions = decode(model, tokenizer, validation, path)
        results = evaluate(validation, predictions)
        save_json(output / "metrics.json", results)
        print(json.dumps(results, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
