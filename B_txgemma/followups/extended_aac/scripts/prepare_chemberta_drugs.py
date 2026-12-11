"""Build offline ChemBERTa drug embeddings for the fixed AAC comparison."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

MODEL_ID = "DeepChem/ChemBERTa-77M-MLM"
MODEL_REVISION = "ed8a5374f2024ec8da53760af91a33fb8f6a15ff"


def load_drugs(project, targets):
    data_path = project / "data/exp2_aac.csv.gz"
    splits = project / "splits/candidate_aac"
    expected_hash = json.loads((splits / "run.json").read_text())["input_sha256"]
    with data_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected_hash:
        raise ValueError("The AAC table does not match the frozen manifest checksum.")
    manifest_paths = [splits / "source_split.csv", *(splits / f"target_split_{s}.csv" for s in targets)]
    keys = ["record_id", "dataset", "drug_id"]
    manifests = pd.concat([pd.read_csv(path, usecols=keys, dtype="string") for path in manifest_paths])
    if manifests.record_id.duplicated().any():
        raise ValueError("Frozen manifest contains duplicate record IDs.")
    data = pd.read_csv(data_path, usecols=[*keys, "smiles"], dtype="string")
    rows = manifests.merge(data, on=keys, how="left", validate="one_to_one")
    if rows.smiles.isna().any() or rows.smiles.str.strip().eq("").any():
        raise ValueError("A manifest record does not have a nonempty SMILES.")
    drugs = rows[["drug_id", "smiles"]].drop_duplicates().sort_values("drug_id")
    if drugs.drug_id.duplicated().any():
        raise ValueError("A drug ID has multiple SMILES in the frozen manifests.")
    return drugs, rows.groupby("dataset").agg(records=("record_id", "size"), drugs=("drug_id", "nunique")), digest


@torch.inference_mode()
def build_features(drugs, snapshot, batch_size, threads):
    torch.set_num_threads(threads)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForMaskedLM.from_pretrained(snapshot, local_files_only=True).base_model.to(device).eval()
    encoded = tokenizer(drugs.smiles.tolist(), return_special_tokens_mask=True, truncation=False, verbose=False)
    token_sequences = encoded["input_ids"]
    limit = min(tokenizer.model_max_length, model.config.max_position_embeddings - model.config.pad_token_id - 1)
    max_length = max(map(len, token_sequences))
    if max_length > limit:
        raise ValueError(f"SMILES token length {max_length} exceeds the encoder limit of {limit}.")
    if any(all(mask) for mask in encoded["special_tokens_mask"]):
        raise ValueError("A SMILES has no ordinary tokens with this tokenizer.")

    pooled = []
    for start in range(0, len(drugs), batch_size):
        stop = min(start + batch_size, len(drugs))
        tokens = tokenizer.pad(
            {"input_ids": token_sequences[start:stop], "special_tokens_mask": encoded["special_tokens_mask"][start:stop]},
            padding=True,
            return_tensors="pt",
        ).to(device)
        mask = tokens["attention_mask"].bool() & ~tokens.pop("special_tokens_mask").bool()
        hidden = model(**tokens).last_hidden_state
        mean = (hidden * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
        pooled.append(mean.float().cpu().numpy())

    matrix = np.concatenate(pooled)
    if not np.isfinite(matrix).all():
        raise ValueError("The model produced a nonfinite embedding.")
    sequences_by_smiles = {}
    for smiles, ids in zip(drugs.smiles, token_sequences, strict=True):
        sequences_by_smiles.setdefault(tuple(ids), set()).add(smiles)
    return matrix, {
        "device": device,
        "max_tokens": max_length,
        "unknown_token_drugs": sum(tokenizer.unk_token_id in row for row in token_sequences),
        "token_sequences_shared_by_distinct_smiles": sum(len(x) > 1 for x in sequences_by_smiles.values()),
        "pooling": "mean of final hidden features over non-padding, non-special tokens",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True, help="Local downloaded ChemBERTa snapshot.")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--targets", nargs="+", default=["CCLE", "gCSI"], choices=["CCLE", "gCSI", "CTRPv2", "PRISM"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--smoke", type=int, help="Limit processing to this many drugs for a smoke test.")
    args = ap.parse_args()
    if len(set(args.targets)) != len(args.targets) or min(args.batch_size, args.threads, args.smoke or 1) < 1:
        ap.error("Targets must be unique and numeric counts must be positive.")

    started = perf_counter()
    drugs, coverage, digest = load_drugs(args.project, args.targets)
    if args.smoke is not None:
        drugs = drugs.head(args.smoke)
    matrix, info = build_features(drugs, args.snapshot, args.batch_size, args.threads)
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "chemberta_drug_embeddings.npz",
                        drug_id=drugs.drug_id.to_numpy(dtype=str), embedding=matrix)
    report = {
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "weights_sha256": hashlib.sha256((args.snapshot / "pytorch_model.bin").read_bytes()).hexdigest(),
        "aac_sha256": digest,
        "mode": "smoke" if args.smoke is not None else "complete",
        "coverage_before_smoke_limit": coverage.to_dict("index"),
        "embedding_rows": len(matrix),
        "embedding_columns": matrix.shape[1],
        "seconds": round(perf_counter() - started, 2),
        **info,
    }
    (args.output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
