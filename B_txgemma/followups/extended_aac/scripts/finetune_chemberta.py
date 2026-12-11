"""Warm-start the frozen AAC model and fine-tune the last ChemBERTa layer."""
import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Epochs and batch size must be positive.")
    args.output.mkdir(parents=True, exist_ok=False)
    project = args.project.resolve()
    frozen_dir = project / "results/chemberta_frozen_20261208"
    sys.path.insert(0, str(frozen_dir))
    from train_chemberta_regressor import AACRegressor, within_drug

    started = perf_counter()
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    manifests = project / "splits/candidate_aac"
    snapshot = project / "results/chemberta_prepared/model_snapshot"
    aac = project / "data/exp2_aac.csv.gz"
    expression = project / "data/a_exp2_features_20261208/cell_lincs978_log2cpm.parquet"
    frozen_run = json.loads((frozen_dir / "run.json").read_text())
    feature_provenance = json.loads((frozen_dir / "feature_inputs.json").read_text())
    encoder_provenance = json.loads((frozen_dir / "embeddings/run.json").read_text())
    inputs_to_verify = {
        aac: frozen_run["aac_sha256"],
        expression: feature_provenance["sha256"][expression.name],
        snapshot / "pytorch_model.bin": encoder_provenance["weights_sha256"],
    }
    for path, expected in inputs_to_verify.items():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Input differs from the frozen run: {path.name}")

    cols = ["record_id", "drug_id", "cell_id", "partition"]
    source = pd.read_csv(manifests / "source_split.csv", usecols=cols, dtype="string")
    targets = {
        study: pd.read_csv(manifests / f"target_split_{study}.csv", usecols=cols, dtype="string")
        .query("partition == 'test'").reset_index(drop=True)
        for study in ("CCLE", "gCSI", "CTRPv2", "PRISM")
    }
    all_data = pd.read_csv(aac, usecols=["record_id", "drug_id", "smiles", "value"], dtype={
        "record_id": "string", "drug_id": "string", "smiles": "string"
    })
    source = source.merge(all_data[["record_id", "value"]], on="record_id", how="left", validate="one_to_one")
    train = source.query("partition == 'train'").reset_index(drop=True)
    valid = source.query("partition == 'validation'").reset_index(drop=True)
    if not source.value.between(0, 1).all():
        raise ValueError("Invalid source AAC labels.")

    drug_ids = pd.Index(pd.unique(pd.concat([source.drug_id, *(x.drug_id for x in targets.values())])))
    structures = all_data.loc[all_data.drug_id.isin(drug_ids), ["drug_id", "smiles"]].drop_duplicates()
    structures = structures.set_index("drug_id", verify_integrity=True).reindex(drug_ids)
    if structures.smiles.isna().any() or structures.smiles.str.strip().eq("").any():
        raise ValueError("Missing SMILES.")
    del all_data

    frozen = torch.load(frozen_dir / "regressor.pt", map_location="cpu", weights_only=True)
    expression_table = pd.read_parquet(expression)
    if "MODEL_ID" in expression_table.columns:
        expression_table = expression_table.set_index("MODEL_ID")
    if not expression_table.index.is_unique or expression_table.columns.tolist() != frozen["cell_columns"]:
        raise ValueError("Expression table columns differ from the frozen regressor.")
    cell_index = expression_table.index
    cells = (torch.tensor(expression_table.to_numpy(dtype=np.float32)) - frozen["cell_mean"]) / frozen["cell_scale"]
    if not torch.isfinite(cells).all():
        raise ValueError("Nonfinite cell features.")

    def aligned_indices(rows):
        drugs = drug_ids.get_indexer(rows.drug_id)
        cell = cell_index.get_indexer(rows.cell_id)
        if (drugs < 0).any() or (cell < 0).any():
            raise ValueError("An input ID has no features.")
        return torch.from_numpy(drugs), torch.from_numpy(cell)

    encoder = AutoModelForMaskedLM.from_pretrained(snapshot, local_files_only=True).base_model.to(device).eval()
    encoder.requires_grad_(False)
    last_layer = encoder.encoder.layer[-1]
    last_layer.requires_grad_(True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    tokens = tokenizer(structures.smiles.tolist(), return_special_tokens_mask=True, truncation=False, verbose=False)
    max_tokens = min(tokenizer.model_max_length, encoder.config.max_position_embeddings - encoder.config.pad_token_id - 1)
    if any(len(ids) > max_tokens for ids in tokens.input_ids):
        raise ValueError("SMILES exceeds ChemBERTa's sequence limit.")
    regressor = AACRegressor(encoder.config.hidden_size, expression_table.shape[1]).to(device)
    regressor.load_state_dict(frozen["state_dict"])
    encoder_lr, regressor_lr = 1e-5, 1e-4
    optimizer = torch.optim.AdamW([
        {"params": last_layer.parameters(), "lr": encoder_lr},
        {"params": regressor.parameters(), "lr": regressor_lr},
    ])

    def encode(indices):
        pad = tokenizer.pad(
            {key: [tokens[key][i] for i in indices.tolist()] for key in ("input_ids", "special_tokens_mask")},
            return_tensors="pt",
        ).to(device)
        mask = pad["attention_mask"].bool() & ~pad.pop("special_tokens_mask").bool()
        hidden = encoder(**pad).last_hidden_state
        return (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)

    @torch.inference_mode()
    def predict(indices, embedding_batch=32, score_batch=2048):
        regressor.eval()
        drug, cell = indices
        unique, inverse = drug.unique(return_inverse=True)
        cached = torch.cat([encode(batch).cpu() for batch in unique.split(embedding_batch)])
        scores = torch.cat([
            regressor(cached[d].to(device), cells[c].to(device)).cpu()
            for d, c in zip(inverse.split(score_batch), cell.split(score_batch), strict=True)
        ]).numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite model prediction.")
        return scores

    train_drug, train_cell = aligned_indices(train)
    valid_indices = aligned_indices(valid)
    target_indices = {study: aligned_indices(rows) for study, rows in targets.items()}
    values = torch.tensor(train.value.to_numpy(dtype=np.float32))
    selection = (-np.inf, -np.inf)
    best = None
    history = []
    print(f"Training {len(train):,} records on {device}. Only the last encoder layer and regressor can update.", flush=True)

    for epoch in range(1, args.epochs + 1):
        epoch_time = perf_counter()
        regressor.train()
        order = torch.randperm(len(train))
        batches = order.split(args.batch_size)
        for step, idx in enumerate(batches, start=1):
            optimizer.zero_grad()
            unique, inverse = train_drug[idx].unique(return_inverse=True)
            prediction = regressor(encode(unique)[inverse.to(device)], cells[train_cell[idx]].to(device))
            loss = (prediction - values[idx].to(device)).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss.")
            loss.backward()
            optimizer.step()
            if step % 250 == 0:
                print(f"Epoch {epoch}/{args.epochs}, batches {step}/{len(batches)}, elapsed {perf_counter()-epoch_time:.0f}s", flush=True)
        predicted = predict(valid_indices)
        spearman, usable = within_drug(valid.value, predicted, valid.drug_id)
        mae = float(np.abs(valid.value.to_numpy() - predicted).mean())
        history.append({"epoch": epoch, "within_drug_spearman": spearman, "mae": mae, "scored_drugs": usable,
                        "seconds": round(perf_counter()-epoch_time, 2)})
        print(f"Epoch {epoch} done. GDSC2 validation within-drug Spearman {spearman:.4f}, MAE {mae:.4f}.", flush=True)
        if (spearman, -mae) > selection:
            selection = (spearman, -mae)
            best = {"epoch": epoch, "last_layer": copy.deepcopy(last_layer.state_dict()),
                    "regressor": copy.deepcopy(regressor.state_dict())}

    last_layer.load_state_dict(best["last_layer"])
    regressor.load_state_dict(best["regressor"])
    state = {**best, "cell_mean": frozen["cell_mean"], "cell_scale": frozen["cell_scale"],
             "cell_columns": frozen["cell_columns"]}
    torch.save(state, args.output / "finetuned_checkpoint.pt")
    for study, rows in targets.items():
        print(f"Predicting {study}, {len(rows):,} held-out records.", flush=True)
        pd.DataFrame({"record_id": rows.record_id, "prediction": predict(target_indices[study])}).to_csv(
            args.output / f"chemberta_{study}_test.csv", index=False)
    report = {
        "model": frozen_run["model"], "revision": frozen_run["revision"], "mode": "last_layer_finetuned",
        "device": str(device), "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "train_records": len(train), "validation_records": len(valid),
        "target_records": {study: len(rows) for study, rows in targets.items()},
        "encoder_lr": encoder_lr, "regressor_lr": regressor_lr, "warm_start_epoch": frozen_run["best_epoch"],
        "trainable_encoder_parameters": sum(x.numel() for x in last_layer.parameters()),
        "aac_sha256": frozen_run["aac_sha256"], "expression_sha256": feature_provenance["sha256"][expression.name],
        "best_epoch": best["epoch"], "validation_history": history, "seconds": round(perf_counter()-started, 2),
    }
    (args.output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
