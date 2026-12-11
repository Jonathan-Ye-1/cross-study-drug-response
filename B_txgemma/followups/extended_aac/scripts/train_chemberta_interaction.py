"""Compare equal-size AAC heads under a GDSC2 whole-drug validation split."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--architecture", choices=["concat", "conditioned"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epochs must be positive.")
    if args.output.exists():
        raise FileExistsError(args.output)
    started = perf_counter()
    project = args.project.resolve()
    frozen = project / "results/chemberta_frozen_20261208"
    sys.path.insert(0, str(frozen))
    from train_chemberta_regressor import AACRegressor, within_drug

    class ConditionedRegressor(AACRegressor):
        def forward(self, drug, cell):
            drug = self.drug(drug)
            cell = self.cell(cell)
            adjusted_cell = cell * (1 + torch.tanh(drug))
            return self.response(torch.cat((drug, adjusted_cell), dim=1)).squeeze(1)

    torch.set_num_threads(4)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    manifests = project / "splits/candidate_aac"
    aac = project / "data/exp2_aac.csv.gz"
    expression = project / "data/a_exp2_features_20261208/cell_lincs978_log2cpm.parquet"
    metadata = json.loads((frozen / "run.json").read_text())
    provenance = json.loads((frozen / "feature_inputs.json").read_text())
    for path, expected in ((aac, metadata["aac_sha256"]), (expression, provenance["sha256"][expression.name])):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Input changed: {path.name}.")

    cols = ["record_id", "drug_id", "cell_id", "partition"]
    source = pd.read_csv(manifests / "source_split.csv", usecols=cols, dtype="string").query("partition == 'train'")
    labels = pd.read_csv(aac, usecols=["record_id", "value"], dtype={"record_id": "string"})
    source = source.merge(labels, on="record_id", how="left", validate="one_to_one")
    if not source.value.between(0, 1).all():
        raise ValueError("Invalid source AAC labels.")
    del labels
    targets = {
        study: pd.read_csv(manifests / f"target_split_{study}.csv", usecols=cols, dtype="string")
        .query("partition == 'test'").reset_index(drop=True)
        for study in ("CCLE", "gCSI", "CTRPv2", "PRISM")
    }

    with np.load(frozen / "embeddings/chemberta_drug_embeddings.npz", allow_pickle=False) as cache:
        drug_index = pd.Index(cache["drug_id"])
        drug_features = torch.from_numpy(cache["embedding"])
    raw_cells = pd.read_parquet(expression)
    if "MODEL_ID" in raw_cells.columns:
        raw_cells = raw_cells.set_index("MODEL_ID")
    cell_index = raw_cells.index
    cell_features = torch.tensor(raw_cells.to_numpy(dtype=np.float32))

    def indices(frame):
        drugs, cells = drug_index.get_indexer(frame.drug_id), cell_index.get_indexer(frame.cell_id)
        if (drugs < 0).any() or (cells < 0).any():
            raise ValueError("Missing features for one or more IDs.")
        return torch.from_numpy(drugs), torch.from_numpy(cells)

    # Whole-drug validation stays inside the original source training split.
    all_training_drugs = sorted(source.drug_id.unique())
    holdout_drugs = sorted(np.random.default_rng(args.seed).choice(
        all_training_drugs, size=int(np.ceil(len(all_training_drugs) * 0.2)), replace=False
    ).tolist())
    is_heldout = source.drug_id.isin(holdout_drugs)
    train = source.loc[~is_heldout].reset_index(drop=True)
    validation = source.loc[is_heldout].reset_index(drop=True)
    if set(train.drug_id) & set(validation.drug_id):
        raise ValueError("Whole-drug validation overlaps training drugs.")

    architecture = ConditionedRegressor if args.architecture == "conditioned" else AACRegressor
    batch_size, lr = 256, 1e-3

    def train_model(training, n_epochs, callback):
        torch.manual_seed(args.seed)
        model = architecture(drug_features.shape[1], cell_features.shape[1]).to(device)
        dr, ce = indices(training)
        norm_rows = cell_features[ce.unique()]
        center = norm_rows.mean(dim=0)
        scale = norm_rows.std(dim=0, correction=0).clamp_min(1e-6)
        normalized = (cell_features - center) / scale
        y = torch.tensor(training.value.to_numpy(dtype=np.float32))
        batches = DataLoader(TensorDataset(dr, ce, y), batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        for epoch in range(1, n_epochs + 1):
            model.train()
            for drug, cell, actual in batches:
                optimizer.zero_grad()
                prediction = model(drug_features[drug].to(device), normalized[cell].to(device))
                loss = (prediction - actual.to(device)).square().mean()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss.")
                loss.backward()
                optimizer.step()
            if callback:
                callback(epoch, model, normalized)
        return model, normalized, center, scale

    @torch.inference_mode()
    def predict(model, normalized, row_indices):
        model.eval()
        dr, ce = row_indices
        scores = torch.cat([
            model(drug_features[d].to(device), normalized[c].to(device)).cpu()
            for d, c in zip(dr.split(2048), ce.split(2048), strict=True)
        ]).numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite predictions.")
        return scores

    valid_indices = indices(validation)
    history = []

    def validate(epoch, model, normalized):
        prediction = predict(model, normalized, valid_indices)
        score, scored = within_drug(validation.value, prediction, validation.drug_id)
        mae = float(np.abs(prediction - validation.value.to_numpy()).mean())
        history.append({"epoch": epoch, "within_drug_spearman": score, "mae": mae, "drugs_scored": scored})
        print(f"{args.architecture}: validation epoch {epoch}, Spearman {score:.4f}, MAE {mae:.4f}", flush=True)

    train_model(train, args.epochs, validate)
    best = max(history, key=lambda row: (row["within_drug_spearman"], -row["mae"]))
    print(f"{args.architecture}: refitting on all {len(source):,} rows for {best['epoch']} epochs.", flush=True)
    final_model, normalized, center, scale = train_model(source, best["epoch"], None)
    args.output.mkdir(parents=True)
    for study, frame in targets.items():
        pd.DataFrame({"record_id": frame.record_id, "prediction": predict(final_model, normalized, indices(frame))}) \
            .to_csv(args.output / f"chemberta_{study}_test.csv", index=False)
    torch.save({"state_dict": final_model.cpu().state_dict(), "cell_mean": center,
                "cell_scale": scale, "cell_columns": raw_cells.columns.tolist()}, args.output / "regressor.pt")
    report = {
        "architecture": args.architecture, "encoder": metadata["model"], "encoder_frozen": True,
        "regressor_parameters": sum(p.numel() for p in final_model.parameters()), "seed": args.seed,
        "loss": "mean squared error", "batch_size": batch_size, "learning_rate": lr,
        "source_drug_holdout_fraction": 0.2, "heldout_drugs": holdout_drugs,
        "model_selection_train_records": len(train), "model_selection_validation_records": len(validation),
        "model_selection_train_drugs": train.drug_id.nunique(), "model_selection_validation_drugs": len(holdout_drugs),
        "refit_train_records": len(source), "best_validation": best, "validation_history": history,
        "target_records": {study: len(frame) for study, frame in targets.items()},
        "aac_sha256": metadata["aac_sha256"], "expression_sha256": provenance["sha256"][expression.name],
        "seconds": round(perf_counter() - started, 2),
    }
    (args.output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{args.architecture}: completed in {report['seconds']}s.", flush=True)


if __name__ == "__main__":
    main()
