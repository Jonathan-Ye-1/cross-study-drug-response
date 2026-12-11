"""Train an AAC regressor with a same-drug pairwise ranking term."""
import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class AACRegressor(nn.Module):
    def __init__(self, drug_size, cell_size):
        super().__init__()
        self.drug = nn.Sequential(nn.Linear(drug_size, 64), nn.ReLU())
        self.cell = nn.Sequential(nn.Linear(cell_size, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 64), nn.ReLU())
        self.response = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1), nn.Sigmoid())

    def forward(self, drug, cell):
        return self.response(torch.cat((self.drug(drug), self.cell(cell)), dim=1)).squeeze(1)


def aligned(table, keys, name):
    missing = pd.Index(keys).difference(table.index)
    if len(missing):
        raise ValueError(f"{len(missing)} distinct IDs lack {name}: {missing[:5].tolist()}")
    matrix = table.loc[keys].to_numpy(dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains nonfinite values.")
    return torch.from_numpy(matrix)


def within_drug(actual, predicted, drug):
    scores = []
    for _, group in pd.DataFrame({"actual": actual, "prediction": predicted, "drug": drug}).groupby("drug"):
        if len(group) >= 3 and group.actual.nunique() > 1 and group.prediction.nunique() > 1:
            scores.append(group.actual.rank().corr(group.prediction.rank()))
    if not scores:
        raise ValueError("No drug has defined validation Spearman.")
    return float(np.mean(scores)), len(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cell-features", type=Path, help="A's processed cell expression Parquet.")
    mode.add_argument("--smoke", action="store_true", help="Exercise the pipeline with mock cell features.")
    parser.add_argument("--targets", nargs="+", default=["CCLE", "gCSI"], choices=["CCLE", "gCSI", "CTRPv2", "PRISM"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or len(set(args.targets)) != len(args.targets):
        parser.error("Counts must be positive and targets must be distinct.")
    if args.output.exists():
        raise FileExistsError(args.output)

    started = perf_counter()
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    manifests = args.project / "splits/candidate_aac"
    split_info = json.loads((manifests / "run.json").read_text())
    encoding = json.loads(args.embeddings.with_name("run.json").read_text())
    if encoding["mode"] != "complete" or encoding["aac_sha256"] != split_info["input_sha256"]:
        raise ValueError("Use complete drug embeddings matching the AAC table.")
    columns = ["record_id", "drug_id", "cell_id", "partition"]
    source = pd.read_csv(manifests / "source_split.csv", usecols=columns, dtype="string")
    target = {
        study: pd.read_csv(manifests / f"target_split_{study}.csv", usecols=columns, dtype="string")
        .query("partition == 'test'").reset_index(drop=True)
        for study in args.targets
    }
    labels = pd.read_csv(args.project / "data/exp2_aac.csv.gz", usecols=["record_id", "value"])
    source = source.merge(labels, on="record_id", how="left", validate="one_to_one")
    if not source.value.between(0, 1).all():
        raise ValueError("A source AAC label is missing or outside [0, 1].")
    train = source.query("partition == 'train'").reset_index(drop=True)
    valid = source.query("partition == 'validation'").reset_index(drop=True)
    with np.load(args.embeddings, allow_pickle=False) as saved:
        drugs = pd.DataFrame(saved["embedding"], index=saved["drug_id"])
    if args.smoke:
        train = train.head(256).reset_index(drop=True)
        valid = valid.head(256).reset_index(drop=True)
        target = {study: frame.head(24).copy() for study, frame in target.items()}
        mock_ids = pd.unique(pd.concat([x.cell_id for x in [train, valid, *target.values()]]))
        cells = pd.DataFrame(np.random.default_rng(args.seed).normal(size=(len(mock_ids), 12)), index=mock_ids)
    else:
        cells = pd.read_parquet(args.cell_features)
        if "MODEL_ID" in cells.columns:
            cells = cells.set_index("MODEL_ID")
    if not cells.index.is_unique or not drugs.index.is_unique:
        raise ValueError("Feature IDs must be unique.")

    # Fit preprocessing from distinct training cells only.
    training_cells = aligned(cells, train.cell_id.unique(), "cell-expression features")
    mean = training_cells.mean(dim=0)
    scale = training_cells.std(dim=0, correction=0).clamp_min(1e-6)

    def inputs(frame):
        return aligned(drugs, frame.drug_id, "drug embeddings"), (
            aligned(cells, frame.cell_id, "cell-expression features") - mean
        ) / scale

    train_input, valid_input = inputs(train), inputs(valid)
    y = torch.tensor(train.value.to_numpy(dtype=np.float32))
    loader = DataLoader(TensorDataset(torch.arange(len(train))), batch_size=args.batch_size, shuffle=True)
    groups = list(train.groupby("drug_id", sort=False).indices.values())
    pair_rng = np.random.default_rng(args.seed)
    rank_weight = 0.05
    rank_temperature = 0.1
    model = AACRegressor(drugs.shape[1], cells.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    @torch.inference_mode()
    def predict(tensors):
        model.eval()
        return torch.cat([
            model(a.to(device), b.to(device)).cpu()
            for a, b in zip(*(x.split(args.batch_size) for x in tensors), strict=True)
        ]).numpy()

    best_key = (-np.inf, -np.inf)
    best_weights = None
    history = []
    for epoch in range(1, (1 if args.smoke else args.epochs) + 1):
        model.train()
        partner = np.arange(len(train))
        for group in groups:
            if len(group) > 1:
                # Each training row has a partner from the same drug.
                offset = pair_rng.integers(1, len(group), size=len(group))
                partner[group] = group[(np.arange(len(group)) + offset) % len(group)]
        partner = torch.from_numpy(partner)
        comparable_pairs = 0
        for (idx,) in loader:
            other = partner[idx]
            observed = y[idx].to(device)
            sign = (y[idx] - y[other]).sign().to(device)
            comparable = sign.ne(0)
            comparable_pairs += int(comparable.sum())
            combined = torch.cat((idx, other))
            optimizer.zero_grad()
            prediction, paired_prediction = model(
                train_input[0][combined].to(device), train_input[1][combined].to(device)
            ).chunk(2)
            penalty = torch.nn.functional.softplus(-sign * (prediction - paired_prediction) / rank_temperature)
            rank_loss = (penalty * comparable).sum() / comparable.sum().clamp_min(1)
            loss = loss_fn(prediction, observed) + rank_weight * rank_loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss.")
            loss.backward()
            optimizer.step()
        estimate = predict(valid_input)
        ranking, usable_drugs = within_drug(valid.value, estimate, valid.drug_id)
        mae = float(np.abs(valid.value.to_numpy() - estimate).mean())
        history.append({"epoch": epoch, "within_drug_spearman": ranking, "mae": mae, "drugs": usable_drugs,
                        "ordered_training_pairs": comparable_pairs})
        print(f"Epoch {epoch}: validation drug Spearman {ranking:.4f}, MAE {mae:.4f}", flush=True)
        key = (ranking, -mae)
        if key > best_key:
            best_key, best_weights, best_epoch = key, copy.deepcopy(model.state_dict()), epoch

    model.load_state_dict(best_weights)
    args.output.mkdir(parents=True)
    for study, frame in target.items():
        pred = np.concatenate([
            predict(inputs(frame.iloc[start:start + 8192]))
            for start in range(0, len(frame), 8192)
        ])
        if not np.isfinite(pred).all():
            raise ValueError(f"{study} has nonfinite predictions.")
        suffix = "MOCK" if args.smoke else "test"
        pd.DataFrame({"record_id": frame.record_id, "prediction": pred}).to_csv(
            args.output / f"chemberta_{study}_{suffix}.csv", index=False
        )
    if not args.smoke:
        torch.save({"state_dict": model.cpu().state_dict(), "cell_mean": mean, "cell_scale": scale,
                    "cell_columns": cells.columns.tolist()}, args.output / "regressor.pt")
    report = {"mode": "mock_cell_features" if args.smoke else "frozen_encoder_with_expression_and_ranking",
              "model": encoding["model"], "revision": encoding["revision"], "seed": args.seed,
              "aac_sha256": split_info["input_sha256"], "device": str(device), "train_rows": len(train),
              "validation_rows": len(valid), "target_rows": {k: len(v) for k, v in target.items()},
              "learning_rate": 1e-3, "batch_size": args.batch_size, "loss": "mean squared error + weighted within-drug pairwise logistic loss",
              "ranking_weight": rank_weight, "ranking_temperature": rank_temperature,
              "regressor_parameters": sum(p.numel() for p in model.parameters()),
              "best_epoch": best_epoch, "validation_history": history, "seconds": round(perf_counter() - started, 2)}
    (args.output / "run.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
