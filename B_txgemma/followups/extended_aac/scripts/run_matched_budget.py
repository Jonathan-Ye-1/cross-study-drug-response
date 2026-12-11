"""Compare AAC training sources with a fixed optimization budget."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch


STUDIES = ("CCLE", "gCSI", "PRISM")
SEEDS = (42, 43, 44)
ARMS = {
    "gdsc2_morgan": ("gdsc2", True),
    "ctrpv2_morgan": ("ctrpv2", True),
    "pooled_morgan": ("pooled", True),
    "balanced_morgan": ("balanced", True),
    "balanced_cell_only": ("balanced", False),
    "balanced_rank_morgan": ("balanced", True),
    "gdsc2_double_steps": ("gdsc2", True),
    "gdsc2_plus_ctrpv2_equal_steps": ("augmented", True),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=["gdsc2_double_steps", "gdsc2_plus_ctrpv2_equal_steps"])
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.arms)) != len(args.arms):
        parser.error("Epoch count must be positive and arms unique.")
    if args.output.exists():
        raise FileExistsError(args.output)
    started = perf_counter()
    project = args.project.resolve()
    torch.set_num_threads(4)
    sys.path.insert(0, str(project / "results/chemberta_frozen_20261208"))
    from train_chemberta_regressor import AACRegressor

    manifest_dir = project / "splits/candidate_aac"
    data_dir = project / "data/a_exp2_features_20261208"
    aac = project / "data/exp2_aac.csv.gz"
    expected_files = json.loads((project / "results/chemberta_frozen_20261208/feature_inputs.json").read_text())["sha256"]
    expected_files[str(aac)] = json.loads((manifest_dir / "run.json").read_text())["input_sha256"]
    for path, digest in expected_files.items():
        with (data_dir / path).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum changed: {path}.")

    cols = ["record_id", "drug_id", "cell_id", "partition"]
    gdsc = pd.read_csv(manifest_dir / "source_split.csv", usecols=cols).query('partition == "train"').reset_index(drop=True)
    ctrp = pd.read_csv(manifest_dir / "target_split_CTRPv2.csv", usecols=cols).reset_index(drop=True)
    sets = {study: pd.read_csv(manifest_dir / f"target_split_{study}.csv", usecols=cols)
            .query('partition == "test"').reset_index(drop=True) for study in STUDIES}
    labels = pd.read_csv(aac, usecols=["record_id", "value"]).set_index("record_id", verify_integrity=True).value
    frames = pd.concat([gdsc, ctrp], ignore_index=True)
    if frames.record_id.duplicated().any():
        raise ValueError("Duplicate source record_id.")
    y = torch.tensor(labels.loc[frames.record_id].to_numpy(dtype=np.float32))
    if not (torch.isfinite(y).all() and y.ge(0).all() and y.le(1).all()):
        raise ValueError("Missing or invalid source labels.")
    del labels
    n_gdsc, n_ctrp = len(gdsc), len(ctrp)
    drugs = pd.read_parquet(data_dir / "drug_morgan1024.parquet")
    cells = pd.read_parquet(data_dir / "cell_lincs978_log2cpm.parquet")
    if not (drugs.index.is_unique and cells.index.is_unique):
        raise ValueError("Duplicate feature IDs.")
    drug_features = torch.tensor(drugs.to_numpy(dtype=np.float32))
    cell_features = torch.tensor(cells.to_numpy(dtype=np.float32))
    if not (torch.isfinite(drug_features).all() and torch.isfinite(cell_features).all()):
        raise ValueError("Nonfinite features.")

    def indices(frame):
        drug, cell = drugs.index.get_indexer(frame.drug_id), cells.index.get_indexer(frame.cell_id)
        if (drug < 0).any() or (cell < 0).any():
            raise ValueError("Missing features in a manifest.")
        return torch.from_numpy(drug), torch.from_numpy(cell)

    d, c = indices(frames)
    targets = {key: indices(frame) for key, frame in sets.items()}
    fingerprint_off = torch.zeros((1, drug_features.shape[1]), dtype=drug_features.dtype)
    batch_size, lr = 256, 0.001
    n_budget = n_gdsc
    drug_study = pd.factorize(pd.MultiIndex.from_arrays([
        np.arange(len(frames)) >= n_gdsc, frames.drug_id
    ]), sort=True)[0]
    rank_weight, rank_temperature = 0.05, 0.1

    def same_study_drug_partners(order, rng):
        ids = drug_study[order.numpy()]
        sorted_positions = np.argsort(ids, kind="stable")
        sorted_groups = ids[sorted_positions]
        breaks = np.flatnonzero(sorted_groups[1:] != sorted_groups[:-1]) + 1
        paired = order.clone()
        for indices in np.split(sorted_positions, breaks):
            if len(indices) < 2:
                continue
            offsets = rng.integers(1, len(indices), size=len(indices))
            paired[indices] = order[indices[(np.arange(len(indices)) + offsets) % len(indices)]]
        return paired

    def draw(mode, gen):
        if mode == "gdsc2":
            return torch.randperm(n_gdsc, generator=gen)
        if mode == "ctrpv2":
            return n_gdsc + torch.randperm(n_ctrp, generator=gen)[:n_budget]
        if mode == "pooled":
            return torch.randperm(n_gdsc + n_ctrp, generator=gen)[:n_budget]
        if mode == "augmented":
            joined = torch.cat((torch.arange(n_gdsc), n_gdsc + torch.randperm(n_ctrp, generator=gen)[:n_gdsc]))
            return joined[torch.randperm(len(joined), generator=gen)]
        n_left = n_budget // 2
        order = torch.cat([torch.randperm(n_gdsc, generator=gen)[:n_left],
                           n_gdsc + torch.randperm(n_ctrp, generator=gen)[:n_budget - n_left]])
        return order[torch.randperm(n_budget, generator=gen)]

    @torch.inference_mode()
    def predict(model, normal, test_indices, use_drugs):
        model.eval()
        dr, ce = test_indices
        parts = [
            model(drug_features[di] if use_drugs else fingerprint_off.expand(len(di), -1), normal[ci])
            for di, ci in zip(dr.split(2048), ce.split(2048), strict=True)
        ]
        result = torch.cat(parts).numpy()
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite prediction.")
        return result

    args.output.mkdir(parents=True)
    for arm in args.arms:
        mode, use_drugs = ARMS[arm]
        rank_training = arm == "balanced_rank_morgan"
        epochs = 2 * args.epochs if arm == "gdsc2_double_steps" else args.epochs
        rows_per_epoch = 2 * n_budget if mode == "augmented" else n_budget
        pool = c[:n_gdsc] if mode in ("gdsc2", "augmented") else c[n_gdsc:] if mode == "ctrpv2" else c
        available_cells = cell_features[pool.unique()]
        center = available_cells.mean(dim=0)
        scale = available_cells.std(dim=0, correction=0)
        normal = (cell_features - center) / torch.where(scale > 1e-6, scale, torch.ones_like(scale))
        out = args.output / arm
        out.mkdir()
        outputs = {key: [] for key in sets}
        source_draws = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            gen = torch.Generator().manual_seed(seed)
            rank_rng = np.random.default_rng(seed)
            model = AACRegressor(drug_features.shape[1], cell_features.shape[1])
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
            exposure = torch.zeros(len(frames), dtype=torch.bool)
            for _ in range(epochs):
                model.train()
                order = draw(mode, gen)
                exposure[order] = True
                partners = same_study_drug_partners(order, rank_rng) if rank_training else order
                for chosen, paired in zip(order.split(batch_size), partners.split(batch_size), strict=True):
                    optimizer.zero_grad()
                    if rank_training:
                        rows = torch.cat((chosen, paired))
                        predicted, predicted_partner = model(drug_features[d[rows]], normal[c[rows]]).chunk(2)
                        sign = (y[chosen] - y[paired]).sign()
                        eligible = sign.ne(0)
                        penalty = torch.nn.functional.softplus(-sign * (predicted - predicted_partner) / rank_temperature)
                        pairwise = (penalty * eligible).sum() / eligible.sum().clamp_min(1)
                        loss = (predicted - y[chosen]).square().mean() + rank_weight * pairwise
                    else:
                        drug = drug_features[d[chosen]] if use_drugs else fingerprint_off.expand(len(chosen), -1)
                        loss = (model(drug, normal[c[chosen]]) - y[chosen]).square().mean()
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite loss.")
                    loss.backward()
                    optimizer.step()
            source_draws.append({"seed": seed, "unique_gdsc2_rows": int(exposure[:n_gdsc].sum()),
                                 "unique_ctrpv2_rows": int(exposure[n_gdsc:].sum())})
            for key in sets:
                outputs[key].append(predict(model, normal, targets[key], use_drugs))
            torch.save({"state_dict": model.state_dict(), "expression_center": center, "expression_scale": scale},
                       out / f"regressor_seed{seed}.pt")
        for study, pred in outputs.items():
            values = np.asarray(pred).mean(axis=0, dtype=np.float64)
            pd.DataFrame({"record_id": sets[study].record_id, "prediction": values}).to_csv(
                out / f"{study}_test.csv.gz", index=False,
                compression={"method": "gzip", "compresslevel": 3, "mtime": 1},
            )
            np.savez_compressed(out / f"{study}_seeds.npz", predictions=np.asarray(pred))
        meta = {"arm": arm, "mode": mode, "reads_drug": use_drugs, "epochs": epochs, "seeds": SEEDS,
                "batch_size": batch_size, "lr": lr, "train_rows_per_epoch": rows_per_epoch,
                "row_exposures_per_seed": epochs * rows_per_epoch,
                "optimizer_steps_per_seed": epochs * ((rows_per_epoch + batch_size - 1) // batch_size),
                "expression_normalization_source": "GDSC2" if mode in ("gdsc2", "augmented") else mode,
                "pairwise_rank_weight": rank_weight if rank_training else 0.0,
                "pairwise_rank_temperature": rank_temperature if rank_training else None,
                "training_pool_records": {"GDSC2": n_gdsc if mode != "ctrpv2" else 0,
                                          "CTRPv2": n_ctrp if mode != "gdsc2" else 0},
                "trainable_parameters": sum(p.numel() for p in model.parameters()),
                "unique_training_exposure": source_draws,
                "test_records": {key: len(frame) for key, frame in sets.items()},
                "fixed_epoch_count_from_previous_gdsc2_morgan_validation": 6,
                "seconds_elapsed": round(perf_counter() - started, 2)}
        (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(arm, 'completed', meta["seconds_elapsed"], 'seconds elapsed.', flush=True)


if __name__ == "__main__":
    main()
