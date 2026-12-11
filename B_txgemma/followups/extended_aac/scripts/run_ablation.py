"""Train three controlled AAC models using repeated whole-drug validation."""
import argparse
import hashlib
import io
import json
import sys
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset


SEEDS = (42, 43, 44)
STUDIES = ("CCLE", "gCSI", "CTRPv2", "PRISM")


class Study:
    def __init__(self, manifest, labels):
        self.frame = manifest
        self.y = labels.loc[manifest.record_id].to_numpy()
        self.group, self.drug_ids = pd.factorize(manifest.drug_id.to_numpy(), sort=True)
        self.counts = np.bincount(self.group)
        self.seen = manifest.groupby("drug_id").drug_seen.first().reindex(self.drug_ids).to_numpy(dtype=bool)
        self.actual_rank = self.centered_ranks(self.y)
        self.actual_ss = np.bincount(self.group, weights=self.actual_rank ** 2)

    def centered_ranks(self, values):
        ranked = pd.Series(values).groupby(self.group, sort=False).rank().to_numpy()
        mean = np.bincount(self.group, weights=ranked) / self.counts
        return ranked - mean[self.group]

    def score(self, values):
        pred = self.centered_ranks(values)
        cov = np.bincount(self.group, weights=self.actual_rank * pred)
        divisor = np.sqrt(self.actual_ss * np.bincount(self.group, weights=pred ** 2))
        corr = np.full(len(self.counts), np.nan)
        np.divide(cov, divisor, where=(divisor > 0) & (self.counts >= 3), out=corr)
        return corr


def fit_features(features, train_index, zscore):
    if not zscore:
        return features
    training = features[train_index.unique()]
    mean = training.mean(dim=0)
    scale = training.std(dim=0, correction=0)
    return (features - mean) / torch.where(scale > 1e-6, scale, torch.ones_like(scale))


def read_baseline(project, expected):
    samples = {}
    deliveries = project.parent
    with ZipFile(next(deliveries.glob("A_LightGBM_AAC_predictions_20261208*.zip"))) as outer:
        for name, study in expected.items():
            if name in ("CCLE", "gCSI"):
                source = next(deliveries.glob(f"A_LightGBM_AAC_GDSC2to{name}_*.zip"))
            else:
                member = next(name_ for name_ in outer.namelist() if f"to{name}_" in name_)
                source = io.BytesIO(outer.read(member))
            with ZipFile(source) as inner:
                frame = pd.read_csv(inner.open("predictions.csv"), usecols=["record_id", "prediction"])
            values = frame.set_index("record_id", verify_integrity=True).prediction.loc[study.frame.record_id].to_numpy()
            if not np.isfinite(values).all():
                raise ValueError("A baseline contains invalid test predictions.")
            samples[name] = values
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--molformer-cache", type=Path)
    parser.add_argument("--models", nargs="+", choices=["cell_only", "morgan", "morgan384", "chemberta", "molformer"],
                        default=["cell_only", "morgan", "chemberta"])
    args = parser.parse_args()
    if args.epochs <= 0 or len(set(args.models)) != len(args.models) or ("molformer" in args.models and args.molformer_cache is None):
        parser.error("Provide positive epochs, unique models and a cache for MoLFormer.")
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    project = args.project.resolve()
    frozen = project / "results/chemberta_frozen_20261208"
    sys.path.insert(0, str(frozen))
    from train_chemberta_regressor import AACRegressor

    torch.set_num_threads(4)
    manifest_path = project / "splits/candidate_aac"
    columns = ["record_id", "drug_id", "cell_id", "partition"]
    input_root = project / "data/a_exp2_features_20261208"
    aac = project / "data/exp2_aac.csv.gz"
    run_meta = json.loads((frozen / "run.json").read_text())
    inputs = json.loads((frozen / "feature_inputs.json").read_text())["sha256"]
    for path, digest in [(aac, run_meta["aac_sha256"]), *((input_root / f, h) for f, h in inputs.items())]:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Input checksum changed: {path.name}")
    label_table = pd.read_csv(aac, usecols=["record_id", "value"]).set_index("record_id", verify_integrity=True).value
    source = pd.read_csv(manifest_path / "source_split.csv", usecols=columns).query('partition == "train"').reset_index(drop=True)
    y = torch.tensor(label_table.loc[source.record_id].to_numpy(dtype=np.float32))
    external = {name: Study(pd.read_csv(manifest_path / f"target_split_{name}.csv", usecols=[*columns, "drug_seen"])
                            .query('partition == "test"').reset_index(drop=True), label_table) for name in STUDIES}
    all_studies = pd.concat([source, *(study.frame for study in external.values())], ignore_index=True)
    drugs = pd.Index(sorted(all_studies.drug_id.unique()))
    cells = pd.read_parquet(input_root / "cell_lincs978_log2cpm.parquet")
    if not cells.index.is_unique:
        raise ValueError("Duplicate expression IDs.")
    raw_cells = torch.tensor(cells.to_numpy(dtype=np.float32))
    if not torch.isfinite(raw_cells).all() or not torch.isfinite(y).all():
        raise ValueError("Nonfinite source values.")

    def indices(frame):
        d, c = drugs.get_indexer(frame.drug_id), cells.index.get_indexer(frame.cell_id)
        if (d < 0).any() or (c < 0).any():
            raise ValueError("An expected input ID has no features.")
        return torch.from_numpy(d), torch.from_numpy(c)

    source_index = indices(source)
    ext_idx = {k: indices(v.frame) for k, v in external.items()}
    holdouts = np.random.default_rng(42).permutation(sorted(source.drug_id.unique()))[:99].reshape(3, 33)
    holdout_specs = []
    for i, names in enumerate(holdouts):
        valid = source.drug_id.isin(names).to_numpy()
        train_ids, valid_ids = torch.from_numpy(np.flatnonzero(~valid)), torch.from_numpy(np.flatnonzero(valid))
        view = source.iloc[valid_ids.numpy()].reset_index(drop=True).assign(drug_seen=False)
        holdout_specs.append((train_ids, valid_ids, Study(view, label_table)))
    (args.output / "holdouts.json").write_text(json.dumps({
        "seeds": list(SEEDS), "heldout_drugs": [list(x) for x in holdouts],
        "holdout_sizes": [{"fit": len(t), "heldout": len(v)} for t, v, _ in holdout_specs],
        "aac_sha256": run_meta["aac_sha256"], "expression_sha256": inputs["cell_lincs978_log2cpm.parquet"],
    }, indent=2) + "\n")

    def drug_matrix(name):
        if name == "cell_only":
            return torch.zeros((len(drugs), 384))
        if name in ("morgan", "morgan384"):
            table = pd.read_parquet(input_root / "drug_morgan1024.parquet")
        else:
            cache_path = (frozen / "embeddings/chemberta_drug_embeddings.npz" if name == "chemberta"
                          else args.molformer_cache)
            with np.load(cache_path, allow_pickle=False) as cache:
                table = pd.DataFrame(cache["embedding"], index=cache["drug_id"])
        array = table.loc[drugs].to_numpy(dtype=np.float32)
        if not np.isfinite(array).all():
            raise ValueError(f"Nonfinite {name} features.")
        if name == "morgan384":
            # Fixed sign projection preserves comparable geometry in 384 features.
            rng = np.random.default_rng(42)
            signs = rng.choice(np.array([-1, 1], dtype=np.float32), size=(array.shape[1], 384))
            array = array @ (signs / np.float32(np.sqrt(384)))
        return torch.tensor(array)

    batch_size = 256

    @torch.inference_mode()
    def predict(model, drug_features, normalized, an_index):
        model.eval()
        d, c = an_index
        return torch.cat([model(drug_features[x], normalized[q])
                          for x, q in zip(d.split(2048), c.split(2048), strict=True)]).numpy()

    def fit(features, selected, seed, epochs, valid_ids=None, valid_study=None):
        torch.manual_seed(seed)
        model = AACRegressor(features.shape[1], raw_cells.shape[1])
        d, c = source_index
        normal = fit_features(raw_cells, c[selected], zscore=True)
        loader = DataLoader(TensorDataset(d[selected], c[selected], y[selected]), batch_size=batch_size, shuffle=True)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        history = []
        for i in range(epochs):
            model.train()
            for dr, ce, labels in loader:
                opt.zero_grad()
                loss = (model(features[dr], normal[ce]) - labels).square().mean()
                loss.backward()
                opt.step()
            if valid_ids is not None:
                pred = predict(model, features, normal, (d[valid_ids], c[valid_ids]))
                ranks = valid_study.score(pred)
                if np.isfinite(ranks).sum() != len(valid_study.drug_ids):
                    raise ValueError("Undefined score in the whole-drug validation.")
                history.append((float(np.mean(ranks)), float(np.abs(valid_study.y - pred).mean())))
        return model, normal, history

    summary, ranks_by_drug, validation = [], [], []
    all_src = torch.arange(len(source))
    for method in args.models:
        features = drug_matrix(method)
        histories = []
        for fold, (train_idx, val_idx, val_study) in enumerate(holdout_specs, start=1):
            model, _, history = fit(features, train_idx, SEEDS[fold - 1], args.epochs, val_idx, val_study)
            histories.append(history)
            validation.extend({"model": method, "fold": fold, "epoch": i, "within_drug_spearman": rho, "mae": mae}
                              for i, (rho, mae) in enumerate(history, 1))
        average = np.asarray(histories).mean(axis=0)
        best_epoch = max(range(len(average)), key=lambda i: (average[i, 0], -average[i, 1])) + 1
        print(f"{method}: chose epoch {best_epoch}, three-fold Spearman {average[best_epoch - 1, 0]:.4f}; refitting.", flush=True)
        model_dir = args.output / method
        model_dir.mkdir()
        predictions = {name: [] for name in external}
        param_count = sum(param.numel() for param in model.parameters())
        for seed in SEEDS:
            model, normal, _ = fit(features, all_src, seed, best_epoch)
            for name in external:
                predictions[name].append(predict(model, features, normal, ext_idx[name]))
            torch.save(model.state_dict(), model_dir / f"regressor_seed{seed}.pt")
        for name, study in external.items():
            ensemble = np.asarray(predictions[name]).mean(axis=0, dtype=np.float64)
            if not (np.isfinite(ensemble).all() and np.min(ensemble) >= 0 and np.max(ensemble) <= 1):
                raise ValueError(f"Invalid {method} predictions in {name}.")
            pd.DataFrame({"record_id": study.frame.record_id, "prediction": ensemble}).to_csv(
                model_dir / f"{name}_test.csv.gz", index=False, float_format="%.9g",
                compression={"method": "gzip", "compresslevel": 3, "mtime": 1}
            )
            for run, scores in zip([*SEEDS, "ensemble"], [*predictions[name], ensemble], strict=True):
                drug_scores = study.score(scores)
                ranks_by_drug.extend({"model": method, "study": name, "run": run, "drug_id": k, "drug_seen": seen,
                                      "test_records": n, "spearman": s}
                                     for k, seen, n, s in zip(study.drug_ids, study.seen, study.counts, drug_scores, strict=True))
                for group, eligible in (("all", np.ones(len(study.seen), dtype=bool)),
                                        ("seen", study.seen), ("unseen", ~study.seen)):
                    values = drug_scores[eligible]
                    defined = np.isfinite(values)
                    summary.append({"model": method, "study": name, "run": run, "drug_group": group,
                                    "test_records": int(study.counts[eligible].sum()), "test_drugs": len(values),
                                    "valid_drugs": int(defined.sum()), "within_drug_spearman": float(values[defined].mean())})
        (model_dir / "run.json").write_text(json.dumps({
            "model": method, "best_epoch": best_epoch, "validation_mean_spearman": average[best_epoch - 1, 0],
            "validation_fold_spearman": [h[best_epoch - 1][0] for h in histories], "seeds": SEEDS,
            "regressor_parameters": param_count, "train_rows": len(source),
            "predictions": "arithmetic mean of three prespecified refit seeds",
        }, indent=2) + "\n")
        print(f"{method}: all four predictions saved.", flush=True)
    baseline = read_baseline(project, external)
    for name, scores in baseline.items():
        s = external[name]
        values = s.score(scores)
        ranks_by_drug.extend({"model": "lightgbm_full", "study": name, "run": "baseline", "drug_id": k,
                              "drug_seen": seen, "test_records": n, "spearman": r}
                             for k, seen, n, r in zip(s.drug_ids, s.seen, s.counts, values, strict=True))
    pd.DataFrame(validation).to_csv(args.output / "inner_validation.csv", index=False)
    pd.DataFrame(summary).to_csv(args.output / "metrics.csv", index=False)
    pd.DataFrame(ranks_by_drug).to_csv(args.output / "per_drug.csv", index=False)
    print(f"Finished in {perf_counter() - started:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
