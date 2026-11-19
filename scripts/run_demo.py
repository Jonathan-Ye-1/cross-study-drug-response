"""Run the workflow on synthetic responses."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drp.workflow import calibrate, evaluate, fit_tree, make_split, predict, read_data, write_prompts


def main():
    output = ROOT / "results" / "demo"
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    cells = rng.normal(size=(30, 4))
    drugs = rng.normal(size=(15, 3))
    rows = []
    for dataset, cell_range, drug_range, shift in [
        ("STUDY_A", range(20), range(10), 0.0),
        ("STUDY_B", range(10, 30), range(5, 15), 0.4),
    ]:
        for cell in cell_range:
            for drug in drug_range:
                value = 2 * cells[cell, 0] - drugs[drug, 0] + 0.5 * cells[cell, 1] * drugs[drug, 1]
                row = {
                    "record_id": f"{dataset}-{cell}-{drug}",
                    "dataset": dataset,
                    "cell_id": f"CELL_{cell:02}",
                    "drug_id": f"DRUG_{drug:02}",
                    "endpoint": "ln_ic50",
                    "unit": "ln(uM)",
                    "value": value + shift + rng.normal(scale=0.1),
                    "smiles": "CCO",
                    "cell_description": "Synthetic example cell line",
                }
                row.update({f"cell_feature_{i}": feature for i, feature in enumerate(cells[cell])})
                row.update({f"drug_feature_{i}": feature for i, feature in enumerate(drugs[drug])})
                rows.append(row)
    path = output / "prepared.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    frame = read_data(path)
    manifest = make_split(frame, "STUDY_A", "cell")
    manifest.to_csv(output / "source_split.csv", index=False)
    fit_tree(path, output / "source_split.csv", "random_forest", output / "rf", parameters={"n_estimators": 40, "n_jobs": 1})
    predictions = predict(frame, output / "rf" / "model.joblib", "STUDY_B")
    predictions.to_csv(output / "predictions.csv", index=False)
    evaluate(predictions, output / "evaluation")
    calibrate(predictions, 0.05, 42, output / "calibration")
    write_prompts(frame, manifest, output / "prompts")
    print(f"Synthetic workflow complete: {output}")


if __name__ == "__main__":
    main()
