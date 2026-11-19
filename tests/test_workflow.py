"""Check split isolation and paired evaluation."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from drp.workflow import calibrate, make_split, read_data, score


def sample_frame():
    rows = []
    for cell in range(10):
        for drug in range(6):
            rows.append({
                "record_id": f"{cell}-{drug}", "dataset": "source", "cell_id": str(cell),
                "drug_id": str(drug), "endpoint": "ln_ic50", "unit": "ln(uM)",
                "value": float(cell + drug), "prediction": float(cell + drug + 2),
                "cell_seen": False, "drug_seen": True,
            })
    return pd.DataFrame(rows)


@pytest.mark.parametrize("group", ["cell", "drug", "both"])
def test_group_split_has_no_entity_overlap(group):
    frame = sample_frame()
    split = make_split(frame, "source", group)
    joined = frame.merge(split, on="record_id")
    keys = ["cell_id", "drug_id"] if group == "both" else [f"{group}_id"]
    for key in keys:
        assert not set(joined.loc[joined.partition == "train", key]) & set(joined.loc[joined.partition == "validation", key])


def test_calibration_uses_disjoint_cells_and_paired_test_rows(tmp_path):
    adaptation, test = calibrate(sample_frame(), 0.2, 42, tmp_path)
    assert not set(adaptation.cell_id) & set(test.cell_id)
    assert len(test) == 48
    assert np.allclose(test.value, test.calibrated_prediction)


def test_constant_target_has_no_defined_r2():
    frame = sample_frame()
    frame["value"] = 1
    assert score(frame)["r2"] is None


def test_mixed_endpoints_are_rejected(tmp_path):
    frame = sample_frame()
    frame.loc[0, "endpoint"] = "gi50"
    path = tmp_path / "mixed.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="endpoint"):
        read_data(path)


def test_numeric_parser_rejects_explanations():
    path = Path(__file__).resolve().parents[1] / "scripts" / "predict_txgemma.py"
    spec = importlib.util.spec_from_file_location("predict_txgemma", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.parse_number(" -1.25e-2 ") == -0.0125
    assert module.parse_number("IC50 is 2") is None
    assert module.parse_number("nan") is None
