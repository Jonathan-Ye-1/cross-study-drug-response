"""Check frozen target selection and paired scoring."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from drp.workflow import make_split

path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_adaptation.py"
spec = importlib.util.spec_from_file_location("evaluate_adaptation", path)
workflow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workflow)


def test_frozen_comparison(tmp_path):
    data = pd.DataFrame([
        {
            "record_id": f"{dataset}-{cell}-{drug}", "dataset": dataset,
            "cell_id": str(cell), "drug_id": str(drug),
            "endpoint": "ln_ic50", "unit": "ln(uM)", "value": float(cell + drug),
        }
        for dataset, cells, drugs in (("A", range(10), range(2)), ("B", range(20), range(3)))
        for cell in cells for drug in drugs
    ])
    source = make_split(data, "A", "cell")
    roster = workflow.freeze(data, source, "B", 42, .05, tmp_path / "split")
    reordered = workflow.freeze(data.iloc[::-1], source, "B", 42, .05, tmp_path / "reordered")
    pd.testing.assert_frame_equal(roster, reordered)
    adapted = roster.query("partition == 'adaptation'")
    held_out = roster.query("partition == 'test'")
    assert adapted.cell_id.nunique() == 1
    assert len(held_out) == 57
    assert set(adapted.cell_id).isdisjoint(held_out.cell_id)

    baseline = data[data.dataset == "B"].assign(prediction=lambda rows: rows.value + 2)
    lora = baseline[baseline.record_id.isin(held_out.record_id)].iloc[::-1].copy()
    lora["prediction"] = lora.value
    compared = workflow.compare(data, roster, baseline, tmp_path / "comparison", lora)
    assert set(compared.record_id) == set(held_out.record_id)
    assert np.allclose(compared.value, compared.linear)
    assert np.allclose(compared.value, compared.lora)
    assert len(pd.read_csv(tmp_path / "comparison" / "lora" / "subgroups.csv")) == 4

    with pytest.raises(ValueError, match="LoRA: prediction IDs differ"):
        workflow.compare(data, roster, baseline, tmp_path / "incomplete", lora.iloc[1:])
    with pytest.raises(ValueError, match="unique and finite"):
        workflow.compare(data, roster, baseline, tmp_path / "duplicated", pd.concat([lora, lora.iloc[:1]]))
