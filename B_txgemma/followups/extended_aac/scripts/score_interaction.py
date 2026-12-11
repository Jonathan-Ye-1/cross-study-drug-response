"""Score the drug-conditioned network against its equal-size concatenation control and LightGBM."""
import argparse
import io
import sys
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--concat", type=Path, required=True)
    args = parser.parse_args()
    frozen = args.project / "results/chemberta_frozen_20261208"
    sys.path.insert(0, str(frozen.resolve()))
    from score_chemberta_comparison import evaluate, read_predictions

    manifests = args.project / "splits/candidate_aac"
    data = pd.read_csv(args.project / "data/exp2_aac.csv.gz", usecols=["record_id", "value"],
                       dtype={"record_id": "string"}).set_index("record_id", verify_integrity=True)
    source = args.project.resolve().parent
    baseline_zip = next(source.glob("A_LightGBM_AAC_predictions_20261208*.zip"))
    results, rank_tables = [], []
    with ZipFile(baseline_zip) as outer:
        for study in ("CCLE", "gCSI", "CTRPv2", "PRISM"):
            manifest = pd.read_csv(manifests / f"target_split_{study}.csv", dtype={"record_id": "string"})
            manifest = manifest.set_index("record_id", verify_integrity=True)
            frame = manifest.loc[manifest.partition.eq("test"), ["drug_id", "drug_seen"]].copy()
            frame["actual"] = data.value.loc[frame.index]
            pred_name = f"chemberta_{study}_test.csv"
            for name, root in (("tuned", args.run), ("concat", args.concat)):
                with (root / pred_name).open("rb") as pred:
                    frame[name] = read_predictions(pred, frame.index, frame.index)
            if study in ("CCLE", "gCSI"):
                archive = next(source.glob(f"A_LightGBM_AAC_GDSC2to{study}_*.zip"))
            else:
                member = next(n for n in outer.namelist() if f"to{study}_" in n)
                archive = io.BytesIO(outer.read(member))
            with ZipFile(archive) as baseline, baseline.open("predictions.csv") as pred:
                frame["lightgbm"] = read_predictions(pred, frame.index, manifest.index)

            ranks = None
            for reference in ("concat", "lightgbm"):
                paired = frame.rename(columns={"tuned": "ChemBERTa_frozen", reference: "LightGBM"})
                rows, drugs = evaluate(paired)
                for row in rows:
                    renamed = {
                        key.replace("LightGBM_", "reference_")
                           .replace("ChemBERTa_frozen_", "conditioned_")
                           .replace("paired_diff_chemberta_minus_lightgbm", "paired_diff_conditioned_minus_reference"): value
                        for key, value in row.items()
                    }
                    results.append({"study": study, "reference": reference, **renamed})
                drugs = drugs.rename(columns={"LightGBM": reference, "ChemBERTa_frozen": "conditioned"})
                if ranks is None:
                    ranks = drugs
                else:
                    ranks = ranks.merge(drugs[["drug_id", reference]], on="drug_id", validate="one_to_one")
            rank_tables.append(ranks.assign(study=study))
            print(f"{study}: scored {len(frame):,} matched test records.", flush=True)
    summary = pd.DataFrame(results)
    summary.to_csv(args.run / "comparison_conditioned.csv", index=False, float_format="%.8f")
    pd.concat(rank_tables, ignore_index=True).to_csv(args.run / "per_drug_spearman.csv", index=False, float_format="%.8f")
    columns = ["study", "reference", "drug_group", "test_records", "reference_within_drug_spearman",
               "conditioned_within_drug_spearman", "paired_ci_low", "paired_ci_high"]
    print(summary[columns].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
