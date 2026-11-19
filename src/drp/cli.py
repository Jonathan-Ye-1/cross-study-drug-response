"""Command-line entry points."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .workflow import calibrate, evaluate, fit_tree, make_split, predict, read_data, read_predictions, write_prompts


def main():
    parser = argparse.ArgumentParser(description="Cross-study drug response workflows")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ["validate", "split", "train", "predict", "prompts"]:
        command = commands.add_parser(name)
        command.add_argument("--data", required=True)
        if name != "validate":
            command.add_argument("--output", required=True)
        if name in ["train", "prompts"]:
            command.add_argument("--split", required=True)
        if name in ["split", "train"]:
            command.add_argument("--seed", type=int, default=42)
        if name == "split":
            command.add_argument("--source", required=True)
            command.add_argument("--group", choices=["cell", "drug", "both"], default="cell")
            command.add_argument("--fraction", type=float, default=0.2)
        if name == "train":
            command.add_argument("--model", choices=["random_forest", "lightgbm"], required=True)
            command.add_argument("--parameters", help="JSON mapping model names to parameters")
        if name == "predict":
            command.add_argument("--model", required=True)
            command.add_argument("--dataset", required=True)
    for name in ["evaluate", "calibrate"]:
        command = commands.add_parser(name)
        command.add_argument("--predictions", required=True)
        command.add_argument("--output", required=True)
        if name == "calibrate":
            command.add_argument("--fraction", type=float, default=0.05)
            command.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "validate":
        frame = read_data(args.data)
        print(f"Validated {len(frame)} records across {frame.dataset.nunique()} studies.")
    elif args.command == "split":
        manifest = make_split(read_data(args.data), args.source, args.group, args.fraction, args.seed)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(args.output, index=False)
    elif args.command == "train":
        parameters = None
        if args.parameters:
            parameters = json.loads(Path(args.parameters).read_text(encoding="utf-8"))[args.model]
        fit_tree(args.data, args.split, args.model, args.output, args.seed, parameters)
    elif args.command == "predict":
        predictions = predict(read_data(args.data), args.model, args.dataset)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(args.output, index=False)
    elif args.command == "evaluate":
        evaluate(read_predictions(args.predictions), args.output)
    elif args.command == "calibrate":
        calibrate(read_predictions(args.predictions), args.fraction, args.seed, args.output)
    elif args.command == "prompts":
        manifest = pd.read_csv(args.split, dtype={"record_id": "string"})
        write_prompts(read_data(args.data), manifest, args.output)
