#!/usr/bin/env python3
"""Fit M2 probe52 on base-training rows and score held-out training calibration rows."""

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch

REPOSITORY = Path(__file__).resolve().parents[2]
M2_ROOT = REPOSITORY / "M2_CalibratedMultiSignalAttack"
sys.path.insert(0, str(M2_ROOT))

from evaluate_forward20 import load_complete_run  # noqa: E402
from train_probe52 import (  # noqa: E402
    fit_all, make_internal_split, predict, tune_epochs,
)


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--assignments", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30)
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit("Output directory is not empty")
    output.mkdir(parents=True, exist_ok=True)
    manifest, frame = load_complete_run(args.run_dir.resolve())
    train = frame[(frame.split == "train") & frame.y.notna()].copy()
    assignments = pd.read_parquet(args.assignments.resolve())[
        ["sample_key", "sample_id", "content_sha256", "role"]
    ]
    train = train.merge(
        assignments, on=["sample_key", "sample_id", "content_sha256"],
        how="inner", validate="one_to_one",
    )
    base = train[train.role == "base_train"].reset_index(drop=True)
    calibration = train[train.role == "calibration"].reset_index(drop=True)
    if len(base) + len(calibration) != len(assignments) or not len(calibration):
        raise ValueError("Assignments do not cover the complete training feature table")
    fit_indices, tune_indices = make_internal_split(base, args.seed)
    best_epoch, tuning_auc, history = tune_epochs(
        base, fit_indices, tune_indices, device, args.seed, args.hidden, args.dropout,
        args.learning_rate, args.weight_decay, args.batch_size, args.max_epochs, args.patience,
    )
    history.to_csv(output / "tuning_history.csv", index=False)
    model, preprocessor, _ = fit_all(
        base, best_epoch, device, args.seed, args.hidden, args.dropout,
        args.learning_rate, args.weight_decay, args.batch_size,
    )
    calibration["probe_52"] = predict(
        model, preprocessor.transform(calibration), device)
    calibration[["sample_id", "y", "membership", "probe_52"]].to_csv(
        output / "calibration_predictions.csv", index=False)
    atomic_json(output / "experiment.json", {
        "dataset_commit": manifest["dataset_commit"],
        "model_commit": manifest["model_commit"],
        "base_train_rows": len(base), "calibration_rows": len(calibration),
        "selected_epoch": best_epoch, "internal_tuning_auc": tuning_auc,
        "seed": args.seed, "higher_score_means": "member",
    })
    print(f"M2 calibration predictions: {len(calibration)} rows")


if __name__ == "__main__":
    main()
