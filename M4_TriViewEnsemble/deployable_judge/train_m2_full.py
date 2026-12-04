#!/usr/bin/env python3
"""Fit the 52-signal M2 probe on a full language train split and score validation."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

REPOSITORY = Path(__file__).resolve().parents[2]
M2_ROOT = REPOSITORY / "M2_CalibratedMultiSignalAttack"
sys.path.insert(0, str(M2_ROOT))

from analyze_python import split_for_analysis  # noqa: E402
from evaluate_forward20 import load_complete_run  # noqa: E402
from train_probe52 import (  # noqa: E402
    fit_all, make_internal_split, predict, tune_epochs,
)


def atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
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
    if manifest["requested"].get("profile", "full") != "full":
        raise ValueError("The complete 52-signal M2 extraction is required")
    train, validation = split_for_analysis(frame)
    fit_indices, tune_indices = make_internal_split(train, args.seed)
    best_epoch, tuning_auc, history = tune_epochs(
        train, fit_indices, tune_indices, device, args.seed, args.hidden,
        args.dropout, args.learning_rate, args.weight_decay, args.batch_size,
        args.max_epochs, args.patience,
    )
    history.to_csv(output / "tuning_history.csv", index=False)
    model, preprocessor, _ = fit_all(
        train, best_epoch, device, args.seed, args.hidden, args.dropout,
        args.learning_rate, args.weight_decay, args.batch_size,
    )
    validation["probe_52"] = predict(
        model, preprocessor.transform(validation), device
    )
    predictions = validation[
        ["sample_key", "sample_id", "y", "membership", "metric_status", "probe_52"]
    ].copy()
    predictions.to_csv(output / "validation_predictions.csv", index=False)
    predictions.to_parquet(output / "validation_predictions.parquet", index=False)
    visible = (predictions.metric_status == "included") & predictions.y.notna()
    labels = predictions.loc[visible, "y"].astype(int)
    scores = predictions.loc[visible, "probe_52"]
    atomic_json(output / "experiment.json", {
        "language": manifest["requested"]["language"],
        "dataset_commit": manifest["dataset_commit"],
        "model_commit": manifest["model_commit"],
        "training_rows": len(train),
        "validation_rows": len(validation),
        "visible_validation_rows": int(visible.sum()),
        "selected_epoch": best_epoch,
        "internal_tuning_auc": tuning_auc,
        "validation_roc_auc": float(roc_auc_score(labels, scores)),
        "validation_average_precision": float(average_precision_score(labels, scores)),
        "seed": args.seed,
        "higher_score_means": "member",
    })
    print(
        f"M2 full validation predictions: {len(validation)} rows; "
        f"visible AUC={roc_auc_score(labels, scores):.6f}"
    )


if __name__ == "__main__":
    main()
