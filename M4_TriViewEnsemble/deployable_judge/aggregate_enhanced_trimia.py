#!/usr/bin/env python3
"""Aggregate enhanced-LSC deployable TriMIA metrics across five languages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


LANGUAGES = ("Go", "Java", "Python", "Ruby", "Rust")


def aggregate(input_root: Path, output_dir: Path):
    frames = []
    for language in LANGUAGES:
        path = input_root / language.lower() / "evaluation" / "validation_metrics.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing language metrics: {path}")
        frame = pd.read_csv(path)
        frame.insert(0, "language", language)
        frames.append(frame)
    language_metrics = pd.concat(frames, ignore_index=True)
    numeric = [
        "roc_auc", "average_precision", "tpr_at_fpr_0.01",
        "log_loss", "brier_score",
    ]
    macro = language_metrics.groupby("method", sort=False)[numeric].mean().reset_index()
    macro = macro.rename(columns={name: f"{name}_mean" for name in numeric})
    output_dir.mkdir(parents=True, exist_ok=True)
    language_metrics.to_csv(output_dir / "language_metrics.csv", index=False)
    macro.to_csv(output_dir / "macro_metrics.csv", index=False)
    best = macro.loc[macro.roc_auc_mean.idxmax()]
    summary = {
        "stage": "complete",
        "languages": list(LANGUAGES),
        "language_count": len(LANGUAGES),
        "best_macro_auc": {
            "method": best.method,
            "mean": float(best.roc_auc_mean),
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return language_metrics, macro


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    _, macro = aggregate(args.input_root, args.output_dir)
    print(macro.sort_values("roc_auc_mean", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
