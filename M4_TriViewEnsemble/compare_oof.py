#!/usr/bin/env python3
"""Fuse standardized expert scores using training-only out-of-fold calibration."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from M4_TriViewEnsemble.ensemble import (
    EXPERTS, build_comparisons, evaluate_scores, expert_correlations, fit_oof_calibrators,
)


def _read(path):
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _write_parquet(path, frame):
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof", type=Path, required=True,
                        help="Training predictions with sample_key,label,is_out_of_fold and four expert scores")
    parser.add_argument("--evaluation", type=Path, required=True,
                        help="Disjoint evaluation scores; labels may be missing for masked rows")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference", default="m1")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.bootstrap < 1:
        parser.error("bootstrap must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    oof = _read(args.oof.resolve())
    evaluation = _read(args.evaluation.resolve())
    required = {"sample_key", "label", *EXPERTS}
    missing = required - set(evaluation.columns)
    if missing:
        raise ValueError(f"Evaluation scores are missing columns: {sorted(missing)}")
    if evaluation.sample_key.isna().any() or evaluation.sample_key.duplicated().any():
        raise ValueError("Evaluation sample_key values must be unique and non-missing")
    overlap = set(oof.sample_key) & set(evaluation.sample_key)
    if overlap:
        raise ValueError(f"OOF training and evaluation keys overlap: {len(overlap)}")
    if not np.isfinite(evaluation[list(EXPERTS)].astype(float).to_numpy()).all():
        raise ValueError("Evaluation expert scores must be finite")
    calibrators = fit_oof_calibrators(oof)
    comparisons = build_comparisons(
        evaluation, calibration="oof_ecdf", calibrators=calibrators)
    visible = comparisons.label.notna()
    if visible.sum() < 2:
        raise ValueError("Evaluation metrics require visible labels")
    metrics = evaluate_scores(
        comparisons.loc[visible].reset_index(drop=True), reference=args.reference,
        bootstrap=args.bootstrap, seed=args.seed)
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit("Output directory is not empty; choose a fresh path")
    output.mkdir(parents=True, exist_ok=True)
    _write_parquet(output / "comparison_predictions.parquet", comparisons)
    comparisons.to_csv(output / "comparison_predictions.csv", index=False)
    metrics.to_csv(output / "comparison_metrics.csv", index=False)
    expert_correlations(evaluation).to_csv(output / "expert_spearman_correlations.csv")
    _write_json(output / "calibrators.json", {
        expert: calibrator.state() for expert, calibrator in calibrators.items()})
    _write_json(output / "comparison.json", {
        "calibration": "training_oof_ecdf", "exploratory_by_design": False,
        "warning": (
            "This design avoids evaluation-score calibration. The result is unbiased only if "
            "the supplied evaluation labels and scores were untouched during all design choices."
        ),
        "oof_rows": len(oof), "evaluation_rows": len(evaluation),
        "visible_evaluation_rows": int(visible.sum()), "masked_evaluation_rows": int((~visible).sum()),
        "bootstrap_samples": args.bootstrap, "bootstrap_seed": args.seed,
        "paired_reference": args.reference, "oof_path": str(args.oof.resolve()),
        "evaluation_path": str(args.evaluation.resolve()),
    })
    print(metrics.sort_values("roc_auc", ascending=False).to_string(index=False), flush=True)
    print(f"Saved OOF-calibrated M4 comparison: {output}", flush=True)
    return metrics


if __name__ == "__main__":
    main()
