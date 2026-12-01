#!/usr/bin/env python3
"""Explore the predeclared M1/M2/M3 comparisons on existing saved predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from M4_TriViewEnsemble.adapters import load_saved_experts
from M4_TriViewEnsemble.ensemble import build_comparisons, evaluate_scores, expert_correlations


ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parent


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _parquet(path, frame):
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m1", type=Path, default=REPOSITORY / "data/results/weighted_probe_ablation/278685/ablation_predictions.csv")
    parser.add_argument("--m2", type=Path, default=REPOSITORY / "M2_CalibratedMultiSignalAttack/runs/probe52_278603/validation_predictions.csv")
    parser.add_argument("--m2-forward20", type=Path, default=REPOSITORY / "M2_CalibratedMultiSignalAttack/runs/python_forward20_full/comparison_278565/validation_predictions.csv")
    parser.add_argument("--m3", type=Path, default=REPOSITORY / "M3_LORA/cluster_results/job_278531/validation_predictions.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/saved_comparison")
    parser.add_argument("--reference", default="m1")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.bootstrap < 1:
        parser.error("bootstrap must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    inputs = {
        "m1": args.m1.resolve(), "m2": args.m2.resolve(),
        "m2_forward20": args.m2_forward20.resolve(), "m3": args.m3.resolve(),
    }
    missing = [str(path) for path in inputs.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing expert prediction files: {missing}")
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit("Output directory is not empty; choose a fresh path")
    output.mkdir(parents=True, exist_ok=True)

    aligned, audit = load_saved_experts(*inputs.values())
    comparisons = build_comparisons(aligned, calibration="batch_rank")
    visible = comparisons.label.notna()
    if visible.sum() < 2:
        raise ValueError("Comparison metrics require visible labels")
    metrics = evaluate_scores(
        comparisons.loc[visible].reset_index(drop=True), reference=args.reference,
        bootstrap=args.bootstrap, seed=args.seed)
    correlations = expert_correlations(aligned)

    _parquet(output / "aligned_expert_scores.parquet", aligned)
    _parquet(output / "comparison_predictions.parquet", comparisons)
    comparisons.to_csv(output / "comparison_predictions.csv", index=False)
    metrics.to_csv(output / "comparison_metrics.csv", index=False)
    correlations.to_csv(output / "expert_spearman_correlations.csv")
    _json(output / "comparison.json", {
        "calibration": "batch_rank", "exploratory": True,
        "warning": (
            "Post-hoc analysis of previously inspected public validation labels. "
            "Batch ranks use the evaluation score distribution without labels; use OOF ECDF mode for a new study."
        ),
        "alignment": audit, "bootstrap_samples": args.bootstrap,
        "prediction_rows": len(comparisons),
        "visible_evaluation_rows": int(visible.sum()),
        "masked_prediction_rows": int((~visible).sum()),
        "bootstrap_seed": args.seed, "paired_reference": args.reference,
        "input_files": {
            name: {"path": str(path), "sha256": _sha256(path)}
            for name, path in inputs.items()
        },
        "method_contract": {
            "m1": "M1 equal mean of selected weighted-activation layer probes",
            "m2": "M2 nonlinear probe over 52 signals",
            "m2_forward20": "M2 gradient-free forward-20 boosted classifier",
            "m3": "M3 Qwen2.5-0.5B LoRA membership probability",
            "pair_*__without_*": "Equal mean of the named two calibrated experts; also leave-one-expert-out",
            "triple_m1_m2_m3": "Equal mean of M1, M2-52, and M3 calibrated scores",
            "triple_m1_m2forward20_m3": "Efficiency variant replacing M2-52 with forward-20",
        },
    })
    print(metrics.sort_values("roc_auc", ascending=False).to_string(index=False), flush=True)
    print(f"Saved M4 comparison: {output}", flush=True)
    return metrics


if __name__ == "__main__":
    main()
