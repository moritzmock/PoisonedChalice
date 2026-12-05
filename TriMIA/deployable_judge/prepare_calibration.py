#!/usr/bin/env python3
"""Create a deterministic 80/20 base-training/calibration split from train only."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-train", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--calibration-fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.folds < 2 or not 0 <= args.calibration_fold < args.folds:
        parser.error("Require folds >= 2 and a valid calibration fold")
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit("Output directory is not empty")
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(args.source_train.resolve()).copy()
    required = {"sample_key", "sample_id", "content_sha256", "content", "membership", "y"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Source train snapshot misses columns: {sorted(missing)}")
    if len(frame) < args.folds * 2 or frame.sample_id.duplicated().any():
        raise ValueError("Expected unique training sample IDs and enough rows for the folds")
    if frame.content_sha256.duplicated().any() or frame.y.isna().any():
        raise ValueError("Training calibration source must be unique and fully labelled")
    splitter = StratifiedGroupKFold(args.folds, shuffle=True, random_state=args.seed)
    partitions = list(splitter.split(frame, frame.y.astype(int), frame.content_sha256))
    base_indices, calibration_indices = partitions[args.calibration_fold]
    base, calibration = frame.iloc[base_indices].copy(), frame.iloc[calibration_indices].copy()
    if set(base.content_sha256) & set(calibration.content_sha256):
        raise AssertionError("Base-training and calibration content overlap")
    if set(base.y.astype(int)) != {0, 1} or set(calibration.y.astype(int)) != {0, 1}:
        raise ValueError("Both partitions require both classes")
    base.to_parquet(output / "train.parquet", index=False)
    calibration.to_parquet(output / "validation.parquet", index=False)
    assignments = frame[["sample_key", "sample_id", "content_sha256", "y"]].copy()
    assignments["role"] = "base_train"
    assignments.loc[calibration.index, "role"] = "calibration"
    assignments.to_parquet(output / "assignments.parquet", index=False)
    atomic_json(output / "manifest.json", {
        "source_train": str(args.source_train.resolve()),
        "source_sha256": sha256(args.source_train),
        "seed": args.seed, "folds": args.folds,
        "calibration_fold": args.calibration_fold,
        "base_train_rows": len(base), "calibration_rows": len(calibration),
        "base_label_counts": base.membership.value_counts().to_dict(),
        "calibration_label_counts": calibration.membership.value_counts().to_dict(),
        "content_overlap": 0,
    })
    print(f"Prepared {len(base)} base-training and {len(calibration)} calibration rows")


if __name__ == "__main__":
    main()
