#!/usr/bin/env python3
"""Export one M3 ablation score in the deployable-judge input format."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def export_variant(input_path: Path, output_path: Path, variant: str) -> pd.DataFrame:
    frame = pd.read_csv(input_path)
    required = {"sample_id", "membership", variant}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing M3 columns: {sorted(missing)}")
    if frame.sample_id.isna().any() or frame.sample_id.duplicated().any():
        raise ValueError("M3 sample_id values must be present and unique")
    scores = pd.to_numeric(frame[variant], errors="raise")
    if not np.isfinite(scores).all() or not scores.between(0, 1).all():
        raise ValueError("M3 probabilities must be finite and within [0, 1]")
    labels = frame.membership.map({"non-member": 0.0, "member": 1.0})
    output = pd.DataFrame({
        "sample_id": frame.sample_id.astype(str),
        "label_visible": labels,
        "p_member": scores,
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_path}")
    output.to_csv(output_path, index=False)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    args = parser.parse_args(argv)
    output = export_variant(args.input, args.output, args.variant)
    print(f"Exported {len(output)} predictions to {args.output}")


if __name__ == "__main__":
    main()
