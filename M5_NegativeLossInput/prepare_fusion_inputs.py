#!/usr/bin/env python3
"""Adapt M5 predictions to the deployable three-expert fusion contract."""

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignments", type=Path, required=True)
    parser.add_argument("--m2-oof", type=Path, required=True)
    parser.add_argument("--m2-validation", type=Path, required=True)
    parser.add_argument("--m3-validation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit("Output directory is not empty")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    assignments = pd.read_parquet(args.assignments)
    calibration = assignments.loc[
        assignments.role == "calibration", ["sample_key", "sample_id", "y"]
    ]
    oof = pd.read_parquet(args.m2_oof, columns=["sample_key", "y", "gbm_depth3_length"])
    calibration = calibration.merge(oof, on=["sample_key", "y"], validate="one_to_one")
    if len(calibration) != int((assignments.role == "calibration").sum()):
        raise ValueError("M2 OOF predictions do not cover the calibration partition")
    calibration["membership"] = calibration.y.map({0: "non-member", 1: "member"})
    calibration = calibration.rename(columns={"gbm_depth3_length": "probe_52"})
    calibration.to_csv(args.output_dir / "calibration_m2.csv", index=False)

    validation = pd.read_csv(args.m2_validation)
    validation = validation.rename(columns={"full": "probe_52"})
    validation.to_csv(args.output_dir / "validation_m2.csv", index=False)

    m3 = pd.read_csv(args.m3_validation)
    m3.to_csv(args.output_dir / "validation_m3.csv", index=False)


if __name__ == "__main__":
    main()
