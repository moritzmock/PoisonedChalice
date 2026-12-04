#!/usr/bin/env python3
"""Fit the judge on held-out train rows, freeze it, then evaluate validation once."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from M4_TriViewEnsemble.deployable_judge.judge import fit_deployable_judge
from M4_TriViewEnsemble.ensemble import evaluate_scores


def read(path):
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def align_three(m1_path, m2_path, m3_path, *, require_labels):
    m1, m2, m3 = read(m1_path), read(m2_path), read(m3_path)
    for name, frame in (("m1", m1), ("m2", m2), ("m3", m3)):
        if frame.sample_id.isna().any() or frame.sample_id.duplicated().any():
            raise ValueError(f"{name} requires unique sample_id values")
    m1_score = "score_equal_mean" if "score_equal_mean" in m1 else "score"
    a = m1[["sample_id", "membership", m1_score]].copy()
    a["label_m1"] = a.membership.map({"non-member": 0, "member": 1})
    a = a.rename(columns={m1_score: "m1"})
    b = m2[["sample_id", "y", "probe_52"]].rename(
        columns={"y": "label_m2", "probe_52": "m2"})
    c = m3[["sample_id", "label_visible", "p_member"]].rename(
        columns={"label_visible": "label_m3", "p_member": "m3"})
    joined = a.merge(b, on="sample_id", validate="one_to_one").merge(
        c, on="sample_id", validate="one_to_one")
    if len(joined) != len(a) or len(joined) != len(b) or len(joined) != len(c):
        raise ValueError("Expert files do not cover identical sample IDs")
    labels = joined[["label_m1", "label_m2", "label_m3"]].astype(float)
    masks = labels.notna().to_numpy()
    if not np.equal(masks, masks[:, [0]]).all():
        raise ValueError("Expert label masks disagree")
    visible = masks[:, 0]
    values = labels.loc[visible].to_numpy()
    if not np.equal(values, values[:, [0]]).all():
        raise ValueError("Expert labels disagree")
    if require_labels and not visible.all():
        raise ValueError("Calibration predictions must all have training labels")
    scores = joined[["m1", "m2", "m3"]].astype(float)
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Expert scores must be finite")
    return pd.DataFrame({
        "sample_key": joined.sample_id.astype(str),
        "label": labels.label_m1,
        **{name: scores[name].to_numpy() for name in ("m1", "m2", "m3")},
    }).sort_values("sample_key").reset_index(drop=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for split in ("calibration", "validation"):
        for expert in ("m1", "m2", "m3"):
            parser.add_argument(f"--{split}-{expert}", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit("Output directory is not empty")
    output.mkdir(parents=True, exist_ok=True)
    calibration_paths = {name: getattr(args, f"calibration_{name}").resolve()
                         for name in ("m1", "m2", "m3")}
    validation_paths = {name: getattr(args, f"validation_{name}").resolve()
                        for name in ("m1", "m2", "m3")}
    calibration = align_three(*calibration_paths.values(), require_labels=True)
    validation = align_three(*validation_paths.values(), require_labels=False)
    if set(calibration.sample_key) & set(validation.sample_key):
        raise ValueError("Calibration and validation sample IDs overlap")
    judge, internal_oof = fit_deployable_judge(calibration, seed=args.seed)
    methods = judge.predict_methods(validation.m1, validation.m2, validation.m3)
    predictions = validation[["sample_key", "label"]].copy()
    for name, values in methods.items():
        predictions[name] = np.asarray(values).round(12)
    visible = predictions.label.notna()
    metrics = evaluate_scores(
        predictions.loc[visible].reset_index(drop=True), reference="m1",
        bootstrap=args.bootstrap, seed=args.seed)
    predictions.to_parquet(output / "validation_predictions.parquet", index=False)
    predictions.to_csv(output / "validation_predictions.csv", index=False)
    metrics.to_csv(output / "validation_metrics.csv", index=False)
    joblib.dump(judge, output / "deployable_judge.joblib")
    atomic_json(output / "manifest.json", {
        "design": "held_out_training_calibration_then_frozen_validation_evaluation",
        "batch_independent_inference": True,
        "calibration_rows": len(calibration),
        "validation_prediction_rows": len(validation),
        "visible_validation_rows": int(visible.sum()),
        "masked_validation_rows": int((~visible).sum()),
        "selected_logistic_c": judge.selected_c,
        "logistic_internal_oof_auc": judge.internal_oof_auc,
        "logistic_coefficients": judge.logistic.coef_[0].tolist(),
        "logistic_intercept": float(judge.logistic.intercept_[0]),
        "learned_fusions": {
            name: {
                "selected_c": judge.selected_cs[name],
                "internal_oof_auc": judge.internal_oof_aucs[name],
                "coefficients": judge.logistics[name].coef_[0].tolist(),
                "intercept": float(judge.logistics[name].intercept_[0]),
            }
            for name in judge.logistics
        },
        "calibration_inputs": {name: {"path": str(path), "sha256": sha256(path)}
                               for name, path in calibration_paths.items()},
        "validation_inputs": {name: {"path": str(path), "sha256": sha256(path)}
                              for name, path in validation_paths.items()},
        "warning": "Public validation labels were inspected in earlier experiments; results are exploratory.",
    })
    print(metrics.sort_values("roc_auc", ascending=False).to_string(index=False))
    print(f"Saved deployable judge experiment: {output}")


if __name__ == "__main__":
    main()
