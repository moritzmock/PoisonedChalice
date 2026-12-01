#!/usr/bin/env python3
"""Evaluate a complete forward_20 extraction against archived full-run predictions."""

import argparse
import fcntl
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from analyze_python import CANDIDATES, make_model, metric_bootstrap, prepare, split_for_analysis
from schema import FORWARD_20, extraction_profiles
from storage import FeatureStore, ROOT, sha256_file, write_json, write_parquet


def load_complete_run(run_dir):
    run_dir = Path(run_dir).resolve()
    manifest = json.loads((run_dir / "extraction.json").read_text())
    if not manifest.get("complete"):
        raise ValueError(f"Extraction is incomplete: {run_dir}")
    identity = {
        "requested": manifest["requested"], "model_commit": manifest["model_commit"],
        "dataset_commit": manifest["dataset_commit"], "dataset_files": manifest["dataset_files"],
        "environment": manifest["environment"],
    }
    with (run_dir / ".extract.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Extraction is still running: {run_dir}") from error
        frame = FeatureStore(run_dir / "features", identity).read()
    expected = sum(item["selected_rows"] for item in manifest["dataset_files"].values())
    if len(frame) != expected:
        raise ValueError(f"Expected {expected} rows but read {len(frame)} from {run_dir}")
    return manifest, frame


def feature_agreement(compact, reference, columns=FORWARD_20, rtol=1e-3, atol=1e-4):
    """Check that independently extracted shared signals reproduce the full run."""
    if compact.sample_key.duplicated().any() or reference.sample_key.duplicated().any():
        raise ValueError("sample_key must be unique in both runs")
    left = compact.set_index("sample_key")
    right = reference.set_index("sample_key")
    if set(left.index) != set(right.index):
        raise ValueError("Compact and reference runs do not contain identical sample keys")
    right = right.loc[left.index]
    rows = []
    for column in columns:
        a = left[column].astype(float).to_numpy()
        b = right[column].astype(float).to_numpy()
        finite = np.isfinite(a) & np.isfinite(b)
        same_missing = np.isnan(a) & np.isnan(b)
        close = np.zeros(len(a), dtype=bool)
        close[finite] = np.isclose(a[finite], b[finite], rtol=rtol, atol=atol)
        close |= same_missing
        absolute = np.abs(a[finite] - b[finite])
        rows.append({
            "feature": column, "rows": len(a), "finite_pairs": int(finite.sum()),
            "mismatched_rows": int((~close).sum()),
            "max_absolute_difference": float(absolute.max()) if len(absolute) else None,
            "mean_absolute_difference": float(absolute.mean()) if len(absolute) else None,
            "rtol": rtol, "atol": atol,
        })
    return pd.DataFrame(rows)


def reference_scores(path, score_column, target, name):
    predictions = pd.read_parquet(path)
    if predictions.sample_key.duplicated().any() or score_column not in predictions:
        raise ValueError(f"Invalid archived predictions: {path}")
    selected = predictions[["sample_key", "y", "metric_status", score_column]].rename(
        columns={score_column: name, "y": f"{name}_y", "metric_status": f"{name}_metric_status"}
    )
    merged = target.merge(selected, on="sample_key", how="left", validate="one_to_one")
    if merged[name].isna().any():
        raise ValueError(f"Archived predictions do not cover every validation row: {path}")
    labels_match = np.isclose(merged.y, merged[f"{name}_y"], equal_nan=True)
    if not labels_match.all() or not (merged.metric_status == merged[f"{name}_metric_status"]).all():
        raise ValueError(f"Validation labels or eligibility changed relative to {path}")
    return merged.drop(columns=[f"{name}_y", f"{name}_metric_status"])


def copy_reference(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return {"source": str(Path(source).resolve()), "copy": str(destination.resolve()),
            "sha256": sha256_file(destination)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-run-dir", type=Path, required=True)
    parser.add_argument("--reference-cv-analysis", type=Path, required=True)
    parser.add_argument("--reference-fixed-analysis", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    if args.bootstrap < 1 or args.threads < 1:
        parser.error("bootstrap and threads must be positive")
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit("Comparison output is not empty; choose a fresh directory")
    output.mkdir(parents=True, exist_ok=True)

    manifest, frame = load_complete_run(args.run_dir)
    reference_manifest, reference = load_complete_run(args.reference_run_dir)
    profile = extraction_profiles()["forward_20"]
    requested = manifest["requested"]
    if (requested.get("profile") != "forward_20"
            or tuple(requested.get("profile_features", ())) != tuple(profile["features"])
            or requested.get("profile_gradient") is not False):
        raise ValueError("The candidate run is not the versioned gradient-free forward_20 profile")
    if manifest["model_commit"] != reference_manifest["model_commit"]:
        raise ValueError("Model commits differ between compact and reference runs")
    if manifest["dataset_commit"] != reference_manifest["dataset_commit"]:
        raise ValueError("Dataset commits differ between compact and reference runs")

    agreement = feature_agreement(frame, reference)
    agreement.to_csv(output / "feature_agreement.csv", index=False)
    if agreement.mismatched_rows.sum():
        raise ValueError("Shared forward features differ from the archived full extraction")

    train, validation = split_for_analysis(frame)
    columns = tuple(FORWARD_20)
    spec = CANDIDATES["gbm_depth3_length"]
    with threadpool_limits(limits=args.threads):
        xtrain, train_normalization = prepare(train, columns)
        xvalidation, validation_normalization = prepare(validation, columns)
        model = make_model(spec, args.seed).fit(xtrain, train.y.astype(int))
        compact_scores = model.predict_proba(xvalidation)[:, 1]
    models = output / "models"
    models.mkdir(exist_ok=True)
    joblib.dump({
        "model": model, "columns": list(columns), "hyperparameters": spec,
        "training_normalization": train_normalization,
        "normalization": "transductive_per_batch",
    }, models / "forward_20.joblib")

    predictions = validation[[
        "sample_key", "sample_id", "content_sha256", "y", "membership", "status", "metric_status"
    ]].copy()
    cv_path = args.reference_cv_analysis / "validation_predictions.parquet"
    fixed_path = args.reference_fixed_analysis / "validation_predictions.parquet"
    predictions = reference_scores(cv_path, "full", predictions, "full_cv_selected")
    predictions = reference_scores(fixed_path, "full", predictions, "full_fixed_depth4")
    predictions["forward_20"] = compact_scores
    write_parquet(output / "validation_predictions.parquet", predictions)
    predictions.to_csv(output / "validation_predictions.csv", index=False)

    eligible = predictions.metric_status == "included"
    labels = predictions.loc[eligible, "y"].astype(int).to_numpy()
    score_map = {
        "full": predictions.loc[eligible, "full_cv_selected"].to_numpy(),
        "full_fixed_depth4": predictions.loc[eligible, "full_fixed_depth4"].to_numpy(),
        "forward_20": predictions.loc[eligible, "forward_20"].to_numpy(),
    }
    metrics = metric_bootstrap(labels, score_map, args.seed, args.bootstrap)
    metrics["method"] = metrics.method.replace({"full": "full_cv_selected"})
    metrics.to_csv(output / "validation_metrics.csv", index=False)

    copied = []
    for label, directory in (("cv_selected", args.reference_cv_analysis),
                             ("fixed_depth4", args.reference_fixed_analysis)):
        for filename in ("validation_metrics.csv", "validation_predictions.parquet"):
            copied.append(copy_reference(directory / filename, output / "references" / f"{label}_{filename}"))
    write_json(output / "comparison.json", {
        "candidate_run": str(args.run_dir.resolve()),
        "reference_run": str(args.reference_run_dir.resolve()),
        "model_commit": manifest["model_commit"], "dataset_commit": manifest["dataset_commit"],
        "profile": "forward_20", "features": list(columns), "feature_count": len(columns),
        "gradient_enabled": False, "model_spec": spec, "seed": args.seed,
        "bootstrap_samples": args.bootstrap, "eligible_validation_rows": int(eligible.sum()),
        "normalization": {"train": train_normalization, "validation": validation_normalization},
        "archived_reference_copies": copied,
        "interpretation": "Exploratory comparison: validation results were inspected in earlier analyses.",
        "code_sha256": {name: sha256_file(ROOT / name) for name in (
            "evaluate_forward20.py", "analyze_python.py", "schema.py", "storage.py")},
    })
    print(metrics.to_string(index=False), flush=True)
    print(f"Comparison bundle: {output}", flush=True)


if __name__ == "__main__":
    main()
