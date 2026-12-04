#!/usr/bin/env python3
"""Build and aggregate leakage-aware M4 comparisons for all public languages."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from M4_TriViewEnsemble.ensemble import EmpiricalCDF, evaluate_scores


LANGUAGES = ("Go", "Java", "Python", "Ruby", "Rust")
M3_VARIANTS = (
    "lora_head_1024_qv",
    "lora_head_tail_1024_qv",
    "lora_head_tail_2048_qv",
    "lora_head_tail_1024_all_linear",
    "lora_head_tail_1024_m2_score",
)
PRIMARY_M3_VARIANT = "lora_head_tail_1024_all_linear"


def _fusion_subsets() -> dict[str, tuple[str, ...]]:
    subsets = {"pair_m1_m2__without_m3": ("m1", "m2")}
    for variant in M3_VARIANTS:
        subsets[f"pair_m1_{variant}"] = ("m1", variant)
        subsets[f"pair_m2_{variant}"] = ("m2", variant)
        subsets[f"triple_m1_m2_{variant}"] = ("m1", "m2", variant)
    return subsets


def fit_language_fusions(
    calibration: pd.DataFrame,
    evaluation: pd.DataFrame,
    *,
    seed: int = 42,
    c_values: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0),
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Fit TriMIA-style logistic fusions on disjoint training calibration rows."""
    experts = ("m1", "m2", *M3_VARIANTS)
    required = {"sample_key", "label", *experts}
    for name, frame in (("calibration", calibration), ("evaluation", evaluation)):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} misses learned-fusion columns: {sorted(missing)}")
        if frame.sample_key.duplicated().any():
            raise ValueError(f"{name} sample_key values must be unique")
        if not np.isfinite(frame[list(experts)].to_numpy(dtype=float)).all():
            raise ValueError(f"{name} expert scores must be finite")
    if set(calibration.sample_key.astype(str)) & set(evaluation.sample_key.astype(str)):
        raise ValueError("Calibration and evaluation sample keys overlap")
    if calibration.label.isna().any() or set(calibration.label.astype(int)) != {0, 1}:
        raise ValueError("Calibration requires visible binary labels")
    if not c_values or any(not np.isfinite(value) or value <= 0 for value in c_values):
        raise ValueError("c_values must contain positive finite values")

    labels = calibration.label.to_numpy(dtype=int)
    class_counts = np.bincount(labels, minlength=2)
    folds_count = min(5, int(class_counts.min()))
    if folds_count < 2:
        raise ValueError("Calibration requires at least two rows per class")
    calibrators = {
        expert: EmpiricalCDF().fit(calibration[expert].to_numpy(dtype=float))
        for expert in experts
    }
    train = np.column_stack([
        calibrators[expert].transform(calibration[expert].to_numpy(dtype=float))
        for expert in experts
    ])
    test = np.column_stack([
        calibrators[expert].transform(evaluation[expert].to_numpy(dtype=float))
        for expert in experts
    ])
    expert_indices = {expert: index for index, expert in enumerate(experts)}
    folds = StratifiedKFold(folds_count, shuffle=True, random_state=seed)
    predictions, manifest = {}, {}
    for mean_name, subset in _fusion_subsets().items():
        columns = [expert_indices[expert] for expert in subset]
        best = None
        for candidate in c_values:
            oof = np.full(len(labels), np.nan)
            for fit, holdout in folds.split(train, labels):
                model = LogisticRegression(
                    C=float(candidate), class_weight="balanced", max_iter=2000,
                    random_state=seed,
                ).fit(train[fit][:, columns], labels[fit])
                oof[holdout] = model.predict_proba(train[holdout][:, columns])[:, 1]
            auc = float(roc_auc_score(labels, oof))
            if best is None or auc > best[0]:
                best = (auc, float(candidate))
        model = LogisticRegression(
            C=best[1], class_weight="balanced", max_iter=2000, random_state=seed,
        ).fit(train[:, columns], labels)
        learned_name = f"{mean_name}__linear"
        predictions[learned_name] = model.predict_proba(test[:, columns])[:, 1]
        manifest[learned_name] = {
            "experts": list(subset), "selected_c": best[1],
            "internal_oof_auc": best[0],
            "coefficients": model.coef_[0].tolist(),
            "intercept": float(model.intercept_[0]),
        }
    return predictions, manifest


def _read(path: Path) -> pd.DataFrame:
    path = Path(path)
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def _require_unique_ids(frame: pd.DataFrame, expert: str) -> None:
    if "sample_id" not in frame or frame.sample_id.isna().any():
        raise ValueError(f"{expert} requires non-missing sample_id values")
    if frame.sample_id.astype(str).duplicated().any():
        raise ValueError(f"{expert} requires unique sample_id values")


def load_language_experts(
    language: str, m1_path: Path, m2_path: Path, m3_path: Path
) -> pd.DataFrame:
    """Strictly align one language's three experts and all M3 variants."""
    if language not in LANGUAGES:
        raise ValueError(f"Unknown language: {language}")
    frames = {name: _read(path) for name, path in (
        ("m1", m1_path), ("m2", m2_path), ("m3", m3_path)
    )}
    for name, frame in frames.items():
        _require_unique_ids(frame, name)

    m1_score = "score_equal_mean" if "score_equal_mean" in frames["m1"] else "score"
    m2_score = "full" if "full" in frames["m2"] else "probe_52"
    required = {
        "m1": {"membership", m1_score},
        "m2": {"y", m2_score},
        "m3": {"membership", *M3_VARIANTS},
    }
    for name, columns in required.items():
        missing = columns - set(frames[name].columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {sorted(missing)}")

    m1 = frames["m1"][["sample_id", "membership", m1_score]].copy()
    m1["label_m1"] = m1.membership.map({"non-member": 0, "member": 1})
    m1 = m1.rename(columns={m1_score: "m1"}).drop(columns="membership")
    m2 = frames["m2"][["sample_id", "y", m2_score]].rename(
        columns={"y": "label_m2", m2_score: "m2"}
    )
    m3 = frames["m3"][["sample_id", "membership", *M3_VARIANTS]].copy()
    m3["label_m3"] = m3.membership.map({"non-member": 0, "member": 1})
    m3 = m3.drop(columns="membership")

    joined = m1.merge(m2, on="sample_id", how="inner", validate="one_to_one")
    joined = joined.merge(m3, on="sample_id", how="inner", validate="one_to_one")
    if any(len(joined) != len(frame) for frame in frames.values()):
        raise ValueError("Expert files must cover identical sample_id values")
    labels = joined[["label_m1", "label_m2", "label_m3"]].astype(float)
    masks = labels.notna().to_numpy()
    if not np.equal(masks, masks[:, [0]]).all():
        raise ValueError("Expert label masks disagree")
    visible = masks[:, 0]
    if not np.equal(labels.loc[visible].to_numpy(), labels.loc[visible].to_numpy()[:, [0]]).all():
        raise ValueError("Expert labels disagree")
    score_columns = ["m1", "m2", *M3_VARIANTS]
    scores = joined[score_columns].astype(float)
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Expert scores must be finite")
    result = pd.DataFrame({
        "sample_key": language + ":" + joined.sample_id.astype(str),
        "language": language,
        "label": labels.label_m1,
        **{name: scores[name].to_numpy() for name in score_columns},
    })
    return result.sort_values("sample_key").reset_index(drop=True)


def build_language_comparisons(frame: pd.DataFrame) -> pd.DataFrame:
    """Calibrate within one language and predeclare every M3 fusion ablation."""
    score_columns = ["m1", "m2", *M3_VARIANTS]
    required = {"sample_key", "language", "label", *score_columns}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing language-comparison columns: {sorted(missing)}")
    if frame.sample_key.duplicated().any() or frame.language.nunique() != 1:
        raise ValueError("A language comparison requires unique keys from one language")
    result = frame[["sample_key", "language", "label"]].copy()
    for name in score_columns:
        values = frame[name].astype(float)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite expert score: {name}")
        result[name] = ((values.rank(method="average") - 0.5) / len(values)).to_numpy()
    result["pair_m1_m2__without_m3"] = result[["m1", "m2"]].mean(axis=1)
    for variant in M3_VARIANTS:
        result[f"pair_m1_{variant}"] = result[["m1", variant]].mean(axis=1)
        result[f"pair_m2_{variant}"] = result[["m2", variant]].mean(axis=1)
        result[f"triple_m1_m2_{variant}"] = result[["m1", "m2", variant]].mean(axis=1)
    methods = result.columns.difference(["sample_key", "language", "label"])
    result.loc[:, methods] = result.loc[:, methods].round(12)
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def run_language_study(
    language: str,
    m1_path: Path,
    m2_path: Path,
    m3_path: Path,
    output_dir: Path,
    *,
    calibration_paths: tuple[Path, Path, Path] | list[Path] | None = None,
    bootstrap: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """Produce one complete, auditable language-level M4 comparison bundle."""
    if bootstrap < 1:
        raise ValueError("bootstrap must be positive")
    inputs = {name: Path(path).resolve() for name, path in (
        ("m1", m1_path), ("m2", m2_path), ("m3", m3_path)
    )}
    missing = [str(path) for path in inputs.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing language expert inputs: {missing}")
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    aligned = load_language_experts(language, *inputs.values())
    predictions = build_language_comparisons(aligned)
    learned_manifest = {}
    calibration_inputs = {}
    if calibration_paths is not None:
        if len(calibration_paths) != 3:
            raise ValueError("calibration_paths must contain M1, M2, and M3 paths")
        calibration_inputs = {
            name: Path(path).resolve()
            for name, path in zip(("m1", "m2", "m3"), calibration_paths)
        }
        missing = [str(path) for path in calibration_inputs.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing calibration expert inputs: {missing}")
        calibration = load_language_experts(language, *calibration_inputs.values())
        learned, learned_manifest = fit_language_fusions(
            calibration, aligned, seed=seed,
        )
        for name, values in learned.items():
            predictions[name] = np.asarray(values).round(12)
    visible = predictions.label.notna()
    metric_input = predictions.loc[visible].drop(columns="language").reset_index(drop=True)
    metrics = evaluate_scores(
        metric_input, reference="m1", bootstrap=bootstrap, seed=seed
    )
    _atomic_parquet(output / "aligned_expert_scores.parquet", aligned)
    _atomic_parquet(output / "comparison_predictions.parquet", predictions)
    _atomic_csv(output / "comparison_predictions.csv", predictions)
    _atomic_csv(output / "comparison_metrics.csv", metrics)
    raw_experts = (
        aligned[["m1", "m2", *M3_VARIANTS]].corr(method="spearman")
        .rename_axis("expert").reset_index()
    )
    _atomic_csv(output / "expert_spearman_correlations.csv", raw_experts)
    _atomic_json(output / "comparison.json", {
        "stage": "complete",
        "language": language,
        "calibration": "within_language_batch_rank_without_labels",
        "primary_m3_variant": PRIMARY_M3_VARIANT,
        "m3_variants": list(M3_VARIANTS),
        "prediction_rows": len(predictions),
        "visible_evaluation_rows": int(visible.sum()),
        "masked_prediction_rows": int((~visible).sum()),
        "bootstrap_samples": bootstrap,
        "bootstrap_seed": seed,
        "paired_reference": "m1",
        "learned_fusion_design": (
            "training_only_calibration_frozen_before_validation"
            if calibration_paths is not None else None
        ),
        "learned_fusions": learned_manifest,
        "inputs": {
            name: {"path": str(path), "sha256": _sha256(path)}
            for name, path in inputs.items()
        },
        "calibration_inputs": {
            name: {"path": str(path), "sha256": _sha256(path)}
            for name, path in calibration_inputs.items()
        },
        "warning": (
            "Exploratory public-validation comparison. Expert variants and fusion rules "
            "are predeclared; evaluation labels are used only for final metrics."
        ),
    })
    return metrics


def aggregate_language_studies(
    input_root: Path,
    output_dir: Path,
    *,
    bootstrap: int = 5000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate five completed language studies without pooling calibration."""
    if bootstrap < 1:
        raise ValueError("bootstrap must be positive")
    input_root = Path(input_root).resolve()
    prediction_frames, metric_frames, input_files = [], [], {}
    expected_columns = None
    for language in LANGUAGES:
        folder = input_root / language
        comparison_folder = folder / "comparison"
        prediction_path = comparison_folder / "comparison_predictions.parquet"
        metric_path = comparison_folder / "comparison_metrics.csv"
        if not prediction_path.is_file() or not metric_path.is_file():
            raise FileNotFoundError(f"Incomplete language result: {folder}")
        predictions = pd.read_parquet(prediction_path)
        if predictions.language.nunique() != 1 or predictions.language.iloc[0] != language:
            raise ValueError(f"Language marker mismatch: {prediction_path}")
        columns = tuple(predictions.columns)
        if expected_columns is None:
            expected_columns = columns
        elif columns != expected_columns:
            raise ValueError("Language prediction methods do not match")
        metrics = pd.read_csv(metric_path)
        metrics.insert(0, "language", language)
        prediction_frames.append(predictions)
        metric_frames.append(metrics)
        input_files[language] = {
            "predictions": {"path": str(prediction_path), "sha256": _sha256(prediction_path)},
            "metrics": {"path": str(metric_path), "sha256": _sha256(metric_path)},
        }
    all_predictions = pd.concat(prediction_frames, ignore_index=True)
    if all_predictions.sample_key.duplicated().any():
        raise ValueError("Cross-language sample_key values must be unique")
    visible = all_predictions.label.notna()
    pooled_input = all_predictions.loc[visible].drop(columns="language").reset_index(drop=True)
    pooled = evaluate_scores(
        pooled_input, reference="m1", bootstrap=bootstrap, seed=seed
    )
    language_metrics = pd.concat(metric_frames, ignore_index=True)
    summary_fields = ("roc_auc", "average_precision", "tpr_at_fpr_0.01")
    grouped = language_metrics.groupby("method", sort=False)
    macro = grouped[list(summary_fields)].agg(["mean", "std", "min", "max"])
    macro.columns = [f"{metric}_{stat}" for metric, stat in macro.columns]
    macro = macro.reset_index()
    macro["language_count"] = grouped.language.nunique().to_numpy()

    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    _atomic_parquet(output / "pooled_predictions.parquet", all_predictions)
    _atomic_csv(output / "pooled_metrics.csv", pooled)
    _atomic_csv(output / "language_metrics.csv", language_metrics)
    _atomic_csv(output / "macro_metrics.csv", macro)
    best_macro = macro.sort_values("roc_auc_mean", ascending=False).iloc[0]
    best_pooled = pooled.sort_values("roc_auc", ascending=False).iloc[0]
    _atomic_json(output / "summary.json", {
        "stage": "complete",
        "languages": list(LANGUAGES),
        "language_count": len(LANGUAGES),
        "prediction_rows": len(all_predictions),
        "visible_metric_rows": int(visible.sum()),
        "primary_m3_variant": PRIMARY_M3_VARIANT,
        "primary_fusion": f"triple_m1_m2_{PRIMARY_M3_VARIANT}",
        "best_macro_auc": {
            "method": best_macro.method,
            "mean": float(best_macro.roc_auc_mean),
            "minimum_language_auc": float(best_macro.roc_auc_min),
        },
        "best_pooled_auc": {
            "method": best_pooled.method,
            "roc_auc": float(best_pooled.roc_auc),
        },
        "bootstrap_samples": bootstrap,
        "bootstrap_seed": seed,
        "inputs": input_files,
    })
    return pooled, macro


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    language = subparsers.add_parser("language", help="compare one language")
    language.add_argument("--language", choices=LANGUAGES, required=True)
    language.add_argument("--m1", type=Path, required=True)
    language.add_argument("--m2", type=Path, required=True)
    language.add_argument("--m3", type=Path, required=True)
    language.add_argument("--calibration-m1", type=Path)
    language.add_argument("--calibration-m2", type=Path)
    language.add_argument("--calibration-m3", type=Path)
    language.add_argument("--output-dir", type=Path, required=True)
    aggregate = subparsers.add_parser("aggregate", help="aggregate all languages")
    aggregate.add_argument("--input-root", type=Path, required=True)
    aggregate.add_argument("--output-dir", type=Path, required=True)
    for subparser in (language, aggregate):
        subparser.add_argument("--bootstrap", type=int, default=5000)
        subparser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    if args.command == "language":
        calibration = [args.calibration_m1, args.calibration_m2, args.calibration_m3]
        if any(path is not None for path in calibration) and not all(
            path is not None for path in calibration
        ):
            parser.error("supply all three --calibration-m* paths or none")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.command == "language":
        metrics = run_language_study(
            args.language, args.m1, args.m2, args.m3, args.output_dir,
            calibration_paths=(
                (args.calibration_m1, args.calibration_m2, args.calibration_m3)
                if args.calibration_m1 is not None else None
            ),
            bootstrap=args.bootstrap, seed=args.seed,
        )
        print(metrics.sort_values("roc_auc", ascending=False).to_string(index=False))
        print(f"Completed {args.language} M4 comparison: {args.output_dir}")
        return metrics
    pooled, macro = aggregate_language_studies(
        args.input_root, args.output_dir,
        bootstrap=args.bootstrap, seed=args.seed,
    )
    print(macro.sort_values("roc_auc_mean", ascending=False).to_string(index=False))
    print(f"Completed five-language M4 aggregation: {args.output_dir}")
    return pooled, macro


if __name__ == "__main__":
    main()
