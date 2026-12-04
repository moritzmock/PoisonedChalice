"""Run predeclared baselines and LoRA ablations on one full language example.

Every method is fixed before validation metrics are computed. Source-only
baselines and target-model baselines are compared with five resumable LoRA
variants. The combined variant receives out-of-fold M2 scores for training and
held-out M2 scores for validation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import membership_lora as lora


@dataclass(frozen=True)
class LoraVariant:
    name: str
    max_length: int
    truncation: str
    target_modules: tuple[str, ...]
    auxiliary_m2_score: bool = False


def baseline_names() -> tuple[str, ...]:
    return (
        "length_logistic",
        "char_ngram_logistic",
        "m2_loss",
        "m2_min_k20",
        "m2_min_kpp20",
        "m2_full",
    )


def variant_specs() -> tuple[LoraVariant, ...]:
    qv = ("q_proj", "v_proj")
    all_linear = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    )
    return (
        LoraVariant("lora_head_1024_qv", 1024, "head", qv),
        LoraVariant("lora_head_tail_1024_qv", 1024, "head-tail", qv),
        LoraVariant("lora_head_tail_2048_qv", 2048, "head-tail", qv),
        LoraVariant("lora_head_tail_1024_all_linear", 1024, "head-tail", all_linear),
        LoraVariant("lora_head_tail_1024_m2_score", 1024, "head-tail", qv, True),
    )


def variant_command(variant: LoraVariant, args) -> list[str]:
    command = [
        str(args.python), "-u", str(args.script),
        "--output-dir", str(args.output_dir / "lora" / variant.name),
        "--max-length", str(variant.max_length),
        "--truncation-strategy", variant.truncation,
        "--target-modules", ",".join(variant.target_modules),
        "--seed", str(args.seed),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--eval-batch-size", str(args.eval_batch_size),
        "--gradient-accumulation-steps", str(args.gradient_accumulation_steps),
        "--dtype", args.dtype,
        "--language", args.language,
        "--resume",
    ]
    if args.input_dir is not None:
        command.extend(("--input-dir", str(args.input_dir)))
    if args.cache_dir is not None:
        command.extend(("--cache-dir", str(args.cache_dir)))
    if variant.auxiliary_m2_score:
        command.extend((
            "--aux-train-predictions",
            str(args.m2_analysis_dir / "training_oof_predictions.parquet"),
            "--aux-validation-predictions",
            str(args.m2_analysis_dir / "validation_predictions.parquet"),
            "--aux-train-column", "gbm_depth3_length",
            "--aux-validation-column", "full",
        ))
    return command


def ranking_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float | int]:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(labels) != len(scores) or not len(labels) or len(np.unique(labels)) != 2:
        raise ValueError("Ranking metrics require equally sized scores and both classes")
    fpr, tpr, _ = roc_curve(labels, scores)

    def at_fpr(limit: float) -> float:
        eligible = tpr[fpr <= limit]
        return float(eligible.max()) if len(eligible) else 0.0

    return {
        "n": int(len(labels)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "tpr_at_fpr_0_01": at_fpr(0.01),
        "tpr_at_fpr_0_05": at_fpr(0.05),
        "tpr_at_fpr_0_10": at_fpr(0.10),
    }


def bootstrap_auc_comparison(
    labels: np.ndarray,
    predictions: dict[str, np.ndarray],
    *,
    reference: str,
    samples: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    """Return stratified AUC intervals and paired differences to one reference."""
    labels = np.asarray(labels, dtype=int)
    if reference not in predictions or samples < 1:
        raise ValueError("A valid reference and at least one bootstrap sample are required")
    arrays = {name: np.asarray(values, dtype=float) for name, values in predictions.items()}
    if any(len(values) != len(labels) for values in arrays.values()):
        raise ValueError("Every prediction vector must align with labels")
    class_indexes = [np.flatnonzero(labels == value) for value in (0, 1)]
    if any(not len(indexes) for indexes in class_indexes):
        raise ValueError("Bootstrap requires both classes")
    rng = np.random.default_rng(seed)
    aucs = {name: [] for name in arrays}
    differences = {name: [] for name in arrays}
    for _ in range(samples):
        indexes = np.concatenate([
            rng.choice(values, size=len(values), replace=True) for values in class_indexes
        ])
        sample_labels = labels[indexes]
        sample_aucs = {
            name: roc_auc_score(sample_labels, values[indexes])
            for name, values in arrays.items()
        }
        reference_auc = sample_aucs[reference]
        for name, auc in sample_aucs.items():
            aucs[name].append(auc)
            differences[name].append(auc - reference_auc)
    output = {}
    reference_point = roc_auc_score(labels, arrays[reference])
    for name, values in arrays.items():
        point = roc_auc_score(labels, values)
        output[name] = {
            "auc_ci_low": float(np.quantile(aucs[name], 0.025)),
            "auc_ci_high": float(np.quantile(aucs[name], 0.975)),
            "auc_difference_vs_reference": float(point - reference_point),
            "difference_ci_low": float(np.quantile(differences[name], 0.025)),
            "difference_ci_high": float(np.quantile(differences[name], 0.975)),
        }
    return output


def _length_features(contents: list[str]) -> np.ndarray:
    return np.asarray([
        [np.log1p(len(text)), np.log1p(text.count("\n") + 1), np.log1p(len(text.split()))]
        for text in contents
    ], dtype=np.float64)


def fit_code_baselines(
    train_contents: list[str],
    train_labels: np.ndarray,
    validation_contents: list[str],
    *,
    seed: int,
) -> dict[str, np.ndarray]:
    """Fit predeclared source-only baselines without validation-label access."""
    labels = np.asarray(train_labels, dtype=int)
    length_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=seed),
    )
    length_model.fit(_length_features(train_contents), labels)

    vectorizer = HashingVectorizer(
        analyzer="char", ngram_range=(3, 5), n_features=2 ** 18,
        alternate_sign=False, lowercase=False, norm="l2",
    )
    char_model = SGDClassifier(
        loss="log_loss", alpha=1e-5, max_iter=100, tol=1e-4,
        average=True, random_state=seed,
    )
    train_vectors = vectorizer.transform(train_contents)
    char_model.fit(train_vectors, labels)
    validation_vectors = vectorizer.transform(validation_contents)
    return {
        "length_logistic": length_model.predict_proba(
            _length_features(validation_contents)
        )[:, 1],
        "char_ngram_logistic": char_model.predict_proba(validation_vectors)[:, 1],
    }


def load_m2_baselines(validation, analysis_dir) -> dict[str, np.ndarray]:
    """Load and align the precomputed target-model attacks from M2."""
    import pandas as pd

    analysis_dir = Path(analysis_dir)
    path = analysis_dir / "validation_predictions.parquet"
    columns = ["sample_key", "loss", "min_k20", "min_kpp20", "full"]
    frame = pd.read_parquet(path, columns=columns)
    if frame.sample_key.duplicated().any():
        raise ValueError(f"Duplicate M2 validation sample keys: {path}")
    lookup = frame.set_index("sample_key")
    keys = [str(row["sample_key"]) for row in validation]
    missing = [key for key in keys if key not in lookup.index]
    if missing:
        # A training-only calibration split contains keys from M2's train set,
        # not its public-validation prediction table. Use OOF full-probe scores
        # and the already extracted raw target-model signals for those rows.
        oof_path = analysis_dir / "training_oof_predictions.parquet"
        feature_paths = sorted(
            (analysis_dir.parent / "m2_extraction" / "features").glob("part-*.parquet")
        )
        raw_columns = [
            "sample_key", "loss_1024", "mink20_1024", "minkpp20_1024",
        ]
        if not oof_path.is_file() or not feature_paths:
            raise ValueError(f"M2 predictions miss {len(missing)} validation rows")
        oof = pd.read_parquet(oof_path, columns=["sample_key", "ablation_full"])
        raw = pd.concat(
            [pd.read_parquet(item, columns=raw_columns) for item in feature_paths],
            ignore_index=True,
        )
        if oof.sample_key.duplicated().any() or raw.sample_key.duplicated().any():
            raise ValueError("Duplicate M2 training sample keys")
        training = raw.merge(oof, on="sample_key", how="inner", validate="one_to_one")
        training = training.set_index("sample_key")
        missing = [key for key in keys if key not in training.index]
        if missing:
            raise ValueError(f"M2 predictions miss {len(missing)} calibration rows")
        selected = training.loc[keys]
        raw_mapping = {
            "m2_loss": ("loss_1024", -1.0),
            "m2_min_k20": ("mink20_1024", 1.0),
            "m2_min_kpp20": ("minkpp20_1024", 1.0),
            "m2_full": ("ablation_full", 1.0),
        }
        output = {}
        for name, (column, sign) in raw_mapping.items():
            values = selected[column].astype(float).replace([np.inf, -np.inf], np.nan)
            median = float(values.median()) if values.notna().any() else 0.0
            output[name] = sign * values.fillna(median).to_numpy(dtype=float)
        return output
    mapping = {
        "m2_loss": "loss",
        "m2_min_k20": "min_k20",
        "m2_min_kpp20": "min_kpp20",
        "m2_full": "full",
    }
    output = {
        name: lookup.loc[keys, column].to_numpy(dtype=float)
        for name, column in mapping.items()
    }
    if any(not np.isfinite(values).all() for values in output.values()):
        raise ValueError("M2 baseline predictions contain non-finite values")
    return output


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _persist_config(path: Path, config: dict) -> None:
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        comparable = lambda value: {key: item for key, item in value.items()
                                    if key != "created_at_utc"}
        if comparable(existing) != comparable(config):
            raise ValueError(f"Existing ablation output uses different settings: {path}")
        return
    lora.atomic_write_json(path, config)


def _save_prediction_cache(path: Path, predictions: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.npz")
    np.savez_compressed(temporary, **predictions)
    temporary.replace(path)


def load_baseline_cache(path: Path, expected_rows: int) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as cached:
        predictions = {name: cached[name] for name in cached.files}
    missing = sorted(set(baseline_names()) - predictions.keys())
    if missing:
        raise ValueError(f"Baseline cache is missing methods: {missing}")
    for name in baseline_names():
        values = np.asarray(predictions[name], dtype=float)
        if values.shape != (expected_rows,) or not np.isfinite(values).all():
            raise ValueError(
                f"Invalid cached predictions for {name}: expected {expected_rows} finite values"
            )
        predictions[name] = values
    return predictions


def _load_lora_predictions(path: Path, validation) -> np.ndarray:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    lookup = {row["sample_key"]: float(row["p_member"]) for row in rows}
    if len(lookup) != len(rows):
        raise ValueError(f"Duplicate LoRA prediction keys: {path}")
    keys = [str(row["sample_key"]) for row in validation]
    missing = [key for key in keys if key not in lookup]
    if missing:
        raise ValueError(f"LoRA predictions miss {len(missing)} validation rows: {path}")
    values = np.asarray([lookup[key] for key in keys], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite LoRA predictions: {path}")
    return values


def _write_all_predictions(
    path: Path, validation, predictions: dict[str, np.ndarray]
) -> None:
    columns = ["sample_key", "sample_id", "membership", *predictions]
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for index, row in enumerate(validation):
            membership = lora.normalize_membership(row.get("membership")) or "masked"
            writer.writerow({
                "sample_key": row["sample_key"],
                "sample_id": row.get("sample_id", ""),
                "membership": membership,
                **{name: float(values[index]) for name, values in predictions.items()},
            })
    temporary.replace(path)


def _write_comparison_plot(path: Path, rows: list[dict]) -> None:
    import matplotlib.pyplot as plt

    names = [row["method"] for row in rows]
    aucs = np.asarray([row["roc_auc"] for row in rows])
    lower = aucs - np.asarray([row["auc_ci_low"] for row in rows])
    upper = np.asarray([row["auc_ci_high"] for row in rows]) - aucs
    figure, axis = plt.subplots(figsize=(11, max(5, len(rows) * 0.42)))
    positions = np.arange(len(rows))
    axis.barh(positions, aucs, xerr=np.vstack([lower, upper]), color="#4472C4",
              alpha=0.9, capsize=3)
    axis.axvline(0.5, color="black", linewidth=1, linestyle="--")
    axis.set_yticks(positions, names)
    axis.set_xlim(0.45, min(1.0, max(0.75, float(aucs.max()) + 0.08)))
    axis.set_xlabel("Visible-validation ROC-AUC (95% stratified bootstrap CI)")
    axis.invert_yaxis()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def run_study(args) -> list[dict]:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    lora.write_status(output_dir, "loading_data")
    data_args = SimpleNamespace(
        input_dir=args.input_dir,
        cache_dir=args.cache_dir,
        dataset_id=args.dataset_id,
        dataset_revision=args.dataset_revision,
        language=args.language,
        limit_train=None,
        limit_validation=None,
    )
    train, validation, source = lora.load_splits(data_args)
    manifest = lora.validate_splits(train, validation)
    m2_files = {
        "training_oof": args.m2_analysis_dir / "training_oof_predictions.parquet",
        "validation": args.m2_analysis_dir / "validation_predictions.parquet",
    }
    missing = [str(path) for path in m2_files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing M2 prediction artifacts: {missing}")
    config = {
        "created_at_utc": lora.utc_now(),
        "source": source,
        "language": args.language,
        "data_manifest": manifest,
        "m2_analysis_dir": str(args.m2_analysis_dir.resolve()),
        "m2_prediction_sha256": {
            name: _file_sha256(path) for name, path in m2_files.items()
        },
        "baselines": list(baseline_names()),
        "lora_variants": [asdict(variant) for variant in variant_specs()],
        "seed": args.seed,
        "bootstrap_samples": args.bootstrap_samples,
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "dtype": args.dtype,
        },
        "implementation_sha256": {
            "ablation_study.py": _file_sha256(Path(__file__).resolve()),
            "membership_lora.py": _file_sha256(
                Path(__file__).resolve().with_name("membership_lora.py")
            ),
        },
        "warning": (
            "Exploratory: public validation labels have already been inspected in prior "
            "runs and are used here only after every variant is predeclared."
        ),
    }
    _persist_config(output_dir / "study_config.json", config)

    baseline_cache = output_dir / "baseline_predictions.npz"
    if baseline_cache.is_file():
        predictions = load_baseline_cache(baseline_cache, len(validation))
    else:
        lora.write_status(output_dir, "fitting_cpu_baselines")
        train_contents = [str(row["content"]) for row in train]
        validation_contents = [str(row["content"]) for row in validation]
        train_labels = np.asarray([
            lora.LABELS[lora.normalize_membership(row["membership"])] for row in train
        ])
        predictions = fit_code_baselines(
            train_contents, train_labels, validation_contents, seed=args.seed
        )
        predictions.update(load_m2_baselines(validation, args.m2_analysis_dir))
        _save_prediction_cache(baseline_cache, predictions)

    if not args.skip_lora:
        command_args = SimpleNamespace(
            python=sys.executable,
            script=Path(__file__).resolve().with_name("membership_lora.py"),
            output_dir=output_dir,
            input_dir=args.input_dir,
            cache_dir=args.cache_dir,
            m2_analysis_dir=args.m2_analysis_dir,
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            dtype=args.dtype,
            language=args.language,
        )
        for variant in variant_specs():
            lora.write_status(output_dir, "running_lora", variant=variant.name)
            command = variant_command(variant, command_args)
            print(json.dumps({"event": "start_variant", "name": variant.name,
                              "command": command}), flush=True)
            subprocess.run(command, check=True)
            predictions[variant.name] = _load_lora_predictions(
                output_dir / "lora" / variant.name / "validation_predictions.csv",
                validation,
            )

    visible = np.asarray([
        lora.normalize_membership(row.get("membership")) is not None
        for row in validation
    ])
    labels = np.asarray([
        lora.LABELS[lora.normalize_membership(row.get("membership"))]
        for row in validation if lora.normalize_membership(row.get("membership")) is not None
    ])
    visible_predictions = {name: values[visible] for name, values in predictions.items()}
    intervals = bootstrap_auc_comparison(
        labels, visible_predictions, reference="m2_full",
        samples=args.bootstrap_samples, seed=args.seed + 100,
    )
    rows = []
    ordered_names = [name for name in baseline_names() if name in predictions]
    ordered_names.extend(
        variant.name for variant in variant_specs() if variant.name in predictions
    )
    for name in ordered_names:
        rows.append({
            "method": name,
            "family": "lora" if name.startswith("lora_") else "baseline",
            **ranking_metrics(labels, visible_predictions[name]),
            **intervals[name],
        })
    comparison_path = output_dir / "comparison.csv"
    temporary_comparison = comparison_path.with_name(f".{comparison_path.name}.tmp")
    with temporary_comparison.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary_comparison.replace(comparison_path)
    lora.atomic_write_json(output_dir / "comparison.json", {
        "reference": "m2_full", "methods": rows, "configuration": config,
    })
    _write_all_predictions(output_dir / "validation_predictions.csv", validation, predictions)
    _write_comparison_plot(output_dir / "auc_comparison.pdf", rows)
    lora.write_status(
        output_dir, "complete", methods=len(rows),
        comparison_path=str(comparison_path),
        predictions_path=str(output_dir / "validation_predictions.csv"),
    )
    print(json.dumps({"event": "study_complete", "methods": rows}), flush=True)
    return rows


def parse_args(argv: list[str] | None = None):
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--dataset-id", default=lora.DATASET_ID)
    parser.add_argument("--dataset-revision", default=lora.DATASET_REVISION)
    parser.add_argument(
        "--language", choices=getattr(lora, "DATASET_CONFIGS", (lora.DATASET_CONFIG,)),
        default=lora.DATASET_CONFIG,
    )
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--m2-analysis-dir", type=Path,
        default=script_dir.parent / "M2_CalibratedMultiSignalAttack" /
                "runs" / "python_full" / "analysis_278548",
    )
    parser.add_argument("--output-dir", type=Path, default=script_dir / "ablation_results")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument(
        "--dtype", choices=("auto", "bfloat16", "float16", "float32"),
        default="auto",
    )
    parser.add_argument("--skip-lora", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run_study(args)
    except Exception as error:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        lora.write_status(
            args.output_dir, "failed", error_type=type(error).__name__, error=str(error)
        )
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
