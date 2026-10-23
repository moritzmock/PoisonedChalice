"""Run a label-safe ablation study for loss-based membership inference.

The target and reference models remain frozen. Hyperparameters and supervised
classifiers are selected/fitted only on the training split; all reported final
scores are evaluated on the validation split. Larger scores always mean that a
file is more likely to be a training member.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import datasets
import numpy as np
import pandas as pd
import sklearn
import torch
import transformers
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

from loss_baseline import (
    DEFAULT_DATASET_ID,
    DEFAULT_MODEL_ID,
    LANGUAGES,
    load_public_split,
    load_scoring_model,
    positive_int,
    resolve_device,
    resolve_dtype,
    write_json,
)
from loss_threshold import probability
from min_k_loss import min_k_log_probability, token_log_probabilities_from_logits
from reference_loss import DEFAULT_REFERENCE_MODEL_ID

DEFAULT_K_PERCENTAGES = (1.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 75.0, 100.0)


def parse_k_percentages(value: str) -> tuple[float, ...]:
    """Parse a unique, ascending comma-separated list of percentages."""
    try:
        parsed = sorted({float(item.strip()) for item in value.split(",")})
    except ValueError as error:
        raise argparse.ArgumentTypeError("K values must be comma-separated numbers") from error
    if not parsed or any(item <= 0.0 or item > 100.0 for item in parsed):
        raise argparse.ArgumentTypeError("Every K value must be in (0, 100]")
    return tuple(parsed)


def k_label(k_percent: float) -> str:
    """Return a stable column-safe label for one K percentage."""
    return f"{k_percent:g}".replace(".", "p")


def min_k_column(k_percent: float) -> str:
    return f"target_min_k_{k_label(k_percent)}_score"


def tokenizer_fingerprint(tokenizer: Any) -> str:
    """Hash a tokenizer vocabulary to identify exact vocabulary compatibility."""
    vocabulary = sorted(tokenizer.get_vocab().items())
    encoded = json.dumps(vocabulary, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def model_metadata(model: Any, tokenizer: Any, requested_id: str) -> dict[str, Any]:
    """Capture model and tokenizer identifiers needed for reproducibility."""
    config = model.config
    return {
        "requested_id": requested_id,
        "resolved_name_or_path": getattr(config, "_name_or_path", None),
        "revision": getattr(config, "_commit_hash", None),
        "model_type": getattr(config, "model_type", None),
        "architectures": getattr(config, "architectures", None),
        "vocab_size": getattr(config, "vocab_size", None),
        "max_position_embeddings": getattr(config, "max_position_embeddings", None),
        "tokenizer_class": tokenizer.__class__.__name__,
        "tokenizer_vocab_size": len(tokenizer.get_vocab()),
        "tokenizer_fingerprint_sha256": tokenizer_fingerprint(tokenizer),
    }


@torch.inference_mode()
def score_model_features(
    sources: Sequence[str],
    model: Any,
    tokenizer: Any,
    device: torch.device,
    max_length: int,
    description: str,
    prefix: str,
    k_percentages: Sequence[float] = (),
) -> pd.DataFrame:
    """Extract loss, length, and optional Min-K features from a frozen model."""
    rows: list[dict[str, float | int]] = []
    for source_code in tqdm(sources, desc=description):
        tokens = tokenizer(
            source_code,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        ).to(device)
        input_ids = tokens["input_ids"]
        if input_ids.shape[1] < 2:
            row: dict[str, float | int] = {
                f"{prefix}_token_count": 0,
                f"{prefix}_scored_byte_count": 0,
                f"{prefix}_scored_character_count": 0,
                f"{prefix}_total_nll": float("nan"),
                f"{prefix}_mean_nll": float("nan"),
                f"{prefix}_nll_per_byte": float("nan"),
                f"{prefix}_nll_per_character": float("nan"),
            }
            for k_percent in k_percentages:
                row[min_k_column(k_percent)] = float("nan")
            rows.append(row)
            continue

        output = model(**tokens, use_cache=False)
        log_probabilities = token_log_probabilities_from_logits(
            output.logits, input_ids
        )[0].cpu().numpy()
        decoded = tokenizer.decode(
            input_ids[0].detach().cpu(),
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        byte_count = max(1, len(decoded.encode("utf-8")))
        character_count = max(1, len(decoded))
        total_nll = float(-log_probabilities.sum())
        row = {
            f"{prefix}_token_count": int(log_probabilities.size),
            f"{prefix}_scored_byte_count": byte_count,
            f"{prefix}_scored_character_count": character_count,
            f"{prefix}_total_nll": total_nll,
            f"{prefix}_mean_nll": float(total_nll / log_probabilities.size),
            f"{prefix}_nll_per_byte": float(total_nll / byte_count),
            f"{prefix}_nll_per_character": float(total_nll / character_count),
        }
        for k_percent in k_percentages:
            score, _ = min_k_log_probability(log_probabilities, k_percent)
            row[min_k_column(k_percent)] = score
        rows.append(row)

    return pd.DataFrame(rows)


def evaluate_scores(
    labels: Sequence[int], scores: Sequence[float], target_fpr: float
) -> dict[str, float | int]:
    """Evaluate ROC-AUC and the strongest ROC point within the FPR budget."""
    labels_array = np.asarray(labels, dtype=np.int64)
    scores_array = np.asarray(scores, dtype=np.float64)
    if labels_array.size == 0 or labels_array.shape != scores_array.shape:
        raise ValueError("labels and scores must have the same non-zero shape")
    if set(np.unique(labels_array)) != {0, 1}:
        raise ValueError("both binary classes are required")
    if not np.isfinite(scores_array).all():
        raise ValueError("scores must be finite")

    fpr, tpr, thresholds = roc_curve(labels_array, scores_array)
    eligible = np.flatnonzero(fpr <= target_fpr + np.finfo(float).eps)
    best_index = int(eligible[np.argmax(tpr[eligible])])
    threshold = float(thresholds[best_index])
    predictions = scores_array >= threshold
    return {
        "roc_auc": float(roc_auc_score(labels_array, scores_array)),
        "target_fpr": target_fpr,
        "realized_fpr": float(fpr[best_index]),
        "tpr_at_target_fpr": float(tpr[best_index]),
        "score_threshold": threshold,
        "detected_members": int(((labels_array == 1) & predictions).sum()),
        "false_positives": int(((labels_array == 0) & predictions).sum()),
    }


def paired_bootstrap_auc(
    labels: Sequence[int],
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    n_bootstraps: int,
    seed: int,
) -> dict[str, float]:
    """Return stratified bootstrap CIs for candidate AUC and paired AUC gain."""
    labels_array = np.asarray(labels, dtype=np.int64)
    baseline_array = np.asarray(baseline_scores, dtype=np.float64)
    candidate_array = np.asarray(candidate_scores, dtype=np.float64)
    negative_indices = np.flatnonzero(labels_array == 0)
    positive_indices = np.flatnonzero(labels_array == 1)
    generator = np.random.default_rng(seed)
    candidate_aucs = np.empty(n_bootstraps, dtype=np.float64)
    auc_gains = np.empty(n_bootstraps, dtype=np.float64)

    for index in range(n_bootstraps):
        sample_indices = np.concatenate(
            [
                generator.choice(
                    negative_indices, size=negative_indices.size, replace=True
                ),
                generator.choice(
                    positive_indices, size=positive_indices.size, replace=True
                ),
            ]
        )
        sampled_labels = labels_array[sample_indices]
        baseline_auc = roc_auc_score(
            sampled_labels, baseline_array[sample_indices]
        )
        candidate_auc = roc_auc_score(
            sampled_labels, candidate_array[sample_indices]
        )
        candidate_aucs[index] = candidate_auc
        auc_gains[index] = candidate_auc - baseline_auc

    return {
        "auc_ci_low": float(np.quantile(candidate_aucs, 0.025)),
        "auc_ci_high": float(np.quantile(candidate_aucs, 0.975)),
        "auc_gain_ci_low": float(np.quantile(auc_gains, 0.025)),
        "auc_gain_ci_high": float(np.quantile(auc_gains, 0.975)),
    }


def standardization_parameters(values: Sequence[float]) -> tuple[float, float]:
    """Fit a population mean and non-zero standard deviation."""
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("standardization values must be finite and non-empty")
    standard_deviation = float(array.std(ddof=0))
    if standard_deviation == 0.0:
        raise ValueError("cannot standardize a constant feature")
    return float(array.mean()), standard_deviation


def z_score(values: Sequence[float], mean: float, standard_deviation: float) -> np.ndarray:
    return (np.asarray(values, dtype=np.float64) - mean) / standard_deviation


def fit_classifier(
    train_frame: pd.DataFrame,
    eval_frame: pd.DataFrame,
    feature_names: Sequence[str],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float | str]]]:
    """Fit one scaled logistic regression and score train and validation."""
    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2_000,
                    random_state=seed,
                    solver="lbfgs",
                ),
            ),
        ]
    )
    pipeline.fit(train_frame[list(feature_names)], train_frame["label"])
    train_probabilities = pipeline.predict_proba(
        train_frame[list(feature_names)]
    )[:, 1]
    eval_probabilities = pipeline.predict_proba(
        eval_frame[list(feature_names)]
    )[:, 1]
    classifier = pipeline.named_steps["classifier"]
    coefficients = [
        {"feature": name, "standardized_coefficient": float(coefficient)}
        for name, coefficient in zip(feature_names, classifier.coef_[0])
    ]
    return train_probabilities, eval_probabilities, coefficients


def clear_device_cache(using_cuda: bool) -> None:
    gc.collect()
    if using_cuda:
        torch.cuda.empty_cache()


def save_ablation_plot(results: pd.DataFrame, output_path: Path) -> None:
    """Save side-by-side AUC and low-FPR detection summaries."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = results.sort_values("validation_roc_auc", ascending=True)
    height = max(6.0, 0.42 * len(ordered))
    fig, axes = plt.subplots(1, 2, figsize=(14, height), sharey=True)
    axes[0].barh(ordered["method"], ordered["validation_roc_auc"])
    axes[0].axvline(0.5, linestyle="--", color="0.5")
    axes[0].set(xlabel="Validation ROC-AUC", xlim=(0.0, 1.0))
    axes[1].barh(ordered["method"], ordered["validation_tpr_at_target_fpr"])
    axes[1].set(xlabel="Validation TPR at target FPR", xlim=(0.0, 1.0))
    for axis in axes:
        axis.grid(axis="x", alpha=0.25)
    fig.suptitle("Loss-attack ablation")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run train/validation ablations for loss-based MIA scores."
    )
    parser.add_argument("--dataset-id", default=DEFAULT_DATASET_ID)
    parser.add_argument("--language", choices=LANGUAGES, default="Python")
    parser.add_argument("--train-split", choices=("train", "validation"), default="train")
    parser.add_argument(
        "--eval-split", choices=("train", "validation"), default="validation"
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--reference-model-id", default=DEFAULT_REFERENCE_MODEL_ID)
    parser.add_argument(
        "--k-percentages",
        type=parse_k_percentages,
        default=DEFAULT_K_PERCENTAGES,
        help="Comma-separated Min-K percentages selected/evaluated in one model pass.",
    )
    parser.add_argument(
        "--k-selection-metric",
        choices=("roc_auc", "tpr_at_target_fpr"),
        default="roc_auc",
    )
    parser.add_argument("--target-fpr", type=probability, default=0.01)
    parser.add_argument("--bootstrap-samples", type=positive_int, default=1_000)
    parser.add_argument("--train-sample-limit", type=positive_int, default=None)
    parser.add_argument("--eval-sample-limit", type=positive_int, default=None)
    parser.add_argument("--max-length", type=positive_int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        default="auto",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/loss_ablation"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.train_split == args.eval_split:
        raise ValueError("train-split and eval-split must differ")
    if args.model_id == args.reference_model_id:
        raise ValueError("target and reference model IDs must differ")

    started_at = time.time()
    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    train_frame = load_public_split(
        args.dataset_id,
        args.language,
        args.train_split,
        args.train_sample_limit,
        args.seed,
    )
    eval_frame = load_public_split(
        args.dataset_id,
        args.language,
        args.eval_split,
        args.eval_sample_limit,
        args.seed,
    )
    for frame in (train_frame, eval_frame):
        frame["original_byte_count"] = frame["content"].map(
            lambda value: len(value.encode("utf-8"))
        )
        frame["original_character_count"] = frame["content"].str.len()
    print(
        f"Loaded {len(train_frame):,} train rows and {len(eval_frame):,} "
        f"validation rows from {args.language}"
    )

    target_started = time.perf_counter()
    print(f"Loading target model {args.model_id} on {device} with {dtype}")
    target_model, target_tokenizer = load_scoring_model(args.model_id, device, dtype)
    target_metadata = model_metadata(target_model, target_tokenizer, args.model_id)
    target_train = score_model_features(
        train_frame["content"].tolist(),
        target_model,
        target_tokenizer,
        device,
        args.max_length,
        "Target/train",
        "target",
        args.k_percentages,
    )
    target_eval = score_model_features(
        eval_frame["content"].tolist(),
        target_model,
        target_tokenizer,
        device,
        args.max_length,
        "Target/validation",
        "target",
        args.k_percentages,
    )
    target_seconds = time.perf_counter() - target_started
    del target_model, target_tokenizer
    clear_device_cache(device.type == "cuda")

    reference_started = time.perf_counter()
    print(f"Loading reference model {args.reference_model_id} on {device} with {dtype}")
    reference_model, reference_tokenizer = load_scoring_model(
        args.reference_model_id, device, dtype
    )
    reference_metadata = model_metadata(
        reference_model, reference_tokenizer, args.reference_model_id
    )
    reference_train = score_model_features(
        train_frame["content"].tolist(),
        reference_model,
        reference_tokenizer,
        device,
        args.max_length,
        "Reference/train",
        "reference",
    )
    reference_eval = score_model_features(
        eval_frame["content"].tolist(),
        reference_model,
        reference_tokenizer,
        device,
        args.max_length,
        "Reference/validation",
        "reference",
    )
    reference_seconds = time.perf_counter() - reference_started

    train_features = pd.concat(
        [
            train_frame.drop(columns=["content"]).reset_index(drop=True),
            target_train,
            reference_train,
        ],
        axis=1,
    )
    eval_features = pd.concat(
        [
            eval_frame.drop(columns=["content"]).reset_index(drop=True),
            target_eval,
            reference_eval,
        ],
        axis=1,
    )
    numeric_columns = train_features.select_dtypes(include=[np.number]).columns
    train_valid_mask = np.isfinite(train_features[numeric_columns]).all(axis=1)
    eval_valid_mask = np.isfinite(eval_features[numeric_columns]).all(axis=1)
    train_valid = train_features[train_valid_mask].reset_index(drop=True)
    eval_valid = eval_features[eval_valid_mask].reset_index(drop=True)
    if train_valid.empty or eval_valid.empty:
        raise ValueError("No rows have complete finite target/reference features")

    train_scores: dict[str, np.ndarray] = {}
    eval_scores: dict[str, np.ndarray] = {}
    method_details: dict[str, dict[str, Any]] = {}

    def register(
        name: str,
        family: str,
        components: Sequence[str],
        train_score: Sequence[float],
        eval_score: Sequence[float],
        uses_training_labels: bool = False,
        uses_train_distribution: bool = False,
    ) -> None:
        train_scores[name] = np.asarray(train_score, dtype=np.float64)
        eval_scores[name] = np.asarray(eval_score, dtype=np.float64)
        method_details[name] = {
            "family": family,
            "components": "+".join(components),
            "uses_training_labels": uses_training_labels,
            "uses_train_distribution": uses_train_distribution,
        }

    register(
        "negative_loss",
        "training_free",
        ["target_mean_nll"],
        -train_valid["target_mean_nll"],
        -eval_valid["target_mean_nll"],
    )
    register(
        "target_loss_per_byte",
        "training_free",
        ["target_nll_per_byte"],
        -train_valid["target_nll_per_byte"],
        -eval_valid["target_nll_per_byte"],
    )
    register(
        "target_loss_per_character",
        "training_free",
        ["target_nll_per_character"],
        -train_valid["target_nll_per_character"],
        -eval_valid["target_nll_per_character"],
    )

    train_k_metrics: dict[float, dict[str, float | int]] = {}
    for k_percent in args.k_percentages:
        column = min_k_column(k_percent)
        method = f"min_k_{k_label(k_percent)}"
        register(
            method,
            "min_k_sweep",
            [column],
            train_valid[column],
            eval_valid[column],
        )
        train_k_metrics[k_percent] = evaluate_scores(
            train_valid["label"], train_valid[column], args.target_fpr
        )
    selected_k = max(
        args.k_percentages,
        key=lambda value: (
            float(train_k_metrics[value][args.k_selection_metric]),
            -value,
        ),
    )
    selected_k_column = min_k_column(selected_k)

    register(
        "reference_raw_difference",
        "reference_heuristic",
        ["reference_mean_nll", "target_mean_nll"],
        train_valid["reference_mean_nll"] - train_valid["target_mean_nll"],
        eval_valid["reference_mean_nll"] - eval_valid["target_mean_nll"],
    )
    register(
        "reference_byte_difference",
        "reference_heuristic",
        ["reference_nll_per_byte", "target_nll_per_byte"],
        train_valid["reference_nll_per_byte"]
        - train_valid["target_nll_per_byte"],
        eval_valid["reference_nll_per_byte"] - eval_valid["target_nll_per_byte"],
    )
    register(
        "reference_character_difference",
        "reference_heuristic",
        ["reference_nll_per_character", "target_nll_per_character"],
        train_valid["reference_nll_per_character"]
        - train_valid["target_nll_per_character"],
        eval_valid["reference_nll_per_character"]
        - eval_valid["target_nll_per_character"],
    )

    normalization_parameters: dict[str, dict[str, float]] = {}
    for suffix in ("mean_nll", "nll_per_byte", "nll_per_character"):
        target_column = f"target_{suffix}"
        reference_column = f"reference_{suffix}"
        target_mean, target_std = standardization_parameters(train_valid[target_column])
        reference_mean, reference_std = standardization_parameters(
            train_valid[reference_column]
        )
        normalization_parameters[suffix] = {
            "target_mean": target_mean,
            "target_std": target_std,
            "reference_mean": reference_mean,
            "reference_std": reference_std,
        }
        method = f"reference_standardized_{suffix}"
        register(
            method,
            "reference_standardized",
            [reference_column, target_column],
            z_score(train_valid[reference_column], reference_mean, reference_std)
            - z_score(train_valid[target_column], target_mean, target_std),
            z_score(eval_valid[reference_column], reference_mean, reference_std)
            - z_score(eval_valid[target_column], target_mean, target_std),
            uses_train_distribution=True,
        )

    classifier_feature_sets: list[tuple[str, list[str]]] = [
        ("classifier_target_loss", ["target_mean_nll"]),
        (
            "classifier_plus_selected_min_k",
            ["target_mean_nll", selected_k_column],
        ),
        (
            "classifier_plus_reference",
            ["target_mean_nll", selected_k_column, "reference_mean_nll"],
        ),
        (
            "classifier_plus_normalized_losses",
            [
                "target_mean_nll",
                selected_k_column,
                "reference_mean_nll",
                "target_nll_per_byte",
                "reference_nll_per_byte",
                "target_nll_per_character",
                "reference_nll_per_character",
            ],
        ),
        (
            "classifier_plus_length_counts",
            [
                "target_mean_nll",
                selected_k_column,
                "reference_mean_nll",
                "target_nll_per_byte",
                "reference_nll_per_byte",
                "target_nll_per_character",
                "reference_nll_per_character",
                "original_byte_count",
                "original_character_count",
                "target_token_count",
                "reference_token_count",
                "target_scored_byte_count",
                "reference_scored_byte_count",
            ],
        ),
    ]
    all_k_features = [min_k_column(value) for value in args.k_percentages]
    classifier_feature_sets.append(
        (
            "classifier_all_features",
            list(dict.fromkeys(classifier_feature_sets[-1][1] + all_k_features)),
        )
    )

    coefficient_rows: list[dict[str, float | str]] = []
    for method, features in classifier_feature_sets:
        train_probabilities, eval_probabilities, coefficients = fit_classifier(
            train_valid, eval_valid, features, args.seed
        )
        register(
            method,
            "supervised_ablation",
            features,
            train_probabilities,
            eval_probabilities,
            uses_training_labels=True,
            uses_train_distribution=True,
        )
        for coefficient in coefficients:
            coefficient_rows.append({"method": method, **coefficient})

    baseline_eval_scores = eval_scores["negative_loss"]
    baseline_auc = float(
        roc_auc_score(eval_valid["label"], baseline_eval_scores)
    )
    result_rows: list[dict[str, Any]] = []
    previous_classifier_auc: float | None = None
    for method, eval_score in eval_scores.items():
        train_metrics = evaluate_scores(
            train_valid["label"], train_scores[method], args.target_fpr
        )
        validation_metrics = evaluate_scores(
            eval_valid["label"], eval_score, args.target_fpr
        )
        intervals = paired_bootstrap_auc(
            eval_valid["label"],
            baseline_eval_scores,
            eval_score,
            args.bootstrap_samples,
            args.seed,
        )
        validation_auc = float(validation_metrics["roc_auc"])
        incremental_change = float("nan")
        if method_details[method]["family"] == "supervised_ablation":
            if previous_classifier_auc is not None:
                incremental_change = validation_auc - previous_classifier_auc
            previous_classifier_auc = validation_auc
        result_rows.append(
            {
                "method": method,
                **method_details[method],
                "selected_on_train": method == f"min_k_{k_label(selected_k)}",
                "train_roc_auc": float(train_metrics["roc_auc"]),
                "train_tpr_at_target_fpr": float(
                    train_metrics["tpr_at_target_fpr"]
                ),
                "validation_roc_auc": validation_auc,
                "validation_auc_gain_vs_negative_loss": validation_auc
                - baseline_auc,
                "incremental_classifier_auc_change": incremental_change,
                "validation_tpr_at_target_fpr": float(
                    validation_metrics["tpr_at_target_fpr"]
                ),
                "validation_realized_fpr": float(
                    validation_metrics["realized_fpr"]
                ),
                "validation_detected_members": int(
                    validation_metrics["detected_members"]
                ),
                "validation_false_positives": int(
                    validation_metrics["false_positives"]
                ),
                **intervals,
            }
        )
    results = pd.DataFrame(result_rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_features.to_csv(args.output_dir / "train_features.csv", index=False)
    eval_features.to_csv(args.output_dir / "validation_features.csv", index=False)
    validation_scores = eval_valid[
        ["sample_id", "membership", "label"]
    ].copy()
    for method, scores in eval_scores.items():
        validation_scores[method] = scores
    validation_scores.to_csv(
        args.output_dir / "validation_scores.csv", index=False
    )
    results.to_csv(args.output_dir / "ablation_results.csv", index=False)
    pd.DataFrame(coefficient_rows).to_csv(
        args.output_dir / "classifier_coefficients.csv", index=False
    )
    save_ablation_plot(results, args.output_dir / "ablation_summary.png")

    finished_at = time.time()
    metrics = {
        "experiment": "loss_membership_inference_ablation",
        "dataset_id": args.dataset_id,
        "language": args.language,
        "train_split": args.train_split,
        "eval_split": args.eval_split,
        "target_model": target_metadata,
        "reference_model": reference_metadata,
        "tokenizers_have_identical_vocabularies": (
            target_metadata["tokenizer_fingerprint_sha256"]
            == reference_metadata["tokenizer_fingerprint_sha256"]
        ),
        "k_percentages": list(args.k_percentages),
        "k_selection_metric": args.k_selection_metric,
        "selected_k_percent_on_train": selected_k,
        "target_fpr": args.target_fpr,
        "bootstrap_samples": args.bootstrap_samples,
        "normalization_parameters_fitted_on_train": normalization_parameters,
        "max_length": args.max_length,
        "seed": args.seed,
        "device": str(device),
        "dtype": str(dtype),
        "n_train_loaded": len(train_features),
        "n_train_evaluated": len(train_valid),
        "n_eval_loaded": len(eval_features),
        "n_eval_evaluated": len(eval_valid),
        "target_scoring_seconds": target_seconds,
        "reference_scoring_seconds": reference_seconds,
        "total_wall_seconds": finished_at - started_at,
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "datasets": datasets.__version__,
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "validation_results": json.loads(results.to_json(orient="records")),
    }
    write_json(args.output_dir / "metrics.json", metrics)

    print(
        f"Selected Min-K on train: K={selected_k:g}% "
        f"using {args.k_selection_metric}"
    )
    print("\nValidation ablation (sorted by ROC-AUC):")
    display_columns = [
        "method",
        "validation_roc_auc",
        "validation_auc_gain_vs_negative_loss",
        "auc_gain_ci_low",
        "auc_gain_ci_high",
        "validation_tpr_at_target_fpr",
    ]
    print(
        results.sort_values("validation_roc_auc", ascending=False)[display_columns]
        .to_string(index=False)
    )
    print(f"\nSaved outputs to {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
