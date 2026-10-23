"""Learn and evaluate a membership threshold from negative LM loss.

The only learned parameter is a scalar threshold. It is calibrated from the
negative-loss scores of non-members in the training split, then frozen before
the validation split is evaluated. This prevents validation-label leakage.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from loss_baseline import (
    DEFAULT_DATASET_ID,
    DEFAULT_MODEL_ID,
    LANGUAGES,
    evaluate_continuous_scores,
    finite_scored_rows,
    load_public_split,
    load_scoring_model,
    positive_int,
    resolve_device,
    resolve_dtype,
    save_roc_plot,
    score_frame,
    write_json,
)


def calibrate_threshold(
    non_member_scores: Sequence[float], target_fpr: float = 0.01
) -> float:
    """Choose the lowest score threshold whose empirical FPR is in budget."""
    if not 0.0 <= target_fpr <= 1.0:
        raise ValueError("target_fpr must be between 0 and 1")

    scores = np.asarray(non_member_scores, dtype=np.float64)
    if scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError("non_member_scores must contain finite values")

    allowed_false_positives = int(np.floor(target_fpr * scores.size))
    if allowed_false_positives == 0:
        return float(np.nextafter(scores.max(), np.inf))
    if allowed_false_positives >= scores.size:
        return float(-np.inf)

    threshold = float(np.sort(scores)[-allowed_false_positives])
    if int((scores >= threshold).sum()) > allowed_false_positives:
        threshold = float(np.nextafter(threshold, np.inf))
    return threshold


def evaluate_threshold(
    labels: Sequence[int], scores: Sequence[float], threshold: float
) -> dict[str, float | int]:
    """Evaluate a fixed threshold, treating larger scores as members."""
    labels_array = np.asarray(labels, dtype=np.int64)
    scores_array = np.asarray(scores, dtype=np.float64)
    if labels_array.ndim != 1 or scores_array.ndim != 1:
        raise ValueError("labels and scores must be one-dimensional")
    if labels_array.size == 0 or labels_array.size != scores_array.size:
        raise ValueError("labels and scores must have the same non-zero length")
    if not np.isfinite(scores_array).all():
        raise ValueError("scores must all be finite")
    if set(np.unique(labels_array)) != {0, 1}:
        raise ValueError("both binary membership classes are required")
    predictions = (scores_array >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(
        labels_array, predictions, labels=[0, 1]
    ).ravel()
    return {
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "false_positive_rate": float(fp / (fp + tn)),
        "true_positive_rate": float(tp / (tp + fn)),
        "accuracy": float(accuracy_score(labels_array, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels_array, predictions)
        ),
        "precision": float(
            precision_score(labels_array, predictions, zero_division=0)
        ),
        "recall": float(recall_score(labels_array, predictions, zero_division=0)),
        "f1": float(f1_score(labels_array, predictions, zero_division=0)),
    }


def probability(value: str) -> float:
    parsed = float(value)
    if not 0.0 < parsed < 1.0:
        raise argparse.ArgumentTypeError("value must be strictly between 0 and 1")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate a fixed membership threshold from training negative-loss "
            "scores and evaluate it on a separate validation split."
        )
    )
    parser.add_argument("--dataset-id", default=DEFAULT_DATASET_ID)
    parser.add_argument("--language", choices=LANGUAGES, default="Python")
    parser.add_argument("--train-split", choices=("train", "validation"), default="train")
    parser.add_argument(
        "--eval-split", choices=("train", "validation"), default="validation"
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--train-sample-limit", type=positive_int, default=None)
    parser.add_argument("--eval-sample-limit", type=positive_int, default=None)
    parser.add_argument("--target-fpr", type=probability, default=0.01)
    parser.add_argument("--max-length", type=positive_int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        default="auto",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/loss_threshold")
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.train_split == args.eval_split:
        raise ValueError("train-split and eval-split must be different")

    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    print(f"Loading {args.model_id} on {device} with {dtype}")
    model, tokenizer = load_scoring_model(args.model_id, device, dtype)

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
    print(
        f"Loaded {len(train_frame):,} calibration rows and "
        f"{len(eval_frame):,} evaluation rows"
    )

    train_scored = score_frame(
        train_frame,
        model,
        tokenizer,
        device,
        args.max_length,
        "Scoring calibration split",
    )
    eval_scored = score_frame(
        eval_frame,
        model,
        tokenizer,
        device,
        args.max_length,
        "Scoring evaluation split",
    )
    train_evaluated = finite_scored_rows(train_scored)
    eval_evaluated = finite_scored_rows(eval_scored)

    non_member_train_scores = train_evaluated.loc[
        train_evaluated["label"] == 0, "score"
    ]
    threshold = calibrate_threshold(non_member_train_scores, args.target_fpr)
    train_scored["predicted_member"] = train_scored["score"] >= threshold
    eval_scored["predicted_member"] = eval_scored["score"] >= threshold

    train_continuous = evaluate_continuous_scores(
        train_evaluated["label"], train_evaluated["score"]
    )
    eval_continuous = evaluate_continuous_scores(
        eval_evaluated["label"], eval_evaluated["score"]
    )
    train_threshold = evaluate_threshold(
        train_evaluated["label"], train_evaluated["score"], threshold
    )
    eval_threshold = evaluate_threshold(
        eval_evaluated["label"], eval_evaluated["score"], threshold
    )
    metrics = {
        "attack": "negative_loss_with_calibrated_threshold",
        "dataset_id": args.dataset_id,
        "language": args.language,
        "model_id": args.model_id,
        "train_split": args.train_split,
        "eval_split": args.eval_split,
        "target_false_positive_rate": args.target_fpr,
        "learned_score_threshold": threshold,
        "score_definition": "-loss.item()",
        "decision_rule": "score >= threshold",
        "max_length": args.max_length,
        "seed": args.seed,
        "device": str(device),
        "dtype": str(dtype),
        "train_continuous": train_continuous,
        "train_threshold": train_threshold,
        "eval_continuous": eval_continuous,
        "eval_threshold": eval_threshold,
        "train_unscored": int(len(train_scored) - len(train_evaluated)),
        "eval_unscored": int(len(eval_scored) - len(eval_evaluated)),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    columns = [
        "sample_id",
        "membership",
        "label",
        "loss",
        "score",
        "predicted_member",
    ]
    train_scored[columns].to_csv(
        args.output_dir / "train_predictions.csv", index=False
    )
    eval_scored[columns].to_csv(
        args.output_dir / "validation_predictions.csv", index=False
    )
    write_json(args.output_dir / "metrics.json", metrics)
    save_roc_plot(
        eval_evaluated["label"],
        eval_evaluated["score"],
        args.output_dir / "validation_roc_curve.png",
        f"{args.language} validation negative-loss ROC",
    )

    print(f"Learned threshold: {threshold:.8f}")
    print(f"Validation ROC-AUC: {eval_continuous['roc_auc']:.6f}")
    print(
        "Validation threshold: "
        f"TPR={eval_threshold['true_positive_rate']:.6f}, "
        f"FPR={eval_threshold['false_positive_rate']:.6f}, "
        f"balanced_accuracy={eval_threshold['balanced_accuracy']:.6f}"
    )
    print(f"Saved outputs to {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
