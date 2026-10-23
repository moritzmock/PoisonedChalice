"""Evaluate the Min-K% token-log-probability membership attack.

For each source file, the attack selects the k percent least likely predicted
tokens and averages their log probabilities.  A larger (less negative) score
means that even the model's least likely tokens were relatively unsurprising,
which is evidence for membership.  Labels are used only after scoring.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm.auto import tqdm

from loss_baseline import (
    DEFAULT_DATASET_ID,
    DEFAULT_MODEL_ID,
    LANGUAGES,
    evaluate_continuous_scores,
    load_public_split,
    load_scoring_model,
    positive_int,
    resolve_device,
    resolve_dtype,
    write_json,
)


def percentage(value: str) -> float:
    """Parse a percentage in the interval (0, 100]."""
    parsed = float(value)
    if not 0.0 < parsed <= 100.0:
        raise argparse.ArgumentTypeError("value must be greater than 0 and at most 100")
    return parsed


def min_k_log_probability(
    token_log_probabilities: Sequence[float], k_percent: float
) -> tuple[float, int]:
    """Average the least likely k percent of token log probabilities."""
    if not 0.0 < k_percent <= 100.0:
        raise ValueError("k_percent must be greater than 0 and at most 100")
    values = np.asarray(token_log_probabilities, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("token_log_probabilities must be a non-empty finite vector")
    k_count = max(1, int(values.size * k_percent / 100.0))
    least_likely = np.partition(values, k_count - 1)[:k_count]
    return float(least_likely.mean()), k_count


def token_log_probabilities_from_logits(
    logits: torch.Tensor, input_ids: torch.Tensor
) -> torch.Tensor:
    """Return next-token log probabilities aligned with ``input_ids[:, 1:]``."""
    if logits.ndim != 3 or input_ids.ndim != 2:
        raise ValueError("logits must be 3-D and input_ids must be 2-D")
    if logits.shape[:2] != input_ids.shape or input_ids.shape[1] < 2:
        raise ValueError("logits and input_ids must have matching sequence dimensions")
    shifted_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1])
    shifted_targets = input_ids[:, 1:].reshape(-1)
    negative_log_likelihood = F.cross_entropy(
        shifted_logits, shifted_targets, reduction="none"
    )
    return -negative_log_likelihood.reshape(input_ids.shape[0], -1).float()


@torch.inference_mode()
def score_sources_min_k(
    sources: Sequence[str],
    model: Any,
    tokenizer: Any,
    device: torch.device,
    max_length: int,
    k_percent: float,
) -> tuple[list[int], list[float], list[int], list[float]]:
    """Return token counts, all-token means, selected counts, and Min-K scores."""
    token_counts: list[int] = []
    mean_scores: list[float] = []
    min_k_counts: list[int] = []
    min_k_scores: list[float] = []

    for source_code in tqdm(sources, desc=f"Scoring Min-{k_percent:g}%"):
        tokens = tokenizer(
            source_code,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        ).to(device)
        if tokens["input_ids"].shape[1] < 2:
            token_counts.append(0)
            mean_scores.append(float("nan"))
            min_k_counts.append(0)
            min_k_scores.append(float("nan"))
            continue

        output = model(**tokens, use_cache=False)
        log_probabilities = token_log_probabilities_from_logits(
            output.logits, tokens["input_ids"]
        )[0].cpu().numpy()
        min_k_score, min_k_count = min_k_log_probability(
            log_probabilities, k_percent
        )
        token_counts.append(int(log_probabilities.size))
        mean_scores.append(float(log_probabilities.mean()))
        min_k_counts.append(min_k_count)
        min_k_scores.append(min_k_score)

    return token_counts, mean_scores, min_k_counts, min_k_scores


def save_comparison_plot(
    labels: Sequence[int],
    baseline_scores: Sequence[float],
    min_k_scores: Sequence[float],
    output_path: Path,
    k_percent: float,
) -> None:
    """Save ROC curves for Min-K and its same-pass negative-loss baseline."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    for scores, label in (
        (baseline_scores, "negative loss"),
        (min_k_scores, f"Min-{k_percent:g}%"),
    ):
        auc = roc_auc_score(labels, scores)
        fpr, tpr, _ = roc_curve(labels, scores)
        ax.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="0.5", label="random")
    ax.set(
        xlabel="False-positive rate",
        ylabel="True-positive rate",
        title="Min-K% versus negative-loss membership inference",
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate Min-K% token log probability as a membership score."
    )
    parser.add_argument("--dataset-id", default=DEFAULT_DATASET_ID)
    parser.add_argument("--language", choices=LANGUAGES, default="Python")
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--k-percent", type=percentage, default=20.0)
    parser.add_argument("--sample-limit", type=positive_int, default=None)
    parser.add_argument("--max-length", type=positive_int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        default="auto",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/min_k_loss"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    print(f"Loading {args.model_id} on {device} with {dtype}")

    frame = load_public_split(
        args.dataset_id, args.language, args.split, args.sample_limit, args.seed
    )
    print(f"Loaded {len(frame):,} rows from {args.language}/{args.split}")
    model, tokenizer = load_scoring_model(args.model_id, device, dtype)
    token_counts, mean_scores, min_k_counts, min_k_scores = score_sources_min_k(
        frame["content"].tolist(),
        model,
        tokenizer,
        device,
        args.max_length,
        args.k_percent,
    )

    scored = frame.copy()
    scored["token_count"] = token_counts
    scored["negative_loss_score"] = mean_scores
    scored["min_k_token_count"] = min_k_counts
    scored["score"] = min_k_scores
    finite_mask = np.isfinite(scored["negative_loss_score"]) & np.isfinite(scored["score"])
    evaluated = scored[finite_mask].copy()
    min_k_metrics = evaluate_continuous_scores(evaluated["label"], evaluated["score"])
    baseline_metrics = evaluate_continuous_scores(
        evaluated["label"], evaluated["negative_loss_score"]
    )
    auc_gain = float(min_k_metrics["roc_auc"] - baseline_metrics["roc_auc"])
    metrics = {
        "attack": "min_k_percent_token_log_probability",
        "dataset_id": args.dataset_id,
        "language": args.language,
        "split": args.split,
        "model_id": args.model_id,
        "k_percent": args.k_percent,
        "score_definition": "mean of the k% smallest next-token log probabilities",
        "higher_score_means": "more likely member",
        "max_length": args.max_length,
        "seed": args.seed,
        "device": str(device),
        "dtype": str(dtype),
        "n_unscored": int(len(scored) - len(evaluated)),
        "min_k": min_k_metrics,
        "same_pass_negative_loss": baseline_metrics,
        "auc_gain_over_negative_loss": auc_gain,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scored[
        [
            "sample_id",
            "membership",
            "label",
            "token_count",
            "negative_loss_score",
            "min_k_token_count",
            "score",
        ]
    ].to_csv(args.output_dir / "predictions.csv", index=False)
    write_json(args.output_dir / "metrics.json", metrics)
    save_comparison_plot(
        evaluated["label"],
        evaluated["negative_loss_score"],
        evaluated["score"],
        args.output_dir / "roc_comparison.png",
        args.k_percent,
    )
    print(f"Negative-loss ROC-AUC: {baseline_metrics['roc_auc']:.6f}")
    print(f"Min-{args.k_percent:g}% ROC-AUC: {min_k_metrics['roc_auc']:.6f}")
    print(f"AUC gain over negative loss: {auc_gain:+.6f}")
    print(f"Saved outputs to {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
