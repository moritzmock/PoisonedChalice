"""Evaluate reference-model-normalized loss for membership inference.

The score is ``reference_loss - target_loss``.  It is high when the target
model finds a source file substantially less surprising than an independent
reference model does.  Target and reference losses are mean next-token losses,
so files of different token lengths remain comparable.
"""

from __future__ import annotations

import argparse
import gc
from collections.abc import Sequence
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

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
    score_sources,
    write_json,
)

DEFAULT_REFERENCE_MODEL_ID = "Salesforce/codegen-350M-multi"


def reference_normalized_score(target_loss: float, reference_loss: float) -> float:
    """Return a higher-means-member reference-normalized score."""
    return float(reference_loss) - float(target_loss)


def clear_device_cache(using_cuda: bool) -> None:
    """Return unused model memory to the CUDA allocator when applicable."""
    gc.collect()
    if using_cuda:
        import torch

        torch.cuda.empty_cache()


def save_comparison_plot(
    labels: Sequence[int],
    baseline_scores: Sequence[float],
    normalized_scores: Sequence[float],
    output_path: Path,
) -> None:
    """Save ROC curves for normalized loss and the target-loss baseline."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    for scores, label in (
        (baseline_scores, "target negative loss"),
        (normalized_scores, "reference-normalized loss"),
    ):
        auc = roc_auc_score(labels, scores)
        fpr, tpr, _ = roc_curve(labels, scores)
        ax.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="0.5", label="random")
    ax.set(
        xlabel="False-positive rate",
        ylabel="True-positive rate",
        title="Reference-normalized versus negative-loss membership inference",
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate reference-model-normalized loss as a membership score."
    )
    parser.add_argument("--dataset-id", default=DEFAULT_DATASET_ID)
    parser.add_argument("--language", choices=LANGUAGES, default="Python")
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--reference-model-id", default=DEFAULT_REFERENCE_MODEL_ID)
    parser.add_argument("--sample-limit", type=positive_int, default=None)
    parser.add_argument("--max-length", type=positive_int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        default="auto",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/reference_loss")
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.model_id == args.reference_model_id:
        raise ValueError("model-id and reference-model-id must be different")
    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    frame = load_public_split(
        args.dataset_id, args.language, args.split, args.sample_limit, args.seed
    )
    print(f"Loaded {len(frame):,} rows from {args.language}/{args.split}")

    print(f"Loading target model {args.model_id} on {device} with {dtype}")
    target_model, target_tokenizer = load_scoring_model(args.model_id, device, dtype)
    target_losses, target_scores = score_sources(
        frame["content"].tolist(),
        target_model,
        target_tokenizer,
        device,
        args.max_length,
        "Scoring target model",
    )
    del target_model, target_tokenizer
    clear_device_cache(device.type == "cuda")

    print(f"Loading reference model {args.reference_model_id} on {device} with {dtype}")
    reference_model, reference_tokenizer = load_scoring_model(
        args.reference_model_id, device, dtype
    )
    reference_losses, _ = score_sources(
        frame["content"].tolist(),
        reference_model,
        reference_tokenizer,
        device,
        args.max_length,
        "Scoring reference model",
    )

    scored = frame.copy()
    scored["target_loss"] = target_losses
    scored["reference_loss"] = reference_losses
    scored["negative_loss_score"] = target_scores
    scored["score"] = [
        reference_normalized_score(target_loss, reference_loss)
        for target_loss, reference_loss in zip(target_losses, reference_losses)
    ]
    finite_mask = np.isfinite(scored["negative_loss_score"]) & np.isfinite(scored["score"])
    evaluated = scored[finite_mask].copy()
    normalized_metrics = evaluate_continuous_scores(
        evaluated["label"], evaluated["score"]
    )
    baseline_metrics = evaluate_continuous_scores(
        evaluated["label"], evaluated["negative_loss_score"]
    )
    auc_gain = float(normalized_metrics["roc_auc"] - baseline_metrics["roc_auc"])
    metrics = {
        "attack": "reference_model_normalized_loss",
        "dataset_id": args.dataset_id,
        "language": args.language,
        "split": args.split,
        "target_model_id": args.model_id,
        "reference_model_id": args.reference_model_id,
        "score_definition": "reference_loss - target_loss",
        "higher_score_means": "more likely member",
        "max_length": args.max_length,
        "seed": args.seed,
        "device": str(device),
        "dtype": str(dtype),
        "n_unscored": int(len(scored) - len(evaluated)),
        "reference_normalized": normalized_metrics,
        "same_rows_negative_loss": baseline_metrics,
        "auc_gain_over_negative_loss": auc_gain,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scored[
        [
            "sample_id",
            "membership",
            "label",
            "target_loss",
            "reference_loss",
            "negative_loss_score",
            "score",
        ]
    ].to_csv(args.output_dir / "predictions.csv", index=False)
    write_json(args.output_dir / "metrics.json", metrics)
    save_comparison_plot(
        evaluated["label"],
        evaluated["negative_loss_score"],
        evaluated["score"],
        args.output_dir / "roc_comparison.png",
    )
    print(f"Negative-loss ROC-AUC: {baseline_metrics['roc_auc']:.6f}")
    print(f"Reference-normalized ROC-AUC: {normalized_metrics['roc_auc']:.6f}")
    print(f"AUC gain over negative loss: {auc_gain:+.6f}")
    print(f"Saved outputs to {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
