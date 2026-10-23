"""Evaluate the continuous negative-loss membership-inference baseline.

Each complete source file is passed through the target causal language model.
The attack score is exactly ``-model_loss.item()``: larger scores mean that the
model found the file less surprising and therefore more likely to be a member.
No classifier is trained in this baseline.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import transformers
from datasets import Dataset, load_dataset
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_DATASET_ID = "Poisoned-Chalice/ICSE-2027-public"
DEFAULT_MODEL_ID = "bigcode/starcoder2-3b"
LANGUAGES = ("Go", "Java", "Python", "Ruby", "Rust")
LABEL_MAP = {"non-member": 0, "member": 1}


def loss_to_membership_score(loss: float) -> float:
    """Convert language-model loss to a higher-means-member score."""
    return -float(loss)


def _validated_arrays(
    labels: Sequence[int], scores: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    labels_array = np.asarray(labels, dtype=np.int64)
    scores_array = np.asarray(scores, dtype=np.float64)
    if labels_array.ndim != 1 or scores_array.ndim != 1:
        raise ValueError("labels and scores must be one-dimensional")
    if labels_array.size == 0 or labels_array.size != scores_array.size:
        raise ValueError("labels and scores must have the same non-zero length")
    if not np.isfinite(scores_array).all():
        raise ValueError("scores must all be finite")
    if not set(np.unique(labels_array)).issubset({0, 1}):
        raise ValueError("labels must contain only 0 and 1")
    if np.unique(labels_array).size != 2:
        raise ValueError("both membership classes are required")
    return labels_array, scores_array


def evaluate_continuous_scores(
    labels: Sequence[int], scores: Sequence[float]
) -> dict[str, float | int]:
    """Return ROC-AUC and class counts for continuous membership scores."""
    labels_array, scores_array = _validated_arrays(labels, scores)
    return {
        "n_samples": int(labels_array.size),
        "n_members": int(labels_array.sum()),
        "n_non_members": int((labels_array == 0).sum()),
        "roc_auc": float(roc_auc_score(labels_array, scores_array)),
    }


def resolve_device(requested: str) -> torch.device:
    """Resolve ``auto``, ``cpu``, or ``cuda`` to an available torch device."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    return torch.device(requested)


def resolve_dtype(requested: str, device: torch.device) -> torch.dtype:
    """Resolve the requested weight dtype."""
    if requested == "auto":
        return torch.float16 if device.type == "cuda" else torch.float32
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[requested]


def load_scoring_model(
    model_id: str, device: torch.device, dtype: torch.dtype
) -> tuple[Any, Any]:
    """Load a tokenizer and causal LM across Transformers 4.x and 5.x."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    transformers_major = int(transformers.__version__.split(".", maxsplit=1)[0])
    dtype_argument = "dtype" if transformers_major >= 5 else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, **{dtype_argument: dtype}
    )
    model = model.to(device).eval()
    return model, tokenizer


def load_public_split(
    dataset_id: str,
    language: str,
    split: str,
    sample_limit: int | None,
    seed: int,
) -> pd.DataFrame:
    """Load one public split and return valid, optionally sampled rows."""
    dataset: Dataset = load_dataset(dataset_id, language, split=split)
    if "sample_id" not in dataset.column_names:
        generated_ids = [f"{language.lower()}-{split}-{index}" for index in range(len(dataset))]
        dataset = dataset.add_column("sample_id", generated_ids)

    dataset = dataset.filter(lambda row: row["membership"] in LABEL_MAP)
    if sample_limit is not None:
        if sample_limit <= 0:
            raise ValueError("sample_limit must be positive")
        dataset = dataset.shuffle(seed=seed)
        dataset = dataset.select(range(min(sample_limit, len(dataset))))

    frame = dataset.to_pandas()[["sample_id", "content", "membership"]]
    frame = frame[frame["content"].map(lambda value: isinstance(value, str))].copy()
    frame["label"] = frame["membership"].map(LABEL_MAP)
    if frame.empty:
        raise ValueError(f"No valid rows found in {language}/{split}")
    if frame["label"].isna().any():
        unexpected = sorted(frame.loc[frame["label"].isna(), "membership"].unique())
        raise ValueError(f"Unexpected membership labels: {unexpected}")
    frame["label"] = frame["label"].astype(int)
    return frame.reset_index(drop=True)


@torch.inference_mode()
def score_sources(
    sources: Sequence[str],
    model: Any,
    tokenizer: Any,
    device: torch.device,
    max_length: int,
    description: str,
) -> tuple[list[float], list[float]]:
    """Return raw losses and negative-loss scores for complete source files."""
    losses: list[float] = []
    scores: list[float] = []
    for source_code in tqdm(sources, desc=description):
        tokens = tokenizer(
            source_code,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        ).to(device)
        if tokens["input_ids"].shape[1] < 2:
            losses.append(float("nan"))
            scores.append(float("nan"))
            continue
        output = model(
            **tokens,
            labels=tokens["input_ids"],
            use_cache=False,
        )
        loss = float(output.loss.item())
        losses.append(loss)
        scores.append(loss_to_membership_score(loss))
    return losses, scores


def score_frame(
    frame: pd.DataFrame,
    model: Any,
    tokenizer: Any,
    device: torch.device,
    max_length: int,
    description: str,
) -> pd.DataFrame:
    """Add ``loss`` and continuous ``score`` columns to a data frame."""
    result = frame.copy()
    losses, scores = score_sources(
        result["content"].tolist(),
        model,
        tokenizer,
        device,
        max_length,
        description,
    )
    result["loss"] = losses
    result["score"] = scores
    return result


def finite_scored_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Return rows containing finite loss-based scores."""
    return frame[np.isfinite(frame["score"].to_numpy(dtype=float))].copy()


def save_roc_plot(
    labels: Sequence[int], scores: Sequence[float], output_path: Path, title: str
) -> None:
    """Save a headless ROC plot for continuous scores."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    auc = roc_auc_score(labels, scores)
    fpr, tpr, _ = roc_curve(labels, scores)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"negative loss (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="0.5", label="random")
    ax.set(
        xlabel="False-positive rate",
        ylabel="True-positive rate",
        title=title,
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write reproducible, human-readable JSON."""
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate raw negative LM loss as a continuous MIA score."
    )
    parser.add_argument("--dataset-id", default=DEFAULT_DATASET_ID)
    parser.add_argument("--language", choices=LANGUAGES, default="Python")
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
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
        "--output-dir", type=Path, default=Path("artifacts/loss_baseline")
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    print(f"Loading {args.model_id} on {device} with {dtype}")

    frame = load_public_split(
        args.dataset_id,
        args.language,
        args.split,
        args.sample_limit,
        args.seed,
    )
    print(f"Loaded {len(frame):,} rows from {args.language}/{args.split}")
    model, tokenizer = load_scoring_model(args.model_id, device, dtype)
    scored = score_frame(
        frame,
        model,
        tokenizer,
        device,
        args.max_length,
        "Scoring loss baseline",
    )
    evaluated = finite_scored_rows(scored)
    metrics = evaluate_continuous_scores(evaluated["label"], evaluated["score"])
    metrics.update(
        {
            "attack": "negative_loss",
            "dataset_id": args.dataset_id,
            "language": args.language,
            "split": args.split,
            "model_id": args.model_id,
            "max_length": args.max_length,
            "seed": args.seed,
            "device": str(device),
            "dtype": str(dtype),
            "n_unscored": int(len(scored) - len(evaluated)),
        }
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scored[["sample_id", "membership", "label", "loss", "score"]].to_csv(
        args.output_dir / "predictions.csv", index=False
    )
    write_json(args.output_dir / "metrics.json", metrics)
    save_roc_plot(
        evaluated["label"],
        evaluated["score"],
        args.output_dir / "roc_curve.png",
        f"{args.language} negative-loss membership inference",
    )
    print(f"ROC-AUC: {metrics['roc_auc']:.6f}")
    print(f"Saved outputs to {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
