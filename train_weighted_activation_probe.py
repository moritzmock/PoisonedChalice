"""Train and evaluate data-weighted activation membership probes for source code.

This command intentionally keeps the public validation split out of probe fitting
and layer selection. It downloads the configured model and dataset when they are
not already present in the Hugging Face cache.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from weighted_activation_probe import (
    ActivationFeatureExtractor,
    NgramWeightConfig,
    PythonSyntaxWeighter,
    choose_candidate_layers,
    fit_ngram_weighter,
    fit_weighted_probes,
    make_content_disjoint_split,
    transformer_layers,
)
from M5_NegativeLossInput.negative_loss_input import augment_m1_features


LABELS = {"non-member": 0, "member": 1}
DEFAULT_DATASET_REVISION = "65da2b20d2460959d387bb4b54763f4cf0b6c022"
DEFAULT_MODEL_REVISION = "733247c55e3f73af49ce8e9c7949bf14af205928"
LANGUAGES = ("Go", "Java", "Python", "Ruby", "Rust")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train language-specific data-weighted activation membership probes."
    )
    parser.add_argument(
        "--dataset-id", default="Poisoned-Chalice/ICSE-2027-public"
    )
    parser.add_argument("--dataset-revision", default=DEFAULT_DATASET_REVISION)
    parser.add_argument("--language", choices=LANGUAGES, default="Python")
    parser.add_argument("--model-id", default="bigcode/starcoder2-3b")
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--final-evaluation-split", default="validation")
    parser.add_argument(
        "--input-dir", type=Path,
        help="Optional directory containing train.parquet and validation.parquet.",
    )
    parser.add_argument("--train-per-class", type=int, default=500)
    parser.add_argument("--eval-per-class", type=int, default=250)
    parser.add_argument(
        "--eval-all-visible", action="store_true",
        help="Score every visibly labelled final-evaluation row without class balancing.",
    )
    parser.add_argument(
        "--eval-all-rows", action="store_true",
        help=(
            "Score every final-evaluation row, including rows with masked labels; "
            "metrics still use visible labels only."
        ),
    )
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--candidate-layer-count", type=int, default=8)
    parser.add_argument(
        "--candidate-layers",
        help="Comma-separated zero-based layers; overrides --candidate-layer-count.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--weighting-mode",
        choices=("code-ngrams", "unrestricted-ngrams", "syntax"),
        default="code-ngrams",
        help=(
            "Token-region weighting. code-ngrams excludes license/provenance "
            "phrases; unrestricted-ngrams retains them; syntax is the legacy "
            "fixed Tree-sitter weighting ablation."
        ),
    )
    parser.add_argument("--ngram-min-n", type=int, default=1)
    parser.add_argument("--ngram-max-n", type=int, default=10)
    parser.add_argument("--ngram-min-documents", type=int, default=8)
    parser.add_argument("--ngram-min-documents-per-class", type=int, default=2)
    parser.add_argument("--ngram-max-features-per-class", type=int, default=5_000)
    parser.add_argument("--probe-validation-fraction", type=float, default=0.2)
    parser.add_argument("--selection-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", choices=("auto", "cuda", "mps", "cpu"), default="auto"
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "float32", "float16", "bfloat16"),
        default="auto",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/weighted_activation_probe")
    )
    parser.add_argument(
        "--include-a-score", action="store_true",
        help="Append the input parquet's explicit a_score to every layer feature vector",
    )
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        device = torch.device(requested)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    return device


def resolve_dtype(requested: str, device: torch.device) -> torch.dtype:
    if requested == "auto":
        return torch.float32 if device.type == "cpu" else torch.float16
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[requested]


def load_labeled_split(
    dataset_id: str, dataset_revision: str, split: str, *, include_masked: bool = False,
    input_dir: Path | None = None, language: str = "Python",
) -> pd.DataFrame:
    if input_dir is None:
        dataset = load_dataset(
            dataset_id, language, split=split, revision=dataset_revision
        )
        frame = dataset.to_pandas()
    else:
        path = Path(input_dir) / f"{split}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing split snapshot: {path}")
        frame = pd.read_parquet(path)
        if "language" in frame:
            snapshot_languages = set(frame["language"].dropna().astype(str))
            if snapshot_languages != {language}:
                raise ValueError(
                    f"{split} snapshot language mismatch: expected {language}, "
                    f"found {sorted(snapshot_languages)}"
                )
    frame["label"] = frame["membership"].map(LABELS)
    if include_masked:
        frame["label"] = frame["label"].astype("Int64")
    else:
        frame = frame[frame["label"].notna()].copy()
        frame["label"] = frame["label"].astype(int)
    if "sample_id" not in frame:
        frame["sample_id"] = frame.index.astype(str)
    conflicts = frame.groupby("content")["label"].nunique()
    if (conflicts > 1).any():
        raise ValueError(f"{split} contains exact content with conflicting labels")
    return frame.drop_duplicates("content", keep="first").reset_index(drop=True)


def balanced_sample(frame: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    if per_class < 2:
        raise ValueError("per-class sample size must be at least two")
    available = frame.groupby("label").size().to_dict()
    if set(available) != {0, 1}:
        raise ValueError("both membership classes are required")
    count = min(per_class, available[0], available[1])
    parts = [
        frame[frame["label"] == label].sample(n=count, random_state=seed + label)
        for label in (0, 1)
    ]
    return (
        pd.concat(parts)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )


def select_evaluation_rows(
    frame: pd.DataFrame, per_class: int, seed: int, all_visible: bool = False,
    all_rows: bool = False,
) -> pd.DataFrame:
    """Choose the final evaluation rows without ever exposing them to training."""
    if all_rows:
        return frame.copy().reset_index(drop=True)
    visible = frame[frame["label"].notna()].copy()
    if all_visible:
        return visible.reset_index(drop=True)
    return balanced_sample(visible, per_class, seed)


def build_token_weighter(
    texts,
    labels,
    *,
    fit_indices,
    tokenizer,
    weighting_mode: str,
    max_length: int,
    min_n: int = 1,
    max_n: int = 10,
    min_documents: int = 8,
    min_documents_per_class: int = 2,
    max_features_per_class: int = 5_000,
):
    """Fit token weights without inspecting validation or selection rows."""
    if weighting_mode == "syntax":
        return PythonSyntaxWeighter()
    if weighting_mode not in {"code-ngrams", "unrestricted-ngrams"}:
        raise ValueError(f"unknown weighting mode: {weighting_mode}")
    fit_indices = tuple(int(index) for index in fit_indices)
    return fit_ngram_weighter(
        [texts[index] for index in fit_indices],
        [int(labels[index]) for index in fit_indices],
        tokenizer,
        config=NgramWeightConfig(
            min_n=min_n,
            max_n=max_n,
            min_documents=min_documents,
            min_documents_per_class=min_documents_per_class,
            max_features_per_class=max_features_per_class,
            exclude_provenance=weighting_mode == "code-ngrams",
        ),
        max_length=max_length,
    )


def load_model(
    model_id: str, model_revision: str, device: torch.device, dtype: torch.dtype
):
    revision = None if Path(model_id).is_dir() else model_revision
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, revision=revision, use_fast=True
    )
    if not tokenizer.is_fast:
        raise ValueError("activation weighting requires a fast tokenizer with offsets")
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=dtype
    )
    model.to(device).eval()
    return model, tokenizer


def parse_candidate_layers(value: str | None, model, count: int) -> tuple[int, ...]:
    total = len(transformer_layers(model))
    if value:
        layers = tuple(dict.fromkeys(int(item.strip()) for item in value.split(",")))
        invalid = [layer for layer in layers if layer < 0 or layer >= total]
        if invalid:
            raise ValueError(f"candidate layers out of range for {total} layers: {invalid}")
        return layers
    return choose_candidate_layers(total, count)


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.weighting_mode == "syntax" and args.language != "Python":
        raise ValueError("syntax weighting is only implemented for Python")
    print(f"Loading {args.language} train and final-evaluation splits...")
    train_frame = load_labeled_split(
        args.dataset_id, args.dataset_revision, args.train_split,
        input_dir=args.input_dir, language=args.language,
    )
    final_evaluation_frame = load_labeled_split(
        args.dataset_id, args.dataset_revision, args.final_evaluation_split,
        include_masked=True, input_dir=args.input_dir, language=args.language,
    )
    final_evaluation_contents = set(final_evaluation_frame["content"])
    overlap_count = int(train_frame["content"].isin(final_evaluation_contents).sum())
    train_frame = train_frame[
        ~train_frame["content"].isin(final_evaluation_contents)
    ].copy()
    train_frame = balanced_sample(train_frame, args.train_per_class, args.seed)
    final_evaluation_frame = select_evaluation_rows(
        final_evaluation_frame, args.eval_per_class, args.seed + 10_000,
        args.eval_all_visible, args.eval_all_rows,
    )
    if args.include_a_score:
        for split_name, frame in (
            ("train", train_frame), ("final evaluation", final_evaluation_frame)
        ):
            if "a_score" not in frame or not np.isfinite(
                pd.to_numeric(frame["a_score"], errors="coerce").to_numpy(dtype=float)
            ).all():
                raise ValueError(f"{split_name} requires a finite a_score column")
    print(
        f"Using {len(train_frame)} training and "
        f"{len(final_evaluation_frame)} final-evaluation files; "
        f"removed {overlap_count} train/evaluation content overlaps."
    )

    print(f"Loading {args.model_id} on {device} with {dtype}...")
    model, tokenizer = load_model(
        args.model_id, args.model_revision, device, dtype
    )
    candidates = parse_candidate_layers(
        args.candidate_layers, model, args.candidate_layer_count
    )
    print(f"Candidate layers: {candidates}")

    split = make_content_disjoint_split(
        train_frame["content"].tolist(),
        train_frame["label"].tolist(),
        validation_fraction=args.probe_validation_fraction,
        selection_fraction=args.selection_fraction,
        seed=args.seed,
    )
    token_weighter = build_token_weighter(
        train_frame["content"].tolist(),
        train_frame["label"].tolist(),
        fit_indices=split.fit_indices,
        tokenizer=tokenizer,
        weighting_mode=args.weighting_mode,
        max_length=args.max_length,
        min_n=args.ngram_min_n,
        max_n=args.ngram_max_n,
        min_documents=args.ngram_min_documents,
        min_documents_per_class=args.ngram_min_documents_per_class,
        max_features_per_class=args.ngram_max_features_per_class,
    )
    if args.weighting_mode == "syntax":
        print("Weighting mode: legacy fixed syntax regions")
    else:
        print(
            f"Weighting mode: {args.weighting_mode}; learned "
            f"{len(token_weighter.member_weights)} member and "
            f"{len(token_weighter.non_member_weights)} non-member n-grams "
            "from probe-fit rows only."
        )
    extractor = ActivationFeatureExtractor(
        model,
        tokenizer,
        candidates,
        max_length=args.max_length,
        weighter=token_weighter,
    )
    train_features = extractor.extract(
        tqdm(train_frame["content"].tolist(), desc="Training activations")
    )
    if args.include_a_score:
        train_features = augment_m1_features(train_features, train_frame["a_score"])
    artifact = fit_weighted_probes(
        train_features,
        train_frame["label"].to_numpy(),
        split,
        model_id=args.model_id,
        model_revision=args.model_revision,
        dataset_id=args.dataset_id,
        dataset_revision=args.dataset_revision,
        max_length=args.max_length,
        top_k=args.top_k,
        seed=args.seed,
        token_weighter=(
            token_weighter if args.weighting_mode != "syntax" else None
        ),
    )
    artifact_path = args.output_dir / "python_weighted_probe.joblib"
    artifact.save(artifact_path)
    print(f"Selected layers: {artifact.selected_layers}")

    final_evaluation_extractor = ActivationFeatureExtractor(
        model,
        tokenizer,
        artifact.selected_layers,
        max_length=args.max_length,
        weighter=token_weighter,
    )
    final_evaluation_features = final_evaluation_extractor.extract(
        tqdm(
            final_evaluation_frame["content"].tolist(),
            desc="Final evaluation activations",
        )
    )
    if args.include_a_score:
        final_evaluation_features = augment_m1_features(
            final_evaluation_features, final_evaluation_frame["a_score"]
        )
    final_evaluation_frame["score"] = artifact.predict_scores(
        final_evaluation_features
    )
    final_evaluation_frame["score_equal_mean"] = final_evaluation_frame["score"]
    visible_evaluation = final_evaluation_frame["label"].notna()
    if visible_evaluation.sum() < 2:
        raise ValueError("Final-evaluation metrics require visible labels")
    final_evaluation_auc = float(
        roc_auc_score(
            final_evaluation_frame.loc[visible_evaluation, "label"].astype(int),
            final_evaluation_frame.loc[visible_evaluation, "score"],
        )
    )
    predictions_path = args.output_dir / "final_evaluation_predictions.csv"
    prediction_columns = ["sample_id", "membership", "score", "score_equal_mean"]
    if args.include_a_score:
        prediction_columns.append("a_score")
    final_evaluation_frame[prediction_columns].to_csv(
        predictions_path, index=False
    )

    metrics = {
        "dataset_id": args.dataset_id,
        "dataset_revision": args.dataset_revision,
        "input_dir": str(args.input_dir.resolve()) if args.input_dir else None,
        "language": args.language,
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "max_length": args.max_length,
        "dtype": str(dtype),
        "seed": args.seed,
        "weighting_mode": args.weighting_mode,
        "include_a_score": args.include_a_score,
        "ngram_config": (
            asdict(token_weighter.config)
            if args.weighting_mode != "syntax"
            else None
        ),
        "train_rows": len(train_frame),
        "probe_fit_rows": len(split.fit_indices),
        "probe_validation_rows": len(split.validation_indices),
        "layer_selection_rows": len(split.selection_indices),
        "final_evaluation_rows": len(final_evaluation_frame),
        "final_evaluation_visible_rows": int(visible_evaluation.sum()),
        "final_evaluation_masked_rows": int((~visible_evaluation).sum()),
        "final_evaluation_policy": (
            "all_rows" if args.eval_all_rows else
            "all_visible" if args.eval_all_visible else "balanced_per_class"
        ),
        "removed_cross_split_content_overlaps": overlap_count,
        "candidate_layers": list(candidates),
        "selected_layers": list(artifact.selected_layers),
        "ngram_member_features": (
            len(token_weighter.member_weights)
            if args.weighting_mode != "syntax"
            else 0
        ),
        "ngram_non_member_features": (
            len(token_weighter.non_member_weights)
            if args.weighting_mode != "syntax"
            else 0
        ),
        "layer_selection_auc": {
            str(layer): auc for layer, auc in artifact.layer_selection_auc.items()
        },
        "layer_validation_auc": {
            str(layer): auc for layer, auc in artifact.layer_validation_auc.items()
        },
        "layer_regularization": {
            str(layer): value
            for layer, value in artifact.layer_regularization.items()
        },
        "final_evaluation_roc_auc": final_evaluation_auc,
    }
    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Final evaluation ROC-AUC: {final_evaluation_auc:.6f}")
    print(f"Saved artifact to {artifact_path}")
    print(f"Saved predictions to {predictions_path}")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
