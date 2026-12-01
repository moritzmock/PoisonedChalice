"""Run classifier-head ablations on one shared weighted-activation extraction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

from train_weighted_activation_probe import (
    DEFAULT_DATASET_REVISION,
    DEFAULT_MODEL_REVISION,
    balanced_sample,
    build_token_weighter,
    load_labeled_split,
    load_model,
    parse_candidate_layers,
    resolve_device,
    resolve_dtype,
    select_evaluation_rows,
)
from weighted_activation_probe import (
    ActivationFeatureExtractor,
    fit_weighted_probes,
    make_content_disjoint_split,
)
from weighted_activation_probe.ablation import (
    cross_fitted_linear_layer_scores,
    fit_dynamic_gate,
    fit_neural_probe_ensemble,
    fit_static_stacker,
    ngram_metadata_features,
)


APPROACHES = (
    "equal_mean",
    "static_stacker",
    "metadata_stacker",
    "dynamic_gate",
    "low_rank_residual",
    "direct_mlp",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-id", default="Poisoned-Chalice/ICSE-2027-public")
    parser.add_argument("--dataset-revision", default=DEFAULT_DATASET_REVISION)
    parser.add_argument("--model-id", default="bigcode/starcoder2-3b")
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--train-per-class", type=int, default=500)
    parser.add_argument("--eval-per-class", type=int, default=250)
    parser.add_argument(
        "--eval-all-visible",
        action="store_true",
        help="Evaluate every validation row whose membership label is visible.",
    )
    parser.add_argument(
        "--eval-all-rows",
        action="store_true",
        help=(
            "Score every validation row, including masked labels; metrics use "
            "visible labels only."
        ),
    )
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--candidate-layer-count", type=int, default=8)
    parser.add_argument("--candidate-layers")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument(
        "--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto"
    )
    parser.add_argument("--neural-epochs", type=int, default=100)
    parser.add_argument("--gate-epochs", type=int, default=500)
    parser.add_argument("--bootstrap-repetitions", type=int, default=10_000)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/weighted_probe_ablation")
    )
    return parser.parse_args()


def paired_bootstrap(
    labels: np.ndarray,
    baseline: np.ndarray,
    candidate: np.ndarray,
    *,
    repetitions: int,
    seed: int,
) -> dict[str, float | list[float]]:
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    rng = np.random.default_rng(seed)
    baseline_samples = np.empty(repetitions)
    candidate_samples = np.empty(repetitions)
    for index in range(repetitions):
        sampled = np.r_[
            rng.choice(positive, len(positive), replace=True),
            rng.choice(negative, len(negative), replace=True),
        ]
        sampled_labels = labels[sampled]
        baseline_samples[index] = roc_auc_score(sampled_labels, baseline[sampled])
        candidate_samples[index] = roc_auc_score(sampled_labels, candidate[sampled])
    differences = candidate_samples - baseline_samples
    return {
        "auc_ci": np.quantile(candidate_samples, [0.025, 0.975]).tolist(),
        "delta_ci": np.quantile(differences, [0.025, 0.975]).tolist(),
        "p_delta_le_zero": float(
            (np.count_nonzero(differences <= 0) + 1) / (repetitions + 1)
        ),
    }


def main() -> None:
    args = parse_args()
    if args.eval_all_visible and args.eval_all_rows:
        raise ValueError("choose at most one full-evaluation mode")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_frame = load_labeled_split(
        args.dataset_id, args.dataset_revision, "train"
    )
    evaluation_frame = load_labeled_split(
        args.dataset_id,
        args.dataset_revision,
        "validation",
        include_masked=args.eval_all_rows,
    )
    evaluation_contents = set(evaluation_frame["content"])
    train_frame = train_frame[
        ~train_frame["content"].isin(evaluation_contents)
    ].copy()
    train_frame = balanced_sample(train_frame, args.train_per_class, args.seed)
    evaluation_frame = select_evaluation_rows(
        evaluation_frame,
        args.eval_per_class,
        args.seed + 10_000,
        all_visible=args.eval_all_visible,
        all_rows=args.eval_all_rows,
    )
    labels = train_frame["label"].to_numpy()
    texts = train_frame["content"].tolist()
    evaluation_texts = evaluation_frame["content"].tolist()

    print(f"Loading {args.model_id} on {device} with {dtype}...")
    model, tokenizer = load_model(
        args.model_id, args.model_revision, device, dtype
    )
    candidates = parse_candidate_layers(
        args.candidate_layers, model, args.candidate_layer_count
    )
    split = make_content_disjoint_split(texts, labels, seed=args.seed)
    weighter = build_token_weighter(
        texts,
        labels,
        fit_indices=split.fit_indices,
        tokenizer=tokenizer,
        weighting_mode="code-ngrams",
        max_length=args.max_length,
    )
    print(
        f"Learned {len(weighter.member_weights)} member and "
        f"{len(weighter.non_member_weights)} non-member n-grams."
    )

    extractor = ActivationFeatureExtractor(
        model, tokenizer, candidates, max_length=args.max_length, weighter=weighter
    )
    train_features = extractor.extract(tqdm(texts, desc="Training activations"))
    evaluation_features = extractor.extract(
        tqdm(evaluation_texts, desc="Evaluation activations")
    )
    baseline_artifact = fit_weighted_probes(
        train_features,
        labels,
        split,
        model_id=args.model_id,
        model_revision=args.model_revision,
        dataset_id=args.dataset_id,
        dataset_revision=args.dataset_revision,
        max_length=args.max_length,
        top_k=args.top_k,
        seed=args.seed,
        token_weighter=weighter,
    )
    selected_layers = baseline_artifact.selected_layers
    predictions: dict[str, np.ndarray] = {
        "equal_mean": baseline_artifact.predict_scores(evaluation_features)
    }

    meta_train_indices = np.asarray(
        split.fit_indices + split.validation_indices, dtype=np.int64
    )
    oof_layer_scores, evaluation_layer_scores = cross_fitted_linear_layer_scores(
        train_features,
        labels,
        train_indices=meta_train_indices,
        evaluation_features_by_layer=evaluation_features,
        layers=selected_layers,
        regularization=baseline_artifact.layer_regularization,
        folds=5,
        seed=args.seed,
    )
    metadata = ngram_metadata_features(
        texts, tokenizer, weighter, max_length=args.max_length
    )
    evaluation_metadata = ngram_metadata_features(
        evaluation_texts, tokenizer, weighter, max_length=args.max_length
    )
    meta_labels = labels[meta_train_indices]
    meta_features = metadata[meta_train_indices]
    predictions["static_stacker"] = fit_static_stacker(
        oof_layer_scores, meta_labels, evaluation_layer_scores, seed=args.seed
    )
    predictions["metadata_stacker"] = fit_static_stacker(
        oof_layer_scores,
        meta_labels,
        evaluation_layer_scores,
        seed=args.seed,
        training_metadata=meta_features,
        evaluation_metadata=evaluation_metadata,
    )
    predictions["dynamic_gate"], gate_weights = fit_dynamic_gate(
        oof_layer_scores,
        meta_labels,
        evaluation_layer_scores,
        training_metadata=meta_features,
        evaluation_metadata=evaluation_metadata,
        seed=args.seed,
        epochs=args.gate_epochs,
        device=device,
    )
    predictions["low_rank_residual"], residual_layers, residual_selection = (
        fit_neural_probe_ensemble(
            train_features,
            labels,
            split,
            evaluation_features,
            kind="low-rank-residual",
            top_k=args.top_k,
            seed=args.seed,
            epochs=args.neural_epochs,
            device=device,
        )
    )
    predictions["direct_mlp"], direct_layers, direct_selection = (
        fit_neural_probe_ensemble(
            train_features,
            labels,
            split,
            evaluation_features,
            kind="direct-mlp",
            top_k=args.top_k,
            seed=args.seed,
            epochs=args.neural_epochs,
            device=device,
        )
    )

    baseline_scores = predictions["equal_mean"]
    visible_evaluation = evaluation_frame["label"].notna().to_numpy()
    if visible_evaluation.sum() < 2:
        raise ValueError("evaluation metrics require visible member labels")
    evaluation_labels = (
        evaluation_frame.loc[visible_evaluation, "label"].astype(int).to_numpy()
    )
    visible_baseline_scores = baseline_scores[visible_evaluation]
    baseline_auc = float(
        roc_auc_score(evaluation_labels, visible_baseline_scores)
    )
    rows = []
    details = {
        "selected_layers": list(selected_layers),
        "residual_selected_layers": list(residual_layers),
        "direct_mlp_selected_layers": list(direct_layers),
        "residual_layer_selection_auc": residual_selection,
        "direct_mlp_layer_selection_auc": direct_selection,
        "mean_dynamic_gate_weights": gate_weights.mean(axis=0).tolist(),
        "meta_train_rows": len(meta_train_indices),
        "final_evaluation_rows": len(evaluation_frame),
        "final_evaluation_visible_rows": int(visible_evaluation.sum()),
        "final_evaluation_masked_rows": int((~visible_evaluation).sum()),
        "train_rows": len(train_frame),
    }
    for approach in APPROACHES:
        scores = predictions[approach]
        visible_scores = scores[visible_evaluation]
        auc = float(roc_auc_score(evaluation_labels, visible_scores))
        uncertainty = paired_bootstrap(
            evaluation_labels,
            visible_baseline_scores,
            visible_scores,
            repetitions=args.bootstrap_repetitions,
            seed=args.seed,
        )
        rows.append(
            {
                "approach": approach,
                "roc_auc": auc,
                "delta_vs_equal_mean": auc - baseline_auc,
                "auc_ci_low": uncertainty["auc_ci"][0],
                "auc_ci_high": uncertainty["auc_ci"][1],
                "delta_ci_low": uncertainty["delta_ci"][0],
                "delta_ci_high": uncertainty["delta_ci"][1],
                "p_delta_le_zero": uncertainty["p_delta_le_zero"],
            }
        )
        evaluation_frame[f"score_{approach}"] = scores
        print(f"{approach}: AUC={auc:.6f}, delta={auc - baseline_auc:+.6f}")

    pd.DataFrame(rows).to_csv(args.output_dir / "ablation_metrics.csv", index=False)
    evaluation_frame[
        ["sample_id", "membership"]
        + [f"score_{approach}" for approach in APPROACHES]
    ].to_csv(args.output_dir / "ablation_predictions.csv", index=False)
    (args.output_dir / "ablation_details.json").write_text(
        json.dumps(details, indent=2) + "\n"
    )
    print(f"Saved ablation results to {args.output_dir}")


if __name__ == "__main__":
    main()
