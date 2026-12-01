"""Leakage-aware classifier-head ablations for weighted activation probes."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .ngrams import NgramTokenWeighter
from .probes import ContentSplit


class _DirectMLP(torch.nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.network = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 128),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.5),
            torch.nn.Linear(128, 1),
        )

    def forward(self, values):
        return self.network(values).squeeze(-1)


class _LowRankResidualMLP(torch.nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        bottleneck = min(32, input_dim)
        self.linear = torch.nn.Linear(input_dim, 1)
        self.residual = torch.nn.Sequential(
            torch.nn.Linear(input_dim, bottleneck, bias=False),
            torch.nn.GELU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(bottleneck, 1),
        )

    def forward(self, values):
        return (self.linear(values) + self.residual(values)).squeeze(-1)


def _train_torch_classifier(
    model,
    fit_features,
    fit_labels,
    validation_features,
    validation_labels,
    *,
    device,
    seed,
    epochs,
):
    torch.manual_seed(seed)
    target_device = torch.device(device)
    model = model.to(target_device)
    x_fit = torch.as_tensor(fit_features, dtype=torch.float32, device=target_device)
    y_fit = torch.as_tensor(fit_labels, dtype=torch.float32, device=target_device)
    x_validation = torch.as_tensor(
        validation_features, dtype=torch.float32, device=target_device
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=1e-3, weight_decay=1e-4
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best_auc = float("-inf")
    best_validation_loss = float("inf")
    best_state = None
    stale_checks = 0
    for epoch in range(epochs):
        model.train()
        permutation = torch.randperm(len(x_fit), generator=generator).to(target_device)
        for start in range(0, len(x_fit), 32):
            batch = permutation[start : start + 32]
            optimizer.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(x_fit[batch]), y_fit[batch]
            )
            loss.backward()
            optimizer.step()
        if epoch % 5 == 0:
            model.eval()
            with torch.inference_mode():
                validation_logits = model(x_validation)
                predictions = torch.sigmoid(validation_logits).cpu().numpy()
                validation_loss = float(
                    torch.nn.functional.binary_cross_entropy_with_logits(
                        validation_logits,
                        torch.as_tensor(
                            validation_labels,
                            dtype=torch.float32,
                            device=target_device,
                        ),
                    ).item()
                )
            auc = float(roc_auc_score(validation_labels, predictions))
            if auc > best_auc or (
                auc == best_auc and validation_loss < best_validation_loss
            ):
                best_auc = auc
                best_validation_loss = validation_loss
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                stale_checks = 0
            else:
                stale_checks += 1
                if stale_checks >= 5:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def fit_neural_probe_ensemble(
    features_by_layer: dict[int, np.ndarray],
    labels: np.ndarray,
    split: ContentSplit,
    evaluation_features_by_layer: dict[int, np.ndarray],
    *,
    kind: str,
    top_k: int = 5,
    seed: int = 42,
    epochs: int = 100,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, tuple[int, ...], dict[int, float]]:
    """Train nonlinear probes and select layers without evaluation labels."""
    if kind not in {"direct-mlp", "low-rank-residual"}:
        raise ValueError(f"unknown neural probe kind: {kind}")
    labels = np.asarray(labels, dtype=np.int64)
    fit_indices = np.asarray(split.fit_indices, dtype=np.int64)
    validation_indices = np.asarray(split.validation_indices, dtype=np.int64)
    selection_indices = np.asarray(split.selection_indices, dtype=np.int64)
    models = {}
    evaluation_matrices = {}
    selection_auc = {}
    for layer, raw_features in sorted(features_by_layer.items()):
        torch.manual_seed(seed + layer)
        features = np.asarray(raw_features, dtype=np.float32)
        evaluation_features = np.asarray(
            evaluation_features_by_layer[layer], dtype=np.float32
        )
        if kind == "low-rank-residual":
            scaler = StandardScaler().fit(features[fit_indices])
            features = scaler.transform(features).astype(np.float32)
            evaluation_features = scaler.transform(evaluation_features).astype(
                np.float32
            )
            model = _LowRankResidualMLP(features.shape[1])
        else:
            model = _DirectMLP(features.shape[1])
        model = _train_torch_classifier(
            model,
            features[fit_indices],
            labels[fit_indices],
            features[validation_indices],
            labels[validation_indices],
            device=device,
            seed=seed + layer,
            epochs=epochs,
        )
        model.eval()
        with torch.inference_mode():
            selection_scores = torch.sigmoid(
                model(
                    torch.as_tensor(
                        features[selection_indices],
                        dtype=torch.float32,
                        device=torch.device(device),
                    )
                )
            ).cpu().numpy()
        models[layer] = model
        evaluation_matrices[layer] = evaluation_features
        selection_auc[layer] = float(
            roc_auc_score(labels[selection_indices], selection_scores)
        )
    selected = tuple(
        sorted(selection_auc, key=lambda layer: (-selection_auc[layer], layer))[:top_k]
    )
    layer_scores = []
    with torch.inference_mode():
        for layer in selected:
            layer_scores.append(
                torch.sigmoid(
                    models[layer](
                        torch.as_tensor(
                            evaluation_matrices[layer],
                            dtype=torch.float32,
                            device=torch.device(device),
                        )
                    )
                ).cpu().numpy()
            )
    return np.mean(layer_scores, axis=0), selected, selection_auc


def _linear_estimator(regularization: float, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "probe",
                LogisticRegression(
                    C=regularization,
                    class_weight="balanced",
                    max_iter=2_000,
                    random_state=seed,
                ),
            ),
        ]
    )


def cross_fitted_linear_layer_scores(
    features_by_layer: dict[int, np.ndarray],
    labels: np.ndarray,
    *,
    train_indices,
    evaluation_features_by_layer: dict[int, np.ndarray],
    layers,
    regularization: dict[int, float],
    folds: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate out-of-fold train scores and full-fit evaluation scores."""
    indices = np.asarray(train_indices, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    train_labels = labels[indices]
    layers = tuple(layers)
    oof = np.empty((len(indices), len(layers)), dtype=np.float64)
    evaluation = np.empty(
        (len(next(iter(evaluation_features_by_layer.values()))), len(layers)),
        dtype=np.float64,
    )
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for column, layer in enumerate(layers):
        matrix = np.asarray(features_by_layer[layer])[indices]
        for fold_train, fold_test in splitter.split(matrix, train_labels):
            estimator = _linear_estimator(regularization[layer], seed)
            estimator.fit(matrix[fold_train], train_labels[fold_train])
            oof[fold_test, column] = estimator.predict_proba(matrix[fold_test])[:, 1]
        estimator = _linear_estimator(regularization[layer], seed)
        estimator.fit(matrix, train_labels)
        evaluation[:, column] = estimator.predict_proba(
            evaluation_features_by_layer[layer]
        )[:, 1]
    return oof, evaluation


class _DynamicLayerGate(torch.nn.Module):
    def __init__(self, input_dim: int, layer_count: int) -> None:
        super().__init__()
        self.gate = torch.nn.Linear(input_dim, layer_count)

    def forward(self, gate_features, layer_logits):
        weights = torch.softmax(self.gate(gate_features), dim=1)
        return (weights * layer_logits).sum(dim=1), weights


def fit_dynamic_gate(
    training_layer_scores: np.ndarray,
    training_labels: np.ndarray,
    evaluation_layer_scores: np.ndarray,
    *,
    training_metadata: np.ndarray,
    evaluation_metadata: np.ndarray,
    seed: int = 42,
    epochs: int = 500,
    learning_rate: float = 0.03,
    weight_decay: float = 0.01,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a sample-dependent softmax gate over fixed layer probabilities."""
    torch.manual_seed(seed)
    train_scores = np.asarray(training_layer_scores, dtype=np.float32)
    eval_scores = np.asarray(evaluation_layer_scores, dtype=np.float32)
    train_gate = np.column_stack((train_scores, training_metadata)).astype(np.float32)
    eval_gate = np.column_stack((eval_scores, evaluation_metadata)).astype(np.float32)
    mean = train_gate.mean(axis=0, keepdims=True)
    scale = train_gate.std(axis=0, keepdims=True)
    scale[scale < 1e-6] = 1.0
    train_gate = (train_gate - mean) / scale
    eval_gate = (eval_gate - mean) / scale

    def logits(values):
        values = np.clip(values, 1e-5, 1 - 1e-5)
        return np.log(values / (1 - values)).astype(np.float32)

    target_device = torch.device(device)
    model = _DynamicLayerGate(train_gate.shape[1], train_scores.shape[1]).to(
        target_device
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    gate_tensor = torch.as_tensor(train_gate, device=target_device)
    score_tensor = torch.as_tensor(logits(train_scores), device=target_device)
    labels_tensor = torch.as_tensor(
        np.asarray(training_labels, dtype=np.float32), device=target_device
    )
    for _ in range(epochs):
        optimizer.zero_grad()
        combined, _weights = model(gate_tensor, score_tensor)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            combined, labels_tensor
        )
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.inference_mode():
        combined, weights = model(
            torch.as_tensor(eval_gate, device=target_device),
            torch.as_tensor(logits(eval_scores), device=target_device),
        )
    return (
        torch.sigmoid(combined).cpu().numpy(),
        weights.cpu().numpy(),
    )


def ngram_metadata_features(
    texts,
    tokenizer,
    weighter: NgramTokenWeighter,
    *,
    max_length: int,
) -> np.ndarray:
    """Summarize n-gram coverage without exposing labels to the classifier."""
    rows = []
    baseline = weighter.config.baseline_weight
    for text in texts:
        encoded = tokenizer(text, add_special_tokens=False)
        token_ids = encoded["input_ids"]
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        if token_ids and isinstance(token_ids[0], list):
            token_ids = token_ids[0]
        original_length = len(token_ids)
        token_ids = token_ids[:max_length]
        weights = weighter.weights_for_token_ids(token_ids)
        member_mask = weights[:, 0] > baseline
        non_member_mask = weights[:, 1] > baseline
        denominator = max(1, len(token_ids))
        rows.append(
            [
                len(token_ids) / max_length,
                member_mask.sum() / denominator,
                non_member_mask.sum() / denominator,
                np.logical_or(member_mask, non_member_mask).sum() / denominator,
                float(weights[:, 0].mean()) if len(weights) else baseline,
                float(weights[:, 1].mean()) if len(weights) else baseline,
                float(original_length > max_length),
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def fit_static_stacker(
    training_layer_scores: np.ndarray,
    training_labels: np.ndarray,
    evaluation_layer_scores: np.ndarray,
    *,
    seed: int = 42,
    training_metadata: np.ndarray | None = None,
    evaluation_metadata: np.ndarray | None = None,
) -> np.ndarray:
    """Fit a regularized low-dimensional stacker and return member scores."""
    train = np.asarray(training_layer_scores, dtype=np.float64)
    evaluation = np.asarray(evaluation_layer_scores, dtype=np.float64)
    labels = np.asarray(training_labels, dtype=np.int64)
    if training_metadata is not None:
        train = np.column_stack((train, np.asarray(training_metadata)))
        evaluation = np.column_stack((evaluation, np.asarray(evaluation_metadata)))
    estimator = _linear_estimator(1.0, seed)
    estimator.fit(train, labels)
    return estimator.predict_proba(evaluation)[:, 1]
