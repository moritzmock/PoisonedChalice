"""Content-disjoint data splitting and linear membership probes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .syntax import WeightConfig
from .ngrams import NgramTokenWeighter


@dataclass(frozen=True)
class ContentSplit:
    fit_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    selection_indices: tuple[int, ...]
    dropped_indices: tuple[int, ...]


@dataclass
class WeightedProbeArtifact:
    """Portable standardized linear probes and their extraction metadata."""

    model_id: str
    model_revision: str
    dataset_id: str
    dataset_revision: str
    max_length: int
    selected_layers: tuple[int, ...]
    estimators: dict[int, Pipeline]
    layer_regularization: dict[int, float]
    layer_validation_auc: dict[int, float]
    layer_selection_auc: dict[int, float]
    weight_config: dict[str, float | int]
    weighting_mode: str = "syntax"
    token_weighter: NgramTokenWeighter | None = None

    def predict_scores(self, features_by_layer: dict[int, np.ndarray]) -> np.ndarray:
        layer_scores = []
        for layer in self.selected_layers:
            if layer not in features_by_layer:
                raise ValueError(f"features are missing selected layer {layer}")
            layer_scores.append(
                self.estimators[layer].predict_proba(features_by_layer[layer])[:, 1]
            )
        return np.mean(np.vstack(layer_scores), axis=0)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "WeightedProbeArtifact":
        artifact: Any = joblib.load(path)
        if not isinstance(artifact, cls):
            raise TypeError(f"{path} does not contain a WeightedProbeArtifact")
        if not hasattr(artifact, "weighting_mode"):
            artifact.weighting_mode = "syntax"
        if not hasattr(artifact, "token_weighter"):
            artifact.token_weighter = None
        return artifact


def make_content_disjoint_split(
    texts: Sequence[str],
    labels: Sequence[int],
    validation_fraction: float = 0.2,
    selection_fraction: float = 0.2,
    seed: int = 42,
) -> ContentSplit:
    """Deduplicate exact content and create a deterministic stratified split."""
    if len(texts) != len(labels):
        raise ValueError("texts and labels must have equal length")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    if not 0.0 < selection_fraction < 1.0:
        raise ValueError("selection_fraction must be between zero and one")
    if validation_fraction + selection_fraction >= 1.0:
        raise ValueError("validation and selection fractions must sum to less than one")
    if set(labels) - {0, 1}:
        raise ValueError("labels must contain only 0 and 1")

    representative: dict[str, int] = {}
    dropped: list[int] = []
    for index, (text, label) in enumerate(zip(texts, labels, strict=True)):
        if text in representative:
            existing = representative[text]
            if labels[existing] != label:
                raise ValueError("identical content has conflicting membership labels")
            dropped.append(index)
        else:
            representative[text] = index

    rng = np.random.default_rng(seed)
    fit: list[int] = []
    validation: list[int] = []
    selection: list[int] = []
    for label in (0, 1):
        indices = np.asarray(
            [index for index in representative.values() if labels[index] == label],
            dtype=np.int64,
        )
        if len(indices) < 3:
            raise ValueError("each class needs at least three distinct contents")
        rng.shuffle(indices)
        validation_count = max(1, int(round(len(indices) * validation_fraction)))
        selection_count = max(1, int(round(len(indices) * selection_fraction)))
        if validation_count + selection_count >= len(indices):
            raise ValueError("split fractions leave no probe-fitting rows")
        selection.extend(int(index) for index in indices[:selection_count])
        validation.extend(
            int(index)
            for index in indices[selection_count : selection_count + validation_count]
        )
        fit.extend(int(index) for index in indices[selection_count + validation_count :])

    rng.shuffle(fit)
    rng.shuffle(validation)
    rng.shuffle(selection)
    return ContentSplit(tuple(fit), tuple(validation), tuple(selection), tuple(dropped))


def fit_weighted_probes(
    features_by_layer: dict[int, np.ndarray],
    labels: Sequence[int],
    split: ContentSplit,
    *,
    model_id: str,
    model_revision: str,
    dataset_id: str,
    dataset_revision: str,
    max_length: int,
    top_k: int = 5,
    seed: int = 42,
    weight_config: WeightConfig | None = None,
    token_weighter: NgramTokenWeighter | None = None,
    regularization_values: Sequence[float] = (0.01, 0.1, 1.0, 10.0),
) -> WeightedProbeArtifact:
    """Tune probes on validation data, then select layers on a third subset."""
    if not features_by_layer:
        raise ValueError("features_by_layer cannot be empty")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    labels_array = np.asarray(labels, dtype=np.int64)
    fit_indices = np.asarray(split.fit_indices, dtype=np.int64)
    validation_indices = np.asarray(split.validation_indices, dtype=np.int64)
    selection_indices = np.asarray(split.selection_indices, dtype=np.int64)
    if len(np.unique(labels_array[fit_indices])) != 2:
        raise ValueError("probe fitting requires both membership classes")
    if len(np.unique(labels_array[validation_indices])) != 2:
        raise ValueError("probe validation requires both membership classes")
    if len(np.unique(labels_array[selection_indices])) != 2:
        raise ValueError("layer selection requires both membership classes")
    regularization_values = tuple(sorted(set(float(value) for value in regularization_values)))
    if not regularization_values or any(value <= 0 for value in regularization_values):
        raise ValueError("regularization values must be positive")

    estimators: dict[int, Pipeline] = {}
    regularization: dict[int, float] = {}
    validation_auc: dict[int, float] = {}
    selection_auc: dict[int, float] = {}
    for layer, features in sorted(features_by_layer.items()):
        matrix = np.asarray(features)
        if matrix.ndim != 2 or len(matrix) != len(labels_array):
            raise ValueError(
                f"layer {layer} features must have shape [len(labels), feature_dim]"
            )
        best_c = regularization_values[0]
        best_validation_auc = float("-inf")
        for candidate_c in regularization_values:
            candidate = _new_estimator(candidate_c, seed)
            candidate.fit(matrix[fit_indices], labels_array[fit_indices])
            candidate_predictions = candidate.predict_proba(matrix[validation_indices])[:, 1]
            candidate_auc = float(
                roc_auc_score(labels_array[validation_indices], candidate_predictions)
            )
            if candidate_auc > best_validation_auc:
                best_c = candidate_c
                best_validation_auc = candidate_auc

        estimator = _new_estimator(best_c, seed)
        refit_indices = np.concatenate((fit_indices, validation_indices))
        estimator.fit(matrix[refit_indices], labels_array[refit_indices])
        predictions = estimator.predict_proba(matrix[selection_indices])[:, 1]
        estimators[layer] = estimator
        regularization[layer] = best_c
        validation_auc[layer] = best_validation_auc
        selection_auc[layer] = float(
            roc_auc_score(labels_array[selection_indices], predictions)
        )

    ranked = sorted(selection_auc, key=lambda layer: (-selection_auc[layer], layer))
    selected_layers = tuple(ranked[: min(top_k, len(ranked))])
    return WeightedProbeArtifact(
        model_id=model_id,
        model_revision=model_revision,
        dataset_id=dataset_id,
        dataset_revision=dataset_revision,
        max_length=max_length,
        selected_layers=selected_layers,
        estimators={layer: estimators[layer] for layer in selected_layers},
        layer_regularization=regularization,
        layer_validation_auc=validation_auc,
        layer_selection_auc=selection_auc,
        weight_config=asdict(weight_config or WeightConfig()),
        weighting_mode=(
            "code-ngrams"
            if token_weighter is not None and token_weighter.config.exclude_provenance
            else "unrestricted-ngrams"
            if token_weighter is not None
            else "syntax"
        ),
        token_weighter=token_weighter,
    )


def _new_estimator(regularization: float, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "probe",
                LogisticRegression(
                    C=regularization,
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=seed,
                ),
            ),
        ]
    )
