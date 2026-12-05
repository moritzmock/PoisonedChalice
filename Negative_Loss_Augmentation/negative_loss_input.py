"""Shared, explicit StarCoder2 negative-loss input for M1, M2, and M3."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd


A_SCORE_COLUMN = "a_score"
DEFAULT_LOSS_COLUMN = "loss"


def add_a_score(
    frame: pd.DataFrame, *, loss_column: str = DEFAULT_LOSS_COLUMN
) -> pd.DataFrame:
    """Return a copy with ``a_score = -StarCoder2 loss``.

    By default the loss covers the full source when it fits, or all tokens
    available under the configured model/context limit. The raw loss is
    retained so the sign convention remains inspectable.
    """
    if loss_column not in frame.columns:
        raise ValueError(f"Missing StarCoder loss column: {loss_column}")
    loss = pd.to_numeric(frame[loss_column], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(loss).all():
        raise ValueError(f"StarCoder loss column must contain only finite values: {loss_column}")
    output = frame.copy()
    output[A_SCORE_COLUMN] = -loss
    return output


def align_a_scores(
    rows: pd.DataFrame,
    losses: pd.DataFrame,
    *,
    key_column: str = "sample_key",
    loss_column: str = DEFAULT_LOSS_COLUMN,
) -> pd.DataFrame:
    """Attach A scores by stable sample key while preserving row order."""
    if key_column not in rows or key_column not in losses:
        raise ValueError(f"Both inputs must contain {key_column}")
    if rows[key_column].duplicated().any() or losses[key_column].duplicated().any():
        raise ValueError(f"Duplicate {key_column} values prevent score alignment")
    scored = add_a_score(losses[[key_column, loss_column]], loss_column=loss_column)
    output = rows.merge(
        scored[[key_column, A_SCORE_COLUMN]], on=key_column, how="left", validate="one_to_one",
        sort=False,
    )
    if output[A_SCORE_COLUMN].isna().any():
        missing = int(output[A_SCORE_COLUMN].isna().sum())
        raise ValueError(f"A scores miss {missing} input rows")
    return output


def augment_m1_features(
    features_by_layer: Mapping[int, np.ndarray], a_scores: Sequence[float]
) -> dict[int, np.ndarray]:
    """Append A's score to every M1 per-layer activation feature matrix."""
    scores = np.asarray(a_scores, dtype=np.float32)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("A scores must be a finite one-dimensional vector")
    output = {}
    for layer, matrix in features_by_layer.items():
        values = np.asarray(matrix)
        if values.ndim != 2 or len(values) != len(scores):
            raise ValueError(f"M1 layer {layer} does not align with A scores")
        dtype = np.result_type(values.dtype, np.float32)
        output[layer] = np.column_stack((values, scores)).astype(dtype, copy=False)
    if not output:
        raise ValueError("M1 features must contain at least one layer")
    return output


def m2_feature_columns(existing: Sequence[str]) -> tuple[str, ...]:
    """Extend M2's explicit predictor contract with the named A score."""
    columns = tuple(existing)
    if A_SCORE_COLUMN in columns:
        raise ValueError(f"M2 predictors already contain {A_SCORE_COLUMN}")
    return columns + (A_SCORE_COLUMN,)


def m3_input_prefix(a_score: float, *, language: str = "Python") -> str:
    """Build M3's detector prefix with A's score explicitly identified."""
    score = float(a_score)
    if not np.isfinite(score):
        raise ValueError("A score must be finite")
    return (
        f"Classify whether the following {language} source was a member of the target "
        "bigcode/starcoder2-3b training corpus. Class 0 is non-member and class "
        "1 is member.\n"
        f"A (bigcode/starcoder2-3b) negative-loss score: {score:.6f}\n\n"
        f"{language} source:\n"
    )
