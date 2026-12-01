"""Score calibration and predeclared tri-view comparisons."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve,
)


EXPERTS = ("m1", "m2", "m2_forward20", "m3")


class EmpiricalCDF:
    """Training-fitted percentile mapping that never inspects evaluation labels."""

    def __init__(self):
        self.reference = None

    def fit(self, values):
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 1 or not len(array) or not np.isfinite(array).all():
            raise ValueError("ECDF fitting requires a non-empty finite vector")
        self.reference = np.sort(array)
        return self

    def transform(self, values):
        if self.reference is None:
            raise ValueError("ECDF must be fitted before transform")
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 1 or not np.isfinite(array).all():
            raise ValueError("ECDF transform requires a finite vector")
        lower = np.searchsorted(self.reference, array, side="left")
        upper = np.searchsorted(self.reference, array, side="right")
        return ((lower + upper) / 2 + 0.5) / (len(self.reference) + 1)

    def state(self):
        if self.reference is None:
            raise ValueError("Cannot serialize an unfitted ECDF")
        return {"sorted_reference": self.reference.tolist(), "rows": len(self.reference)}


def _batch_percentiles(values):
    series = pd.Series(np.asarray(values, dtype=np.float64))
    if not np.isfinite(series).all():
        raise ValueError("Batch-rank calibration requires finite scores")
    return ((series.rank(method="average") - 0.5) / len(series)).to_numpy()


def build_comparisons(frame, *, calibration, calibrators=None):
    """Return calibrated experts and all point-9 pairwise/triple comparisons."""
    required = {"sample_key", "label", *EXPERTS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing comparison columns: {sorted(missing)}")
    if frame.sample_key.duplicated().any():
        raise ValueError("sample_key must be unique")
    if set(frame.label.dropna().astype(int)) - {0, 1}:
        raise ValueError("Visible labels must be binary")
    result = frame[["sample_key", "label"]].copy()
    for expert in EXPERTS:
        values = frame[expert].to_numpy(dtype=float)
        if calibration == "batch_rank":
            result[expert] = _batch_percentiles(values)
        elif calibration == "oof_ecdf":
            if calibrators is None or expert not in calibrators:
                raise ValueError(f"Missing training-fitted calibrator for {expert}")
            result[expert] = calibrators[expert].transform(values)
        else:
            raise ValueError("calibration must be batch_rank or oof_ecdf")
    result["pair_m1_m2__without_m3"] = result[["m1", "m2"]].mean(axis=1)
    result["pair_m1_m3__without_m2"] = result[["m1", "m3"]].mean(axis=1)
    result["pair_m2_m3__without_m1"] = result[["m2", "m3"]].mean(axis=1)
    result["triple_m1_m2_m3"] = result[["m1", "m2", "m3"]].mean(axis=1)
    result["triple_m1_m2forward20_m3"] = result[["m1", "m2_forward20", "m3"]].mean(axis=1)
    # Equal rank combinations can differ by a few floating-point ulps depending
    # on arithmetic order. Stabilize mathematical ties so metrics survive a
    # CSV/Parquet round trip without tie-breaking changes.
    score_columns = result.columns.difference(["sample_key", "label"])
    result.loc[:, score_columns] = result.loc[:, score_columns].round(12)
    return result


def _tpr_at_fpr(labels, scores, target=0.01):
    fpr, tpr, _ = roc_curve(labels, scores)
    return float(tpr[fpr <= target].max())


def evaluate_scores(frame, *, reference="m1", bootstrap=2000, seed=42):
    """Evaluate all score columns with a paired, class-stratified bootstrap."""
    methods = [column for column in frame.columns if column not in {"sample_key", "label"}]
    if reference not in methods:
        raise ValueError(f"Unknown reference method: {reference}")
    if bootstrap < 1:
        raise ValueError("bootstrap must be positive")
    labels = frame.label.to_numpy(dtype=int)
    if set(labels) != {0, 1}:
        raise ValueError("Metrics require both binary classes")
    scores = {method: frame[method].to_numpy(dtype=float) for method in methods}
    if not all(np.isfinite(values).all() for values in scores.values()):
        raise ValueError("Metric scores must be finite")
    negative, positive = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
    rng = np.random.default_rng(seed)
    auc_draws = {method: [] for method in methods}
    tpr_draws = {method: [] for method in methods}
    for _ in range(bootstrap):
        sample = np.concatenate((
            rng.choice(negative, len(negative), replace=True),
            rng.choice(positive, len(positive), replace=True),
        ))
        sampled_labels = labels[sample]
        for method in methods:
            sampled_scores = scores[method][sample]
            auc_draws[method].append(roc_auc_score(sampled_labels, sampled_scores))
            tpr_draws[method].append(_tpr_at_fpr(sampled_labels, sampled_scores))
    rows = []
    reference_auc = roc_auc_score(labels, scores[reference])
    reference_draws = np.asarray(auc_draws[reference])
    for method in methods:
        auc = roc_auc_score(labels, scores[method])
        difference = np.asarray(auc_draws[method]) - reference_draws
        rows.append({
            "method": method, "roc_auc": auc,
            "auc_ci_low": float(np.percentile(auc_draws[method], 2.5)),
            "auc_ci_high": float(np.percentile(auc_draws[method], 97.5)),
            "average_precision": float(average_precision_score(labels, scores[method])),
            "tpr_at_fpr_0.01": _tpr_at_fpr(labels, scores[method]),
            "tpr_ci_low": float(np.percentile(tpr_draws[method], 2.5)),
            "tpr_ci_high": float(np.percentile(tpr_draws[method], 97.5)),
            "log_loss": float(log_loss(labels, scores[method], labels=[0, 1])),
            "brier_score": float(brier_score_loss(labels, scores[method])),
            "auc_difference_vs_reference": float(auc - reference_auc),
            "paired_difference_ci_low": float(np.percentile(difference, 2.5)),
            "paired_difference_ci_high": float(np.percentile(difference, 97.5)),
            "p_difference_le_zero": float(np.mean(difference <= 0)),
            "reference": reference, "n": len(labels),
        })
    return pd.DataFrame(rows)


def expert_correlations(frame):
    """Spearman correlations of the four uncalibrated expert score streams."""
    missing = set(EXPERTS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing expert columns: {sorted(missing)}")
    return frame.loc[:, list(EXPERTS)].astype(float).corr(method="spearman")


def fit_oof_calibrators(frame):
    """Fit one score mapping per expert from explicitly out-of-fold predictions."""
    required = {"sample_key", "label", "is_out_of_fold", *EXPERTS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing OOF columns: {sorted(missing)}")
    if frame.sample_key.duplicated().any():
        raise ValueError("OOF sample_key values must be unique")
    flags = frame.is_out_of_fold
    if flags.isna().any() or not flags.astype(bool).all():
        raise ValueError("Every calibration score must be explicitly out-of-fold")
    return {expert: EmpiricalCDF().fit(frame[expert]) for expert in EXPERTS}
