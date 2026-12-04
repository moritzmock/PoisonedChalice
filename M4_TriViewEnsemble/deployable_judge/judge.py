"""Frozen per-sample calibration and learned late-fusion judge."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


EXPERTS = ("m1", "m2", "m3")
LEARNED_SUBSETS = {
    "learned_m1_m2": (0, 1),
    "learned_m1_m3": (0, 2),
    "learned_m2_m3": (1, 2),
    "learned_logistic": (0, 1, 2),
}


@dataclass
class FrozenECDF:
    reference: np.ndarray

    @classmethod
    def fit(cls, values):
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
            raise ValueError("ECDF fitting requires finite one-dimensional scores")
        return cls(np.sort(values))

    def transform(self, values):
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError("ECDF transformation requires finite one-dimensional scores")
        lower = np.searchsorted(self.reference, values, side="left")
        upper = np.searchsorted(self.reference, values, side="right")
        return ((lower + upper) / 2 + 0.5) / (len(self.reference) + 1)


@dataclass
class DeployableJudge:
    calibrators: dict[str, FrozenECDF]
    logistics: dict[str, LogisticRegression]
    selected_cs: dict[str, float]
    internal_oof_aucs: dict[str, float]

    @property
    def logistic(self):
        """Backward-compatible accessor for the three-expert TriMIA model."""
        return self.logistics["learned_logistic"]

    @property
    def selected_c(self):
        return self.selected_cs["learned_logistic"]

    @property
    def internal_oof_auc(self):
        return self.internal_oof_aucs["learned_logistic"]

    def calibrated_experts(self, m1, m2, m3):
        raw = {"m1": m1, "m2": m2, "m3": m3}
        calibrated = {
            name: self.calibrators[name].transform(raw[name]) for name in EXPERTS
        }
        lengths = {len(values) for values in calibrated.values()}
        if len(lengths) != 1:
            raise ValueError("Expert score arrays must have equal length")
        return calibrated

    def predict_methods(self, m1, m2, m3):
        scores = self.calibrated_experts(m1, m2, m3)
        matrix = np.column_stack([scores[name] for name in EXPERTS])
        methods = {
            **scores,
            "equal_m1_m2": matrix[:, [0, 1]].mean(axis=1),
            "equal_m1_m3": matrix[:, [0, 2]].mean(axis=1),
            "equal_m2_m3": matrix[:, [1, 2]].mean(axis=1),
            "equal_all": matrix.mean(axis=1),
        }
        methods.update({
            name: self.logistics[name].predict_proba(matrix[:, columns])[:, 1]
            for name, columns in LEARNED_SUBSETS.items()
        })
        return methods


def _fit_logistic(matrix, labels, columns, *, folds, seed, c_values):
    subset = matrix[:, columns]
    best_c, best_auc, best_oof = None, float("-inf"), None
    for candidate in c_values:
        oof = np.full(len(labels), np.nan)
        for fit, test in folds.split(subset, labels):
            model = LogisticRegression(
                C=float(candidate), class_weight="balanced", max_iter=2000,
                random_state=seed,
            ).fit(subset[fit], labels[fit])
            oof[test] = model.predict_proba(subset[test])[:, 1]
        auc = roc_auc_score(labels, oof)
        if auc > best_auc:
            best_c, best_auc, best_oof = float(candidate), float(auc), oof
    model = LogisticRegression(
        C=best_c, class_weight="balanced", max_iter=2000, random_state=seed,
    ).fit(subset, labels)
    return model, best_c, best_auc, best_oof


def fit_deployable_judge(frame, *, seed=42, c_values=(0.01, 0.1, 1.0, 10.0)):
    required = {"label", *EXPERTS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Calibration frame misses columns: {sorted(missing)}")
    labels = frame.label.to_numpy(dtype=int)
    if set(labels) != {0, 1}:
        raise ValueError("Calibration requires both binary classes")
    calibrators = {
        name: FrozenECDF.fit(frame[name].to_numpy(dtype=float)) for name in EXPERTS
    }
    matrix = np.column_stack([
        calibrators[name].transform(frame[name].to_numpy(dtype=float))
        for name in EXPERTS
    ])
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    fitted = {
        name: _fit_logistic(
            matrix, labels, columns, folds=folds, seed=seed, c_values=c_values,
        )
        for name, columns in LEARNED_SUBSETS.items()
    }
    judge = DeployableJudge(
        calibrators=calibrators,
        logistics={name: result[0] for name, result in fitted.items()},
        selected_cs={name: result[1] for name, result in fitted.items()},
        internal_oof_aucs={name: result[2] for name, result in fitted.items()},
    )
    return judge, fitted["learned_logistic"][3]
