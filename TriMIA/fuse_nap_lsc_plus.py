"""Calibrate and fuse NAP with LSC+ using held-out training predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from TriMIA.deployable_judge.judge import FrozenECDF
from TriMIA.ensemble import evaluate_scores


def _read(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def _align(nap_path: Path, lsc_path: Path, require_labels: bool) -> pd.DataFrame:
    nap, lsc = _read(nap_path), _read(lsc_path)
    nap_score = "score_equal_mean" if "score_equal_mean" in nap else "score"
    left = nap[["sample_id", "membership", nap_score]].rename(columns={nap_score: "nap"})
    left["label"] = left.pop("membership").map({"non-member": 0, "member": 1})
    right = lsc[["sample_id", "label_visible", "p_member"]].rename(
        columns={"label_visible": "lsc_label", "p_member": "lsc_plus"}
    )
    if left.sample_id.duplicated().any() or right.sample_id.duplicated().any():
        raise ValueError("Prediction files require unique sample_id values")
    joined = left.merge(right, on="sample_id", validate="one_to_one")
    if len(joined) != len(left) or len(joined) != len(right):
        raise ValueError("NAP and LSC+ predictions cover different samples")
    visible = joined.label.notna()
    if not joined.loc[visible, "label"].equals(joined.loc[visible, "lsc_label"]):
        raise ValueError("NAP and LSC+ labels disagree")
    if require_labels and not visible.all():
        raise ValueError("Every calibration row must have a label")
    return joined.drop(columns="lsc_label").sort_values("sample_id").reset_index(drop=True)


def _fit(calibration: pd.DataFrame, seed: int):
    labels = calibration.label.to_numpy(dtype=int)
    calibrators = {
        name: FrozenECDF.fit(calibration[name].to_numpy(dtype=float))
        for name in ("nap", "lsc_plus")
    }
    matrix = np.column_stack([
        calibrators[name].transform(calibration[name].to_numpy(dtype=float))
        for name in ("nap", "lsc_plus")
    ])
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    best = None
    for c_value in (0.01, 0.1, 1.0, 10.0):
        oof = np.empty(len(labels))
        for train, test in folds.split(matrix, labels):
            candidate = LogisticRegression(
                C=c_value, class_weight="balanced", max_iter=2000, random_state=seed
            ).fit(matrix[train], labels[train])
            oof[test] = candidate.predict_proba(matrix[test])[:, 1]
        item = (roc_auc_score(labels, oof), c_value)
        if best is None or item[0] > best[0]:
            best = item
    model = LogisticRegression(
        C=best[1], class_weight="balanced", max_iter=2000, random_state=seed
    ).fit(matrix, labels)
    return calibrators, model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-nap", type=Path, required=True)
    parser.add_argument("--calibration-lsc-plus", type=Path, required=True)
    parser.add_argument("--validation-nap", type=Path, required=True)
    parser.add_argument("--validation-lsc-plus", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    calibration = _align(args.calibration_nap, args.calibration_lsc_plus, True)
    validation = _align(args.validation_nap, args.validation_lsc_plus, False)
    calibrators, model = _fit(calibration, args.seed)
    calibrated = {
        name: calibrators[name].transform(validation[name].to_numpy(dtype=float))
        for name in ("nap", "lsc_plus")
    }
    matrix = np.column_stack([calibrated["nap"], calibrated["lsc_plus"]])
    predictions = pd.DataFrame({
        "sample_key": validation.sample_id,
        "label": validation.label,
        **calibrated,
        "nap_lsc_plus": model.predict_proba(matrix)[:, 1],
    })
    visible = predictions.label.notna()
    metrics = evaluate_scores(
        predictions.loc[visible].reset_index(drop=True), reference="nap",
        bootstrap=args.bootstrap, seed=args.seed,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output_dir / "predictions.csv", index=False)
    metrics.to_csv(args.output_dir / "metrics.csv", index=False)
    joblib.dump({"calibrators": calibrators, "model": model}, args.output_dir / "fusion.joblib")
    print(metrics.sort_values("roc_auc", ascending=False).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
