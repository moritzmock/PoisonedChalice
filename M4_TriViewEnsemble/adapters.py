"""Adapters for the existing M1, M2, and M3 saved prediction contracts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _read(path):
    path = Path(path)
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def _unique(frame, name):
    if "sample_id" not in frame or frame.sample_id.isna().any() or frame.sample_id.duplicated().any():
        raise ValueError(f"{name} must contain unique non-missing sample_id values")


def load_saved_experts(m1_path, m2_path, m2_forward20_path, m3_path):
    """Align the current saved expert outputs and verify every visible label."""
    raw = {
        "m1": _read(m1_path), "m2": _read(m2_path),
        "m2_forward20": _read(m2_forward20_path), "m3": _read(m3_path),
    }
    for name, frame in raw.items():
        _unique(frame, name)
    m1_score = "score_equal_mean" if "score_equal_mean" in raw["m1"] else "score"
    required = {
        "m1": {"membership", m1_score},
        "m2": {"y", "probe_52"},
        "m2_forward20": {"forward_20"},
        "m3": {"label_visible", "p_member"},
    }
    for name, columns in required.items():
        missing = columns - set(raw[name].columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {sorted(missing)}")

    m1 = raw["m1"][["sample_id", "membership", m1_score]].copy()
    m1["label_m1"] = m1.membership.map({"non-member": 0, "member": 1})
    m1 = m1.rename(columns={m1_score: "m1"})
    m2 = raw["m2"][["sample_id", "y", "probe_52"]].rename(
        columns={"y": "label_m2", "probe_52": "m2"})
    m2f = raw["m2_forward20"][["sample_id", "forward_20"]].rename(
        columns={"forward_20": "m2_forward20"})
    m3 = raw["m3"][["sample_id", "label_visible", "p_member"]].rename(
        columns={"label_visible": "label_m3", "p_member": "m3"})

    aligned = m1.merge(m2, on="sample_id", how="inner", validate="one_to_one")
    aligned = aligned.merge(m2f, on="sample_id", how="inner", validate="one_to_one")
    aligned = aligned.merge(m3, on="sample_id", how="inner", validate="one_to_one")
    if aligned.empty:
        raise ValueError("The expert prediction files have no aligned rows")
    labels = aligned[["label_m1", "label_m2", "label_m3"]].astype(float)
    visible_masks = labels.notna().to_numpy()
    if not np.equal(visible_masks, visible_masks[:, [0]]).all():
        raise ValueError("Expert prediction label masks disagree after sample alignment")
    visible = visible_masks[:, 0]
    visible_labels = labels.loc[visible].to_numpy()
    if not np.equal(visible_labels, visible_labels[:, [0]]).all():
        raise ValueError("Expert prediction labels disagree after sample alignment")
    scores = aligned[["m1", "m2", "m2_forward20", "m3"]].astype(float)
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Aligned expert scores must be finite")
    result = pd.DataFrame({
        "sample_key": aligned.sample_id.astype(str),
        "label": labels.label_m1,
        **{column: scores[column].to_numpy() for column in scores},
    }).sort_values("sample_key").reset_index(drop=True)
    audit = {
        "source_rows": {name: len(frame) for name, frame in raw.items()},
        "aligned_rows": len(result),
        "visible_label_rows": int(result.label.notna().sum()),
        "masked_label_rows": int(result.label.isna().sum()),
        "dropped_rows": {name: len(frame) - len(result) for name, frame in raw.items()},
        "join_key": "sample_id",
    }
    return result, audit
