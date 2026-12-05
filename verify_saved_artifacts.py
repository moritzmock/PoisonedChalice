"""Verify downloaded paper states and recompute saved validation metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from safetensors import safe_open
from sklearn.metrics import roc_auc_score, roc_curve

import NAP
import TriMIA
from NAP import probes
from TriMIA.deployable_judge import judge


LANGUAGES = ("go", "java", "python", "ruby", "rust")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksums(root: Path, language: str) -> None:
    entries = {}
    for line in (root / "saved_models" / "SHA256SUMS").read_text().splitlines():
        checksum, relative = line.split(maxsplit=1)
        entries[relative] = checksum
    prefix = f"saved_models/{language}/"
    selected = {name: value for name, value in entries.items() if name.startswith(prefix)}
    if len(selected) != 4:
        raise RuntimeError(f"Expected four saved-state checksums for {language}")
    for relative, expected in selected.items():
        if sha256(root / relative) != expected:
            raise RuntimeError(f"Checksum mismatch: {relative}")


def install_pickle_aliases() -> None:
    """Map pre-publication module names used inside the saved joblib files."""
    sys.modules.setdefault("weighted_activation_probe", NAP)
    sys.modules.setdefault("weighted_activation_probe.probes", probes)
    sys.modules.setdefault("M4_TriViewEnsemble", TriMIA)
    sys.modules.setdefault("M4_TriViewEnsemble.deployable_judge", TriMIA.deployable_judge)
    sys.modules.setdefault("M4_TriViewEnsemble.deployable_judge.judge", judge)


def tpr_at_one_percent(labels, scores) -> float:
    fpr, tpr, _ = roc_curve(labels, scores)
    eligible = tpr[fpr <= 0.01]
    return float(eligible.max()) if len(eligible) else 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=LANGUAGES, required=True)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parent
    model_dir = root / "saved_models" / args.language
    result_dir = root / "results" / "negative_loss_augmented" / args.language
    verify_checksums(root, args.language)
    install_pickle_aliases()
    nap = joblib.load(model_dir / "nap.joblib")
    fusion = joblib.load(model_dir / "fusion.joblib")
    with safe_open(model_dir / "lsc_plus" / "adapter_model.safetensors", framework="pt") as state:
        adapter_tensors = len(state.keys())
    adapter_config = json.loads(
        (model_dir / "lsc_plus" / "adapter_config.json").read_text(encoding="utf-8")
    )
    predictions = pd.read_csv(result_dir / "predictions.csv").dropna(subset=["label"])
    published = pd.read_csv(result_dir / "metrics.csv").set_index("method")
    method = "learned_m1_m3"
    auc = roc_auc_score(predictions.label, predictions[method])
    tpr = tpr_at_one_percent(predictions.label, predictions[method])
    if abs(auc - published.loc[method, "roc_auc"]) > 1e-12:
        raise RuntimeError("Saved predictions do not reproduce the published ROC-AUC")
    if abs(tpr - published.loc[method, "tpr_at_fpr_0.01"]) > 1e-12:
        raise RuntimeError("Saved predictions do not reproduce the published TPR")
    print(json.dumps({
        "language": args.language,
        "nap_state": type(nap).__name__,
        "lsc_plus_adapter_tensors": adapter_tensors,
        "lsc_plus_base_model": adapter_config.get("base_model_name_or_path"),
        "fusion_state": type(fusion).__name__,
        "validation_rows": len(predictions),
        "nap_lsc_plus_roc_auc": auc,
        "nap_lsc_plus_tpr_at_fpr_0_01": tpr,
        "status": "verified",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
