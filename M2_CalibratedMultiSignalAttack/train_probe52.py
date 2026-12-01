#!/usr/bin/env python3
"""Train a small neural membership probe on all 52 M2 signals."""

import argparse
import copy
import json
import random
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from analyze_python import metric_bootstrap, split_for_analysis
from evaluate_forward20 import load_complete_run, reference_scores
from schema import SIGNALS
from storage import ROOT, environment, sha256_file, write_json, write_parquet


class SignalPreprocessor:
    """Training-fitted imputation and scaling for exactly the 52 signals."""

    def __init__(self):
        self.median = None
        self.mean = None
        self.std = None

    @staticmethod
    def _raw(frame):
        if tuple(SIGNALS) != tuple(frame.loc[:, list(SIGNALS)].columns):
            raise ValueError("Expected the ordered 52-signal contract")
        values = frame.loc[:, list(SIGNALS)].astype(float).replace([np.inf, -np.inf], np.nan)
        values = values.copy()
        values["gnorm"] = np.log1p(values["gnorm"].clip(lower=0))
        return values

    def fit(self, frame):
        values = self._raw(frame)
        self.median = values.median().fillna(0.0)
        filled = values.fillna(self.median)
        self.mean = filled.mean()
        self.std = filled.std(ddof=0).replace(0, 1).fillna(1)
        return self

    def transform(self, frame):
        if self.median is None:
            raise ValueError("Preprocessor must be fitted before transform")
        values = self._raw(frame).fillna(self.median)
        return ((values - self.mean) / self.std).clip(-6, 6).to_numpy(dtype=np.float32)

    def state(self):
        if self.median is None:
            raise ValueError("Cannot serialize an unfitted preprocessor")
        return {
            "columns": list(SIGNALS), "log1p_columns": ["gnorm"],
            "impute_median": self.median.to_dict(), "mean": self.mean.to_dict(),
            "std": self.std.to_dict(), "clip": [-6, 6],
        }


class SignalProbe(nn.Module):
    """M1-style small nonlinear probe over the M2 signal vector."""

    def __init__(self, hidden=16, dropout=0.2):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(len(SIGNALS), hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )

    def forward(self, values):
        return self.network(values).squeeze(-1)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_internal_split(train, seed):
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    fit, tune = next(splitter.split(train, train.y.astype(int), groups=train.content_sha256))
    if set(train.iloc[fit].content_sha256) & set(train.iloc[tune].content_sha256):
        raise AssertionError("Internal fit/tuning content overlap")
    if set(train.iloc[fit].y.astype(int)) != {0, 1} or set(train.iloc[tune].y.astype(int)) != {0, 1}:
        raise ValueError("Both internal partitions require both labels")
    return fit, tune


def _loader(matrix, labels, batch_size, seed, shuffle):
    dataset = TensorDataset(torch.from_numpy(matrix), torch.from_numpy(labels.astype(np.float32)))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator,
                      num_workers=0, drop_last=False)


def _epoch(model, loader, optimizer, loss_function, device):
    model.train()
    total = 0.0
    for values, labels in loader:
        values, labels = values.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_function(model(values), labels)
        loss.backward()
        optimizer.step()
        total += float(loss.detach()) * len(labels)
    return total / len(loader.dataset)


def predict(model, matrix, device, batch_size=1024):
    model.eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(matrix), batch_size):
            values = torch.from_numpy(matrix[start:start + batch_size]).to(device)
            chunks.append(torch.sigmoid(model(values)).cpu().numpy())
    return np.concatenate(chunks)


def tune_epochs(train, fit_indices, tune_indices, device, seed, hidden, dropout,
                learning_rate, weight_decay, batch_size, max_epochs, patience):
    preprocessor = SignalPreprocessor().fit(train.iloc[fit_indices])
    xfit = preprocessor.transform(train.iloc[fit_indices])
    xtune = preprocessor.transform(train.iloc[tune_indices])
    yfit = train.iloc[fit_indices].y.astype(int).to_numpy()
    ytune = train.iloc[tune_indices].y.astype(int).to_numpy()
    seed_everything(seed)
    model = SignalProbe(hidden, dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loss_function = nn.BCEWithLogitsLoss()
    loader = _loader(xfit, yfit, batch_size, seed, True)
    best_auc, best_epoch, best_state, stale = -np.inf, 0, None, 0
    history = []
    for epoch in range(1, max_epochs + 1):
        training_loss = _epoch(model, loader, optimizer, loss_function, device)
        score = predict(model, xtune, device)
        auc = float(roc_auc_score(ytune, score))
        history.append({"epoch": epoch, "training_loss": training_loss, "tuning_auc": auc})
        if auc > best_auc + 1e-6:
            best_auc, best_epoch = auc, epoch
            best_state = copy.deepcopy({key: value.detach().cpu() for key, value in model.state_dict().items()})
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    if best_state is None:
        raise AssertionError("No tuning checkpoint was selected")
    return best_epoch, best_auc, pd.DataFrame(history)


def fit_all(train, epochs, device, seed, hidden, dropout, learning_rate, weight_decay, batch_size):
    preprocessor = SignalPreprocessor().fit(train)
    matrix = preprocessor.transform(train)
    labels = train.y.astype(int).to_numpy()
    seed_everything(seed)
    model = SignalProbe(hidden, dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loss_function = nn.BCEWithLogitsLoss()
    loader = _loader(matrix, labels, batch_size, seed, True)
    rows = []
    for epoch in range(1, epochs + 1):
        rows.append({"epoch": epoch, "training_loss": _epoch(
            model, loader, optimizer, loss_function, device)})
    return model, preprocessor, pd.DataFrame(rows)


def timed_predict(model, matrix, device, repeats):
    for _ in range(10):
        predict(model, matrix, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(repeats):
        scores = predict(model, matrix, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    return scores, {"repeats": repeats, "rows_per_repeat": len(matrix),
                    "total_seconds": elapsed, "seconds_per_row": elapsed / (repeats * len(matrix))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-analysis", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--timing-repeats", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.hidden < 1 or not 0 <= args.dropout < 1 or min(
            args.batch_size, args.max_epochs, args.patience, args.bootstrap, args.timing_repeats) < 1:
        parser.error("Invalid architecture, training, bootstrap, or timing setting")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit("Output directory is not empty; choose a new path")
    output.mkdir(parents=True, exist_ok=True)

    manifest, frame = load_complete_run(args.run_dir)
    if manifest["requested"].get("profile", "full") != "full":
        raise ValueError("Probe52 requires the complete full-feature extraction")
    train, validation = split_for_analysis(frame)
    if len(train) != 10_000:
        raise ValueError(f"Expected exactly 10,000 training instances, found {len(train)}")
    if train.y.isna().any() or set(train.y.astype(int)) != {0, 1}:
        raise ValueError("All training instances must have binary labels")
    fit_indices, tune_indices = make_internal_split(train, args.seed)
    assignment = train[["sample_key", "content_sha256", "y"]].copy()
    assignment["role"] = "internal_fit"
    assignment.loc[tune_indices, "role"] = "epoch_tuning"
    write_parquet(output / "training_assignments.parquet", assignment)

    best_epoch, tuning_auc, tuning_history = tune_epochs(
        train, fit_indices, tune_indices, device, args.seed, args.hidden, args.dropout,
        args.learning_rate, args.weight_decay, args.batch_size, args.max_epochs, args.patience)
    tuning_history.to_csv(output / "tuning_history.csv", index=False)
    model, preprocessor, full_history = fit_all(
        train, best_epoch, device, args.seed, args.hidden, args.dropout,
        args.learning_rate, args.weight_decay, args.batch_size)
    full_history.to_csv(output / "full_training_history.csv", index=False)

    xvalidation = preprocessor.transform(validation)
    probe_scores, timing = timed_predict(model, xvalidation, device, args.timing_repeats)
    linear = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000, random_state=args.seed)
    linear.fit(preprocessor.transform(train), train.y.astype(int))
    linear_scores = linear.predict_proba(xvalidation)[:, 1]
    predictions = validation[[
        "sample_key", "sample_id", "content_sha256", "y", "membership", "status", "metric_status"
    ]].copy()
    predictions = reference_scores(
        args.reference_analysis / "validation_predictions.parquet", "full", predictions, "full_57_gbm")
    predictions["linear_52"] = linear_scores
    predictions["probe_52"] = probe_scores
    write_parquet(output / "validation_predictions.parquet", predictions)
    predictions.to_csv(output / "validation_predictions.csv", index=False)

    eligible = predictions.metric_status == "included"
    labels = predictions.loc[eligible, "y"].astype(int).to_numpy()
    scores = {
        "full": predictions.loc[eligible, "full_57_gbm"].to_numpy(),
        "linear_52": predictions.loc[eligible, "linear_52"].to_numpy(),
        "probe_52": predictions.loc[eligible, "probe_52"].to_numpy(),
    }
    metrics = metric_bootstrap(labels, scores, args.seed, args.bootstrap)
    metrics["method"] = metrics.method.replace({"full": "full_57_gbm"})
    for name, score in (("full_57_gbm", scores["full"]), ("linear_52", scores["linear_52"]),
                        ("probe_52", scores["probe_52"])):
        selected = metrics.method == name
        metrics.loc[selected, "log_loss"] = log_loss(labels, score)
        metrics.loc[selected, "brier_score"] = brier_score_loss(labels, score)
    metrics.to_csv(output / "validation_metrics.csv", index=False)

    torch.save({
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "input_features": list(SIGNALS), "hidden": args.hidden, "dropout": args.dropout,
        "preprocessing": preprocessor.state(), "higher_score_means": "member",
    }, output / "probe52.pt")
    joblib.dump({"model": linear, "preprocessing": preprocessor.state(),
                 "input_features": list(SIGNALS)}, output / "linear52.joblib")
    reference_dir = output / "references"
    reference_dir.mkdir(exist_ok=True)
    for filename in ("validation_metrics.csv", "validation_predictions.parquet"):
        shutil.copy2(args.reference_analysis / filename, reference_dir / f"archived_full_{filename}")

    write_json(output / "experiment.json", {
        "purpose": "M1-style small probe over all 52 M2 signals",
        "input_features": list(SIGNALS), "input_feature_count": len(SIGNALS),
        "excluded_features": ["nchar", "ntok_total", "ntok_512", "ntok_1024", "ntok_2048"],
        "architecture": [len(SIGNALS), args.hidden, 1], "dropout": args.dropout,
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "training_rows": len(train), "internal_fit_rows": len(fit_indices),
        "epoch_tuning_rows": len(tune_indices), "final_fit_rows": len(train),
        "selected_epoch": best_epoch, "internal_tuning_auc": tuning_auc,
        "optimizer": "AdamW", "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay, "batch_size": args.batch_size,
        "seed": args.seed, "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "classifier_inference_timing": timing,
        "evaluation_rows": len(validation), "eligible_evaluation_rows": int(eligible.sum()),
        "model_commit": manifest["model_commit"], "dataset_commit": manifest["dataset_commit"],
        "environment": environment(),
        "reference_analysis": str(args.reference_analysis.resolve()),
        "interpretation": "Exploratory: the public validation labels were inspected by earlier M2 analyses.",
        "code_sha256": {name: sha256_file(ROOT / name) for name in (
            "train_probe52.py", "analyze_python.py", "evaluate_forward20.py", "schema.py", "storage.py")},
    })
    print(f"Selected epoch from training-only tuning: {best_epoch}; tuning AUC={tuning_auc:.6f}")
    print(metrics.to_string(index=False), flush=True)
    print(f"Saved probe52 experiment: {output}", flush=True)


if __name__ == "__main__":
    main()
