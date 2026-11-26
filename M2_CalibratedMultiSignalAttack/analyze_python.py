#!/usr/bin/env python3
"""CPU-only fitting, inspection and retrained ablations from saved raw features."""

import argparse
import fcntl
import json
import re
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from schema import BASELINES, FEATURES, GROUPS, LOG_COLUMNS, SIGNALS, ablation_sets
from storage import FeatureStore, ROOT, environment, sha256_file, write_json, write_parquet

CANDIDATES = {
    "lr": {"kind": "lr", "length": False},
    "lr_length": {"kind": "lr", "length": True},
    "gbm_depth3": {"kind": "gbm", "length": False, "depth": 3, "iterations": 200, "rate": 0.05},
    "gbm_depth3_length": {"kind": "gbm", "length": True, "depth": 3, "iterations": 200, "rate": 0.05},
    "gbm_depth4_length": {"kind": "gbm", "length": True, "depth": 4, "iterations": 300, "rate": 0.04},
}


def custom_ablation_sets(path):
    """Allow post-hoc individual-signal subsets without modifying extraction code."""
    if path is None:
        return {}
    config = json.loads(Path(path).read_text())
    if not isinstance(config, dict):
        raise ValueError("Ablation config must map names to include/exclude specifications")
    result = {}
    for name, spec in config.items():
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) or name in ablation_sets():
            raise ValueError(f"Invalid or reserved ablation name: {name}")
        if not isinstance(spec, dict) or set(spec) not in ({"include"}, {"exclude"}):
            raise ValueError(f"{name}: specify exactly one include/exclude list")
        selected = spec.get("include", spec.get("exclude"))
        if not isinstance(selected, list) or not all(isinstance(c, str) for c in selected):
            raise ValueError(f"{name}: features must be a list of strings")
        if len(selected) != len(set(selected)) or not set(selected).issubset(FEATURES):
            raise ValueError(f"{name}: unknown or repeated feature names")
        columns = tuple(selected) if "include" in spec else tuple(c for c in FEATURES if c not in selected)
        if not columns:
            raise ValueError(f"{name}: cannot fit zero features")
        result[name] = columns
    return result


def prepare(frame, columns):
    """M2 transductive normalization, separately for each supplied Python batch.

    Returns both the matrix and the complete batch transformation for replay.
    No labels, source text, identities or status fields can enter this matrix.
    """
    if not columns or not set(columns).issubset(FEATURES):
        raise ValueError("Only the explicit 57 numeric features may be predictors")
    values = frame.loc[:, list(columns)].astype(float).replace([np.inf, -np.inf], np.nan)
    for column in columns:
        if column in LOG_COLUMNS:
            values[column] = np.log1p(values[column].clip(lower=0))
    median = values.median().fillna(0.0)
    values = values.fillna(median)
    mean = values.mean()
    std = values.std(ddof=0).replace(0, 1).fillna(1)
    result = ((values - mean) / std).clip(-6, 6).to_numpy()
    return result, {
        "columns": list(columns), "log1p_columns": [c for c in columns if c in LOG_COLUMNS],
        "impute_median": median.to_dict(), "mean": mean.to_dict(), "std": std.to_dict(),
        "clip": [-6, 6], "rows": len(frame),
    }


def make_model(spec, seed):
    if spec["kind"] == "lr":
        return LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000, random_state=seed)
    return HistGradientBoostingClassifier(
        max_depth=spec["depth"], max_iter=spec["iterations"], learning_rate=spec["rate"],
        early_stopping=False, random_state=seed,
    )


def candidate_columns(spec):
    return FEATURES if spec["length"] else SIGNALS


def safe_auc(labels, scores):
    labels, scores = np.asarray(labels, dtype=float), np.asarray(scores, dtype=float)
    ok = np.isfinite(labels) & np.isfinite(scores)
    if len(np.unique(labels[ok])) < 2:
        return None
    return float(roc_auc_score(labels[ok], scores[ok]))


def tpr_at_fpr(labels, scores, target=0.01):
    fpr, tpr, _ = roc_curve(labels, scores)
    # Empirical operating point; no interpolation across an unattainable FPR.
    return float(tpr[fpr <= target].max())


def metric_bootstrap(labels, scores, seed=42, samples=1000):
    """Paired stratified bootstrap; inputs are the same deduplicated validation files."""
    labels = np.asarray(labels, dtype=int)
    rng = np.random.default_rng(seed)
    negative, positive = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
    if min(len(negative), len(positive)) == 0:
        raise ValueError("Both classes are required for validation metrics")
    draws = {name: {"auc": [], "tpr": []} for name in scores}
    for _ in range(samples):
        indices = np.concatenate([rng.choice(negative, len(negative)), rng.choice(positive, len(positive))])
        y = labels[indices]
        for name, score in scores.items():
            score = np.asarray(score)[indices]
            draws[name]["auc"].append(roc_auc_score(y, score))
            draws[name]["tpr"].append(tpr_at_fpr(y, score))
    rows = []
    for name, score in scores.items():
        lo, hi = np.percentile(draws[name]["auc"], [2.5, 97.5])
        tlo, thi = np.percentile(draws[name]["tpr"], [2.5, 97.5])
        diff = np.array(draws[name]["auc"]) - np.array(draws["full"]["auc"])
        dlo, dhi = np.percentile(diff, [2.5, 97.5])
        rows.append({
            "method": name, "roc_auc": roc_auc_score(labels, score), "auc_ci_low": lo, "auc_ci_high": hi,
            "tpr_at_fpr_0.01": tpr_at_fpr(labels, score), "tpr_ci_low": tlo, "tpr_ci_high": thi,
            "auc_difference_vs_full": roc_auc_score(labels, score) - roc_auc_score(labels, scores["full"]),
            "paired_difference_ci_low": dlo, "paired_difference_ci_high": dhi, "n": len(labels),
        })
    return pd.DataFrame(rows)


def split_for_analysis(frame):
    """Preserve every prediction, but exclude train overlap and repeated val content from metrics."""
    train = frame[(frame.split == "train") & frame.y.notna()].copy().reset_index(drop=True)
    validation = frame[frame.split == "validation"].copy().reset_index(drop=True)
    if train.empty or validation.empty or set(train.y.unique()) != {0, 1}:
        raise ValueError("Need labelled train with both classes, and a validation split")
    labelled = frame[frame.y.notna()]
    conflicts = labelled.groupby("content_sha256").y.nunique()
    if (conflicts > 1).any():
        raise ValueError("Identical content has contradictory labels; inspect duplicates.json")
    reasons = np.full(len(validation), "included", dtype=object)
    labelled_duplicates = validation.loc[validation.y.notna(), "content_sha256"].duplicated()
    reasons[labelled_duplicates.index[labelled_duplicates]] = "duplicate_validation_content"
    train_hashes = frame.loc[frame.split == "train", "content_sha256"]
    reasons[validation.content_sha256.isin(train_hashes).to_numpy()] = "overlaps_train"
    reasons[validation.y.isna().to_numpy()] = "masked_label"
    validation["metric_status"] = reasons
    return train, validation


def make_folds(train, count, seed):
    group_labels = train.drop_duplicates("content_sha256").y.value_counts()
    if len(group_labels) < 2 or group_labels.min() < count:
        raise ValueError(f"Need at least {count} distinct training content hashes per class")
    splitter = StratifiedGroupKFold(count, shuffle=True, random_state=seed)
    folds = list(splitter.split(train, train.y.astype(int), groups=train.content_sha256))
    for fit_indices, test_indices in folds:
        if set(train.iloc[fit_indices].content_sha256) & set(train.iloc[test_indices].content_sha256):
            raise AssertionError("Cross-validation hash leakage")
        if len(train.iloc[test_indices].y.unique()) < 2 or len(train.iloc[fit_indices].y.unique()) < 2:
            raise ValueError("A grouped fold has one class; choose fewer folds or a different seed")
    return folds


def cross_validate(train, columns, spec, folds, seed, repeats=0):
    predictions = np.full(len(train), np.nan)
    aucs, normalizers, importances = [], [], []
    for fold, (fit_indices, test_indices) in enumerate(folds):
        fit, test = train.iloc[fit_indices], train.iloc[test_indices]
        xfit, fit_stats = prepare(fit, columns)
        xtest, test_stats = prepare(test, columns)
        model = make_model(spec, seed + fold)
        model.fit(xfit, fit.y.astype(int))
        score = model.predict_proba(xtest)[:, 1]
        predictions[test_indices] = score
        aucs.append(roc_auc_score(test.y, score))
        normalizers.append({"fold": fold, "fit": fit_stats, "heldout": test_stats})
        if repeats:
            importance = permutation_importance(model, xtest, test.y.astype(int), scoring="roc_auc",
                                                n_repeats=repeats, random_state=seed + fold, n_jobs=1)
            for column, values in zip(columns, importance.importances):
                for repeat, value in enumerate(values):
                    importances.append({"feature": column, "fold": fold, "repeat": repeat, "auc_drop": value})
    return {
        "mean_fold_auc": float(np.mean(aucs)), "std_fold_auc": float(np.std(aucs)),
        "pooled_oof_auc": roc_auc_score(train.y, predictions), "fold_aucs": aucs,
    }, predictions, normalizers, importances


def inspect_signals(train, output):
    """Training-only diagnostics; validation labels never drive feature exploration."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    output.mkdir(parents=True, exist_ok=True)
    raw = train[list(FEATURES)].astype(float).replace([np.inf, -np.inf], np.nan)
    raw.corr(method="spearman").to_csv(output / "spearman_correlations.csv")
    transformed, _ = prepare(train, FEATURES)
    pd.DataFrame(transformed, columns=FEATURES).corr().to_csv(output / "normalized_pearson_correlations.csv")
    rows, summaries, bins = [], [], []
    with PdfPages(output / "signal_distributions.pdf") as pdf:
        for column in FEATURES:
            score = raw[column]
            auc = safe_auc(train.y, score)
            sign = -1 if auc is not None and auc < 0.5 else 1
            rows.append({"feature": column, "training_raw_auc": auc, "training_direction": sign,
                         "training_oriented_auc": None if auc is None else max(auc, 1 - auc),
                         "missing_rows": int(score.isna().sum()), "constant": score.nunique() <= 1})
            fig, ax = plt.subplots(figsize=(8, 4))
            shown = np.log1p(score.clip(lower=0)) if column in LOG_COLUMNS else score
            finite = shown[np.isfinite(shown)]
            edges = np.histogram_bin_edges(finite, bins=40) if len(finite) else np.linspace(0, 1, 41)
            for label, name in ((0, "non-member"), (1, "member")):
                values = score[train.y == label].dropna()
                summaries.append({"feature": column, "membership": name, **values.describe().to_dict()})
                displayed = shown[(train.y == label) & shown.notna()]
                counts, _ = np.histogram(displayed, bins=edges)
                for lo, hi, count in zip(edges[:-1], edges[1:], counts):
                    bins.append({"feature": column, "membership": name, "left": lo, "right": hi,
                                 "count": int(count), "scale": "log1p" if column in LOG_COLUMNS else "raw"})
                if len(displayed):
                    ax.hist(displayed, bins=edges, density=True, histtype="step", label=name, linewidth=1.5)
            ax.set(title=f"{column} — training data", xlabel="log1p(value)" if column in LOG_COLUMNS else "Raw value", ylabel="Density")
            if ax.get_legend_handles_labels()[0]:
                ax.legend()
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    pd.DataFrame(rows).sort_values("training_oriented_auc", ascending=False).to_csv(output / "single_signal_auc.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "signal_summary.csv", index=False)
    write_parquet(output / "histogram_bins.parquet", pd.DataFrame(bins))


def run_analysis(frame, output, folds=0, seed=42, bootstrap=1000, permutation_repeats=5,
                 ablations=False, validation_shortlist=("full",), custom_sets=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    train, validation = split_for_analysis(frame)
    split_indices = make_folds(train, folds, seed) if folds else []
    fold_assignment = train[["sample_key", "content_sha256", "y"]].copy()
    fold_assignment["fold"] = -1
    for fold, (_, indices) in enumerate(split_indices):
        fold_assignment.loc[indices, "fold"] = fold
    write_parquet(output / "fold_assignments.parquet", fold_assignment)
    inspect_signals(train, output / "diagnostics")
    cv_rows, oof, normalizers = [], fold_assignment.copy(), {}
    for name, spec in (CANDIDATES.items() if folds else []):
        columns = candidate_columns(spec)
        metrics, predictions, norms, _ = cross_validate(train, columns, spec, split_indices, seed)
        cv_rows.append({"candidate": name, "feature_count": len(columns), **metrics})
        oof[name] = predictions
        normalizers[name] = norms
        print(f"Candidate {name}: train CV AUC={metrics['mean_fold_auc']:.4f}", flush=True)
    selected = max(cv_rows, key=lambda row: row["mean_fold_auc"])["candidate"] if folds else "gbm_depth4_length"
    spec = CANDIDATES[selected]
    # Evaluate full features even when a no-length candidate wins; report selection separately.
    # This preserves the predeclared full-feature boosted baseline requested for ablations.
    boosted_names = [name for name, value in CANDIDATES.items() if value["kind"] == "gbm" and value["length"]]
    boosted = max((row for row in cv_rows if row["candidate"] in boosted_names), key=lambda row: row["mean_fold_auc"])["candidate"] if folds else "gbm_depth4_length"
    boosted_spec = CANDIDATES[boosted]
    pd.DataFrame(cv_rows).to_csv(output / "candidate_cv.csv", index=False)
    validation_scores = validation[["sample_key", "sample_id", "content_sha256", "y", "membership", "status", "metric_status"]].copy()
    validation_norms = {}
    models_dir = output / "models"
    models_dir.mkdir(exist_ok=True)

    def fit_and_score(name, columns, model_spec):
        xtrain, train_stats = prepare(train, columns)
        xval, val_stats = prepare(validation, columns)
        model = make_model(model_spec, seed).fit(xtrain, train.y.astype(int))
        validation_scores[name] = model.predict_proba(xval)[:, 1]
        joblib.dump({"model": model, "columns": list(columns), "hyperparameters": model_spec,
                     "training_normalization": train_stats, "normalization": "transductive_per_batch"}, models_dir / f"{name}.joblib")
        validation_norms[name] = {"train": train_stats, "validation": val_stats}
        if name == "full" and not folds and permutation_repeats:
            eligible = validation.metric_status == "included"
            perm = permutation_importance(model, xval[eligible], validation.loc[eligible, "y"].astype(int),
                                          scoring="roc_auc", n_repeats=permutation_repeats,
                                          random_state=seed, n_jobs=1)
            pd.DataFrame({"feature": columns, "mean": perm.importances_mean,
                          "std": perm.importances_std}).sort_values("mean", ascending=False).to_csv(
                              output / "diagnostics" / "validation_permutation_importance.csv", index=False)

    fit_and_score("selected", candidate_columns(spec), spec)
    fit_and_score("full", FEATURES, boosted_spec)
    for name, (column, sign) in BASELINES.items():
        # Baselines use raw signals; imputation is label-free, using the current batch median.
        raw = validation[column].astype(float).replace([np.inf, -np.inf], np.nan)
        median = float(raw.median()) if raw.notna().any() else 0.0
        if sign is None:
            auc = safe_auc(train.y, train[column])
            sign = -1 if auc is not None and auc < 0.5 else 1
        validation_scores[name] = sign * raw.fillna(median)
        validation_norms[name] = {"feature": column, "direction": sign, "validation_impute_median": median}
    importance = []
    if folds:
        metrics, _, norms, importance = cross_validate(train, FEATURES, boosted_spec, split_indices, seed, permutation_repeats)
        normalizers["permutation_full"] = norms
    if importance:
        importance = pd.DataFrame(importance)
        importance.to_csv(output / "diagnostics" / "permutation_importance_folds.csv", index=False)
        importance.groupby("feature").auc_drop.agg(["mean", "std", "count"]).sort_values("mean", ascending=False).to_csv(output / "diagnostics" / "permutation_importance.csv")
    sets = {**ablation_sets(), **(custom_sets or {})}
    if ablations and folds:
        ablation_rows = []
        for name, columns in sets.items():
            result, predictions, norms, _ = cross_validate(train, columns, boosted_spec, split_indices, seed)
            ablation_rows.append({"ablation": name, "feature_count": len(columns), "columns": json.dumps(columns), **result})
            oof[f"ablation_{name}"] = predictions
            normalizers[f"ablation_{name}"] = norms
            print(f"Ablation {name}: train CV AUC={result['mean_fold_auc']:.4f}", flush=True)
        full_aucs = next(row["fold_aucs"] for row in ablation_rows if row["ablation"] == "full")
        for row in ablation_rows:
            delta = np.array(row["fold_aucs"]) - full_aucs
            row["mean_paired_fold_delta_vs_full"] = float(delta.mean())
            row["paired_fold_deltas"] = delta.tolist()
        pd.DataFrame(ablation_rows).to_csv(output / "ablation_cv.csv", index=False)
    if ablations and not folds:
        validation_shortlist = tuple(sets)
    for name in validation_shortlist:
        if name != "full":
            fit_and_score(f"ablation_{name}", sets[name], boosted_spec)
    write_parquet(output / "training_oof_predictions.parquet", oof)
    write_json(output / "cv_normalization.json", normalizers)
    write_json(output / "validation_normalization.json", validation_norms)
    write_parquet(output / "validation_predictions.parquet", validation_scores)
    validation_scores.to_csv(output / "validation_predictions.csv", index=False)
    eligible = validation.metric_status == "included"
    # Select score fields by explicit names instead of treating numeric metadata as scores.
    prediction_columns = ["selected", "full", *BASELINES, *(f"ablation_{n}" for n in validation_shortlist if n != "full")]
    scores = {c: validation_scores.loc[eligible, c].to_numpy() for c in prediction_columns}
    metrics = metric_bootstrap(validation.loc[eligible, "y"].astype(int), scores, seed, bootstrap)
    metrics.to_csv(output / "validation_metrics.csv", index=False)
    write_json(output / "analysis.json", {
        "environment": environment(), "seed": seed, "folds": folds, "bootstrap_samples": bootstrap,
        "permutation_repeats": permutation_repeats, "candidate_specs": CANDIDATES,
        "selected_candidate": selected, "boosted_ablation_candidate": boosted,
        "train_rows": len(train), "validation_rows": len(validation), "validation_metric_rows": int(eligible.sum()),
        "validation_metric_status": {str(k): int(v) for k, v in validation.metric_status.value_counts().items()},
        "train_status_counts": {str(k): int(v) for k, v in train.status.value_counts().items()},
        "validation_status_counts": {str(k): int(v) for k, v in validation.status.value_counts().items()},
        "training_masked_rows_excluded": int(((frame.split == "train") & frame.y.isna()).sum()),
        "validation_shortlist": list(validation_shortlist), "ablation_feature_sets": {k: list(v) for k, v in sets.items()},
        "validation_class_counts": {str(int(k)): int(v) for k, v in validation.loc[eligible, "y"].value_counts().items()},
        "bootstrap_conditions": "Fixed fitted models, predictions and original calibration batch; stratified resampling of unique eligible validation files.",
        "metric_policy": "Visible labels, no exact training overlap, one validation row per content hash. Predictions include every row.",
        "normalization": "Separate unlabelled fit/held-out batches for each fold; whole validation batch includes masked files.",
        "ablation_policy": "Refit each subset on the full training split with fixed reference settings; evaluate on validation." if not folds else "Retrain the training-CV-selected boosted architecture for every subset.",
        "limitations": ["No near-duplicate detection", "Permutation importance can understate redundant features",
                        "Training CV used for selection is not an independent performance estimate",
                        "Repeated validation inspection makes future results exploratory",
                        "Missing-feature files are retained and imputed, not silently discarded"],
    })
    print(metrics.to_string(index=False), flush=True)
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "python_full")
    parser.add_argument("--output-dir", type=Path, help="Must be new; defaults to <run>/analysis")
    parser.add_argument("--folds", type=int, default=0, help="Default 0: full train / validation, no internal split; >=2 enables optional CV")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--permutation-repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--ablations", action="store_true", help="Run all training-CV feature/group/prefix ablations")
    parser.add_argument("--ablation-config", type=Path, help="JSON defining additional named include/exclude feature subsets")
    parser.add_argument("--validation-shortlist", default="full", help="Predeclare comma-separated ablation names before inspecting validation")
    args = parser.parse_args(argv)
    if (args.folds != 0 and args.folds < 2) or args.bootstrap < 1 or args.permutation_repeats < 0 or args.threads < 1:
        parser.error("Require folds=0 or folds>=2, bootstrap>=1, permutation-repeats>=0, threads>=1")
    shortlist = tuple(dict.fromkeys(args.validation_shortlist.split(",")))
    custom_sets = custom_ablation_sets(args.ablation_config)
    available_sets = {**ablation_sets(), **custom_sets}
    if not set(shortlist).issubset(available_sets):
        parser.error(f"Unknown validation feature set. Choose from: {', '.join(available_sets)}")
    run_dir = args.run_dir.resolve()
    manifest = json.loads((run_dir / "extraction.json").read_text())
    if not manifest["complete"]:
        raise SystemExit("Extraction incomplete; resume it before analysis")
    identity = {"requested": manifest["requested"], "model_commit": manifest["model_commit"],
                "dataset_commit": manifest["dataset_commit"], "dataset_files": manifest["dataset_files"],
                "environment": manifest["environment"]}
    # A nonblocking shared lock prevents analysis of shards while extraction writes them.
    with (run_dir / ".extract.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Extraction is still running")
        store = FeatureStore(run_dir / "features", identity)
        frame = store.read()
    expected = sum(info["selected_rows"] for info in manifest["dataset_files"].values())
    if len(frame) != expected:
        raise ValueError("Feature rows do not match the extraction manifest")
    output = args.output_dir or run_dir / "analysis"
    if output.exists() and any(output.iterdir()):
        raise SystemExit("Analysis output is not empty; choose a fresh --output-dir to preserve previous results")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "input_manifest.json", manifest)
    write_json(output / "analysis_code_sha256.json", {
        name: sha256_file(ROOT / name) for name in ("analyze_python.py", "schema.py", "storage.py")
    })
    if args.ablation_config:
        write_json(output / "custom_ablation_config.json", json.loads(args.ablation_config.read_text()))
    with warnings.catch_warnings(), threadpool_limits(limits=args.threads):
        warnings.filterwarnings("ignore", message="invalid value encountered in cast", category=RuntimeWarning)
        run_analysis(frame, output, args.folds, args.seed, args.bootstrap, args.permutation_repeats,
                     args.ablations, shortlist, custom_sets)


if __name__ == "__main__":
    main()
