"""Offline contract checks. Tiny deterministic tensors are fixtures, not extra target models.

Run: python -m unittest discover -s M2_CalibratedMultiSignalAttack -p 'test_*.py' -v
"""

import importlib.util
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from analyze_python import main as analyze_main
from analyze_python import custom_ablation_sets, make_folds, metric_bootstrap, prepare, split_for_analysis
from analyze_python import run_analysis
from extract_python import duplicate_report, extract_pending, snapshot_frame
from evaluate_forward20 import feature_agreement
from features import configure_model, featurize
from schema import FEATURES, FORWARD_20, GROUPS, LENGTHS, SIGNALS, ablation_sets, extraction_profiles, label_value
from storage import FeatureStore, ROOT, write_json
from train_probe52 import SignalPreprocessor, SignalProbe, make_internal_split


class FixtureTokenizer:
    model_max_length = 4096

    def __call__(self, text, add_special_tokens=True, truncation=False, max_length=None, return_tensors=None):
        values = [ord(c) % 16 for c in text]
        if truncation:
            values = values[:max_length]
        if return_tensors == "pt":
            values = torch.tensor([values], dtype=torch.long)
        return {"input_ids": values}

    def decode(self, values, skip_special_tokens=True):
        return "".join(chr(65 + int(value)) for value in values)


class FixtureModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(use_cache=False, max_position_embeddings=4096)
        self.embedding = torch.nn.Embedding(16, 8)
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)])
        self.head = torch.nn.Linear(8, 16)

    def forward(self, input_ids, use_cache=False):
        value = self.embedding(input_ids)
        for layer in self.model.layers:
            value = layer(value).tanh()
        return SimpleNamespace(logits=self.head(value))


def synthetic_frame():
    """Deliberately labelled fixture measurements, never reported as MIA evidence."""
    rng = np.random.default_rng(15)
    rows = []
    for split, count in (("train", 100), ("validation", 32)):
        for i in range(count):
            label = i % 2
            row = {c: float(rng.normal(label, 1)) for c in FEATURES}
            row.update(nchar=100 + i, ntok_total=50 + i, ntok_512=50 + i,
                       ntok_1024=50 + i, ntok_2048=50 + i, gnorm=abs(row["gnorm"]))
            row.update(sample_key=f"Python:{split}:{i:08d}", sample_id=str(i), split=split, row=i,
                       content_sha256=f"{split}-{i}", language="Python", y=float(label),
                       membership="member" if label else "non-member", status="ok", error="",
                       gradient_status="ok", gradient_error="", seconds=0.001, context_tokens=50 + i)
            if split == "validation" and i >= 28:
                row.update(y=np.nan, membership="masked")
            rows.append(row)
    return pd.DataFrame(rows)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT / "verification").mkdir(exist_ok=True)
        torch.set_num_threads(1)

    def test_schema_has_exactly_52_signals_and_5_lengths(self):
        self.assertEqual((len(SIGNALS), len(LENGTHS), len(set(FEATURES))), (52, 5, 57))
        self.assertEqual(set().union(*map(set, GROUPS.values())), set(FEATURES))
        with self.assertRaises(ValueError):
            prepare(synthetic_frame(), ("y",))
        for value in (None, "masked", -1, np.nan):
            self.assertTrue(np.isnan(label_value(value)))
        with self.assertRaises(ValueError):
            label_value("unexplained")

    def test_all_features_match_archived_reference_without_weight_updates(self):
        reference = ROOT.parent / "PoisonedChalice_Submission" / "pc_attack" / "features.py"
        if not reference.exists():
            self.skipTest("Archived reference not available in this standalone copy")
        spec = importlib.util.spec_from_file_location("archived_features", reference)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        torch.manual_seed(4)
        model, tokenizer = FixtureModel(), FixtureTokenizer()
        params = configure_model(model)
        weights = {name: tensor.detach().clone() for name, tensor in model.named_parameters()}
        text = "abcde fghijklmnop\n" * 125  # >2048 tokens; tests all three distinct prefixes.
        expected = module.featurize(text, tokenizer, model, params, "cpu")
        actual = featurize(text, tokenizer, model, params, "cpu", chunk_size=37)
        self.assertEqual(actual["status"], "ok")
        self.assertEqual(actual["gradient_status"], "ok")
        for column in FEATURES:
            self.assertAlmostEqual(actual[column], expected[column], places=5, msg=column)
        for name, value in model.named_parameters():
            self.assertTrue(torch.equal(value.detach(), weights[name]))
            self.assertIsNone(value.grad)

    def test_short_file_and_missing_gradient_remain_inspectable(self):
        model, tokenizer = FixtureModel(), FixtureTokenizer()
        configure_model(model)
        short = featurize("x", tokenizer, model, [], "cpu")
        self.assertEqual(short["status"], "too_short")
        self.assertEqual(short["ntok_total"], 1)
        self.assertTrue(np.isnan(short["loss_512"]))
        no_grad = featurize("abcd", tokenizer, model, [], "cpu")
        self.assertEqual(no_grad["gradient_status"], "unavailable")
        self.assertTrue(np.isfinite(no_grad["loss_512"]))

    def test_forward_profiles_disable_gradients_and_match_full_features(self):
        torch.manual_seed(9)
        model, tokenizer = FixtureModel(), FixtureTokenizer()
        text = "forward profile fixture\n" * 100
        params = configure_model(model, gradient=True)
        full = featurize(text, tokenizer, model, params, "cpu")
        profile = extraction_profiles()["forward_512"]
        params = configure_model(model, gradient=profile["gradient"])
        forward = featurize(
            text, tokenizer, model, params, "cpu",
            selected_features=profile["features"], maximum_prefix=profile["maximum_prefix"],
            compute_gradient=profile["gradient"],
        )
        self.assertEqual(params, [])
        self.assertEqual(forward["gradient_status"], "disabled")
        self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))
        self.assertEqual(forward["context_tokens"], 512)
        for feature in profile["features"]:
            self.assertAlmostEqual(forward[feature], full[feature], places=5, msg=feature)
        self.assertTrue(np.isnan(forward["loss_1024"]))

    def test_forward20_agreement_is_paired_by_sample_key_and_detects_drift(self):
        reference = synthetic_frame().iloc[:8].copy()
        compact = reference.sample(frac=1, random_state=7).reset_index(drop=True)
        agreement = feature_agreement(compact, reference)
        self.assertEqual(tuple(agreement.feature), FORWARD_20)
        self.assertEqual(int(agreement.mismatched_rows.sum()), 0)
        compact.loc[0, FORWARD_20[0]] += 1.0
        disagreement = feature_agreement(compact, reference)
        self.assertEqual(int(disagreement.mismatched_rows.sum()), 1)

    def test_probe52_contract_preprocessing_and_content_split(self):
        frame = synthetic_frame()
        train = frame[frame.split == "train"].reset_index(drop=True)
        fit, tune = make_internal_split(train, 42)
        self.assertEqual(len(fit) + len(tune), len(train))
        self.assertFalse(set(train.iloc[fit].content_sha256) & set(train.iloc[tune].content_sha256))
        processor = SignalPreprocessor().fit(train.iloc[fit])
        original = processor.transform(train.iloc[tune])
        changed = train.iloc[tune].copy()
        changed.loc[:, "loss_512"] += 1000
        self.assertEqual(processor.state()["columns"], list(SIGNALS))
        self.assertTrue(np.allclose(processor.mean.to_numpy(), SignalPreprocessor().fit(train.iloc[fit]).mean))
        self.assertFalse(np.allclose(original, processor.transform(changed)))
        model = SignalProbe(hidden=16, dropout=0.2)
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 865)
        self.assertEqual(tuple(model(torch.zeros(3, len(SIGNALS))).shape), (3,))

    def test_batch_normalization_and_missing_values(self):
        frame = synthetic_frame().iloc[:4].copy()
        frame.loc[:, "gnorm"] = np.nan
        frame.loc[frame.index[0], "loss_512"] = np.inf
        matrix, stats = prepare(frame, FEATURES)
        self.assertTrue(np.isfinite(matrix).all())
        self.assertEqual(stats["impute_median"]["gnorm"], 0)
        self.assertTrue(np.allclose(prepare(frame.iloc[:1], FEATURES)[0], 0))
        altered = frame.copy()
        altered.loc[altered.index[-1], "loss_512"] = 1e6
        self.assertNotEqual(prepare(frame, FEATURES)[0][1, 0], prepare(altered, FEATURES)[0][1, 0])

    def test_atomic_resume_interruption_and_corruption_detection(self):
        source = snapshot_frame([{"content": str(i), "membership": "member"} for i in range(4)], "train")
        calls = []
        with tempfile.TemporaryDirectory(dir=ROOT / "verification") as directory:
            store = FeatureStore(directory, {"revision": "fixed"})
            def interrupted(text):
                calls.append(text)
                if text == "2":
                    raise KeyboardInterrupt()
                return {**dict.fromkeys(FEATURES, 0.0), "status": "ok"}
            with self.assertRaises(KeyboardInterrupt):
                extract_pending(source, store, interrupted, checkpoint_every=3)
            store = FeatureStore(directory, {"revision": "fixed"})
            self.assertEqual(len(store.completed), 2)
            def resumed(text):
                calls.append(text)
                return {**dict.fromkeys(FEATURES, 0.0), "status": "ok"}
            extract_pending(source, store, resumed, checkpoint_every=1)
            self.assertEqual(calls, ["0", "1", "2", "2", "3"])
            self.assertEqual(len(store.read()), 4)
            with self.assertRaises(ValueError):
                FeatureStore(directory, {"revision": "changed"})
            with store.parts[0].open("ab") as handle:
                handle.write(b"corruption")
            with self.assertRaises(ValueError):
                FeatureStore(directory, {"revision": "fixed"})

    def test_snapshot_uses_requested_language_in_keys_and_metadata(self):
        frame = snapshot_frame(
            [{"content": "package main", "membership": "member"}],
            "train", "Go",
        )
        self.assertEqual(frame.loc[0, "sample_key"], "Go:train:00000000")
        self.assertEqual(frame.loc[0, "language"], "Go")

    def test_masking_duplicate_policy_and_group_folds(self):
        frame = synthetic_frame()
        duplicate = frame.iloc[0].copy()
        duplicate["sample_key"] = "train-duplicate"
        frame = pd.concat([frame, duplicate.to_frame().T], ignore_index=True)
        frame.y = frame.y.astype(float)
        overlap_index = frame.index[frame.split == "validation"][0]
        frame.loc[overlap_index, "content_sha256"] = frame.iloc[0].content_sha256
        train, validation = split_for_analysis(frame)
        self.assertEqual((validation.metric_status == "masked_label").sum(), 4)
        self.assertEqual((validation.metric_status == "overlaps_train").sum(), 1)
        self.assertEqual(duplicate_report(frame)["validation_rows_overlapping_train"], 1)
        for fit, heldout in make_folds(train, 3, 42):
            self.assertFalse(set(train.iloc[fit].content_sha256) & set(train.iloc[heldout].content_sha256))
        frame.loc[overlap_index, "y"] = 1
        with self.assertRaises(ValueError):
            split_for_analysis(frame)

    def test_visible_validation_duplicate_after_masked_copy_is_not_lost(self):
        frame = synthetic_frame()
        masked = frame[(frame.split == "validation") & frame.y.isna()].index[0]
        visible = frame[(frame.split == "validation") & frame.y.notna()].index[0]
        frame.loc[visible, "content_sha256"] = frame.loc[masked, "content_sha256"]
        # Put the masked copy first to exercise the metric eligibility policy.
        frame = pd.concat([frame.loc[[masked]], frame.drop(index=masked)], ignore_index=True)
        _, validation = split_for_analysis(frame)
        visible_row = validation[validation.sample_key == synthetic_frame().loc[visible, "sample_key"]]
        self.assertEqual(visible_row.iloc[0].metric_status, "included")

    def test_hard_failures_are_checkpointed_before_stopping(self):
        source = snapshot_frame([{"content": str(i), "membership": "member"} for i in range(4)], "train")
        with tempfile.TemporaryDirectory(dir=ROOT / "verification") as directory:
            store = FeatureStore(directory, {"fixture": True})
            def failing(text):
                return {**dict.fromkeys(FEATURES, np.nan), "status": "oom", "error": "fixture OOM"}
            with self.assertRaisesRegex(RuntimeError, "Repeated extraction failures"):
                extract_pending(source, store, failing, checkpoint_every=100, max_failures=2)
            self.assertEqual(len(FeatureStore(directory, {"fixture": True}).read()), 2)

    def test_cluster_script_resolves_parent_and_skips_extraction_in_analysis_mode(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "verification") as directory:
            root = Path(directory)
            binaries = root / "bin"
            binaries.mkdir()
            for name in ("python", "srun"):
                path = binaries / name
                path.write_text('#!/bin/bash\nprintf "%s " "' + name + '" "$@" >> "$M2_COMMAND_LOG"\nprintf "\\n" >> "$M2_COMMAND_LOG"\n')
                path.chmod(0o755)
            venv = root / "venv" / "bin"
            venv.mkdir(parents=True)
            (venv / "activate").write_text(":\n")
            settings = {
                "PATH": str(binaries) + os.pathsep + os.environ["PATH"],
                "PC_CODE_ROOT": str(ROOT.parent), "PC_VENV_PATH": str(venv.parent),
                "PC_OUTPUT_PATH": str(root / "output"), "PC_HF_HOME": str(root / "cache"),
                "PC_ANALYSIS_PATH": str(root / "analysis"), "PC_ANALYSIS_ONLY": "1", "PC_RUN_ABLATIONS": "1",
                "SLURM_JOB_ID": "offline-script-fixture", "M2_COMMAND_LOG": str(root / "commands.log"),
            }
            result = subprocess.run(["bash", str(ROOT / "run_python.batch")], env={**os.environ, **settings},
                                    capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            commands = (root / "commands.log").read_text()
            self.assertIn(str(ROOT / "analyze_python.py"), commands)
            self.assertIn("--ablations", commands)
            self.assertNotIn("extract_python.py", commands)
            self.assertIn("--run-dir " + str(root / "output"), commands)

    def test_paired_bootstrap_and_orientation(self):
        y = np.array([0, 1] * 10)
        result = metric_bootstrap(y, {"full": y, "reversed": 1 - y}, samples=20)
        self.assertEqual(result.iloc[0].roc_auc, 1)
        self.assertEqual(result.iloc[0]["tpr_at_fpr_0.01"], 1)
        self.assertEqual(result.iloc[1].paired_difference_ci_high, -1)

    def test_default_full_train_validation_has_no_internal_split(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "verification") as directory:
            output = Path(directory)
            def diagnostics(train, path):
                path.mkdir(parents=True)
            with patch("analyze_python.make_folds", side_effect=AssertionError("No internal split")), \
                 patch("analyze_python.cross_validate", side_effect=AssertionError("No CV")), \
                 patch("analyze_python.inspect_signals", side_effect=diagnostics), threadpool_limits(limits=1):
                run_analysis(synthetic_frame(), output, bootstrap=10, permutation_repeats=1, ablations=True)
            assignment = pd.read_parquet(output / "fold_assignments.parquet")
            self.assertTrue((assignment.fold == -1).all())
            metrics = pd.read_csv(output / "validation_metrics.csv")
            self.assertIn("ablation_without_gradient", set(metrics.method))
            self.assertTrue((output / "diagnostics/validation_permutation_importance.csv").exists())

    def test_custom_signal_subsets_cannot_include_metadata(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "verification") as directory:
            config = Path(directory) / "subsets.json"
            write_json(config, {"drop_one": {"exclude": ["loss_512"]}, "single": {"include": ["gnorm"]}})
            subsets = custom_ablation_sets(config)
            self.assertEqual(len(subsets["drop_one"]), 56)
            self.assertEqual(subsets["single"], ("gnorm",))
            write_json(config, {"leak": {"include": ["membership"]}})
            with self.assertRaisesRegex(ValueError, "unknown"):
                custom_ablation_sets(config)

    def test_end_to_end_saved_features_analysis_and_all_ablations(self):
        # Retain this test's artifacts for inspection, clearly separate from real experiment data.
        root = Path(tempfile.mkdtemp(prefix="offline-", dir=ROOT / "verification"))
        frame = synthetic_frame()
        manifest = {
            "requested": {"fixture": True}, "model_commit": "synthetic-fixture", "dataset_commit": "synthetic-fixture",
            "dataset_files": {"train": {"selected_rows": 100}, "validation": {"selected_rows": 32}},
            "environment": {"fixture": True}, "complete": True,
        }
        identity = {k: v for k, v in manifest.items() if k != "complete"}
        FeatureStore(root / "features", identity).append(frame.to_dict("records"))
        write_json(root / "extraction.json", manifest)
        write_json(root / "custom.json", {"drop_one": {"exclude": ["loss_512"]}})
        with threadpool_limits(limits=1):
            analyze_main(["--run-dir", str(root), "--folds", "3", "--threads", "1", "--bootstrap", "20",
                          "--permutation-repeats", "1", "--ablations", "--ablation-config", str(root / "custom.json"),
                          "--validation-shortlist", "full,without_gradient,prefix_512_no_gradient",
                          "--reduce-features", "--feature-budgets", "3,5", "--inner-folds", "2",
                          "--reduction-exclude", "gnorm", "--analyze-timing"])
        output = root / "analysis"
        predictions = pd.read_parquet(output / "validation_predictions.parquet")
        self.assertEqual(len(predictions), 32)
        self.assertEqual((predictions.metric_status == "masked_label").sum(), 4)
        self.assertTrue(predictions.full.notna().all())
        self.assertEqual(len(pd.read_csv(output / "ablation_cv.csv")), len(ablation_sets()) + 1)
        self.assertEqual(len(pd.read_csv(output / "diagnostics" / "single_signal_auc.csv")), 57)
        self.assertTrue((output / "diagnostics" / "signal_distributions.pdf").stat().st_size > 1000)
        reduction = pd.read_csv(output / "reduction_nested_cv.csv")
        self.assertEqual(set(reduction.method),
                         {"full", "without_gradient", "prefix_512_no_gradient", "compact_3", "compact_5"})
        self.assertTrue((reduction.pooled_oof_auc >= 0).all())
        reduction_config = json.loads((output / "reduction.json").read_text())
        self.assertEqual(len(reduction_config["final_feature_sets"]["compact_3"]), 3)
        self.assertEqual(reduction_config["selection_scope"],
                         "training rows only; validation labels were not used")
        self.assertEqual(reduction_config["excluded_features"], ["gnorm"])
        self.assertTrue(all("gnorm" not in columns for name, columns in
                            reduction_config["final_feature_sets"].items()
                            if name.startswith("compact_")))
        timing = pd.read_csv(output / "timing_cv.csv")
        self.assertEqual(set(timing.method),
                         {"raw_extraction_time", "length_adjusted_extraction_time", "token_length"})
        self.assertTrue((output / "timing_oof_predictions.parquet").exists())
        saved = joblib_load(output / "models" / "full.joblib")
        validation = frame[frame.split == "validation"]
        replayed = saved["model"].predict_proba(prepare(validation, saved["columns"])[0])[:, 1]
        np.testing.assert_allclose(replayed, predictions.full)
        with self.assertRaises(SystemExit):
            analyze_main(["--run-dir", str(root)])
        print(f"\nRetained SYNTHETIC smoke artifacts: {output}")


def joblib_load(path):
    import joblib
    return joblib.load(path)


if __name__ == "__main__":
    unittest.main()
