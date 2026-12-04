import unittest
import tempfile
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import ablation_study as subject


class AblationStudyTests(unittest.TestCase):
    def test_cluster_batch_uses_the_m2_dataset_snapshot(self):
        batch = Path(__file__).with_name("run_ablation_study.batch").read_text()
        self.assertIn('PC_INPUT_PATH=', batch)
        self.assertIn('--input-dir "$PC_INPUT_PATH"', batch)

    def test_predeclared_variant_matrix_covers_code_model_and_combined_attacks(self):
        names = [variant.name for variant in subject.variant_specs()]
        self.assertEqual(
            names,
            [
                "lora_head_1024_qv",
                "lora_head_tail_1024_qv",
                "lora_head_tail_2048_qv",
                "lora_head_tail_1024_all_linear",
                "lora_head_tail_1024_m2_score",
            ],
        )

    def test_predeclared_cpu_baselines_cover_style_and_target_model_signals(self):
        self.assertEqual(
            subject.baseline_names(),
            (
                "length_logistic",
                "char_ngram_logistic",
                "m2_loss",
                "m2_min_k20",
                "m2_min_kpp20",
                "m2_full",
            ),
        )

    def test_ranking_metrics_include_low_false_positive_operating_points(self):
        metrics = subject.ranking_metrics(
            np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])
        )
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertEqual(metrics["average_precision"], 1.0)
        self.assertEqual(metrics["tpr_at_fpr_0_05"], 1.0)

    def test_stratified_bootstrap_reports_zero_reference_difference(self):
        labels = np.array([0, 0, 0, 1, 1, 1])
        scores = np.array([0.1, 0.3, 0.2, 0.7, 0.9, 0.8])
        result = subject.bootstrap_auc_comparison(
            labels, {"reference": scores}, reference="reference",
            samples=50, seed=7,
        )["reference"]
        self.assertEqual(result["auc_difference_vs_reference"], 0.0)
        self.assertEqual(result["difference_ci_low"], 0.0)
        self.assertEqual(result["difference_ci_high"], 0.0)

    def test_code_baselines_return_probabilities_for_each_validation_file(self):
        train_content = [
            "def alpha(): return 1", "def beta(): return 0",
            "class MemberStyle: pass", "# unrelated\nprint('x')",
        ]
        predictions = subject.fit_code_baselines(
            train_content, np.array([1, 0, 1, 0]),
            ["def gamma(): return 2", "print('held out')"], seed=11,
        )
        self.assertEqual(set(predictions), {"length_logistic", "char_ngram_logistic"})
        self.assertTrue(all(values.shape == (2,) for values in predictions.values()))
        self.assertTrue(all(np.isfinite(values).all() for values in predictions.values()))

    def test_m2_baselines_align_to_validation_sample_keys(self):
        validation = [
            {"sample_key": "a"},
            {"sample_key": "b"},
        ]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pd.DataFrame({
                "sample_key": ["b", "a"],
                "loss": [0.2, 0.1],
                "min_k20": [0.4, 0.3],
                "min_kpp20": [0.6, 0.5],
                "full": [0.8, 0.7],
            }).to_parquet(root / "validation_predictions.parquet")
            predictions = subject.load_m2_baselines(validation, root)
        np.testing.assert_array_equal(predictions["m2_loss"], [0.1, 0.2])
        np.testing.assert_array_equal(predictions["m2_full"], [0.7, 0.8])

    def test_m2_baselines_use_training_oof_and_feature_shards_for_calibration_rows(self):
        validation = [{"sample_key": "train-b"}, {"sample_key": "train-a"}]
        with tempfile.TemporaryDirectory() as folder:
            language = Path(folder)
            analysis = language / "m2_analysis"
            features = language / "m2_extraction" / "features"
            analysis.mkdir()
            features.mkdir(parents=True)
            pd.DataFrame({
                "sample_key": ["train-a", "train-b"],
                "ablation_full": [0.7, 0.8],
            }).to_parquet(analysis / "training_oof_predictions.parquet")
            pd.DataFrame({
                "sample_key": ["train-a", "train-b"],
                "loss_1024": [2.0, 3.0],
                "mink20_1024": [-1.0, -2.0],
                "minkpp20_1024": [0.4, 0.5],
            }).to_parquet(features / "part-000000.parquet")
            pd.DataFrame({
                "sample_key": ["public-validation"], "loss": [0.0],
                "min_k20": [0.0], "min_kpp20": [0.0], "full": [0.0],
            }).to_parquet(analysis / "validation_predictions.parquet")
            predictions = subject.load_m2_baselines(validation, analysis)
        np.testing.assert_array_equal(predictions["m2_loss"], [-3.0, -2.0])
        np.testing.assert_array_equal(predictions["m2_min_k20"], [-2.0, -1.0])
        np.testing.assert_array_equal(predictions["m2_min_kpp20"], [0.5, 0.4])
        np.testing.assert_array_equal(predictions["m2_full"], [0.8, 0.7])

    def test_baseline_cache_rejects_missing_methods(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cache.npz"
            np.savez_compressed(path, length_logistic=np.array([0.1, 0.2]))
            with self.assertRaisesRegex(ValueError, "missing methods"):
                subject.load_baseline_cache(path, expected_rows=2)

    def test_combined_variant_command_uses_out_of_fold_train_scores(self):
        variant = subject.variant_specs()[-1]
        args = SimpleNamespace(
            python="python", script=Path("membership_lora.py"),
            output_dir=Path("results"), input_dir=Path("data"),
            cache_dir=Path("cache"), m2_analysis_dir=Path("m2"),
            language="Go",
            seed=2027, epochs=3.0, batch_size=8,
            eval_batch_size=16, gradient_accumulation_steps=2,
            dtype="bfloat16",
        )
        command = subject.variant_command(variant, args)
        self.assertIn("m2/training_oof_predictions.parquet", " ".join(command))
        self.assertIn("--aux-train-column gbm_depth3_length", " ".join(command))
        self.assertIn("--language Go", " ".join(command))

    def test_cpu_only_study_writes_six_matched_baseline_results(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / "data"
            m2 = root / "m2"
            output = root / "output"
            data.mkdir()
            m2.mkdir()
            def record(key, sample_id, membership, content):
                return {
                    "sample_key": key, "sample_id": sample_id,
                    "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
                    "membership": membership, "content": content,
                }

            train = pd.DataFrame([
                record(f"train-{i}", f"t{i}",
                       "member" if i % 2 else "non-member",
                       f"def train_{i}():\n    return {i}\n")
                for i in range(8)
            ])
            validation = pd.DataFrame([
                record("val-0", "v0", "member", "def member(): return True"),
                record("val-1", "v1", "non-member", "def outsider(): return False"),
                record("val-2", "v2", None, "print('masked')"),
            ])
            train.to_parquet(data / "train.parquet")
            validation.to_parquet(data / "validation.parquet")
            pd.DataFrame({
                "sample_key": train.sample_key,
                "gbm_depth3_length": np.linspace(0.1, 0.9, len(train)),
            }).to_parquet(m2 / "training_oof_predictions.parquet")
            pd.DataFrame({
                "sample_key": validation.sample_key,
                "loss": [0.8, 0.2, 0.5], "min_k20": [0.8, 0.2, 0.5],
                "min_kpp20": [0.8, 0.2, 0.5], "full": [0.8, 0.2, 0.5],
            }).to_parquet(m2 / "validation_predictions.parquet")
            args = SimpleNamespace(
                input_dir=data, dataset_id="unused", dataset_revision="unused",
                language="Python",
                cache_dir=root / "cache", m2_analysis_dir=m2, output_dir=output,
                bootstrap_samples=20, seed=7, epochs=1.0, batch_size=2,
                eval_batch_size=2, gradient_accumulation_steps=1,
                dtype="float32", skip_lora=True,
            )
            rows = subject.run_study(args)
            status = __import__("json").loads((output / "status.json").read_text())
        self.assertEqual(len(rows), 6)
        self.assertEqual(status["stage"], "complete")


if __name__ == "__main__":
    unittest.main()
