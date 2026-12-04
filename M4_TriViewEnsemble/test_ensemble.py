import io
import unittest
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from M4_TriViewEnsemble.ensemble import (
    EmpiricalCDF, build_comparisons, evaluate_scores, expert_correlations,
    fit_oof_calibrators,
)
from M4_TriViewEnsemble.adapters import load_saved_experts
from M4_TriViewEnsemble.compare_saved import main as compare_saved_main
from M4_TriViewEnsemble.compare_oof import main as compare_oof_main
from M4_TriViewEnsemble.multilanguage import (
    LANGUAGES, M3_VARIANTS, PRIMARY_M3_VARIANT, build_language_comparisons,
    aggregate_language_studies, fit_language_fusions, load_language_experts,
    run_language_study,
)


class EnsembleTests(unittest.TestCase):
    def test_multilanguage_study_contract_uses_all_public_languages_and_best_m3(self):
        self.assertEqual(LANGUAGES, ("Go", "Java", "Python", "Ruby", "Rust"))
        self.assertEqual(PRIMARY_M3_VARIANT, "lora_head_tail_1024_all_linear")

    def test_cluster_array_runs_every_language_and_every_ablation_layer(self):
        root = Path(__file__).parent
        array = (root / "run_multilanguage_ablation.batch").read_text()
        aggregate = (root / "aggregate_multilanguage_ablation.batch").read_text()
        self.assertIn("#SBATCH --array=0-4%5", array)
        self.assertIn('LANGUAGES=(Go Java Python Ruby Rust)', array)
        self.assertIn("--ablations", array)
        self.assertIn('M3_LORA/ablation_study.py', array)
        self.assertIn('--language "$PC_LANGUAGE"', array)
        self.assertIn("multilanguage language", array)
        self.assertIn("multilanguage aggregate", aggregate)

    def test_multilanguage_experts_align_by_sample_id_with_every_m3_ablation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ids = ["a", "b", "masked"]
            pd.DataFrame({
                "sample_id": ids, "membership": ["non-member", "member", None],
                "score_equal_mean": [0.1, 0.8, 0.4],
            }).to_csv(root / "m1.csv", index=False)
            pd.DataFrame({
                "sample_id": ids[::-1], "y": [np.nan, 1, 0],
                "full": [0.5, 0.7, 0.2],
            }).to_csv(root / "m2.csv", index=False)
            m3 = pd.DataFrame({
                "sample_id": ["b", "masked", "a"],
                "membership": ["member", "masked", "non-member"],
                **{name: [0.9, 0.5, 0.1] for name in M3_VARIANTS},
            })
            m3.to_csv(root / "m3.csv", index=False)
            aligned = load_language_experts(
                "Go", root / "m1.csv", root / "m2.csv", root / "m3.csv"
            )
        self.assertEqual(aligned.sample_key.tolist(), ["Go:a", "Go:b", "Go:masked"])
        self.assertEqual(aligned.label.tolist()[:2], [0.0, 1.0])
        self.assertTrue(np.isnan(aligned.label.iloc[2]))
        self.assertEqual(set(M3_VARIANTS) - set(aligned.columns), set())

    def test_language_comparison_contains_leave_one_out_and_all_m3_substitutions(self):
        frame = pd.DataFrame({
            "sample_key": ["Go:a", "Go:b", "Go:c", "Go:d"],
            "language": ["Go"] * 4, "label": [0, 0, 1, 1],
            "m1": [0.1, 0.4, 0.6, 0.9], "m2": [0.2, 0.3, 0.8, 0.7],
            **{name: [0.4, 0.2, 0.7, 0.8] for name in M3_VARIANTS},
        })
        result = build_language_comparisons(frame)
        for variant in M3_VARIANTS:
            self.assertIn(f"pair_m1_{variant}", result)
            self.assertIn(f"pair_m2_{variant}", result)
            self.assertIn(f"triple_m1_m2_{variant}", result)
        self.assertIn("pair_m1_m2__without_m3", result)
        primary = f"triple_m1_m2_{PRIMARY_M3_VARIANT}"
        np.testing.assert_allclose(
            result[primary],
            result[["m1", "m2", PRIMARY_M3_VARIANT]].mean(axis=1),
        )

    def test_training_calibration_adds_learned_counterpart_for_every_mean_fusion(self):
        rng = np.random.default_rng(9)
        labels = np.tile([0, 1], 30)
        calibration = pd.DataFrame({
            "sample_key": [f"train:{index}" for index in range(len(labels))],
            "language": ["Go"] * len(labels), "label": labels,
            "m1": labels + rng.normal(0, 0.7, len(labels)),
            "m2": labels + rng.normal(0, 0.8, len(labels)),
            **{
                name: labels + rng.normal(0, 0.9, len(labels))
                for name in M3_VARIANTS
            },
        })
        evaluation = calibration.iloc[:6].copy()
        evaluation["sample_key"] = [f"eval:{index}" for index in range(6)]
        learned, manifest = fit_language_fusions(
            calibration, evaluation, seed=3, c_values=(0.1, 1.0),
        )
        mean_methods = {
            "pair_m1_m2__without_m3",
            *{
                f"{prefix}_{variant}"
                for variant in M3_VARIANTS
                for prefix in ("pair_m1", "pair_m2", "triple_m1_m2")
            },
        }
        self.assertEqual(set(learned), {f"{name}__linear" for name in mean_methods})
        self.assertEqual(set(manifest), set(learned))
        self.assertTrue(all(len(values) == len(evaluation) for values in learned.values()))

    def test_language_study_writes_visible_metrics_and_masked_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ids = ["n0", "n1", "m0", "m1", "hidden"]
            labels = [0, 0, 1, 1, np.nan]
            memberships = ["non-member", "non-member", "member", "member", None]
            pd.DataFrame({
                "sample_id": ids, "membership": memberships,
                "score": [0.1, 0.2, 0.8, 0.9, 0.5],
            }).to_csv(root / "m1.csv", index=False)
            pd.DataFrame({
                "sample_id": ids, "y": labels, "full": [0.2, 0.1, 0.9, 0.8, 0.5],
            }).to_csv(root / "m2.csv", index=False)
            pd.DataFrame({
                "sample_id": ids,
                "membership": [value or "masked" for value in memberships],
                **{name: [0.1, 0.3, 0.7, 0.9, 0.5] for name in M3_VARIANTS},
            }).to_csv(root / "m3.csv", index=False)
            output = root / "output"
            metrics = run_language_study(
                "Ruby", root / "m1.csv", root / "m2.csv", root / "m3.csv",
                output, bootstrap=10, seed=7,
            )
            predictions = pd.read_parquet(output / "comparison_predictions.parquet")
            manifest_exists = (output / "comparison.json").is_file()
        self.assertEqual(len(predictions), 5)
        self.assertEqual(int(predictions.label.isna().sum()), 1)
        self.assertTrue((metrics.n == 4).all())
        self.assertTrue(manifest_exists)

    def test_language_study_writes_training_fitted_linear_ablation_outputs(self):
        rng = np.random.default_rng(17)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)

            def write_experts(prefix, count, masked=0):
                labels = np.tile([0, 1], count // 2).astype(float)
                if masked:
                    labels[-masked:] = np.nan
                ids = [f"{prefix}-{index}" for index in range(count)]
                signal = np.nan_to_num(labels, nan=0.5)
                memberships = [
                    "member" if value == 1 else "non-member" if value == 0 else None
                    for value in labels
                ]
                paths = []
                m1 = pd.DataFrame({
                    "sample_id": ids, "membership": memberships,
                    "score": signal + rng.normal(0, 0.4, count),
                })
                m2 = pd.DataFrame({
                    "sample_id": ids, "y": labels,
                    "full": signal + rng.normal(0, 0.5, count),
                })
                m3 = pd.DataFrame({
                    "sample_id": ids,
                    "membership": [value or "masked" for value in memberships],
                    **{
                        name: signal + rng.normal(0, 0.6, count)
                        for name in M3_VARIANTS
                    },
                })
                for name, frame in (("m1", m1), ("m2", m2), ("m3", m3)):
                    path = root / f"{prefix}_{name}.csv"
                    frame.to_csv(path, index=False)
                    paths.append(path)
                return paths

            validation = write_experts("validation", 10, masked=2)
            calibration = write_experts("calibration", 20)
            output = root / "output"
            run_language_study(
                "Go", *validation, output,
                calibration_paths=calibration, bootstrap=5, seed=4,
            )
            predictions = pd.read_parquet(output / "comparison_predictions.parquet")
            manifest = pd.read_json(output / "comparison.json", typ="series")
        linear = [column for column in predictions if column.endswith("__linear")]
        self.assertEqual(len(linear), 1 + 3 * len(M3_VARIANTS))
        self.assertEqual(set(manifest["learned_fusions"]), set(linear))

    def test_aggregation_reports_pooled_and_macro_results_for_all_languages(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            inputs = root / "languages"
            for language in LANGUAGES:
                frame = pd.DataFrame({
                    "sample_key": [f"{language}:{i}" for i in range(4)],
                    "language": [language] * 4, "label": [0, 0, 1, 1],
                    "m1": [0.1, 0.3, 0.7, 0.9],
                    "m2": [0.2, 0.4, 0.8, 0.6],
                    **{name: [0.3, 0.2, 0.8, 0.7] for name in M3_VARIANTS},
                })
                predictions = build_language_comparisons(frame)
                metrics = evaluate_scores(
                    predictions.drop(columns="language"), reference="m1",
                    bootstrap=5, seed=3,
                )
                destination = inputs / language / "comparison"
                destination.mkdir(parents=True)
                predictions.to_parquet(destination / "comparison_predictions.parquet")
                metrics.to_csv(destination / "comparison_metrics.csv", index=False)
            output = root / "aggregate"
            pooled, macro = aggregate_language_studies(
                inputs, output, bootstrap=10, seed=5
            )
            summary_exists = (output / "summary.json").is_file()
        self.assertTrue((pooled.n == 20).all())
        self.assertTrue((macro.language_count == 5).all())
        self.assertTrue(summary_exists)

    def test_builds_all_predeclared_expert_and_fusion_scores(self):
        frame = pd.DataFrame({
            "sample_key": ["a", "b", "c", "d"],
            "label": [0, 0, 1, 1],
            "m1": [0.1, 0.4, 0.6, 0.9],
            "m2": [0.2, 0.3, 0.8, 0.7],
            "m2_forward20": [0.3, 0.1, 0.9, 0.6],
            "m3": [0.4, 0.2, 0.7, 0.8],
        })
        result = build_comparisons(frame, calibration="batch_rank")
        self.assertEqual(set(result.columns) - {"sample_key", "label"}, {
            "m1", "m2", "m2_forward20", "m3",
            "pair_m1_m2__without_m3", "pair_m1_m3__without_m2",
            "pair_m2_m3__without_m1", "triple_m1_m2_m3",
            "triple_m1_m2forward20_m3",
        })
        expected = result[["m1", "m2", "m3"]].mean(axis=1)
        np.testing.assert_allclose(result["triple_m1_m2_m3"], expected)

    def test_training_ecdf_is_fitted_without_evaluation_values(self):
        calibrator = EmpiricalCDF().fit([0.0, 1.0, 2.0, 3.0])
        first = calibrator.transform([-10.0, 0.5, 10.0])
        second = calibrator.transform([-10.0, 0.5, 10_000.0])
        np.testing.assert_allclose(first[:2], second[:2])
        self.assertTrue(np.all((first > 0) & (first < 1)))

    def test_auc_is_stable_after_comparison_csv_round_trip(self):
        rows = 500
        frame = pd.DataFrame({
            "sample_key": [f"sample-{index}" for index in range(rows)],
            "label": np.tile([0, 1], rows // 2),
            "m1": np.arange(rows),
            "m2": np.roll(np.arange(rows), 1),
            "m2_forward20": np.roll(np.arange(rows), 2),
            "m3": np.arange(rows)[::-1],
        })
        scores = build_comparisons(frame, calibration="batch_rank")
        restored = pd.read_csv(io.StringIO(scores.to_csv(index=False)))
        for method in scores.columns.difference(["sample_key", "label"]):
            self.assertEqual(
                roc_auc_score(scores.label, scores[method]),
                roc_auc_score(restored.label, restored[method]),
            )

    def test_oof_calibrators_cover_every_expert_and_reject_in_sample_flags(self):
        oof = pd.DataFrame({
            "sample_key": list("abcd"), "label": [0, 0, 1, 1],
            "is_out_of_fold": [True] * 4,
            "m1": [0.1, 0.2, 0.8, 0.9], "m2": [0.2, 0.1, 0.9, 0.8],
            "m2_forward20": [0.3, 0.2, 0.7, 0.6], "m3": [0.4, 0.3, 0.6, 0.7],
        })
        calibrators = fit_oof_calibrators(oof)
        self.assertEqual(set(calibrators), {"m1", "m2", "m2_forward20", "m3"})
        invalid = oof.copy()
        invalid.loc[0, "is_out_of_fold"] = False
        with self.assertRaisesRegex(ValueError, "out-of-fold"):
            fit_oof_calibrators(invalid)

    def test_saved_adapters_align_by_sample_id_and_audit_dropped_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pd.DataFrame({
                "sample_id": ["b", "a"], "membership": ["member", "non-member"],
                "score_equal_mean": [0.8, 0.1],
            }).to_csv(root / "m1.csv", index=False)
            pd.DataFrame({
                "sample_id": ["a", "b", "c"], "y": [0, 1, np.nan],
                "probe_52": [0.2, 0.7, 0.4],
            }).to_csv(root / "m2.csv", index=False)
            pd.DataFrame({
                "sample_id": ["a", "b", "c"], "forward_20": [0.3, 0.6, 0.5],
            }).to_csv(root / "m2f.csv", index=False)
            pd.DataFrame({
                "sample_id": ["c", "b", "a"], "label_visible": [np.nan, 1, 0],
                "p_member": [0.5, 0.9, 0.1],
            }).to_csv(root / "m3.csv", index=False)
            aligned, audit = load_saved_experts(
                root / "m1.csv", root / "m2.csv", root / "m2f.csv", root / "m3.csv")
        self.assertEqual(aligned.sample_key.tolist(), ["a", "b"])
        self.assertEqual(aligned.label.tolist(), [0, 1])
        self.assertEqual(audit["aligned_rows"], 2)
        self.assertEqual(audit["source_rows"], {"m1": 2, "m2": 3, "m2_forward20": 3, "m3": 3})

    def test_saved_adapters_preserve_rows_with_consistently_masked_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ids = ["negative", "positive", "masked"]
            pd.DataFrame({
                "sample_id": ids, "membership": ["non-member", "member", None],
                "score": [0.1, 0.9, 0.5],
            }).to_csv(root / "m1.csv", index=False)
            pd.DataFrame({
                "sample_id": ids, "y": [0, 1, np.nan], "probe_52": [0.2, 0.8, 0.5],
            }).to_csv(root / "m2.csv", index=False)
            pd.DataFrame({
                "sample_id": ids, "forward_20": [0.3, 0.7, 0.5],
            }).to_csv(root / "m2f.csv", index=False)
            pd.DataFrame({
                "sample_id": ids, "label_visible": [0, 1, np.nan],
                "p_member": [0.25, 0.75, 0.5],
            }).to_csv(root / "m3.csv", index=False)
            aligned, audit = load_saved_experts(
                root / "m1.csv", root / "m2.csv", root / "m2f.csv", root / "m3.csv")
        self.assertEqual(len(aligned), 3)
        self.assertEqual(int(aligned.label.isna().sum()), 1)
        self.assertEqual(audit["visible_label_rows"], 2)
        self.assertEqual(audit["masked_label_rows"], 1)

    def test_saved_comparison_scores_masked_rows_but_metrics_use_visible_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ids = ["n0", "n1", "m0", "m1", "masked"]
            labels = [0, 0, 1, 1, np.nan]
            memberships = ["non-member", "non-member", "member", "member", None]
            pd.DataFrame({
                "sample_id": ids, "membership": memberships,
                "score": [0.1, 0.2, 0.8, 0.9, 0.5],
            }).to_csv(root / "m1.csv", index=False)
            pd.DataFrame({
                "sample_id": ids, "y": labels,
                "probe_52": [0.2, 0.1, 0.9, 0.8, 0.5],
            }).to_csv(root / "m2.csv", index=False)
            pd.DataFrame({
                "sample_id": ids, "forward_20": [0.1, 0.3, 0.7, 0.9, 0.5],
            }).to_csv(root / "m2f.csv", index=False)
            pd.DataFrame({
                "sample_id": ids, "label_visible": labels,
                "p_member": [0.3, 0.2, 0.8, 0.7, 0.5],
            }).to_csv(root / "m3.csv", index=False)
            output = root / "output"
            compare_saved_main([
                "--m1", str(root / "m1.csv"), "--m2", str(root / "m2.csv"),
                "--m2-forward20", str(root / "m2f.csv"), "--m3", str(root / "m3.csv"),
                "--output-dir", str(output), "--bootstrap", "20",
            ])
            manifest = pd.read_json(output / "comparison.json", typ="series")
            predictions = pd.read_parquet(output / "comparison_predictions.parquet")
            metrics = pd.read_csv(output / "comparison_metrics.csv")
        self.assertEqual(len(predictions), 5)
        self.assertEqual(int(predictions.label.isna().sum()), 1)
        self.assertTrue((metrics.n == 4).all())
        self.assertEqual(manifest["prediction_rows"], 5)
        self.assertEqual(manifest["visible_evaluation_rows"], 4)
        self.assertEqual(manifest["masked_prediction_rows"], 1)

    def test_metrics_are_paired_to_m1_and_correlations_use_raw_experts(self):
        frame = pd.DataFrame({
            "sample_key": list("abcdefgh"), "label": [0, 0, 0, 0, 1, 1, 1, 1],
            "m1": [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9],
            "m2": [0.2, 0.1, 0.4, 0.3, 0.8, 0.6, 0.9, 0.7],
            "m2_forward20": [0.1, 0.3, 0.2, 0.4, 0.9, 0.7, 0.6, 0.8],
            "m3": [0.3, 0.2, 0.1, 0.4, 0.7, 0.9, 0.8, 0.6],
        })
        scores = build_comparisons(frame, calibration="batch_rank")
        metrics = evaluate_scores(scores, reference="m1", bootstrap=25, seed=7)
        self.assertEqual(set(metrics.method), set(scores.columns) - {"sample_key", "label"})
        reference = metrics[metrics.method == "m1"].iloc[0]
        self.assertEqual(reference.auc_difference_vs_reference, 0.0)
        self.assertEqual(reference.paired_difference_ci_low, 0.0)
        correlations = expert_correlations(frame)
        self.assertEqual(correlations.index.tolist(), ["m1", "m2", "m2_forward20", "m3"])
        self.assertTrue(np.allclose(np.diag(correlations), 1.0))

    def test_saved_comparison_command_writes_complete_auditable_bundle(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ids = [f"s{i}" for i in range(8)]
            labels = [0, 0, 0, 0, 1, 1, 1, 1]
            pd.DataFrame({
                "sample_id": ids, "membership": ["member" if y else "non-member" for y in labels],
                "score_equal_mean": np.linspace(0.1, 0.9, 8),
            }).to_csv(root / "m1.csv", index=False)
            pd.DataFrame({
                "sample_id": ids, "y": labels, "probe_52": np.linspace(0.2, 0.8, 8),
            }).to_csv(root / "m2.csv", index=False)
            pd.DataFrame({
                "sample_id": ids, "forward_20": np.linspace(0.15, 0.85, 8),
            }).to_csv(root / "m2f.csv", index=False)
            pd.DataFrame({
                "sample_id": ids, "label_visible": labels, "p_member": np.linspace(0.25, 0.75, 8),
            }).to_csv(root / "m3.csv", index=False)
            output = root / "output"
            compare_saved_main([
                "--m1", str(root / "m1.csv"), "--m2", str(root / "m2.csv"),
                "--m2-forward20", str(root / "m2f.csv"), "--m3", str(root / "m3.csv"),
                "--output-dir", str(output), "--bootstrap", "20",
            ])
            manifest = pd.read_json(output / "comparison.json", typ="series")
            metrics = pd.read_csv(output / "comparison_metrics.csv")
            predictions = pd.read_parquet(output / "comparison_predictions.parquet")
        self.assertEqual(manifest["calibration"], "batch_rank")
        self.assertTrue(manifest["exploratory"])
        self.assertIn("triple_m1_m2_m3", set(metrics.method))
        self.assertEqual(len(predictions), 8)

    def test_oof_command_uses_training_calibrators_and_preserves_masked_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            oof = pd.DataFrame({
                "sample_key": [f"t{i}" for i in range(8)], "label": [0] * 4 + [1] * 4,
                "is_out_of_fold": [True] * 8,
                "m1": np.linspace(0.1, 0.9, 8), "m2": np.linspace(0.2, 0.8, 8),
                "m2_forward20": np.linspace(0.15, 0.85, 8), "m3": np.linspace(0.25, 0.75, 8),
            })
            evaluation = pd.DataFrame({
                "sample_key": ["e0", "e1", "e2", "e3", "masked"],
                "label": [0, 0, 1, 1, np.nan],
                "m1": [0.1, 0.2, 0.8, 0.9, 0.5], "m2": [0.2, 0.1, 0.9, 0.8, 0.5],
                "m2_forward20": [0.1, 0.3, 0.7, 0.9, 0.5], "m3": [0.3, 0.2, 0.8, 0.7, 0.5],
            })
            oof.to_parquet(root / "oof.parquet", index=False)
            evaluation.to_parquet(root / "evaluation.parquet", index=False)
            output = root / "output"
            compare_oof_main([
                "--oof", str(root / "oof.parquet"), "--evaluation", str(root / "evaluation.parquet"),
                "--output-dir", str(output), "--bootstrap", "20",
            ])
            manifest = pd.read_json(output / "comparison.json", typ="series")
            predictions = pd.read_parquet(output / "comparison_predictions.parquet")
            metrics = pd.read_csv(output / "comparison_metrics.csv")
        self.assertEqual(manifest["calibration"], "training_oof_ecdf")
        self.assertFalse(manifest["exploratory_by_design"])
        self.assertEqual(len(predictions), 5)
        self.assertTrue(predictions.loc[predictions.sample_key == "masked", "label"].isna().all())
        self.assertTrue((metrics.n == 4).all())


if __name__ == "__main__":
    unittest.main()
