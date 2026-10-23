import unittest

import numpy as np

from loss_ablation import (
    evaluate_scores,
    k_label,
    paired_bootstrap_auc,
    parse_k_percentages,
    standardization_parameters,
    z_score,
)
from min_k_loss import min_k_log_probability


class AblationConfigurationTests(unittest.TestCase):
    def test_k_values_are_unique_and_sorted(self):
        self.assertEqual(parse_k_percentages("20,5,10,20"), (5.0, 10.0, 20.0))

    def test_k_labels_are_column_safe(self):
        self.assertEqual(k_label(2.5), "2p5")

    def test_min_k_100_percent_equals_the_all_token_mean(self):
        values = [-1.0, -5.0, -2.0, -3.0]
        score, count = min_k_log_probability(values, 100.0)

        self.assertEqual(count, len(values))
        self.assertAlmostEqual(score, float(np.mean(values)))


class LowFalsePositiveMetricTests(unittest.TestCase):
    def test_evaluation_uses_best_roc_point_inside_fpr_budget(self):
        labels = [0] * 100 + [1] * 4
        scores = list(range(100)) + [101, 102, 103, 104]

        metrics = evaluate_scores(labels, scores, target_fpr=0.01)

        self.assertAlmostEqual(metrics["roc_auc"], 1.0)
        self.assertLessEqual(metrics["realized_fpr"], 0.01)
        self.assertAlmostEqual(metrics["tpr_at_target_fpr"], 1.0)


class StatisticalComparisonTests(unittest.TestCase):
    def test_standardization_uses_supplied_training_parameters(self):
        mean, standard_deviation = standardization_parameters([1.0, 2.0, 3.0])
        transformed = z_score([1.0, 2.0, 3.0], mean, standard_deviation)

        self.assertAlmostEqual(float(transformed.mean()), 0.0)
        self.assertAlmostEqual(float(transformed.std()), 1.0)

    def test_paired_bootstrap_detects_a_clear_auc_gain(self):
        labels = np.array([0] * 20 + [1] * 20)
        baseline = np.zeros(40)
        candidate = np.array([0.0] * 20 + [1.0] * 20)

        intervals = paired_bootstrap_auc(
            labels, baseline, candidate, n_bootstraps=50, seed=42
        )

        self.assertAlmostEqual(intervals["auc_ci_low"], 1.0)
        self.assertGreater(intervals["auc_gain_ci_low"], 0.0)


if __name__ == "__main__":
    unittest.main()
