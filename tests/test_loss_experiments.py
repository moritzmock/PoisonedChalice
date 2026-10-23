import unittest

from loss_baseline import evaluate_continuous_scores, loss_to_membership_score
from loss_threshold import calibrate_threshold, evaluate_threshold


class ContinuousLossEvaluationTests(unittest.TestCase):
    def test_loss_is_negated_so_higher_scores_mean_more_likely_member(self):
        self.assertEqual(loss_to_membership_score(2.5), -2.5)

    def test_perfect_ranking_has_unit_auc(self):
        metrics = evaluate_continuous_scores(
            labels=[0, 0, 1, 1],
            scores=[-4.0, -3.0, -2.0, -1.0],
        )

        self.assertEqual(metrics["n_samples"], 4)
        self.assertEqual(metrics["n_members"], 2)
        self.assertEqual(metrics["n_non_members"], 2)
        self.assertAlmostEqual(metrics["roc_auc"], 1.0)


class ThresholdCalibrationTests(unittest.TestCase):
    def test_calibrated_threshold_respects_target_false_positive_rate(self):
        non_member_scores = list(range(100))

        threshold = calibrate_threshold(non_member_scores, target_fpr=0.01)
        observed_fpr = sum(score >= threshold for score in non_member_scores) / 100

        self.assertEqual(threshold, 99.0)
        self.assertLessEqual(observed_fpr, 0.01)

    def test_threshold_metrics_use_higher_scores_as_members(self):
        metrics = evaluate_threshold(
            labels=[0, 0, 1, 1],
            scores=[-4.0, -1.0, -2.0, 0.0],
            threshold=-1.5,
        )

        self.assertEqual(metrics["true_negatives"], 1)
        self.assertEqual(metrics["false_positives"], 1)
        self.assertEqual(metrics["false_negatives"], 1)
        self.assertEqual(metrics["true_positives"], 1)
        self.assertAlmostEqual(metrics["false_positive_rate"], 0.5)
        self.assertAlmostEqual(metrics["true_positive_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
