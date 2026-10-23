import unittest

import torch

from min_k_loss import min_k_log_probability, token_log_probabilities_from_logits
from reference_loss import reference_normalized_score


class MinKLossTests(unittest.TestCase):
    def test_min_k_uses_only_the_least_likely_tokens(self):
        score, count = min_k_log_probability([-1.0, -5.0, -2.0, -3.0], 50.0)

        self.assertEqual(count, 2)
        self.assertAlmostEqual(score, -4.0)

    def test_min_k_keeps_at_least_one_token(self):
        score, count = min_k_log_probability([-4.0, -1.0], 1.0)

        self.assertEqual(count, 1)
        self.assertAlmostEqual(score, -4.0)

    def test_token_log_probabilities_are_shifted_for_next_token_prediction(self):
        logits = torch.tensor(
            [[[3.0, 0.0], [0.0, 3.0], [3.0, 0.0]]], dtype=torch.float32
        )
        input_ids = torch.tensor([[0, 0, 1]])

        actual = token_log_probabilities_from_logits(logits, input_ids)
        expected = torch.log_softmax(logits[:, :-1, :], dim=-1).gather(
            -1, input_ids[:, 1:].unsqueeze(-1)
        ).squeeze(-1)

        torch.testing.assert_close(actual, expected)


class ReferenceLossTests(unittest.TestCase):
    def test_reference_normalization_rewards_target_specific_confidence(self):
        self.assertAlmostEqual(reference_normalized_score(1.0, 2.5), 1.5)
        self.assertGreater(
            reference_normalized_score(1.0, 2.5),
            reference_normalized_score(2.0, 2.5),
        )


if __name__ == "__main__":
    unittest.main()
