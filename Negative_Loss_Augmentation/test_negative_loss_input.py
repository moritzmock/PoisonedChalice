import unittest
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from Negative_Loss_Augmentation.negative_loss_input import (
    A_SCORE_COLUMN,
    add_a_score,
    align_a_scores,
    augment_m1_features,
    m2_feature_columns,
    m3_input_prefix,
)
from Negative_Loss_Augmentation.prepare_inputs import prepare_split
from Negative_Loss_Augmentation.extract_loss import mean_next_token_loss


class NegativeLossInputTests(unittest.TestCase):
    def test_add_a_score_is_negative_starcoder_loss(self):
        frame = pd.DataFrame({"sample_key": ["a", "b"], "loss": [1.5, 0.25]})

        augmented = add_a_score(frame)

        np.testing.assert_allclose(augmented[A_SCORE_COLUMN], [-1.5, -0.25])
        self.assertNotIn(A_SCORE_COLUMN, frame.columns)

    def test_align_a_scores_uses_sample_keys_not_row_order(self):
        rows = pd.DataFrame({"sample_key": ["a", "b"], "content": ["A", "B"]})
        losses = pd.DataFrame({"sample_key": ["b", "a"], "loss": [2.0, 1.0]})

        augmented = align_a_scores(rows, losses)

        np.testing.assert_allclose(augmented[A_SCORE_COLUMN], [-1.0, -2.0])

    def test_prepare_split_materializes_inputs_for_all_three_approaches(self):
        rows = pd.DataFrame({
            "sample_key": ["a", "b"], "content": ["A", "B"],
            "membership": ["member", "non-member"],
        })
        features = pd.DataFrame({
            "sample_key": ["b", "a"], "loss": [2.0, 1.0],
            "mink20_1024": [-3.0, -4.0],
        })
        with tempfile.TemporaryDirectory() as folder:
            written = prepare_split(rows, features, Path(folder), "train")
            m1 = pd.read_parquet(written["m1"])
            m2 = pd.read_parquet(written["m2"])
            m3 = pd.read_parquet(written["m3"])

        self.assertEqual(list(m1.columns), ["sample_key", A_SCORE_COLUMN])
        self.assertIn("mink20_1024", m2.columns)
        self.assertIn("content", m3.columns)
        for frame in (m1, m2, m3):
            np.testing.assert_allclose(frame[A_SCORE_COLUMN], [-1.0, -2.0])

    def test_m1_appends_a_score_without_losing_fractional_values(self):
        features = {3: np.array([[1, 2], [3, 4]], dtype=np.int64)}

        augmented = augment_m1_features(features, [-0.25, -1.5])

        np.testing.assert_allclose(augmented[3][:, -1], [-0.25, -1.5])
        self.assertEqual(augmented[3].shape, (2, 3))

    def test_m2_contract_names_a_score_as_an_explicit_predictor(self):
        self.assertEqual(
            m2_feature_columns(("loss_1024", "mink20_1024")),
            ("loss_1024", "mink20_1024", A_SCORE_COLUMN),
        )

    def test_fixed_prefix_loss_requires_an_explicit_override(self):
        frame = pd.DataFrame({"sample_key": ["a"], "loss_1024": [1.5]})

        with self.assertRaisesRegex(ValueError, "loss"):
            add_a_score(frame)
        augmented = add_a_score(frame, loss_column="loss_1024")

        np.testing.assert_allclose(augmented[A_SCORE_COLUMN], [-1.5])

    def test_m3_prompt_identifies_a_score_and_its_direction(self):
        prefix = m3_input_prefix(-1.25, language="Go")

        self.assertIn("A (bigcode/starcoder2-3b) negative-loss score: -1.250000", prefix)
        self.assertIn("Go source:", prefix)

    def test_full_available_loss_uses_every_returned_next_token_position(self):
        import torch

        logits = torch.tensor([
            [[4.0, 0.0], [0.0, 4.0], [4.0, 0.0]],
        ])
        input_ids = torch.tensor([[0, 0, 1, 0]])

        loss, scored_tokens = mean_next_token_loss(logits, input_ids)

        expected = torch.nn.functional.cross_entropy(
            logits[0], input_ids[0, 1:]
        ).item()
        self.assertAlmostEqual(loss, expected)
        self.assertEqual(scored_tokens, 3)


if __name__ == "__main__":
    unittest.main()
