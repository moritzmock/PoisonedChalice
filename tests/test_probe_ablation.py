import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

from weighted_activation_probe import ContentSplit, NgramTokenWeighter, NgramWeightConfig
from weighted_activation_probe.ablation import (
    cross_fitted_linear_layer_scores,
    fit_dynamic_gate,
    fit_neural_probe_ensemble,
    fit_static_stacker,
    ngram_metadata_features,
)


class StaticStackerTests(unittest.TestCase):
    def test_learns_from_layer_scores_and_predicts_held_out_rows(self):
        labels = np.array([0, 0, 0, 1, 1, 1])
        train_scores = np.array(
            [
                [0.1, 0.8],
                [0.2, 0.7],
                [0.3, 0.6],
                [0.7, 0.4],
                [0.8, 0.3],
                [0.9, 0.2],
            ]
        )
        evaluation_scores = np.array(
            [[0.15, 0.75], [0.25, 0.65], [0.75, 0.35], [0.85, 0.25]]
        )

        predictions = fit_static_stacker(
            train_scores, labels, evaluation_scores, seed=7
        )

        self.assertEqual(predictions.shape, (4,))
        self.assertGreater(
            roc_auc_score([0, 0, 1, 1], predictions), 0.99
        )


class MetadataTests(unittest.TestCase):
    def test_reports_directional_ngram_coverage(self):
        class Tokenizer:
            def __call__(self, text, **_kwargs):
                return {"input_ids": [int(value) for value in text.split()]}

        weighter = NgramTokenWeighter(
            NgramWeightConfig(min_n=2, max_n=2),
            member_weights={(1, 2): 8.0},
            non_member_weights={(3, 4): 7.0},
        )

        features = ngram_metadata_features(
            ["1 2 9", "3 4 9"], Tokenizer(), weighter, max_length=8
        )

        self.assertEqual(features.shape, (2, 7))
        self.assertGreater(features[0, 1], features[0, 2])
        self.assertGreater(features[1, 2], features[1, 1])


class DynamicGateTests(unittest.TestCase):
    def test_uses_metadata_to_choose_different_layers_per_sample(self):
        base_rows = np.array(
            [
                [0.1, 0.9], [0.9, 0.1],
                [0.9, 0.1], [0.1, 0.9],
            ]
        )
        layer_scores = np.tile(base_rows, (8, 1))
        labels = np.tile([0, 1, 0, 1], 8)
        metadata = np.tile([[0.0], [0.0], [1.0], [1.0]], (8, 1))

        predictions, weights = fit_dynamic_gate(
            layer_scores,
            labels,
            layer_scores,
            training_metadata=metadata,
            evaluation_metadata=metadata,
            seed=3,
            epochs=500,
        )

        self.assertGreater(roc_auc_score(labels, predictions), 0.99)
        self.assertGreater(weights[0, 0], weights[0, 1])
        self.assertGreater(weights[2, 1], weights[2, 0])


class CrossFittingTests(unittest.TestCase):
    def test_returns_out_of_fold_training_and_evaluation_layer_scores(self):
        labels = np.array([0] * 10 + [1] * 10)
        signal = labels.astype(float)[:, None]
        features = {
            2: np.hstack((signal, np.arange(20)[:, None] / 100)),
            5: np.hstack((signal * 2, np.ones((20, 1)))),
        }
        evaluation = {
            2: np.array([[0.0, 0.1], [1.0, 0.2]]),
            5: np.array([[0.0, 1.0], [2.0, 1.0]]),
        }

        oof, final = cross_fitted_linear_layer_scores(
            features,
            labels,
            train_indices=tuple(range(20)),
            evaluation_features_by_layer=evaluation,
            layers=(2, 5),
            regularization={2: 1.0, 5: 1.0},
            folds=5,
            seed=4,
        )

        self.assertEqual(oof.shape, (20, 2))
        self.assertEqual(final.shape, (2, 2))
        self.assertTrue(np.all((oof > 0) & (oof < 1)))


class NeuralProbeTests(unittest.TestCase):
    def test_direct_mlp_trains_and_selects_layers_without_evaluation_labels(self):
        rng = np.random.default_rng(5)
        labels = np.array([0] * 15 + [1] * 15)
        signal = labels[:, None] * 2 - 1
        features = {
            0: np.hstack((signal, rng.normal(scale=0.1, size=(30, 3)))),
            1: rng.normal(size=(30, 4)),
        }
        evaluation = {
            0: np.array([[-1, 0, 0, 0], [1, 0, 0, 0]], dtype=float),
            1: np.zeros((2, 4), dtype=float),
        }
        split = ContentSplit(
            fit_indices=tuple(list(range(10)) + list(range(15, 25))),
            validation_indices=tuple(list(range(10, 12)) + list(range(25, 27))),
            selection_indices=tuple(list(range(12, 15)) + list(range(27, 30))),
            dropped_indices=(),
        )

        scores, selected, _selection_auc = fit_neural_probe_ensemble(
            features,
            labels,
            split,
            evaluation,
            kind="direct-mlp",
            top_k=1,
            seed=5,
            epochs=80,
            device="cpu",
        )

        self.assertEqual(selected, (0,))
        self.assertLess(scores[0], scores[1])

    def test_low_rank_residual_combines_linear_and_nonlinear_paths(self):
        rng = np.random.default_rng(9)
        labels = np.array([0] * 15 + [1] * 15)
        signal = labels.astype(float)[:, None] * 2 - 1
        features = {
            0: np.hstack((signal, rng.normal(scale=0.1, size=(30, 5)))),
        }
        evaluation = {
            0: np.array(
                [[-1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]], dtype=float
            )
        }
        split = ContentSplit(
            fit_indices=tuple(list(range(10)) + list(range(15, 25))),
            validation_indices=tuple(list(range(10, 12)) + list(range(25, 27))),
            selection_indices=tuple(list(range(12, 15)) + list(range(27, 30))),
            dropped_indices=(),
        )

        scores, selected, _selection_auc = fit_neural_probe_ensemble(
            features,
            labels,
            split,
            evaluation,
            kind="low-rank-residual",
            top_k=1,
            seed=9,
            epochs=80,
            device="cpu",
        )

        self.assertEqual(selected, (0,))
        self.assertLess(scores[0], scores[1])


if __name__ == "__main__":
    unittest.main()
