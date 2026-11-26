import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from weighted_activation_probe import (
    ActivationFeatureExtractor,
    ContentSplit,
    PythonSyntaxWeighter,
    WeightedProbeArtifact,
    WeightedActivationScorer,
    choose_candidate_layers,
    fit_weighted_probes,
    make_content_disjoint_split,
    pool_activation_features,
)
from train_weighted_activation_probe import load_labeled_split


class PythonSyntaxWeightingTests(unittest.TestCase):
    def test_tree_sitter_prioritizes_file_specific_python_regions(self):
        source = (
            "def calculate_customer_balance(order_total):\n"
            "    # TODO: preserve the legacy adjustment\n"
            "    message = 'a deliberately long customer-facing string'\n"
            "    return order_total\n"
        )

        weights = PythonSyntaxWeighter().character_weights(source)

        comment = source.index("# TODO")
        string = source.index("'a deliberately")
        long_identifier = source.index("calculate_customer_balance")
        keyword = source.index("def")

        self.assertEqual(weights[comment], 10.0)
        self.assertEqual(weights[string], 5.0)
        self.assertEqual(weights[long_identifier], 3.0)
        self.assertEqual(weights[keyword], 0.1)

    def test_token_weights_use_the_strongest_character_and_ignore_special_tokens(self):
        source = "value = 1  # TODO: café\n"
        offsets = [(0, 5), (6, 7), (8, 9), (9, 9), (11, len(source) - 1)]

        weights = PythonSyntaxWeighter().token_weights(source, offsets)

        np.testing.assert_allclose(weights, [1.0, 0.1, 0.1, 0.0, 10.0])


class ActivationPoolingTests(unittest.TestCase):
    def test_pooling_excludes_padding_and_keeps_plain_and_weighted_signals(self):
        hidden = torch.tensor([[[1.0], [3.0], [100.0]]])
        attention_mask = torch.tensor([[1, 1, 0]])
        token_weights = torch.tensor([[1.0, 3.0, 10.0]])

        features = pool_activation_features(hidden, attention_mask, token_weights)

        torch.testing.assert_close(features, torch.tensor([[2.0, 2.5]]))

    def test_low_precision_activations_are_accumulated_in_float32(self):
        hidden = torch.tensor([[[1.0], [3.0]]], dtype=torch.bfloat16)
        attention_mask = torch.tensor([[1, 1]])
        token_weights = torch.tensor([[1.0, 3.0]])

        features = pool_activation_features(hidden, attention_mask, token_weights)

        self.assertEqual(features.dtype, torch.float32)


class _FakeTokenizer:
    def __call__(self, text, **_kwargs):
        return {
            "input_ids": torch.tensor([[ord(char) % 17 for char in text]]),
            "attention_mask": torch.ones((1, len(text)), dtype=torch.long),
            "offset_mapping": torch.tensor(
                [[[index, index + 1] for index in range(len(text))]]
            ),
        }


class _AddLayer(torch.nn.Module):
    def __init__(self, amount):
        super().__init__()
        self.amount = amount

    def forward(self, hidden):
        return hidden + self.amount


class _FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(17, 2)
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([_AddLayer(1.0), _AddLayer(2.0)])

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, attention_mask=None, **_kwargs):
        hidden = self.embedding(input_ids)
        for layer in self.model.layers:
            hidden = layer(hidden)
        return hidden


class ActivationExtractionTests(unittest.TestCase):
    def test_extractor_returns_combined_features_for_selected_layers(self):
        torch.manual_seed(4)
        extractor = ActivationFeatureExtractor(
            model=_FakeModel(),
            tokenizer=_FakeTokenizer(),
            layer_indices=[0, 1],
            max_length=64,
        )

        features = extractor.extract(["x = 1  # TODO: retain this\n"])

        self.assertEqual(set(features), {0, 1})
        self.assertEqual(features[0].shape, (1, 4))
        self.assertFalse(np.allclose(features[0][:, :2], features[0][:, 2:]))

    def test_candidate_layers_cover_the_model_depth(self):
        layers = choose_candidate_layers(num_layers=30, count=8)

        self.assertEqual(layers[0], 0)
        self.assertEqual(layers[-1], 29)
        self.assertEqual(len(layers), 8)
        self.assertEqual(len(set(layers)), 8)


class ProbeDataSplitTests(unittest.TestCase):
    def test_split_is_stratified_deterministic_and_content_disjoint(self):
        texts = ["n0", "n1", "n2", "n3", "m0", "m1", "m2", "m3", "m0"]
        labels = [0, 0, 0, 0, 1, 1, 1, 1, 1]

        split = make_content_disjoint_split(
            texts,
            labels,
            validation_fraction=0.25,
            selection_fraction=0.25,
            seed=7,
        )
        repeated = make_content_disjoint_split(
            texts,
            labels,
            validation_fraction=0.25,
            selection_fraction=0.25,
            seed=7,
        )

        self.assertEqual(split, repeated)
        self.assertEqual(len(split.fit_indices), 4)
        self.assertEqual(len(split.validation_indices), 2)
        self.assertEqual(len(split.selection_indices), 2)
        self.assertEqual(split.dropped_indices, (8,))
        self.assertEqual({labels[i] for i in split.selection_indices}, {0, 1})
        self.assertTrue(
            {texts[i] for i in split.fit_indices}.isdisjoint(
                {texts[i] for i in split.validation_indices}
            )
        )
        self.assertTrue(
            {texts[i] for i in split.validation_indices}.isdisjoint(
                {texts[i] for i in split.selection_indices}
            )
        )


class ExperimentRevisionTests(unittest.TestCase):
    def test_dataset_loader_uses_the_pinned_revision(self):
        frame = pd.DataFrame(
            {
                "sample_id": ["n", "m"],
                "content": ["x = 0", "x = 1"],
                "membership": ["non-member", "member"],
            }
        )

        with patch("train_weighted_activation_probe.load_dataset") as loader:
            loader.return_value.to_pandas.return_value = frame
            loaded = load_labeled_split("dataset/id", "dataset-commit", "train")

        loader.assert_called_once_with(
            "dataset/id", "Python", split="train", revision="dataset-commit"
        )
        self.assertEqual(len(loaded), 2)


class LinearProbeTests(unittest.TestCase):
    def test_training_selects_the_best_layer_and_orients_member_scores_upward(self):
        labels = np.array([0, 0, 0, 1, 1, 1])
        features = {
            0: np.zeros((6, 2)),
            1: np.column_stack((labels, labels * 2)).astype(float),
        }
        split = ContentSplit(
            fit_indices=(0, 3),
            validation_indices=(1, 4),
            selection_indices=(2, 5),
            dropped_indices=(),
        )

        artifact = fit_weighted_probes(
            features,
            labels,
            split,
            model_id="synthetic/model",
            model_revision="model-commit",
            dataset_id="synthetic/dataset",
            dataset_revision="dataset-commit",
            max_length=64,
            top_k=1,
            seed=11,
        )
        scores = artifact.predict_scores(features)

        self.assertEqual(artifact.selected_layers, (1,))
        self.assertEqual(artifact.layer_regularization[1], 0.01)
        self.assertEqual(artifact.layer_validation_auc[1], 1.0)
        self.assertGreater(scores[labels == 1].min(), scores[labels == 0].max())

    def test_artifact_round_trip_preserves_scores_and_metadata(self):
        labels = np.array([0, 0, 0, 1, 1, 1])
        features = {3: np.array([[0.0], [0.1], [0.2], [0.8], [0.9], [1.0]])}
        split = ContentSplit((0, 3), (1, 4), (2, 5), ())
        artifact = fit_weighted_probes(
            features,
            labels,
            split,
            model_id="synthetic/model",
            model_revision="model-commit",
            dataset_id="synthetic/dataset",
            dataset_revision="dataset-commit",
            max_length=32,
            top_k=1,
        )

        with TemporaryDirectory() as directory:
            path = Path(directory) / "probe.joblib"
            artifact.save(path)
            loaded = WeightedProbeArtifact.load(path)

        self.assertEqual(loaded.model_id, "synthetic/model")
        self.assertEqual(loaded.model_revision, "model-commit")
        self.assertEqual(loaded.dataset_revision, "dataset-commit")
        self.assertEqual(loaded.weight_config["comment"], 10.0)
        np.testing.assert_allclose(
            loaded.predict_scores(features), artifact.predict_scores(features)
        )


class CompetitionScorerTests(unittest.TestCase):
    def test_scorer_exposes_a_one_text_membership_score(self):
        model = _FakeModel()
        tokenizer = _FakeTokenizer()
        extractor = ActivationFeatureExtractor(model, tokenizer, [1], max_length=64)
        training_texts = [
            "x = 0\n",
            "y = 0\n",
            "z = 0\n",
            "# TODO: private member zero\nx = 1\n",
            "# TODO: private member one\ny = 1\n",
            "# TODO: private member two\nz = 1\n",
        ]
        labels = np.array([0, 0, 0, 1, 1, 1])
        features = extractor.extract(training_texts)
        artifact = fit_weighted_probes(
            features,
            labels,
            ContentSplit((0, 3), (1, 4), (2, 5), ()),
            model_id="synthetic/model",
            model_revision="model-commit",
            dataset_id="synthetic/dataset",
            dataset_revision="dataset-commit",
            max_length=64,
            top_k=1,
        )
        scorer = WeightedActivationScorer(model, tokenizer, artifact)

        score = scorer.score("# TODO: private candidate\nz = 1\n")

        self.assertIsInstance(score, float)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)


if __name__ == "__main__":
    unittest.main()
