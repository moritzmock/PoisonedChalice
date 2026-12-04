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
    NgramWeightConfig,
    PythonSyntaxWeighter,
    WeightedProbeArtifact,
    WeightedActivationScorer,
    choose_candidate_layers,
    fit_weighted_probes,
    fit_ngram_weighter,
    make_content_disjoint_split,
    pool_activation_features,
)
from train_weighted_activation_probe import (
    build_token_weighter,
    load_labeled_split,
    parse_args,
    select_evaluation_rows,
)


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

    def test_pooling_preserves_two_directional_weight_channels(self):
        hidden = torch.tensor([[[1.0], [3.0], [5.0]]])
        attention_mask = torch.tensor([[1, 1, 1]])
        token_weights = torch.tensor(
            [[
                [3.0, 1.0],
                [1.0, 1.0],
                [1.0, 3.0],
            ]]
        )

        features = pool_activation_features(hidden, attention_mask, token_weights)

        torch.testing.assert_close(features, torch.tensor([[3.0, 2.2, 3.8]]))


class NgramWeightingTests(unittest.TestCase):
    def test_fit_produces_directional_weights_for_exact_token_windows(self):
        tokenizer = _FakeTokenizer()
        texts = ["abx", "aby", "abz", "cdx", "cdy", "cdz"]
        labels = [1, 1, 1, 0, 0, 0]

        weighter = fit_ngram_weighter(
            texts,
            labels,
            tokenizer,
            config=NgramWeightConfig(
                min_n=2,
                max_n=2,
                min_documents=2,
                min_documents_per_class=0,
                max_features_per_class=10,
                exclude_provenance=False,
            ),
            max_length=16,
        )
        member_ids = tokenizer("abq")["input_ids"][0].tolist()
        non_member_ids = tokenizer("cdq")["input_ids"][0].tolist()

        member_weights = weighter.weights_for_token_ids(member_ids)
        non_member_weights = weighter.weights_for_token_ids(non_member_ids)

        self.assertEqual(member_weights.shape, (3, 2))
        self.assertGreater(member_weights[0, 0], member_weights[0, 1])
        self.assertGreater(non_member_weights[0, 1], non_member_weights[0, 0])

    def test_code_mode_excludes_license_provenance_windows(self):
        class WordTokenizer:
            vocabulary = {"Apache": 1, "License": 2, "from": 3, ".": 4,
                          "plain": 5, "code": 6}
            reverse = {value: key for key, value in vocabulary.items()}

            def __call__(self, text, **_kwargs):
                return {"input_ids": [self.vocabulary[word] for word in text.split()]}

            def decode(self, token_ids, **_kwargs):
                return " ".join(self.reverse[token_id] for token_id in token_ids)

        tokenizer = WordTokenizer()
        weighter = fit_ngram_weighter(
            ["Apache License from .", "Apache License from .",
             "plain code", "plain code"],
            [1, 1, 0, 0],
            tokenizer,
            config=NgramWeightConfig(
                min_n=2,
                max_n=2,
                min_documents=2,
                min_documents_per_class=0,
                exclude_provenance=True,
            ),
            max_length=16,
        )

        self.assertNotIn((1, 2), weighter.member_weights)
        self.assertIn((3, 4), weighter.member_weights)


class _FakeTokenizer:
    def __call__(self, text, **_kwargs):
        return {
            "input_ids": torch.tensor([[ord(char) % 17 for char in text]]),
            "attention_mask": torch.ones((1, len(text)), dtype=torch.long),
            "offset_mapping": torch.tensor(
                [[[index, index + 1] for index in range(len(text))]]
            ),
        }

    def decode(self, token_ids, **_kwargs):
        return " ".join(str(token_id) for token_id in token_ids)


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

    def test_extractor_passes_token_ids_to_directional_ngram_weighter(self):
        tokenizer = _FakeTokenizer()
        weighter = fit_ngram_weighter(
            ["abx", "aby", "abz", "cdx", "cdy", "cdz"],
            [1, 1, 1, 0, 0, 0],
            tokenizer,
            config=NgramWeightConfig(
                min_n=2,
                max_n=2,
                min_documents=2,
                min_documents_per_class=0,
                exclude_provenance=True,
            ),
            max_length=64,
        )
        extractor = ActivationFeatureExtractor(
            model=_FakeModel(),
            tokenizer=tokenizer,
            layer_indices=[1],
            max_length=64,
            weighter=weighter,
        )

        features = extractor.extract(["abq"])

        self.assertEqual(features[1].shape, (1, 6))


class ProbeDataSplitTests(unittest.TestCase):
    def test_full_validation_mode_keeps_every_visible_row_without_balancing(self):
        frame = pd.DataFrame({
            "label": [0, 0, 0, 1, 1, pd.NA], "content": list("abcdef")})
        selected = select_evaluation_rows(frame, per_class=2, seed=42, all_visible=True)
        self.assertEqual(selected.content.tolist(), list("abcde"))

    def test_all_rows_mode_keeps_visible_and_masked_evaluation_rows(self):
        frame = pd.DataFrame({
            "label": [0, 1, pd.NA], "content": ["negative", "positive", "masked"]})
        selected = select_evaluation_rows(
            frame, per_class=2, seed=42, all_visible=False, all_rows=True)
        self.assertEqual(selected.content.tolist(), ["negative", "positive", "masked"])
        self.assertEqual(int(selected.label.isna().sum()), 1)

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
    def test_training_defaults_to_code_oriented_ngram_weights(self):
        with patch("sys.argv", ["train_weighted_activation_probe.py"]):
            args = parse_args()

        self.assertEqual(args.weighting_mode, "code-ngrams")

    def test_training_accepts_every_public_language_configuration(self):
        for language in ("Go", "Java", "Python", "Ruby", "Rust"):
            with patch(
                "sys.argv", ["train_weighted_activation_probe.py", "--language", language]
            ):
                self.assertEqual(parse_args().language, language)

    def test_dataset_loader_uses_requested_language(self):
        frame = pd.DataFrame(
            {
                "sample_id": ["n", "m"],
                "content": ["package a", "package b"],
                "membership": ["non-member", "member"],
            }
        )
        with patch("train_weighted_activation_probe.load_dataset") as loader:
            loader.return_value.to_pandas.return_value = frame
            load_labeled_split(
                "dataset/id", "dataset-commit", "train", language="Go"
            )

        loader.assert_called_once_with(
            "dataset/id", "Go", split="train", revision="dataset-commit"
        )

    def test_snapshot_loader_rejects_another_language(self):
        frame = pd.DataFrame(
            {
                "sample_id": ["n", "m"],
                "content": ["x = 0", "x = 1"],
                "membership": ["non-member", "member"],
                "language": ["Python", "Python"],
            }
        )
        with TemporaryDirectory() as directory:
            frame.to_parquet(Path(directory) / "train.parquet", index=False)
            with self.assertRaisesRegex(ValueError, "snapshot language mismatch"):
                load_labeled_split(
                    "dataset/id", "dataset-commit", "train",
                    input_dir=Path(directory), language="Go",
                )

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

    def test_dataset_loader_can_preserve_masked_evaluation_rows(self):
        frame = pd.DataFrame({
            "sample_id": ["n", "m", "hidden"],
            "content": ["x = 0", "x = 1", "x = 2"],
            "membership": ["non-member", "member", None],
        })
        with patch("train_weighted_activation_probe.load_dataset") as loader:
            loader.return_value.to_pandas.return_value = frame
            loaded = load_labeled_split(
                "dataset/id", "dataset-commit", "validation", include_masked=True)
        self.assertEqual(len(loaded), 3)
        self.assertEqual(int(loaded.label.isna().sum()), 1)

    def test_dataset_loader_accepts_local_parquet_splits(self):
        frame = pd.DataFrame({
            "sample_id": ["n", "m"], "content": ["x = 0", "x = 1"],
            "membership": ["non-member", "member"],
        })
        with TemporaryDirectory() as folder:
            frame.to_parquet(Path(folder) / "train.parquet", index=False)
            loaded = load_labeled_split(
                "unused", "unused", "train", input_dir=Path(folder))
        self.assertEqual(loaded.sample_id.tolist(), ["n", "m"])

    def test_ngram_discovery_uses_only_probe_fit_rows(self):
        class RecordingTokenizer(_FakeTokenizer):
            def __init__(self):
                self.seen = []

            def __call__(self, text, **kwargs):
                self.seen.append(text)
                return super().__call__(text, **kwargs)

        tokenizer = RecordingTokenizer()
        texts = ["fit-member", "validation-member", "selection-member",
                 "fit-nonmember", "validation-nonmember", "selection-nonmember"]

        build_token_weighter(
            texts,
            [1, 1, 1, 0, 0, 0],
            fit_indices=(0, 3),
            tokenizer=tokenizer,
            weighting_mode="code-ngrams",
            max_length=64,
            min_n=1,
            max_n=2,
            min_documents=1,
            min_documents_per_class=0,
            max_features_per_class=20,
        )

        self.assertEqual(tokenizer.seen, ["fit-member", "fit-nonmember"])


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

    def test_artifact_round_trip_preserves_ngram_scoring_configuration(self):
        tokenizer = _FakeTokenizer()
        model = _FakeModel()
        texts = ["abx", "aby", "abz", "cdx", "cdy", "cdz"]
        labels = np.array([1, 1, 1, 0, 0, 0])
        weighter = fit_ngram_weighter(
            texts,
            labels,
            tokenizer,
            config=NgramWeightConfig(
                min_n=2,
                max_n=2,
                min_documents=2,
                min_documents_per_class=0,
                exclude_provenance=True,
            ),
            max_length=64,
        )
        features = ActivationFeatureExtractor(
            model, tokenizer, [1], max_length=64, weighter=weighter
        ).extract(texts)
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
            token_weighter=weighter,
        )

        with TemporaryDirectory() as directory:
            path = Path(directory) / "ngram-probe.joblib"
            artifact.save(path)
            loaded = WeightedProbeArtifact.load(path)

        score = WeightedActivationScorer(model, tokenizer, loaded).score("abq")

        self.assertEqual(loaded.weighting_mode, "code-ngrams")
        self.assertIsNotNone(loaded.token_weighter)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)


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
