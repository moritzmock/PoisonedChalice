import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from LSC import membership_lora as subject


class Rows:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def row(split, index, membership, content=None):
    text = content or f"def function_{split}_{index}(): return {index}"
    return {
        "sample_key": f"Python:{split}:{index:08d}",
        "sample_id": f"{split}-{index}",
        "row": index,
        "content": text,
        "membership": membership,
    }


class MembershipLoraTests(unittest.TestCase):
    def setUp(self):
        self.train = Rows([
            row("train", 0, "member"), row("train", 1, "non-member")
        ])
        self.validation = Rows([
            row("validation", 0, "member"),
            row("validation", 1, "non-member"),
            row("validation", 2, None),
        ])

    def test_validate_splits_accepts_visible_and_masked_validation(self):
        manifest = subject.validate_splits(self.train, self.validation)
        self.assertEqual(manifest["rows"], {"train": 2, "validation": 3})
        self.assertEqual(
            manifest["label_counts"]["validation"],
            {"member": 1, "non-member": 1, "masked": 1},
        )
        self.assertEqual(len(manifest["ordered_content_hashes_sha256"]["train"]), 64)

    def test_validate_splits_rejects_cross_split_overlap(self):
        validation = Rows([
            row("validation", 0, "member", self.train[0]["content"]),
            row("validation", 1, "non-member"),
        ])
        with self.assertRaisesRegex(ValueError, "overlap"):
            subject.validate_splits(self.train, validation)

    def test_validate_splits_rejects_stale_stored_content_hash(self):
        train = Rows([
            {**self.train[0], "content_sha256": "0" * 64},
            self.train[1],
        ])
        with self.assertRaisesRegex(ValueError, "content hash"):
            subject.validate_splits(train, self.validation)

    def test_measurements(self):
        metrics = subject.measurements([0, 1], [0.1, 0.9])
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertEqual(metrics["balanced_accuracy_at_0_5"], 1.0)
        self.assertEqual(metrics["confusion_matrix_at_0_5"], [[1, 0], [0, 1]])

    def test_probabilities_are_stable_and_normalized(self):
        probabilities = subject.probabilities_from_logits(
            np.array([[1000.0, 1001.0], [-1001.0, -1000.0]])
        )
        np.testing.assert_allclose(probabilities.sum(axis=1), [1.0, 1.0])
        self.assertTrue(np.isfinite(probabilities).all())

    def test_warmup_argument_supports_transformers_4_and_5(self):
        class Version4Arguments:
            def __init__(self, warmup_ratio=0.0):
                pass

        class Version5Arguments:
            def __init__(self, warmup_steps=0.0):
                pass

        self.assertEqual(
            subject.warmup_kwargs(Version4Arguments, 0.05),
            {"warmup_ratio": 0.05},
        )
        self.assertEqual(
            subject.warmup_kwargs(Version5Arguments, 0.05),
            {"warmup_steps": 0.05},
        )

    def test_head_tail_truncation_preserves_both_ends_within_budget(self):
        token_ids = subject.truncate_token_ids(
            prefix_ids=[1, 2],
            code_ids=list(range(10, 20)),
            max_length=8,
            strategy="head-tail",
        )
        self.assertEqual(token_ids, [1, 2, 10, 11, 12, 17, 18, 19])

    def test_auxiliary_score_is_explicitly_identified_in_detector_input(self):
        text = subject.make_input("print('hello')", auxiliary_score=0.125)
        self.assertIn("target-model attack score: 0.125000", text)
        self.assertNotIn("out-of-fold", text)

    def test_auxiliary_score_label_can_identify_a_negative_loss(self):
        text = subject.make_input(
            "print('hello')", auxiliary_score=-1.25,
            auxiliary_score_name="A (bigcode/starcoder2-3b) negative-loss score",
        )
        self.assertIn(
            "A (bigcode/starcoder2-3b) negative-loss score: -1.250000", text
        )

    def test_detector_prompt_uses_requested_source_language(self):
        text = subject.make_input("package main", language="Go")
        self.assertIn("following Go source", text)
        self.assertIn("Go source:", text)
        self.assertNotIn("Python source", text)

    def test_synthesized_identifiers_use_requested_language(self):
        identifier = subject.row_identifier(
            {"content": "package main"}, "validation", 3, language="Go"
        )
        self.assertEqual(identifier["sample_key"], "Go:validation:00000003")
        self.assertTrue(identifier["sample_id"].startswith("go-"))

    def test_auxiliary_scores_are_aligned_by_sample_key_not_file_order(self):
        dataset = Rows([
            {"sample_key": "a", "content": "a", "membership": "member"},
            {"sample_key": "b", "content": "b", "membership": "non-member"},
        ])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scores.parquet"
            pd.DataFrame({"sample_key": ["b", "a"], "score": [0.2, 0.8]}).to_parquet(path)
            scores = subject.aligned_auxiliary_scores(dataset, path, "score")
        self.assertEqual(scores, [0.8, 0.2])

    def test_encode_input_applies_head_tail_at_token_level(self):
        class FakeTokenizer:
            def __call__(self, text, **kwargs):
                return {"input_ids": list(range(len(text)))}

        encoded = subject.encode_input(
            FakeTokenizer(), "abcdef", max_length=4,
            strategy="head-tail", prefix="",
        )
        self.assertEqual(encoded, {"input_ids": [0, 1, 4, 5], "attention_mask": [1, 1, 1, 1]})

    def test_write_predictions_includes_masked_rows_without_labels(self):
        probabilities = np.array([[0.1, 0.9], [0.8, 0.2], [0.4, 0.6]])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.csv"
            subject.write_predictions(path, self.validation, probabilities)
            with path.open(newline="", encoding="utf-8") as handle:
                records = list(csv.DictReader(handle))
        self.assertEqual(len(records), 3)
        self.assertEqual(records[2]["membership"], "masked")
        self.assertEqual(records[2]["label_visible"], "")
        self.assertEqual(records[2]["prediction"], "member")

    def test_persist_run_config_rejects_incompatible_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run_config.json"
            config = {
                "source": {"revision": "one"},
                "data_manifest": {"rows": 2},
                "model": {"name": "detector"},
                "training": {"seed": 2027},
                "created_at_utc": "first",
            }
            subject.persist_run_config(path, config)
            same_run = {**config, "created_at_utc": "later"}
            subject.persist_run_config(path, same_run)
            self.assertEqual(json.loads(path.read_text())["created_at_utc"], "first")
            incompatible = {**config, "training": {"seed": 99}}
            with self.assertRaisesRegex(ValueError, "incompatible"):
                subject.persist_run_config(path, incompatible)

    def test_completed_run_requires_adapter_weights_not_only_configuration(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            (output / "final_adapter").mkdir()
            (output / "metrics.json").write_text("{}")
            (output / "validation_predictions.csv").write_text("header\n")
            (output / "final_adapter" / "adapter_config.json").write_text("{}")
            self.assertFalse(subject.run_is_complete(output))
            (output / "final_adapter" / "adapter_model.safetensors").write_bytes(b"weights")
            self.assertTrue(subject.run_is_complete(output))


if __name__ == "__main__":
    unittest.main()
