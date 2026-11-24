"""Offline checks for full-split scoring, checkpoints, and Excel exports."""

import csv
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json

import torch
from openpyxl import load_workbook

from explore.full_membership_scores import (
    LANGUAGES, export_language_csv, export_workbook, open_state,
    main, score_language, score_source,
)


class FakeEncoding(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    def __call__(self, text, *, return_tensors, truncation, max_length):
        ids = list(range(1, len(text.split()) + 1))[:max_length]
        return FakeEncoding(input_ids=torch.tensor([ids], dtype=torch.long))


class FakeModel:
    def __call__(self, **kwargs):
        return SimpleNamespace(loss=torch.tensor(1.25))


def config(language, rows=2, max_length=16):
    return {"dataset_id": "fixture", "dataset_revision": "fixture",
            "dataset_rows": rows, "split": "train", "model_id": "fixture",
            "model_revision": "fixture", "max_length": max_length,
            "device": "cpu", "dtype": "float32"}


class FullMembershipTests(unittest.TestCase):
    def test_score_is_negative_model_loss(self):
        result = score_source("one two three", FakeModel(), FakeTokenizer(),
                              torch.device("cpu"), 2)
        self.assertEqual(result["loss"], 1.25)
        self.assertEqual(result["score"], -1.25)
        self.assertEqual(result["token_count"], 2)
        self.assertAlmostEqual(result["confidence"], math.exp(-1.25))
        self.assertEqual(result["status"], "ok")
        short = score_source("one", FakeModel(), FakeTokenizer(),
                             torch.device("cpu"), 16)
        self.assertEqual(short["status"], "too_short")
        self.assertIsNone(short["score"])

    def test_resume_and_five_language_workbook(self):
        calls = []

        def scorer(content):
            calls.append(content)
            loss = float(len(content.split()))
            return {"loss": loss, "score": -loss, "confidence": math.exp(-loss),
                    "token_count": int(loss), "status": "ok"}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            configs = {}
            for language in LANGUAGES:
                rows = [
                    {"sample_id": "=1+1", "membership": "member", "content": "alpha beta"},
                    {"membership": "non-member", "content": "gamma delta epsilon"},
                ]
                settings = config(language)
                configs[language] = settings
                folder = root / language
                connection, start = open_state(folder, settings)
                if language == "Go":
                    score_language(rows[:1], language, connection, start, scorer,
                                   progress=False)
                    connection.close()
                    connection, start = open_state(folder, settings)
                    self.assertEqual(start, 1)
                score_language(rows, language, connection, start, scorer,
                               progress=False)
                summary = export_language_csv(folder, language, connection, settings)
                self.assertEqual(summary["status_counts"], {"ok": 2})
                connection.close()
                with (folder / "scores.csv").open(newline="", encoding="utf-8") as handle:
                    exported = list(csv.DictReader(handle, delimiter=";"))
                self.assertEqual(len(exported), 2)
                self.assertEqual(exported[0]["score"], "-2.0")
                self.assertEqual(exported[0]["split"], "train")

            self.assertEqual(len(calls), 10)
            workbook_path = export_workbook(root, configs)
            workbook = load_workbook(workbook_path, read_only=True)
            self.assertEqual(tuple(workbook.sheetnames), LANGUAGES)
            for sheet in workbook:
                rows = list(sheet.values)
                self.assertEqual(len(rows), 3)
                self.assertEqual(rows[1][0], sheet.title)
                self.assertEqual(rows[1][6], -2)
                self.assertEqual(rows[2][3], "non-member")
            self.assertEqual(workbook["Go"]["C2"].value, "=1+1")
            self.assertEqual(workbook["Go"]["C2"].data_type, "s")
            workbook.close()
            connection, start = open_state(root / "Go", configs["Go"])
            self.assertEqual(start, 2)
            connection.close()
            with self.assertRaisesRegex(ValueError, "different settings"):
                open_state(root / "Go", config("Go", max_length=32))

    def test_unknown_membership_does_not_advance_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            connection, start = open_state(folder, config("Go", rows=1))
            with self.assertRaisesRegex(ValueError, "unknown membership"):
                score_language([{"membership": "hidden", "content": "a b"}],
                               "Go", connection, start, lambda _: None,
                               progress=False)
            connection.close()
            connection, start = open_state(folder, config("Go", rows=1))
            self.assertEqual(start, 0)
            connection.close()

    def test_failed_run_records_language_and_resumes(self):
        valid = [{"sample_id": "one", "membership": "member",
                  "content": "alpha beta"}]
        invalid = [{"sample_id": "two", "membership": "hidden",
                    "content": "alpha beta"}]
        datasets = {language: valid for language in LANGUAGES}
        datasets["Java"] = invalid

        def load_dataset(_dataset_id, language, **kwargs):
            self.assertEqual(kwargs["split"], "train")
            return datasets[language]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("datasets.load_dataset", side_effect=load_dataset), \
                    patch("explore.full_membership_scores.load_model",
                          return_value=(FakeModel(), FakeTokenizer())):
                args = ["--output-dir", str(root), "--device", "cpu",
                        "--dtype", "float32", "--max-length", "16"]
                with self.assertRaisesRegex(ValueError, "unknown membership"):
                    main(args)
                status = json.loads((root / "status.json").read_text())
                self.assertEqual(status["state"], "failed")
                self.assertEqual(status["language"], "Java")
                self.assertEqual(status["error_type"], "ValueError")
                self.assertEqual(status["completed_rows"], 0)
                datasets["Java"] = valid
                main(args)
            status = json.loads((root / "status.json").read_text())
            self.assertEqual(status["state"], "complete")
            self.assertEqual(status["workbook"], str(root / "all_languages.xlsx"))
            workbook = load_workbook(root / "all_languages.xlsx", read_only=True)
            self.assertEqual(tuple(workbook.sheetnames), LANGUAGES)
            workbook.close()


if __name__ == "__main__":
    unittest.main()
