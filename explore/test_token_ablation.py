"""Small offline checks for counting, block boundaries, CSVs, and resume."""

import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from tree_sitter_language_pack import get_parser

from explore.token_ablation import (LANGUAGES, block_units, ngram_units,
                                    prefix_ranges, remove_ranges, run)


class CharacterTokenizer:
    is_fast = True
    all_special_ids = []

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(char) for char in text],
                "offset_mapping": [(index, index + 1) for index in range(len(text))]}

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


class MeanNextIdModel:
    def __call__(self, *, input_ids, labels, use_cache):
        return SimpleNamespace(loss=input_ids[0, 1:].float().mean())


class AblationTests(unittest.TestCase):
    def test_ngram_counts_overlap_and_removal_uses_nonoverlapping_positions(self):
        units = ngram_units([1, 1, 1], set())
        self.assertEqual(units[("ngram", (1, 1))], [(0, 2), (1, 3)])
        self.assertEqual(prefix_ranges(units[("ngram", (1, 1))], 3), [(0, 2)])
        self.assertEqual(remove_ranges([1, 1, 1], [(0, 2)]), [1])

    def test_block_modes_find_outer_and_inner_blocks_in_all_languages(self):
        examples = {
            "Go": "func f(){ if true { x:=1 } }",
            "Java": "class A { void f(){ if(true){ int x=1; } } }",
            "Python": "def f():\n    if True:\n        x=1\n",
            "Ruby": "def f\n  if true\n    x=1\n  end\nend\n",
            "Rust": "fn f(){ if true { let x=1; } }",
        }
        self.assertEqual(set(examples), set(LANGUAGES))
        for language, text in examples.items():
            ids = [ord(char) for char in text]
            offsets = [(index, index + 1) for index in range(len(text))]
            parser = get_parser(language.lower())
            parent, error = block_units(text, ids, offsets, language, "parent-blocks", parser)
            nested, error2 = block_units(text, ids, offsets, language, "nested-blocks", parser)
            self.assertFalse(error or error2, language)
            self.assertTrue(parent, language)
            self.assertTrue(nested, language)

    def test_full_run_writes_semicolon_csv_loss_deltas_and_resumes(self):
        tokenizer = CharacterTokenizer()
        model = MeanNextIdModel()
        dataset = [{"content": "aba;\n", "membership": "member"},
                   {"content": "aba", "membership": "non-member"}]
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(output_dir=Path(directory), language="Python", mode="ngrams",
                dataset_id="fixture", dataset_revision="fixture", model_id="fixture",
                model_revision="fixture", max_length=4, dtype="float32", device="cpu",
                cache_dir=None)
            run(args, dataset=dataset, tokenizer=tokenizer, model=model)
            root = Path(directory) / "Python" / "ngrams"
            with (root / "per_function.csv").open(newline="", encoding="utf-8") as handle:
                details = list(csv.DictReader(handle, delimiter=";"))
            with (root / "frequency.csv").open(newline="", encoding="utf-8") as handle:
                frequencies = list(csv.DictReader(handle, delimiter=";"))
            with (root / "functions.csv").open(newline="", encoding="utf-8") as handle:
                functions = list(csv.DictReader(handle, delimiter=";"))
            self.assertEqual(len(functions), 2)
            self.assertEqual(functions[0]["truncated"], "1")
            self.assertTrue(any(row["token_text"] == ";" for row in details))
            self.assertTrue(any(row["token_text"] == "\n" for row in details))
            self.assertTrue(any(row["status"] == "outside_scored_prefix" for row in details))
            a_rows = [row for row in details if row["token_text"] == "a" and row["source_row"] == "1"]
            self.assertEqual(a_rows[0]["occurrences_in_function"], "2")
            self.assertEqual(a_rows[0]["occurrences_in_scored_prefix"], "2")
            b_row = next(row for row in details if row["token_text"] == "b"
                         and row["source_row"] == "1")
            self.assertAlmostEqual(float(b_row["delta_negative_loss"]),
                                   -float(b_row["delta_loss"]))
            frequency_a = next(row for row in frequencies if row["token_text"] == "a")
            self.assertEqual(frequency_a["occurrences"], "4")
            self.assertEqual(frequency_a["functions"], "2")

            # A partial uncommitted tail must be discarded on restart.
            with (root / "per_function.csv").open("a", encoding="utf-8") as handle:
                handle.write("UNCOMMITTED\n")
            run(args, dataset=dataset, tokenizer=tokenizer, model=model)
            with (root / "per_function.csv").open(newline="", encoding="utf-8") as handle:
                self.assertEqual(list(csv.DictReader(handle, delimiter=";")), details)

    def test_block_run_exports_parent_and_nested_frequencies(self):
        source = "def f():\n    if True:\n        x=1\n"
        with tempfile.TemporaryDirectory() as directory:
            for mode in ("parent-blocks", "nested-blocks"):
                args = SimpleNamespace(output_dir=Path(directory), language="Python", mode=mode,
                    dataset_id="fixture", dataset_revision="fixture", model_id="fixture",
                    model_revision="fixture", max_length=128, dtype="float32", device="cpu",
                    cache_dir=None)
                run(args, dataset=[{"content": source, "membership": "member"}],
                    tokenizer=CharacterTokenizer(), model=MeanNextIdModel(),
                    parser=get_parser("python"))
                root = Path(directory) / "Python" / mode
                with (root / "frequency.csv").open(newline="", encoding="utf-8") as handle:
                    rows = list(csv.DictReader(handle, delimiter=";"))
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["unit_kind"], "block")
                self.assertEqual(rows[0]["functions"], "1")
                self.assertEqual(rows[0]["member_scored"], "1")


if __name__ == "__main__":
    unittest.main()
