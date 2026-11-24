"""End-to-end checks for cross-validated block membership analysis."""

import csv
import json
import sqlite3
import struct
import tempfile
import unittest
from pathlib import Path

from explore.analyze_block_membership import analyze_language


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def fixture(root, language="Python", duplicate=False):
    labels = ["member"] * 5 + ["non-member"] * 5
    hashes = [f"hash-{i}" for i in range(10)]
    if duplicate:
        hashes[1] = hashes[0]
    for mode in ("parent-blocks", "nested-blocks"):
        folder = root / language / mode
        folder.mkdir(parents=True)
        write_csv(folder / "functions.csv",
                  ["source_row", "content_sha256", "membership", "status"],
                  [{"source_row": i, "content_sha256": hashes[i],
                    "membership": labels[i], "status": "ok"} for i in range(10)])
        rows = []
        if mode == "parent-blocks":
            for i in range(4):
                rows.append({"source_row": i, "token_ids": json.dumps([1, 2]),
                             "token_text": "if x:\n  pass", "membership": labels[i]})
            rows.append({"source_row": 5, "token_ids": json.dumps([9]),
                         "token_text": "rare", "membership": labels[5]})
        write_csv(folder / "per_function.csv",
                  ["source_row", "token_ids", "token_text", "membership"], rows)
        (folder / "frequency.csv").touch()
        connection = sqlite3.connect(folder / "state.sqlite")
        connection.execute("CREATE TABLE frequency (ids BLOB, functions INTEGER)")
        if rows:
            connection.execute("INSERT INTO frequency VALUES (?, ?)",
                               (struct.pack("<2I", 1, 2), 4))
            connection.execute("INSERT INTO frequency VALUES (?, ?)",
                               (struct.pack("<I", 9), 1))
        connection.commit()
        connection.close()


class AnalysisTests(unittest.TestCase):
    def test_reports_held_out_member_enrichment_and_keeps_duplicate_content_together(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root / "input", duplicate=True)
            summary = analyze_language(root / "input", root / "output", "Python", folds=4,
                                       seed=42, min_train_support=2, min_train_lift=1.5,
                                       min_selected_folds=3, min_validation_support=1)
            with (root / "output" / "Python" / "folds.csv").open(newline="") as handle:
                fold_rows = list(csv.DictReader(handle))
            self.assertAlmostEqual(summary["mean_fold_auc"],
                                   sum(float(row["validation_auc"]) for row in fold_rows) / 4)
            with (root / "output" / "Python" / "blocks.csv").open(newline="") as handle:
                blocks = list(csv.DictReader(handle))
            self.assertEqual(len(blocks), 1)
            self.assertEqual(blocks[0]["token_ids"], "[1, 2]")
            self.assertEqual(blocks[0]["validation_member_present"], "4")
            self.assertEqual(blocks[0]["validation_non_member_present"], "0")
            with (root / "output" / "Python" / "fold_assignments.csv").open(newline="") as handle:
                assignments = list(csv.DictReader(handle))
            self.assertEqual(assignments[0]["fold"], assignments[1]["fold"])

    def test_accepts_large_multiline_block_text_from_real_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root / "input")
            path = root / "input" / "Python" / "parent-blocks" / "per_function.csv"
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle, delimiter=";"))
            rows[0]["token_text"] = "line\n" * 30000
            write_csv(path, rows[0].keys(), rows)
            analyze_language(root / "input", root / "output", "Python", folds=5,
                             min_train_support=2, min_train_lift=1.5,
                             min_selected_folds=3, min_validation_support=1)
            self.assertTrue((root / "output" / "Python" / "blocks.csv").is_file())

    def test_rejects_more_folds_than_unique_content_groups_in_either_class(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root / "input", duplicate=True)
            with self.assertRaisesRegex(ValueError, "unique content groups"):
                analyze_language(root / "input", root / "output", "Python", folds=5,
                                 min_train_support=2, min_validation_support=1)


if __name__ == "__main__":
    unittest.main()
