"""Offline checks for overlapping token windows and exact class counts."""

import csv
import json
import sqlite3
import struct
import tempfile
import unittest
from pathlib import Path

from openpyxl import load_workbook

from explore.token_frequency import COLUMNS, SIZES, XlsxRows, analyze_language


class FakeTokenizer:
    all_special_ids = [0]
    ids = {"special": 0, "to": 1, "do": 2, "x": 3}
    words = {value: key for key, value in ids.items()}

    def encode(self, content, add_special_tokens=True):
        assert not add_special_tokens
        return [self.ids[word] for word in content.split()]

    def decode(self, ids, **kwargs):
        return "".join(self.words[token_id] for token_id in ids)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter=";"))


class TokenFrequencyTests(unittest.TestCase):
    def test_all_sizes_overlap_exclusivity_and_resume(self):
        rows = [
            {"content": "to do to do", "membership": "non-member"},
            {"content": "to do x", "membership": "non-member"},
            {"content": "to special do", "membership": "non-member"},
            {"content": "to x do", "membership": "member"},
            {"content": "x " * 11, "membership": "member"},
            {"content": "to do", "membership": "unknown"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            summaries = analyze_language(rows, FakeTokenizer(), output, min_docs=2,
                                         batch_rows=2)
            self.assertEqual(set(summaries), set(SIZES))
            self.assertTrue(all(summary["next_row"] == len(rows)
                                for summary in summaries.values()))
            self.assertEqual(summaries[2]["rows"], {"member": 2, "non-member": 3})
            self.assertEqual(summaries[2]["skipped_rows"], 1)
            self.assertEqual(summaries[10]["windows"]["member"], 2)
            pairs = read_csv(output / "n2/frequency.csv")
            todo = next(row for row in pairs if json.loads(row["token_ids"]) == [1, 2])
            self.assertEqual(json.loads(todo["token_text_json"]), "todo")
            self.assertEqual(todo["non_member_occurrences"], "3")
            self.assertEqual(todo["non_member_documents"], "2")
            self.assertEqual(todo["member_documents"], "0")
            self.assertEqual(todo["exclusive_class"], "non-member")
            with (output / "n2/frequency.csv").open(encoding="utf-8") as handle:
                self.assertEqual(handle.readline().strip(), ";".join(COLUMNS))
            workbook = load_workbook(output / "n2/frequency.xlsx", read_only=True)
            excel_rows = list(workbook.active.values)
            workbook.close()
            self.assertEqual(excel_rows[0], COLUMNS)
            excel_todo = next(row for row in excel_rows[1:] if row[1] == "[1, 2]")
            self.assertEqual(excel_todo[2], '"todo"')
            self.assertEqual(excel_todo[5], 3)
            self.assertEqual(excel_todo[7], 2)
            workbook = load_workbook(output / "n2/exclusive_tokens.xlsx", read_only=True)
            self.assertEqual(len(list(workbook.active.values)), 2)
            workbook.close()
            self.assertEqual([row["token_ids"] for row in
                              read_csv(output / "n2/exclusive_tokens.csv")], ["[1, 2]"])
            self.assertEqual(read_csv(output / "n10/frequency.csv"), [])

            # Lowering the CSV threshold re-exports the saved exact counts.
            again = analyze_language(rows, FakeTokenizer(), output, min_docs=1,
                                     batch_rows=2)
            self.assertEqual(again[2]["windows"], summaries[2]["windows"])
            ten = read_csv(output / "n10/frequency.csv")
            repeated = next(row for row in ten if json.loads(row["token_ids"]) == [3] * 10)
            self.assertEqual(repeated["member_occurrences"], "2")
            self.assertEqual(repeated["member_documents"], "1")
            workbook = load_workbook(output / "n10/frequency.xlsx", read_only=True)
            self.assertGreater(len(list(workbook.active.values)), 1)
            workbook.close()
            with sqlite3.connect(output / "n2/state.sqlite") as connection:
                stored = connection.execute(
                    "SELECT non_member_occurrences, non_member_documents FROM frequency WHERE ids=?",
                    (struct.pack("<2I", 1, 2),)).fetchone()
            self.assertEqual(stored, (3, 2))

    def test_special_tokens_do_not_create_adjacent_windows(self):
        rows = [{"content": "to special do", "membership": "non-member"},
                {"content": "x do", "membership": "member"}]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            analyze_language(rows, FakeTokenizer(), output, sizes=(2,), min_docs=1)
            pairs = read_csv(output / "n2/frequency.csv")
            self.assertNotIn([1, 2], [json.loads(row["token_ids"]) for row in pairs])

    def test_additional_sizes_reuse_completed_counts(self):
        rows = [{"content": "to do to", "membership": "non-member"},
                {"content": "to x do", "membership": "member"}]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            first = analyze_language(rows, FakeTokenizer(), output, sizes=(1,),
                                     min_docs=1)
            later = analyze_language(rows, FakeTokenizer(), output, sizes=(1, 2),
                                     min_docs=1)
            self.assertEqual(first[1]["windows"], later[1]["windows"])
            self.assertEqual(later[2]["next_row"], len(rows))
            self.assertEqual(later[2]["windows"], {"member": 2, "non-member": 2})

    def test_requires_both_classes(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Both labelled"):
                analyze_language([{"content": "to do", "membership": "non-member"}],
                                 FakeTokenizer(), Path(directory), sizes=(1, 2))

    def test_excel_splits_large_results_into_sheets(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.xlsx"
            writer = XlsxRows("frequency", max_rows=3)
            for index in range(5):
                writer.writerow(dict.fromkeys(COLUMNS, index))
            writer.save(path)
            workbook = load_workbook(path, read_only=True)
            self.assertEqual(workbook.sheetnames, ["frequency_1", "frequency_2", "frequency_3"])
            self.assertEqual([len(list(sheet.values)) for sheet in workbook], [3, 3, 2])
            workbook.close()


if __name__ == "__main__":
    unittest.main()
