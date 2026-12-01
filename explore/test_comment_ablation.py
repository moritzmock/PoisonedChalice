"""Offline checks for comment selection, source variants, and resumable exports."""

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from openpyxl import load_workbook
from tree_sitter_language_pack import get_parser

from explore.comment_ablation import (
    COMPARISON_COLUMNS, METRIC_COLUMNS, PEOPLE, make_variants,
    prepare_nlbse_allocations, run_analysis,
)


PARSERS = {language: get_parser(language) for language in ("c", "cpp")}


def record(text, index, filepath="src/test.c"):
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return {
        "sample_id": f"nlbse-{digest}", "source_row": index, "content": text,
        "original_sha256": digest, "original_label": "[0, 1]",
        "project": "fixture", "filepath": filepath,
    }


class CommentAblationTests(unittest.TestCase):
    def test_selection_keeps_existing_group_mapping_and_disjoint_rows(self):
        rows = [
            {"Function": f"int mat_{i}() {{ // TODO fix\n return {i}; }}",
             "Label": [0, 1], "Filepath": f"mat_{i}.c"}
            for i in range(3)
        ] + [
            {"Function": f"int vulnerable_{i}() {{ return {i}; }}",
             "Label": [1, 0], "Filepath": f"vulnerable_{i}.c"}
            for i in range(3)
        ]
        allocations = prepare_nlbse_allocations(rows, samples_per_group=1)
        self.assertEqual(set(allocations), set(PEOPLE))
        selected = [record["sample_id"] for person in PEOPLE
                    for group in ("mat", "vulnerable")
                    for record in allocations[person][group]]
        self.assertEqual(len(selected), 6)
        self.assertEqual(len(set(selected)), 6)

    def test_satd_only_removes_marked_comments_and_preserves_strings(self):
        text = ('int f() { const char *s = "// TODO literal"; /* normal */\n'
                '  // TODO change this\n  return s[0]; }')
        variants, comments, _ = make_variants(text, "src/test.c", "mat", PARSERS)
        satd_text, removed, status = variants["satd_removed"]
        all_text, all_removed, _ = variants["all_comments_removed"]
        self.assertEqual(len(comments), 2)
        self.assertEqual(len(removed), 1)
        self.assertEqual(status, "removed")
        self.assertIn('"// TODO literal"', satd_text)
        self.assertIn("/* normal */", satd_text)
        self.assertNotIn("// TODO change this", satd_text)
        self.assertNotIn("/* normal */", all_text)
        self.assertEqual(len(all_removed), 2)
        self.assertEqual(text.count("\n"), satd_text.count("\n"))
        self.assertEqual(text.count("\n"), all_text.count("\n"))
        self.assertLess(len(all_text.encode()), len(text.encode()))
        adjacent, _, _ = make_variants(
            "int f() { return foo/* TODO */bar; }", "src/test.c", "mat", PARSERS)
        self.assertIn("foo bar", adjacent["satd_removed"][0])

    def test_no_marker_is_explicit_and_vulnerable_has_two_variants(self):
        text = "int f() { /* explain */ return 1; }"
        mat, _, _ = make_variants(text, "src/test.c", "mat", PARSERS)
        vulnerable, _, _ = make_variants(text, "src/test.c", "vulnerable", PARSERS)
        self.assertEqual(mat["satd_removed"], (text, [], "no_satd_marker_comment"))
        self.assertNotIn("satd_removed", vulnerable)
        self.assertNotEqual(vulnerable["all_comments_removed"][0], text)

    def test_paired_scores_and_resume_without_rescoring(self):
        mat = record("int f() { // TODO fix\n return 1; }", 0)
        vulnerable = record("int g() { /* note */ return 2; }", 1)
        allocations = {"Moritz": {"mat": [mat], "vulnerable": [vulnerable]}}
        config = {"model_id": "fixture", "model_revision": "fixture",
                  "max_length": 100, "device": "cpu", "dtype": "float32", "seed": 42}
        calls = []

        def scorer(text):
            calls.append(text)
            values = dict.fromkeys(METRIC_COLUMNS, 0)
            values.update(score=-sum(not char.isspace() for char in text), confidence=0.5,
                          token_count=len(text.split()))
            return values

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            rows = run_analysis(allocations, output, scorer, PARSERS, config,
                                people=("Moritz",))
            self.assertEqual(len(rows), 5)
            self.assertEqual(len(calls), 5)
            self.assertEqual([r["variant"] for r in rows],
                             ["original", "satd_removed", "all_comments_removed",
                              "original", "all_comments_removed"])
            self.assertEqual({r["source_split"] for r in rows}, {"train"})
            self.assertEqual(rows[1]["removed_comments"], 1)
            self.assertEqual(rows[3]["group"], "vulnerable")
            self.assertGreater(rows[1]["delta_score_from_original"], 0)
            self.assertTrue((output / rows[1]["source_file"]).is_file())
            with (output / "scores.csv").open(newline="", encoding="utf-8") as handle:
                exported = list(csv.DictReader(handle, delimiter=";"))
            self.assertEqual(len(exported), 5)
            with (output / "comparison.csv").open(newline="", encoding="utf-8") as handle:
                comparison_reader = csv.DictReader(handle, delimiter=";")
                self.assertEqual(tuple(comparison_reader.fieldnames), COMPARISON_COLUMNS)
                comparisons = list(comparison_reader)
            self.assertEqual(len(comparisons), 2)
            self.assertEqual(float(comparisons[0]["score_original"]), rows[0]["score"])
            self.assertEqual(float(comparisons[0]["score_without_satd_comments"]),
                             rows[1]["score"])
            self.assertEqual(float(comparisons[0]["score_without_all_comments"]),
                             rows[2]["score"])
            self.assertEqual(comparisons[1]["score_without_satd_comments"], "")
            workbook = load_workbook(output / "scores.xlsx")
            self.assertEqual(workbook.sheetnames, [
                "Comparison", "Variants", "Original distribution",
                "No SATD distribution", "No comments distribution",
            ])
            for name in workbook.sheetnames[2:]:
                self.assertEqual(len(workbook[name]._images), 1)
            self.assertEqual(len(list(workbook["Comparison"].values)), 3)
            self.assertEqual(len(list(workbook["Variants"].values)), 6)
            workbook.close()
            audit = output / "sources/Moritz/mat" / mat["sample_id"] / "comments.json"
            self.assertEqual(sum(c["satd_marker"] for c in json.loads(audit.read_text())["comments"]), 1)
            self.assertEqual(len(run_analysis(allocations, output, scorer, PARSERS, config,
                                              people=("Moritz",))), 5)
            self.assertEqual(len(calls), 5)


if __name__ == "__main__":
    unittest.main()
