import csv
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from explore.local import GROUPS, PEOPLE, prepare_allocations, run_experiment


def make_rows(count=105):
    nlbse_rows = [
        {
            "Function": f"def {group}_{index}():\n    return {index}\n",
            "Label": label.copy(),
            "Projectname": "fixture-project",
            "Filepath": f"{group}/function_{index}.py",
        }
        for group, label in (("mat", [0, 1]), ("vulnerable", [1, 0]))
        for index in range(count)
    ]
    python_rows = [
        {
            "sample_id": f"python-{index}",
            "content": f"def python_{index}():\n    return {index}\n",
            "membership": "member" if index % 2 else "non-member",
        }
        for index in range(count)
    ]
    return nlbse_rows, python_rows


def selected_hashes(allocations):
    return {
        person: {
            group: [row["content_hash"] for row in allocations[person][group]]
            for group in GROUPS
        }
        for person in PEOPLE
    }


class AllocationTests(unittest.TestCase):
    def test_each_person_gets_30_unique_rows_per_group_and_270_overall(self):
        allocations = prepare_allocations(*make_rows())
        all_rows = []

        self.assertEqual(tuple(allocations), PEOPLE)
        for person in PEOPLE:
            self.assertEqual(set(allocations[person]), set(GROUPS))
            for group in GROUPS:
                rows = allocations[person][group]
                self.assertEqual(len(rows), 30)
                all_rows.extend(rows)

        self.assertEqual(len(all_rows), 270)
        self.assertEqual(len({row["content_hash"] for row in all_rows}), 270)
        self.assertEqual(len({row["sample_id"] for row in all_rows}), 270)

    def test_same_seed_repeats_selection_and_changed_seed_changes_it(self):
        rows = make_rows()
        first = prepare_allocations(*rows, seed=42)

        self.assertEqual(first, prepare_allocations(*rows, seed=42))
        self.assertNotEqual(
            selected_hashes(first),
            selected_hashes(prepare_allocations(*rows, seed=43)),
        )

    def test_input_order_does_not_change_selected_content(self):
        nlbse_rows, python_rows = make_rows()
        forward = prepare_allocations(nlbse_rows, python_rows)
        backward = prepare_allocations(reversed(nlbse_rows), reversed(python_rows))

        self.assertEqual(selected_hashes(forward), selected_hashes(backward))

    def test_duplicate_rows_do_not_displace_unique_examples(self):
        nlbse_rows, python_rows = make_rows(count=6)
        expected = selected_hashes(
            prepare_allocations(nlbse_rows, python_rows, samples_per_group=2)
        )
        nlbse_rows.extend([dict(nlbse_rows[0]), dict(nlbse_rows[6])] * 10)
        python_rows.extend([dict(python_rows[0])] * 10)

        actual = prepare_allocations(nlbse_rows, python_rows, samples_per_group=2)

        self.assertEqual(selected_hashes(actual), expected)

    def test_content_shared_by_groups_is_excluded_before_sampling(self):
        nlbse_rows, python_rows = make_rows(count=6)
        shared_content = nlbse_rows[-1]["Function"]
        nlbse_rows[5]["Function"] = shared_content
        python_rows[-1]["content"] = shared_content

        with self.assertRaises(ValueError):
            prepare_allocations(nlbse_rows, python_rows, samples_per_group=2)

    def test_invalid_labels_and_empty_or_nonstring_content_are_not_eligible(self):
        nlbse_rows, python_rows = make_rows(count=6)
        nlbse_rows = nlbse_rows[1:]
        for index, label in enumerate(([1, 1], [0, 0], [0, 1, 0], None, "[0, 1]")):
            nlbse_rows.append(
                {"Function": f"invalid label {index}", "Label": label}
            )
        for text in (None, 123, "", " \n\t"):
            nlbse_rows.append({"Function": text, "Label": [0, 1]})

        with self.assertRaisesRegex(ValueError, "mat"):
            prepare_allocations(nlbse_rows, python_rows, samples_per_group=2)

    def test_exact_label_vectors_accept_tuples(self):
        nlbse_rows, python_rows = make_rows(count=6)
        for row in nlbse_rows:
            row["Label"] = tuple(row["Label"])

        allocations = prepare_allocations(
            nlbse_rows, python_rows, samples_per_group=2
        )

        for person in PEOPLE:
            self.assertTrue(
                all("def mat_" in row["content"] for row in allocations[person]["mat"])
            )
            self.assertTrue(
                all(
                    "def vulnerable_" in row["content"]
                    for row in allocations[person]["vulnerable"]
                )
            )

    def test_insufficient_unique_pool_names_the_group(self):
        for group in GROUPS:
            with self.subTest(group=group):
                nlbse_rows, python_rows = make_rows(count=90)
                if group == "python":
                    python_rows[-1] = dict(python_rows[0])
                else:
                    index = 89 if group == "mat" else 179
                    nlbse_rows[index] = dict(nlbse_rows[index - 1])

                with self.assertRaisesRegex(ValueError, group):
                    prepare_allocations(nlbse_rows, python_rows)


class ExperimentOutputTests(unittest.TestCase):
    def test_csvs_contain_selected_content_scores_and_provenance(self):
        allocations = prepare_allocations(*make_rows())
        scorer = Mock(side_effect=lambda content: -float(len(content)))
        required_columns = {
            "person", "group", "sample_id", "content", "original_label",
            "membership", "content_hash", "source_dataset", "source_config",
            "source_split", "source_revision", "source_row", "score", "seed",
        }

        with TemporaryDirectory() as directory:
            paths = run_experiment("Moritz", allocations, Path(directory), scorer)
            self.assertEqual(len(paths), 3)
            observed_groups = set()
            for path in paths:
                with path.open(newline="", encoding="utf-8") as stream:
                    reader = csv.DictReader(stream)
                    self.assertTrue(required_columns.issubset(reader.fieldnames))
                    rows = list(reader)
                self.assertEqual(len(rows), 30)
                group = rows[0]["group"]
                observed_groups.add(group)
                self.assertEqual(
                    [row["sample_id"] for row in rows],
                    [row["sample_id"] for row in allocations["Moritz"][group]],
                )
                for row in rows:
                    self.assertEqual(row["person"], "Moritz")
                    self.assertEqual(row["group"], group)
                    self.assertEqual(row["seed"], "42")
                    self.assertEqual(float(row["score"]), -float(len(row["content"])))
                    self.assertTrue(row["source_dataset"])
                    self.assertTrue(row["source_revision"])
            self.assertEqual(observed_groups, set(GROUPS))

        self.assertEqual(scorer.call_count, 90)

    def test_invocation_order_preserves_person_assignments_and_inputs(self):
        allocations = prepare_allocations(*make_rows(count=6), samples_per_group=2)
        original = copy.deepcopy(allocations)
        scorer = lambda content: -float(len(content))

        with TemporaryDirectory() as directory:
            root = Path(directory)
            forward = {
                person: run_experiment(person, allocations, root / "forward", scorer)
                for person in PEOPLE
            }
            backward = {
                person: run_experiment(person, allocations, root / "backward", scorer)
                for person in reversed(PEOPLE)
            }
            self.assertEqual(len({paths[0].parent for paths in forward.values()}), 3)
            for person in PEOPLE:
                self.assertEqual(
                    [path.read_bytes() for path in forward[person]],
                    [path.read_bytes() for path in backward[person]],
                )

        self.assertEqual(allocations, original)


if __name__ == "__main__":
    unittest.main()
