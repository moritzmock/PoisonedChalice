import copy
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from openpyxl import load_workbook

from explore import local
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
            self.assertEqual(
                Counter(row["membership"] for row in allocations[person]["python"]),
                {"member": 15, "non-member": 15},
            )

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

    def test_unknown_python_memberships_do_not_change_valid_selections(self):
        nlbse_rows, python_rows = make_rows(count=6)
        expected = selected_hashes(
            prepare_allocations(nlbse_rows, python_rows, samples_per_group=2)
        )
        for index, membership in enumerate((None, "", "hidden", "unknown", "Member", 1)):
            python_rows.append({
                "sample_id": f"invalid-{index}",
                "content": f"invalid membership function {index}",
                "membership": membership,
            })
        python_rows.append({**python_rows[0], "membership": "hidden"})

        allocations = prepare_allocations(
            nlbse_rows, python_rows, samples_per_group=2
        )

        self.assertEqual(selected_hashes(allocations), expected)
        for person in PEOPLE:
            self.assertEqual(
                Counter(row["membership"] for row in allocations[person]["python"]),
                {"member": 1, "non-member": 1},
            )

    def test_90_python_rows_are_insufficient_when_fewer_than_45_are_members(self):
        nlbse_rows, python_rows = make_rows(count=90)
        python_rows[-1]["membership"] = "non-member"

        with self.assertRaises(ValueError) as caught:
            prepare_allocations(nlbse_rows, python_rows)

        message = str(caught.exception)
        self.assertIn("python", message)
        self.assertIn("member", message)
        self.assertIn("45", message)
        self.assertIn("44", message)

    def test_python_content_with_conflicting_known_memberships_is_excluded(self):
        nlbse_rows, python_rows = make_rows(count=6)
        python_rows.extend([
            {
                **row,
                "sample_id": f"conflicting-{index}",
                "membership": "non-member" if row["membership"] == "member" else "member",
            }
            for index, row in enumerate(python_rows)
        ])

        with self.assertRaisesRegex(ValueError, "python"):
            prepare_allocations(nlbse_rows, python_rows, samples_per_group=2)

    def test_samples_per_group_requires_a_positive_even_number(self):
        for count in (0, -2, 1, 3):
            with self.subTest(samples_per_group=count):
                with self.assertRaisesRegex(ValueError, "positive|even"):
                    prepare_allocations([], [], samples_per_group=count)

    def test_python_relabeling_does_not_change_mat_or_vulnerable_selections(self):
        nlbse_rows, python_rows = make_rows()
        before = selected_hashes(prepare_allocations(nlbse_rows, python_rows))
        relabeled = [
            {
                **row,
                "membership": "non-member" if row["membership"] == "member" else "member",
            }
            for row in python_rows
        ]
        after = selected_hashes(prepare_allocations(nlbse_rows, relabeled))

        for person in PEOPLE:
            for group in ("mat", "vulnerable"):
                self.assertEqual(after[person][group], before[person][group])


class ExperimentOutputTests(unittest.TestCase):
    def test_workbooks_contain_selected_content_scores_and_provenance(self):
        allocations = prepare_allocations(*make_rows())
        scorer = Mock(side_effect=lambda content: {"score": -float(len(content))})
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
                workbook = load_workbook(path, read_only=True, data_only=True)
                values = iter(workbook.active.values)
                columns = next(values)
                self.assertTrue(required_columns.issubset(columns))
                rows = [dict(zip(columns, values_row)) for values_row in values]
                workbook.close()
                self.assertEqual(len(rows), 30)
                group = rows[0]["group"]
                observed_groups.add(group)
                if group == "python":
                    self.assertEqual(
                        Counter(row["membership"] for row in rows),
                        {"member": 15, "non-member": 15},
                    )
                self.assertEqual(
                    [row["sample_id"] for row in rows],
                    [row["sample_id"] for row in allocations["Moritz"][group]],
                )
                for row in rows:
                    self.assertEqual(row["person"], "Moritz")
                    self.assertEqual(row["group"], group)
                    self.assertEqual(row["seed"], 42)
                    self.assertEqual(float(row["score"]), -float(len(row["content"])))
                    self.assertTrue(row["source_dataset"])
                    self.assertTrue(row["source_revision"])
            self.assertEqual(observed_groups, set(GROUPS))

        self.assertEqual(scorer.call_count, 90)

    def test_invocation_order_preserves_person_assignments_and_inputs(self):
        allocations = prepare_allocations(*make_rows(count=6), samples_per_group=2)
        original = copy.deepcopy(allocations)
        scorer = lambda content: {"score": -float(len(content))}

        def workbook_rows(path):
            workbook = load_workbook(path, read_only=True, data_only=True)
            rows = list(workbook.active.values)
            workbook.close()
            return rows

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
                    [workbook_rows(path) for path in forward[person]],
                    [workbook_rows(path) for path in backward[person]],
                )

        self.assertEqual(allocations, original)


class CudaCompatibilityTests(unittest.TestCase):
    def make_torch(self):
        fake_torch = Mock()
        fake_torch.__version__ = "2.14.1+cu130"
        fake_torch.version.cuda = "13.0"
        fake_torch.device.return_value.type = "cuda"
        fake_torch.cuda.is_available.return_value = True
        fake_torch.cuda.get_device_name.return_value = "Tesla V100-SXM2-32GB"
        fake_torch.cuda.get_device_capability.return_value = (7, 0)
        fake_torch.cuda.get_arch_list.return_value = ["sm_80", "sm_90"]
        return fake_torch

    def test_unavailable_cuda_fails_without_launching_gpu_work(self):
        fake_torch = self.make_torch()
        fake_torch.cuda.is_available.return_value = False

        with patch("explore.local.torch", fake_torch):
            with self.assertRaisesRegex(RuntimeError, "PyTorch cannot access"):
                local.check_cuda_compatibility()

        fake_torch.ones.assert_not_called()
        fake_torch.cuda.synchronize.assert_not_called()

    def test_missing_v100_kernels_preserve_cause_and_explain_compatible_install(self):
        for failure_stage in ("launch", "synchronize"):
            with self.subTest(failure_stage=failure_stage):
                fake_torch = self.make_torch()
                failure = RuntimeError("CUDA error: no kernel image is available")
                if failure_stage == "launch":
                    fake_torch.ones.return_value.add_.side_effect = failure
                else:
                    fake_torch.cuda.synchronize.side_effect = failure

                with patch("explore.local.torch", fake_torch), redirect_stdout(StringIO()):
                    with self.assertRaises(RuntimeError) as caught:
                        local.check_cuda_compatibility()

                message = str(caught.exception)
                self.assertIs(caught.exception.__cause__, failure)
                self.assertIn("V100", message)
                self.assertIn("7.0", message)
                self.assertIn("2.14.1+cu130", message)
                self.assertIn("pip", message)
                self.assertIn("torch==2.14.1+cu126", message)

    def test_success_checks_a_gpu_operation_and_synchronization(self):
        fake_torch = self.make_torch()
        fake_torch.cuda.get_arch_list.return_value = ["sm_70", "sm_80"]
        output = StringIO()

        with patch("explore.local.torch", fake_torch), redirect_stdout(output):
            result = local.check_cuda_compatibility()

        self.assertIsNone(result)
        fake_torch.ones.assert_called_once_with(1, device="cuda")
        fake_torch.ones.return_value.add_.assert_called_once_with(1)
        fake_torch.cuda.synchronize.assert_called_once_with()
        self.assertIn("V100", output.getvalue())
        self.assertIn("2.14.1+cu130", output.getvalue())

    def test_main_rejects_incompatible_cuda_before_loading_datasets(self):
        fake_torch = self.make_torch()
        failure = RuntimeError("incompatible CUDA build")
        original_globals = {
            name: getattr(local, name)
            for name in ("DEVICE", "DTYPE", "MAX_LENGTH", "MODEL_ID", "MODEL_REVISION")
        }

        with patch("explore.local.torch", fake_torch), patch.multiple(local, **original_globals):
            with patch("explore.local.check_cuda_compatibility", side_effect=failure):
                with patch("explore.local.load_inputs") as load_inputs:
                    with self.assertRaises((RuntimeError, SystemExit)):
                        local.main(["--person", "Moritz", "--device", "cuda"])

        load_inputs.assert_not_called()


if __name__ == "__main__":
    unittest.main()
