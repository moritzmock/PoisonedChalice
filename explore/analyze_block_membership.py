"""Screen exact syntax blocks for member enrichment in held-out folds.

Reads completed parent/nested block ablation outputs. A feature is the exact
token-ID sequence of a block in one mode; presence is counted once per source
function, regardless of how many times that block occurs in the function.
Only training-fold labels select features. Held-out functions measure both
membership enrichment and the AUC of a simple additive block score.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sqlite3
import struct
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

LANGUAGES = ("Go", "Java", "Python", "Ruby", "Rust")
MODES = ("parent-blocks", "nested-blocks")
LABELS = ("member", "non-member")
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Block:
    mode: str
    token_ids: str
    token_text: str = ""
    functions: set[int] = field(default_factory=set)
    selected_folds: int = 0
    validation_member_present: int = 0
    validation_non_member_present: int = 0
    validation_members: int = 0
    validation_non_members: int = 0


def read_functions(root: Path, language: str) -> list[dict[str, str]]:
    """Require the two modes to describe the same labelled source functions."""
    metadata = None
    for mode in MODES:
        folder = root / language / mode
        for name in ("frequency.csv", "functions.csv", "per_function.csv", "state.sqlite"):
            if not (folder / name).is_file():
                raise FileNotFoundError(f"Incomplete block output: {folder / name}")
        with (folder / "functions.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle, delimiter=";"))
        if not rows:
            raise ValueError(f"No functions in {folder}")
        required = ("source_row", "content_sha256", "membership")
        if any(key not in rows[0] for key in required):
            raise ValueError(f"Missing function columns in {folder}")
        for index, row in enumerate(rows):
            if row["source_row"] != str(index) or row["membership"] not in LABELS:
                raise ValueError(f"Invalid function row or label in {folder}: {index}")
            if not row["content_sha256"]:
                raise ValueError(f"Missing content hash in {folder}: {index}")
        identity = [tuple(row[key] for key in required) for row in rows]
        if metadata is None:
            metadata = identity
        elif identity != metadata:
            raise ValueError(f"Parent and nested modes disagree for {language}")
    return [dict(zip(("source_row", "content_sha256", "membership"), row))
            for row in metadata]


def assign_folds(functions: list[dict[str, str]], folds: int, seed: int) -> list[int]:
    """Stratify by label and keep repeated source content in one fold."""
    groups: dict[str, list[int]] = defaultdict(list)
    for index, function in enumerate(functions):
        groups[function["content_sha256"]].append(index)
    by_label: dict[str, list[list[int]]] = {label: [] for label in LABELS}
    for rows in groups.values():
        labels = {functions[index]["membership"] for index in rows}
        if len(labels) != 1:
            raise ValueError("The same source content has conflicting membership labels")
        by_label[labels.pop()].append(rows)
    assignment = [-1] * len(functions)
    counts = {label: [0] * folds for label in LABELS}
    rng = random.Random(seed)
    for label in LABELS:
        if len(by_label[label]) < folds:
            raise ValueError(f"{label} has fewer than {folds} unique content groups")
        rng.shuffle(by_label[label])
        by_label[label].sort(key=lambda rows: -len(rows))
        for rows in by_label[label]:
            fold = min(range(folds), key=lambda i: (counts[label][i],
                                                    sum(counts[other][i] for other in LABELS), i))
            for index in rows:
                assignment[index] = fold
            counts[label][fold] += len(rows)
    return assignment


def read_candidate_blocks(root: Path, language: str, functions: list[dict[str, str]],
                          min_train_support: int) -> dict[tuple[str, str], Block]:
    """Use label-free global support to limit the large per-function CSV scan."""
    csv.field_size_limit(max(csv.field_size_limit(), 1_000_000_000))
    blocks = {}
    for mode in MODES:
        folder = root / language / mode
        connection = sqlite3.connect(f"file:{folder / 'state.sqlite'}?mode=ro", uri=True)
        try:
            for (blob,) in connection.execute(
                    "SELECT ids FROM frequency WHERE functions >= ?", (min_train_support,)):
                ids = struct.unpack(f"<{len(blob) // 4}I", blob)
                key = (mode, json.dumps(ids))
                blocks[key] = Block(mode=mode, token_ids=key[1])
        finally:
            connection.close()
        with (folder / "per_function.csv").open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle, delimiter=";")
            required = {"source_row", "token_ids", "token_text", "membership"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"Missing per-function columns in {folder}")
            for row in reader:
                key = (mode, row["token_ids"])
                block = blocks.get(key)
                if block is None:
                    continue
                index = int(row["source_row"])
                if index < 0 or index >= len(functions) or row["membership"] != functions[index]["membership"]:
                    raise ValueError(f"Mismatched block row in {folder}: {index}")
                block.functions.add(index)
                if not block.token_text:
                    block.token_text = row["token_text"]
    return blocks


def auc(labels: list[int], scores: list[float]) -> float | None:
    """ROC AUC with half credit for tied scores."""
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    ordered = sorted(zip(scores, labels))
    ranks_positive = 0.0
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and ordered[end][0] == ordered[start][0]:
            end += 1
        average_rank = (start + 1 + end) / 2
        ranks_positive += average_rank * sum(label for _, label in ordered[start:end])
        start = end
    return (ranks_positive - positives * (positives + 1) / 2) / (positives * negatives)


def write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def analyze_language(input_dir: Path, output_dir: Path, language: str, *, folds: int = 5,
                     seed: int = 42, min_train_support: int = 5,
                     min_train_lift: float = 2.0, min_selected_folds: int = 3,
                     min_validation_support: int = 5) -> dict:
    if language not in LANGUAGES:
        raise ValueError(f"Unknown language: {language}")
    if folds < 2 or min_train_support < 1 or min_selected_folds < 1 or min_selected_folds > folds:
        raise ValueError("Invalid fold count or support threshold")
    if min_train_lift <= 1 or min_validation_support < 1:
        raise ValueError("Training lift must exceed 1 and validation support must be positive")
    functions = read_functions(input_dir, language)
    assignment = assign_folds(functions, folds, seed)
    blocks = read_candidate_blocks(input_dir, language, functions, min_train_support)
    output = output_dir / language
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "fold_assignments.csv",
              ("source_row", "content_sha256", "membership", "fold"),
              [{**row, "fold": assignment[index]} for index, row in enumerate(functions)])

    fold_rows = []
    all_scores = [0.0] * len(functions)
    for fold in range(folds):
        validation = {i for i, assigned in enumerate(assignment) if assigned == fold}
        train = set(range(len(functions))) - validation
        train_members = sum(functions[i]["membership"] == "member" for i in train)
        train_non_members = len(train) - train_members
        val_members = sum(functions[i]["membership"] == "member" for i in validation)
        val_non_members = len(validation) - val_members
        selected = []
        for block in blocks.values():
            present_train = block.functions & train
            if len(present_train) < min_train_support:
                continue
            member_present = sum(functions[i]["membership"] == "member" for i in present_train)
            non_member_present = len(present_train) - member_present
            member_rate = (member_present + 0.5) / (train_members + 1)
            non_member_rate = (non_member_present + 0.5) / (train_non_members + 1)
            lift = member_rate / non_member_rate
            if lift < min_train_lift:
                continue
            selected.append((block, math.log(lift)))
            block.selected_folds += 1
            block.validation_members += val_members
            block.validation_non_members += val_non_members
            for index in block.functions & validation:
                if functions[index]["membership"] == "member":
                    block.validation_member_present += 1
                else:
                    block.validation_non_member_present += 1
                all_scores[index] += math.log(lift)
        fold_rows.append({"fold": fold, "train_members": train_members,
                          "train_non_members": train_non_members,
                          "validation_members": val_members,
                          "validation_non_members": val_non_members,
                          "selected_blocks": len(selected),
                          "validation_auc": auc(
                              [int(functions[i]["membership"] == "member") for i in sorted(validation)],
                              [all_scores[i] for i in sorted(validation)])})

    block_rows = []
    for block in blocks.values():
        member_present = block.validation_member_present
        non_member_present = block.validation_non_member_present
        support = member_present + non_member_present
        if block.selected_folds < min_selected_folds or support < min_validation_support:
            continue
        member_rate = member_present / block.validation_members
        non_member_rate = non_member_present / block.validation_non_members
        validation_lift = ((member_present + 0.5) / (block.validation_members + 1) /
                           ((non_member_present + 0.5) / (block.validation_non_members + 1)))
        preview = block.token_text.replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")[:160]
        block_rows.append({"language": language, "mode": block.mode,
                           "token_ids": block.token_ids, "token_text": block.token_text,
                           "token_preview": preview,
                           "n_tokens": len(json.loads(block.token_ids)),
                           "selected_folds": block.selected_folds,
                           "validation_members": block.validation_members,
                           "validation_non_members": block.validation_non_members,
                           "validation_member_present": member_present,
                           "validation_non_member_present": non_member_present,
                           "validation_support": support,
                           "validation_member_rate": member_rate,
                           "validation_non_member_rate": non_member_rate,
                           "validation_rate_difference": member_rate - non_member_rate,
                           "validation_lift_smoothed": validation_lift,
                           "heldout_member_rate_higher": int(member_rate > non_member_rate)})
    block_rows.sort(key=lambda row: (-row["heldout_member_rate_higher"],
                                     -row["validation_rate_difference"],
                                     -row["validation_support"], row["mode"], row["token_ids"]))
    write_csv(output / "blocks.csv", (
        "language", "mode", "token_ids", "token_preview", "token_text", "n_tokens", "selected_folds",
        "validation_members", "validation_non_members", "validation_member_present",
        "validation_non_member_present", "validation_support", "validation_member_rate",
        "validation_non_member_rate", "validation_rate_difference", "validation_lift_smoothed",
        "heldout_member_rate_higher"), block_rows)
    write_csv(output / "folds.csv", (
        "fold", "train_members", "train_non_members", "validation_members",
        "validation_non_members", "selected_blocks", "validation_auc"), fold_rows)
    mean_fold_auc = sum(row["validation_auc"] for row in fold_rows) / folds
    overall_auc = auc([int(row["membership"] == "member") for row in functions], all_scores)
    summary = {"language": language, "functions": len(functions), "folds": folds,
               "seed": seed, "min_train_support": min_train_support,
               "min_train_lift": min_train_lift,
               "min_selected_folds": min_selected_folds,
               "min_validation_support": min_validation_support,
               "candidate_blocks": len(blocks), "reported_blocks": len(block_rows),
               "higher_heldout_member_rate_blocks": sum(row["heldout_member_rate_higher"] for row in block_rows),
               "mean_fold_auc": mean_fold_auc,
               "pooled_out_of_fold_auc": overall_auc}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path,
                        default=PROJECT_ROOT / "data/results/token_ablation")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "data/results/token_ablation_analysis")
    parser.add_argument("--languages", nargs="+", choices=LANGUAGES, default=LANGUAGES)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-train-support", type=int, default=5)
    parser.add_argument("--min-train-lift", type=float, default=2.0)
    parser.add_argument("--min-selected-folds", type=int, default=3)
    parser.add_argument("--min-validation-support", type=int, default=5)
    args = parser.parse_args()
    for language in args.languages:
        summary = analyze_language(args.input_dir, args.output_dir, language,
                                   folds=args.folds, seed=args.seed,
                                   min_train_support=args.min_train_support,
                                   min_train_lift=args.min_train_lift,
                                   min_selected_folds=args.min_selected_folds,
                                   min_validation_support=args.min_validation_support)
        print(f"{language}: {summary['reported_blocks']} reported blocks, "
              f"{summary['higher_heldout_member_rate_blocks']} with higher held-out member rate, "
              f"mean fold AUC {summary['mean_fold_auc']:.3f}", flush=True)


if __name__ == "__main__":
    main()
