"""Count overlapping 1–10-token windows by membership class and language.

Windows use exact StarCoder2 tokenizer IDs. SQLite keeps counts off RAM and
checkpoints completed batches so an interrupted run can resume.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

LANGUAGES = ("Go", "Java", "Python", "Ruby", "Rust")
LABELS = ("member", "non-member")
SIZES = tuple(range(1, 11))
DATASET_ID = "Poisoned-Chalice/ICSE-2027-public"
DATASET_REVISION = "65da2b20d2460959d387bb4b54763f4cf0b6c022"
DATASET_SPLIT = "train"
TOKENIZER_ID = "bigcode/starcoder2-3b"
TOKENIZER_REVISION = "733247c55e3f73af49ce8e9c7949bf14af205928"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
COLUMNS = (
    "n_tokens", "token_ids", "token_text_json", "exclusive_class",
    "member_occurrences", "non_member_occurrences",
    "member_documents", "non_member_documents",
    "member_document_rate", "non_member_document_rate",
    "member_per_1000_windows", "non_member_per_1000_windows",
)
EXCEL_MAX_ROWS = 1_048_576
UPSERT = """
INSERT INTO frequency (ids, member_occurrences, non_member_occurrences,
                       member_documents, non_member_documents)
VALUES (?, ?, ?, ?, ?)
ON CONFLICT(ids) DO UPDATE SET
    member_occurrences = member_occurrences + excluded.member_occurrences,
    non_member_occurrences = non_member_occurrences + excluded.non_member_occurrences,
    member_documents = member_documents + excluded.member_documents,
    non_member_documents = non_member_documents + excluded.non_member_documents
"""


@dataclass
class State:
    size: int
    connection: sqlite3.Connection
    progress: dict

    @property
    def next_row(self) -> int:
        return self.progress["next_row"]


class XlsxRows:
    """Stream typed rows into an Excel workbook, starting a new sheet as needed."""

    def __init__(self, title: str, max_rows: int = EXCEL_MAX_ROWS):
        from openpyxl import Workbook

        self.workbook = Workbook(write_only=True)
        self.title = title
        self.max_rows = max_rows
        self.sheet_number = 0
        self.data_rows = 0
        self._new_sheet()

    def _new_sheet(self) -> None:
        self.sheet_number += 1
        self.sheet = self.workbook.create_sheet(f"{self.title}_{self.sheet_number}")
        self.sheet.freeze_panes = "A2"
        self.sheet.append(COLUMNS)
        self.data_rows = 0

    def writerow(self, row: dict) -> None:
        if self.data_rows >= self.max_rows - 1:
            self._new_sheet()
        self.sheet.append([row[column] for column in COLUMNS])
        self.data_rows += 1

    def save(self, path: Path) -> None:
        self.workbook.save(path)


def open_state(folder: Path, size: int, config: dict) -> State:
    folder.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(folder / "state.sqlite")
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("""CREATE TABLE IF NOT EXISTS frequency (
        ids BLOB PRIMARY KEY,
        member_occurrences INTEGER NOT NULL,
        non_member_occurrences INTEGER NOT NULL,
        member_documents INTEGER NOT NULL,
        non_member_documents INTEGER NOT NULL
    ) WITHOUT ROWID""")
    connection.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    requested = json.dumps({**config, "size": size}, sort_keys=True)
    stored = connection.execute("SELECT value FROM metadata WHERE key='config'").fetchone()
    if stored and stored[0] != requested:
        connection.close()
        raise ValueError(f"Existing count database has different inputs: {folder}")
    if stored is None:
        progress = {"next_row": 0, "rows": {label: 0 for label in LABELS},
                    "windows": {label: 0 for label in LABELS}, "skipped_rows": 0}
        with connection:
            connection.execute("INSERT INTO metadata VALUES ('config', ?)", (requested,))
            connection.execute("INSERT INTO metadata VALUES ('progress', ?)",
                               (json.dumps(progress),))
    else:
        progress = json.loads(connection.execute(
            "SELECT value FROM metadata WHERE key='progress'").fetchone()[0])
    return State(size, connection, progress)


def window_counts(token_ids: list[int], size: int, special_ids: set[int]) -> Counter[bytes]:
    """Count every stride-one window without joining across a special token."""
    counts: Counter[bytes] = Counter()
    if len(token_ids) < size:
        return counts
    bad_prefix = [0]
    for token_id in token_ids:
        bad_prefix.append(bad_prefix[-1] + (token_id in special_ids))
    pack = struct.Struct(f"<{size}I").pack
    for start in range(len(token_ids) - size + 1):
        if bad_prefix[start + size] == bad_prefix[start]:
            counts[pack(*token_ids[start:start + size])] += 1
    return counts


def count_batch(state: State, batch: list[tuple[int, str | None, list[int] | None]],
                special_ids: set[int]) -> None:
    """Count and checkpoint one batch atomically for one window size."""
    occurrences = {label: Counter() for label in LABELS}
    documents = {label: Counter() for label in LABELS}
    progress = {"next_row": state.next_row,
                "rows": state.progress["rows"].copy(),
                "windows": state.progress["windows"].copy(),
                "skipped_rows": state.progress["skipped_rows"]}
    for index, label, token_ids in batch:
        if index < state.next_row:
            continue
        progress["next_row"] = index + 1
        if label is None or token_ids is None:
            progress["skipped_rows"] += 1
            continue
        progress["rows"][label] += 1
        counts = window_counts(token_ids, state.size, special_ids)
        progress["windows"][label] += sum(counts.values())
        occurrences[label].update(counts)
        documents[label].update(counts.keys())

    all_ids = occurrences["member"].keys() | occurrences["non-member"].keys()
    values = ((ids, occurrences["member"][ids], occurrences["non-member"][ids],
               documents["member"][ids], documents["non-member"][ids])
              for ids in all_ids)
    with state.connection:
        state.connection.executemany(UPSERT, values)
        state.connection.execute("UPDATE metadata SET value=? WHERE key='progress'",
                                 (json.dumps(progress),))
    state.progress = progress


def export_state(state: State, tokenizer, folder: Path, *, min_docs: int) -> dict:
    """Export supported windows; the database retains every exact window."""
    connection = state.connection
    distinct, member_only, non_member_only = connection.execute("""
        SELECT COUNT(*),
               SUM(CASE WHEN non_member_documents=0 THEN 1 ELSE 0 END),
               SUM(CASE WHEN member_documents=0 THEN 1 ELSE 0 END)
        FROM frequency
    """).fetchone()
    exported = 0
    exclusive = Counter()
    frequency_path = folder / "frequency.csv"
    exclusive_path = folder / "exclusive_tokens.csv"
    frequency_temp = frequency_path.with_suffix(".csv.tmp")
    exclusive_temp = exclusive_path.with_suffix(".csv.tmp")
    frequency_xlsx = folder / "frequency.xlsx"
    exclusive_xlsx = folder / "exclusive_tokens.xlsx"
    frequency_xlsx_temp = folder / "frequency.xlsx.tmp"
    exclusive_xlsx_temp = folder / "exclusive_tokens.xlsx.tmp"
    frequency_book = XlsxRows("frequency")
    exclusive_book = XlsxRows("exclusive")
    with frequency_temp.open("w", newline="", encoding="utf-8") as frequency_file, \
            exclusive_temp.open("w", newline="", encoding="utf-8") as exclusive_file:
        frequency_writer = csv.DictWriter(frequency_file, fieldnames=COLUMNS, delimiter=";")
        exclusive_writer = csv.DictWriter(exclusive_file, fieldnames=COLUMNS, delimiter=";")
        frequency_writer.writeheader()
        exclusive_writer.writeheader()
        for ids, member_occ, non_member_occ, member_docs, non_member_docs in connection.execute("""
            SELECT ids, member_occurrences, non_member_occurrences,
                   member_documents, non_member_documents
            FROM frequency
            WHERE member_documents + non_member_documents >= ?
            ORDER BY max(member_documents, non_member_documents) DESC, ids
        """, (min_docs,)):
            token_ids = list(struct.unpack(f"<{state.size}I", ids))
            token_text = tokenizer.decode(token_ids, skip_special_tokens=False,
                                          clean_up_tokenization_spaces=False)
            exclusive_class = ("member" if member_docs and not non_member_docs else
                               "non-member" if non_member_docs and not member_docs else "")
            result = {
                "n_tokens": state.size,
                "token_ids": json.dumps(token_ids),
                "token_text_json": json.dumps(token_text, ensure_ascii=False),
                "exclusive_class": exclusive_class,
                "member_occurrences": member_occ,
                "non_member_occurrences": non_member_occ,
                "member_documents": member_docs,
                "non_member_documents": non_member_docs,
                "member_document_rate": member_docs / state.progress["rows"]["member"],
                "non_member_document_rate": non_member_docs / state.progress["rows"]["non-member"],
                "member_per_1000_windows": (1000 * member_occ / state.progress["windows"]["member"]
                                            if state.progress["windows"]["member"] else 0),
                "non_member_per_1000_windows": (
                    1000 * non_member_occ / state.progress["windows"]["non-member"]
                    if state.progress["windows"]["non-member"] else 0),
            }
            frequency_writer.writerow(result)
            frequency_book.writerow(result)
            exported += 1
            if exclusive_class:
                exclusive_writer.writerow(result)
                exclusive_book.writerow(result)
                exclusive[exclusive_class] += 1
    frequency_book.save(frequency_xlsx_temp)
    exclusive_book.save(exclusive_xlsx_temp)
    frequency_temp.replace(frequency_path)
    exclusive_temp.replace(exclusive_path)
    frequency_xlsx_temp.replace(frequency_xlsx)
    exclusive_xlsx_temp.replace(exclusive_xlsx)

    summary = {**state.progress, "n_tokens": state.size, "min_docs": min_docs,
               "distinct_windows": distinct,
               "exclusive_windows": {"member": member_only or 0,
                                     "non-member": non_member_only or 0},
               "exported_windows": exported,
               "exported_exclusive_windows": dict(exclusive)}
    summary_path = folder / "summary.json"
    summary_temp = summary_path.with_suffix(".json.tmp")
    summary_temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary_temp.replace(summary_path)
    return summary


def analyze_language(rows, tokenizer, output_dir: Path, *, sizes=SIZES,
                     min_docs: int = 5, batch_rows: int = 10,
                     progress_label: str | None = None, source_id: str = "fixture") -> dict[int, dict]:
    """Count all requested sizes in one tokenization pass, then export each size."""
    sizes = tuple(sizes)
    if not sizes or len(set(sizes)) != len(sizes) or any(size not in SIZES for size in sizes):
        raise ValueError("sizes must be distinct integers from 1 to 10")
    if min_docs < 1 or batch_rows < 1:
        raise ValueError("min_docs and batch_rows must be positive")

    config = {"source_id": source_id, "source_rows": len(rows)}
    states = {size: open_state(output_dir / f"n{size}", size, config) for size in sizes}
    try:
        first_row = min(state.next_row for state in states.values())
        if any(state.next_row > len(rows) for state in states.values()):
            raise ValueError("A count database has more rows than the current input")
        special_ids = set(tokenizer.all_special_ids)
        progress = None
        if progress_label is not None:
            from tqdm.auto import tqdm

            progress = tqdm(total=len(rows), initial=first_row, desc=progress_label,
                            unit="instance")
        try:
            for start in range(first_row, len(rows), batch_rows):
                batch = []
                for index in range(start, min(start + batch_rows, len(rows))):
                    if progress is not None:
                        progress.set_postfix_str(f"current={index + 1}, phase=tokenize",
                                                 refresh=False)
                    row = rows[index]
                    label = row.get("membership")
                    content = row.get("content")
                    if label not in LABELS or not isinstance(content, str) or not content.strip():
                        batch.append((index, None, None))
                    else:
                        batch.append((index, label,
                                      tokenizer.encode(content, add_special_tokens=False)))
                    if progress is not None:
                        progress.update(1)
                for size, state in states.items():
                    if state.next_row < start + len(batch):
                        if progress is not None:
                            progress.set_postfix_str(f"through={start + len(batch)}, counting={size}",
                                                     refresh=True)
                        count_batch(state, batch, special_ids)
        finally:
            if progress is not None:
                progress.close()

        if any(not all(state.progress["rows"][label] for label in LABELS)
               for state in states.values()):
            raise ValueError("Both labelled membership classes need at least one valid source row")
        summaries = {}
        for size, state in states.items():
            if progress_label is not None:
                print(f"Exporting {progress_label} {size}-token windows", flush=True)
            summaries[size] = export_state(state, tokenizer, output_dir / f"n{size}",
                                           min_docs=min_docs)
        return summaries
    finally:
        for state in states.values():
            state.connection.close()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--languages", nargs="+", choices=LANGUAGES, default=LANGUAGES)
    parser.add_argument("--sizes", nargs="+", type=int, default=SIZES,
                        help="Window lengths to count (default: every length from 1 to 10)")
    parser.add_argument("--min-docs", type=int, default=5,
                        help="Minimum source rows across both classes for CSV export; all counts stay in SQLite")
    parser.add_argument("--batch-rows", type=int, default=10,
                        help="Source rows per checkpoint transaction (default: 10)")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "data/results/token_frequency")
    args = parser.parse_args(argv)
    if (not args.sizes or len(set(args.sizes)) != len(args.sizes)
            or any(size not in SIZES for size in args.sizes)):
        parser.error("--sizes must contain distinct integers from 1 to 10")
    if args.min_docs < 1 or args.batch_rows < 1:
        parser.error("--min-docs and --batch-rows must be positive")

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER_ID, revision=TOKENIZER_REVISION, use_fast=True
    )
    for language in args.languages:
        dataset = load_dataset(DATASET_ID, language, split=DATASET_SPLIT,
                               revision=DATASET_REVISION, cache_dir=args.cache_dir)
        destination = args.output_dir / language
        summaries = analyze_language(
            dataset, tokenizer, destination, sizes=args.sizes, min_docs=args.min_docs,
            batch_rows=args.batch_rows, progress_label=f"{language}/{DATASET_SPLIT}",
            source_id=f"{DATASET_ID}@{DATASET_REVISION}/{language}/{DATASET_SPLIT};"
                      f"{TOKENIZER_ID}@{TOKENIZER_REVISION}",
        )
        for size, summary in summaries.items():
            print(f"{language} n={size}: {summary['exported_windows']} supported windows, "
                  f"{summary['exported_exclusive_windows']} exclusive; "
                  f"results in {destination / f'n{size}'}", flush=True)


if __name__ == "__main__":
    main()
