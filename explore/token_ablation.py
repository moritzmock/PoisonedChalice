"""Exact token-ID removal study on one language of the full public train split.

Run one language/mode per invocation. Results are durable at function boundaries.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import math
import os
import sqlite3
import struct
from collections import defaultdict
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

LANGUAGES = ("Go", "Java", "Python", "Ruby", "Rust")
MODES = ("ngrams", "parent-blocks", "nested-blocks")
DATASET_ID = "Poisoned-Chalice/ICSE-2027-public"
DATASET_REVISION = "65da2b20d2460959d387bb4b54763f4cf0b6c022"
MODEL_ID = "bigcode/starcoder2-3b"
MODEL_REVISION = "733247c55e3f73af49ce8e9c7949bf14af205928"
BLOCK_TYPES = {
    "Go": {"block"},
    "Java": {"block", "class_body", "constructor_body", "switch_block"},
    "Python": {"block"},
    "Ruby": {"body_statement", "then", "else", "elsif", "do_block", "block", "rescue", "ensure"},
    "Rust": {"block", "declaration_list", "match_block"},
}
DETAIL_COLUMNS = (
    "language", "mode", "source_row", "sample_id", "content_sha256", "membership",
    "unit_id", "unit_kind", "n_tokens", "token_text", "token_ids", "occurrences_in_function",
    "occurrences_in_scored_prefix", "first_token_start", "first_token_end",
    "original_token_count", "ablated_token_count", "original_loss", "ablated_loss",
    "delta_loss", "original_negative_loss", "ablated_negative_loss",
    "delta_negative_loss", "loss_changed_gt_1e_6", "status",
)
FUNCTION_COLUMNS = (
    "language", "mode", "source_row", "sample_id", "content_sha256", "membership",
    "source_tokens", "scored_tokens", "truncated", "parse_has_error", "unit_count",
    "original_loss", "original_negative_loss", "status",
)
FREQUENCY_COLUMNS = ("language", "mode", "unit_kind", "n_tokens", "token_text", "token_ids",
                     "occurrences", "functions", "scored_functions", "changed_functions",
                     "mean_delta_negative_loss", "member_scored", "member_mean_delta_negative_loss",
                     "non_member_scored", "non_member_mean_delta_negative_loss")


def pack_ids(ids: tuple[int, ...]) -> bytes:
    return struct.pack(f"<{len(ids)}I", *ids)


def unpack_ids(blob: bytes) -> tuple[int, ...]:
    return struct.unpack(f"<{len(blob) // 4}I", blob)


def token_text(tokenizer, ids: tuple[int, ...]) -> str:
    return tokenizer.decode(list(ids), skip_special_tokens=False,
                            clean_up_tokenization_spaces=False)


def ngram_units(ids: list[int], special_ids: set[int]) -> dict[tuple[str, tuple[int, ...]], list[tuple[int, int]]]:
    """Count overlapping occurrences; keep positions for exact removal."""
    units = defaultdict(list)
    for start in range(len(ids)):
        for size in range(1, min(10, len(ids) - start) + 1):
            candidate = tuple(ids[start:start + size])
            if any(value in special_ids for value in candidate):
                break
            units[("ngram", candidate)].append((start, start + size))
    return dict(units)


def _byte_boundaries(text: str) -> list[int]:
    boundaries = [0]
    for char in text:
        boundaries.append(boundaries[-1] + len(char.encode("utf-8")))
    return boundaries


def block_units(text: str, ids: list[int], offsets: list[tuple[int, int]],
                language: str, mode: str, parser) -> tuple[dict, bool]:
    """Map syntax blocks to complete tokenizer tokens that overlap each block."""
    tree = parser.parse(text.encode("utf-8"))
    boundaries = _byte_boundaries(text)
    candidates = []
    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        stack.extend(reversed(node.named_children))
        if node.type in BLOCK_TYPES[language] and not node.has_error:
            candidates.append((node.start_byte, node.end_byte, node.type))
    candidates.sort(key=lambda item: (item[0], -item[1], item[2]))

    # A parent has no selected block ancestor. Nested blocks have one or more.
    active: list[tuple[int, int, str]] = []
    selected = []
    for start_byte, end_byte, kind in candidates:
        while active and start_byte >= active[-1][1]:
            active.pop()
        nested = any(parent_start < start_byte or end_byte < parent_end
                     for parent_start, parent_end, _ in active)
        active.append((start_byte, end_byte, kind))
        if nested == (mode == "nested-blocks"):
            selected.append((start_byte, end_byte, kind))

    units = defaultdict(list)
    for start_byte, end_byte, kind in selected:
        start_char = bisect.bisect_left(boundaries, start_byte)
        end_char = bisect.bisect_left(boundaries, end_byte)
        touched = [index for index, (left, right) in enumerate(offsets)
                   if right > start_char and left < end_char and right > left]
        if not touched:
            continue
        first, last = touched[0], touched[-1] + 1
        units[(kind, tuple(ids[first:last]))].append((first, last))
    return dict(units), bool(tree.root_node.has_error)


def prefix_ranges(ranges: list[tuple[int, int]], limit: int) -> list[tuple[int, int]]:
    """Choose leftmost non-overlapping occurrences wholly in the scored prefix."""
    kept = []
    end = 0
    for start, stop in sorted(ranges):
        if start >= end and stop <= limit:
            kept.append((start, stop))
            end = stop
    return kept


def remove_ranges(ids: list[int], ranges: list[tuple[int, int]]) -> list[int]:
    mask = bytearray(len(ids))
    for start, stop in ranges:
        mask[start:stop] = b"\x01" * (stop - start)
    return [value for index, value in enumerate(ids) if not mask[index]]


@torch.inference_mode()
def score_ids(model, ids: list[int], device: torch.device) -> float | None:
    if len(ids) < 2:
        return None
    tensor = torch.tensor([ids], dtype=torch.long, device=device)
    loss = float(model(input_ids=tensor, labels=tensor, use_cache=False).loss.item())
    return loss if math.isfinite(loss) else None


def open_output(path: Path, columns: tuple[str, ...], committed_size: int | None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if committed_size is None:
        if path.exists():
            raise RuntimeError(f"Untracked output exists: {path}")
        handle = path.open("w+", encoding="utf-8", newline="")
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter=";", extrasaction="ignore")
        writer.writeheader()
        handle.flush()
        os.fsync(handle.fileno())
    else:
        if not path.exists() or path.stat().st_size < committed_size:
            raise RuntimeError(f"Output is missing committed data: {path}")
        handle = path.open("r+", encoding="utf-8", newline="")
        handle.seek(committed_size)
        handle.truncate()
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter=";", extrasaction="ignore")
    handle.seek(0, os.SEEK_END)
    return handle, writer


def init_state(conn: sqlite3.Connection, config: dict, detail_path: Path,
               function_path: Path):
    conn.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute("CREATE TABLE IF NOT EXISTS progress (id INTEGER PRIMARY KEY CHECK(id=1), "
                 "next_row INTEGER NOT NULL, detail_size INTEGER NOT NULL, function_size INTEGER NOT NULL)")
    conn.execute("CREATE TABLE IF NOT EXISTS frequency (kind TEXT NOT NULL, ids BLOB NOT NULL, "
                 "occurrences INTEGER NOT NULL, functions INTEGER NOT NULL, "
                 "scored INTEGER NOT NULL, changed INTEGER NOT NULL, delta_sum REAL NOT NULL, "
                 "member_scored INTEGER NOT NULL, member_delta_sum REAL NOT NULL, "
                 "non_member_scored INTEGER NOT NULL, non_member_delta_sum REAL NOT NULL, "
                 "PRIMARY KEY(kind, ids)) WITHOUT ROWID")
    fingerprint = json.dumps(config, sort_keys=True)
    old = conn.execute("SELECT value FROM metadata WHERE key='config'").fetchone()
    if old and old[0] != fingerprint:
        raise RuntimeError("Existing output was created with different settings; choose a new output directory")
    if not old:
        conn.execute("INSERT INTO metadata VALUES ('config', ?)", (fingerprint,))
        conn.commit()
    progress = conn.execute("SELECT next_row, detail_size, function_size FROM progress WHERE id=1").fetchone()
    detail_file, detail_writer = open_output(detail_path, DETAIL_COLUMNS, progress[1] if progress else None)
    function_file, function_writer = open_output(function_path, FUNCTION_COLUMNS, progress[2] if progress else None)
    if not progress:
        with conn:
            conn.execute("INSERT INTO progress VALUES (1, 0, ?, ?)",
                         (detail_file.tell(), function_file.tell()))
        progress = (0, detail_file.tell(), function_file.tell())
    return progress[0], detail_file, detail_writer, function_file, function_writer


def export_frequency(conn: sqlite3.Connection, path: Path, language: str, mode: str, tokenizer):
    temporary = path.with_suffix(".tmp.csv")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FREQUENCY_COLUMNS, delimiter=";")
        writer.writeheader()
        for (kind, blob, occurrences, functions, scored, changed, delta_sum,
             member_scored, member_delta, non_member_scored, non_member_delta) in conn.execute(
                "SELECT kind, ids, occurrences, functions, scored, changed, delta_sum, "
                "member_scored, member_delta_sum, non_member_scored, non_member_delta_sum "
                "FROM frequency ORDER BY kind, ids"):
            ids = unpack_ids(blob)
            writer.writerow(dict(language=language, mode=mode, unit_kind=kind,
                                 n_tokens=len(ids), token_text=token_text(tokenizer, ids),
                                 token_ids=json.dumps(ids),
                                 occurrences=occurrences, functions=functions,
                                 scored_functions=scored, changed_functions=changed,
                                 mean_delta_negative_loss=delta_sum / scored if scored else "",
                                 member_scored=member_scored,
                                 member_mean_delta_negative_loss=member_delta / member_scored if member_scored else "",
                                 non_member_scored=non_member_scored,
                                 non_member_mean_delta_negative_loss=non_member_delta / non_member_scored if non_member_scored else ""))
    temporary.replace(path)


def run(args, dataset=None, tokenizer=None, model=None, parser=None):
    """Process every source row, with a transaction and CSV checkpoint per row."""
    import transformers
    import tree_sitter_language_pack

    destination = args.output_dir / args.language / args.mode
    destination.mkdir(parents=True, exist_ok=True)
    config = dict(language=args.language, mode=args.mode, dataset_id=args.dataset_id,
                  dataset_revision=args.dataset_revision, model_id=args.model_id,
                  model_revision=args.model_revision, max_length=args.max_length,
                  dtype=args.dtype, parser_version=getattr(tree_sitter_language_pack, "__version__", "0.10.0"),
                  transformers_version=transformers.__version__)
    conn = sqlite3.connect(destination / "state.sqlite")
    next_row, detail_file, detail_writer, function_file, function_writer = init_state(
        conn, config, destination / "per_function.csv", destination / "functions.csv")
    try:
        if dataset is None:
            dataset = load_dataset(args.dataset_id, args.language, split="train",
                                   revision=args.dataset_revision, cache_dir=args.cache_dir)
        if tokenizer is None:
            revision = None if Path(args.model_id).is_dir() else args.model_revision
            tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=revision, use_fast=True)
        if not tokenizer.is_fast:
            raise RuntimeError("Block-to-token alignment requires a fast tokenizer")
        device = torch.device(args.device)
        if model is None:
            revision = None if Path(args.model_id).is_dir() else args.model_revision
            dtype = getattr(torch, args.dtype)
            model = AutoModelForCausalLM.from_pretrained(
                args.model_id, revision=revision, torch_dtype=dtype,
                low_cpu_mem_usage=True).to(device).eval()
        if args.mode != "ngrams" and parser is None:
            parser = tree_sitter_language_pack.get_parser(args.language.lower())
        special_ids = set(tokenizer.all_special_ids)
        print(f"{args.language}/{args.mode}: {len(dataset)} train rows; resume at {next_row}", flush=True)
        for source_row in tqdm(range(next_row, len(dataset)), desc=f"{args.language}/{args.mode}"):
            row = dataset[source_row]
            content = row.get("content")
            sample_id = row.get("sample_id") or f"{args.language.lower()}-train-{source_row}"
            membership = row.get("membership") or ""
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest() if isinstance(content, str) else ""
            common = dict(language=args.language, mode=args.mode, source_row=source_row,
                          sample_id=sample_id, content_sha256=digest, membership=membership)
            frequencies = []
            if not isinstance(content, str) or not content.strip():
                function_writer.writerow({**common, "status": "empty_content", "unit_count": 0})
            else:
                encoding = tokenizer(content, add_special_tokens=True, truncation=False,
                                     return_offsets_mapping=True)
                ids = list(encoding["input_ids"])
                offsets = list(map(tuple, encoding["offset_mapping"]))
                prefix = ids[:args.max_length]
                original_loss = score_ids(model, prefix, device)
                if args.mode == "ngrams":
                    units = ngram_units(ids, special_ids)
                    parse_has_error = ""
                else:
                    units, parse_has_error = block_units(
                        content, ids, offsets, args.language, args.mode, parser)
                function_writer.writerow({**common, "source_tokens": len(ids),
                    "scored_tokens": len(prefix), "truncated": int(len(ids) > len(prefix)),
                    "parse_has_error": parse_has_error, "unit_count": len(units),
                    "original_loss": original_loss, "original_negative_loss":
                    -original_loss if original_loss is not None else "",
                    "status": "ok" if original_loss is not None else
                    "too_short" if len(prefix) < 2 else "nonfinite_loss"})
                for unit_id, ((kind, unit_ids), positions) in enumerate(units.items()):
                    selected = prefix_ranges(positions, len(prefix))
                    ablated = remove_ranges(prefix, selected) if selected else prefix
                    if original_loss is None:
                        status, ablated_loss = (
                            "original_too_short" if len(prefix) < 2 else "original_nonfinite_loss", None)
                    elif not selected:
                        status, ablated_loss = "outside_scored_prefix", None
                    elif len(ablated) < 2:
                        status, ablated_loss = "ablated_too_short", None
                    else:
                        ablated_loss = score_ids(model, ablated, device)
                        status = "ok" if ablated_loss is not None else "nonfinite_loss"
                    delta = ablated_loss - original_loss if ablated_loss is not None and original_loss is not None else None
                    detail_writer.writerow({**common, "unit_id": unit_id,
                        "unit_kind": kind, "n_tokens": len(unit_ids),
                        "token_text": token_text(tokenizer, unit_ids),
                        "token_ids": json.dumps(unit_ids),
                        "occurrences_in_function": len(positions),
                        "occurrences_in_scored_prefix": len(selected),
                        "first_token_start": positions[0][0], "first_token_end": positions[0][1],
                        "original_token_count": len(prefix),
                        "ablated_token_count": len(ablated) if selected else "",
                        "original_loss": original_loss, "ablated_loss": ablated_loss,
                        "delta_loss": delta,
                        "original_negative_loss": -original_loss if original_loss is not None else "",
                        "ablated_negative_loss": -ablated_loss if ablated_loss is not None else "",
                        "delta_negative_loss": -delta if delta is not None else "",
                        "loss_changed_gt_1e_6": int(abs(delta) > 1e-6) if delta is not None else "",
                        "status": status})
                    score_delta = -delta if delta is not None else 0.0
                    scored = int(delta is not None)
                    frequencies.append((kind, pack_ids(unit_ids), len(positions), 1,
                                        scored, int(scored and abs(delta) > 1e-6), score_delta,
                                        int(scored and membership == "member"),
                                        score_delta if scored and membership == "member" else 0.0,
                                        int(scored and membership == "non-member"),
                                        score_delta if scored and membership == "non-member" else 0.0))
            for handle in (detail_file, function_file):
                handle.flush()
                os.fsync(handle.fileno())
            with conn:
                conn.executemany("INSERT INTO frequency VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                                 "ON CONFLICT(kind, ids) DO UPDATE SET "
                                 "occurrences=occurrences+excluded.occurrences, "
                                 "functions=functions+1, scored=scored+excluded.scored, "
                                 "changed=changed+excluded.changed, delta_sum=delta_sum+excluded.delta_sum, "
                                 "member_scored=member_scored+excluded.member_scored, "
                                 "member_delta_sum=member_delta_sum+excluded.member_delta_sum, "
                                 "non_member_scored=non_member_scored+excluded.non_member_scored, "
                                 "non_member_delta_sum=non_member_delta_sum+excluded.non_member_delta_sum", frequencies)
                conn.execute("UPDATE progress SET next_row=?, detail_size=?, function_size=? WHERE id=1",
                             (source_row + 1, detail_file.tell(), function_file.tell()))
        export_frequency(conn, destination / "frequency.csv", args.language, args.mode, tokenizer)
        print(f"Completed {args.language}/{args.mode}: {len(dataset)} rows", flush=True)
    finally:
        detail_file.close()
        function_file.close()
        conn.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", required=True, choices=LANGUAGES)
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--dataset-id", default=DATASET_ID)
    parser.add_argument("--dataset-revision", default=DATASET_REVISION)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    parser.add_argument("--dtype", choices=("float16", "float32", "bfloat16"), default="float16")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/token_ablation"))
    args = parser.parse_args(argv)
    if not 2 <= args.max_length <= 16384:
        parser.error("--max-length must be between 2 and 16384")
    return args


if __name__ == "__main__":
    run(parse_args())
