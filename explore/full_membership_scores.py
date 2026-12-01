"""Score every public training source with the negative-loss MIA baseline.

The default runs Go, Java, Python, Ruby, and Rust in one model process. Each
source row is committed to SQLite before the next one starts, so a cluster job
can resume. Completed rows are exported as semicolon CSVs and one Excel
workbook with a worksheet per language.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from explore import local

LANGUAGES = ("Go", "Java", "Python", "Ruby", "Rust")
CHART_SHEETS = {language: f"{language} score chart" for language in LANGUAGES}
SPLIT = "train"
LABELS = {"non-member": 0, "member": 1}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_COLUMNS = (
    "language", "source_row", "sample_id", "membership", "label",
    "loss", "score", "confidence", "token_count", "status",
    "content_chars", "content_sha256", "content_preview_json",
    "dataset_id", "dataset_revision", "split", "model_id",
    "model_revision", "max_length", "device", "dtype",
)
SQL_COLUMNS = (
    "source_row", "sample_id", "membership", "label", "loss", "score",
    "confidence", "token_count", "status", "content_chars",
    "content_sha256", "content_preview_json",
)


def write_status(output_dir: Path, status: dict) -> None:
    """Persist a small status snapshot for an unattended cluster run."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "status.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({**status, "updated_at_utc":
                                     datetime.now(timezone.utc).isoformat()}, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def log_event(event: str, **fields) -> None:
    print(json.dumps({"event": event, **fields}), flush=True)


def open_state(folder: Path, config: dict) -> tuple[sqlite3.Connection, int]:
    """Open one language checkpoint and validate all scoring settings."""
    folder.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(folder / "state.sqlite")
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("""CREATE TABLE IF NOT EXISTS metadata (
        key TEXT PRIMARY KEY, value TEXT NOT NULL
    )""")
    connection.execute("""CREATE TABLE IF NOT EXISTS scores (
        source_row INTEGER PRIMARY KEY,
        sample_id TEXT NOT NULL,
        membership TEXT NOT NULL,
        label INTEGER NOT NULL,
        loss REAL,
        score REAL,
        confidence REAL,
        token_count INTEGER,
        status TEXT NOT NULL,
        content_chars INTEGER,
        content_sha256 TEXT,
        content_preview_json TEXT
    )""")
    requested = json.dumps(config, sort_keys=True)
    existing = connection.execute("SELECT value FROM metadata WHERE key='config'").fetchone()
    if existing and existing[0] != requested:
        connection.close()
        raise ValueError(f"Existing checkpoint uses different settings: {folder}")
    if existing is None:
        with connection:
            connection.execute("INSERT INTO metadata (key, value) VALUES ('config', ?)",
                               (requested,))
    count, last_row = connection.execute(
        "SELECT COUNT(*), MAX(source_row) FROM scores").fetchone()
    next_row = 0 if last_row is None else last_row + 1
    if count != next_row or next_row > config["dataset_rows"]:
        connection.close()
        raise ValueError(f"Checkpoint rows are not a contiguous prefix: {folder}")
    return connection, next_row


def score_source(content: str, model, tokenizer, device, max_length: int) -> dict:
    """Use the same one-pass negative language-model loss as the baseline."""
    import torch

    tokens = tokenizer(content, return_tensors="pt", truncation=True,
                       max_length=max_length).to(device)
    token_count = int(tokens["input_ids"].shape[1])
    if token_count < 2:
        return {"loss": None, "score": None, "confidence": None,
                "token_count": token_count, "status": "too_short"}
    with torch.inference_mode():
        loss = float(model(**tokens, labels=tokens["input_ids"], use_cache=False).loss.item())
    if not math.isfinite(loss):
        return {"loss": None, "score": None, "confidence": None,
                "token_count": token_count, "status": "nonfinite_loss"}
    score = -loss
    return {"loss": loss, "score": score, "confidence": math.exp(score),
            "token_count": token_count, "status": "ok"}


def score_language(dataset, language: str, connection: sqlite3.Connection,
                   start_row: int, scorer, *, progress: bool = True,
                   on_commit=None) -> None:
    """Score every remaining row, committing each result before proceeding."""
    indexes = range(start_row, len(dataset))
    if progress:
        from tqdm.auto import tqdm

        indexes = tqdm(indexes, total=len(dataset), initial=start_row,
                       desc=f"{language}/{SPLIT}", unit="source")
    for source_row in indexes:
        row = dataset[source_row]
        membership = row.get("membership")
        if membership not in LABELS:
            raise ValueError(f"{language}/{SPLIT} row {source_row}: unknown membership {membership!r}")
        content = row.get("content")
        if not isinstance(content, str) or not content.strip():
            metrics = {"loss": None, "score": None, "confidence": None,
                       "token_count": None, "status": "empty_content"}
            content_chars = 0
            content_hash = ""
            preview = ""
        else:
            metrics = scorer(content)
            content_chars = len(content)
            content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
            preview = json.dumps(content[:300], ensure_ascii=False)
        sample_id = row.get("sample_id") or f"{language.lower()}-{SPLIT}-{source_row}"
        values = {
            "source_row": source_row, "sample_id": str(sample_id),
            "membership": membership, "label": LABELS[membership],
            **metrics, "content_chars": content_chars,
            "content_sha256": content_hash, "content_preview_json": preview,
        }
        with connection:
            connection.execute(
                f"INSERT INTO scores ({', '.join(SQL_COLUMNS)}) VALUES ({', '.join('?' for _ in SQL_COLUMNS)})",
                tuple(values[column] for column in SQL_COLUMNS),
            )
        if on_commit is not None:
            on_commit(source_row + 1, len(dataset))


def result_rows(connection: sqlite3.Connection, language: str, config: dict):
    """Yield workbook and CSV rows in original dataset order."""
    query = f"SELECT {', '.join(SQL_COLUMNS)} FROM scores ORDER BY source_row"
    for values in connection.execute(query):
        stored = dict(zip(SQL_COLUMNS, values))
        yield {
            "language": language, **stored,
            "dataset_id": config["dataset_id"],
            "dataset_revision": config["dataset_revision"],
            "split": config["split"], "model_id": config["model_id"],
            "model_revision": config["model_revision"],
            "max_length": config["max_length"],
            "device": config["device"], "dtype": config["dtype"],
        }


def export_language_csv(folder: Path, language: str, connection: sqlite3.Connection,
                        config: dict) -> dict:
    """Export all rows and record how many received a finite score."""
    csv_path = folder / "scores.csv"
    temporary = csv_path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS, delimiter=";")
        writer.writeheader()
        writer.writerows(result_rows(connection, language, config))
    temporary.replace(csv_path)
    counts = dict(connection.execute(
        "SELECT status, COUNT(*) FROM scores GROUP BY status").fetchall())
    summary = {"language": language, "dataset_rows": config["dataset_rows"],
               "status_counts": counts, "configuration": config}
    summary_path = folder / "summary.json"
    summary_temp = summary_path.with_suffix(".json.tmp")
    summary_temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary_temp.replace(summary_path)
    return summary


def export_workbook(output_dir: Path, configs: dict[str, dict]) -> Path:
    """Create language sheets and sorted score charts for every language."""
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell

    workbook = Workbook(write_only=True)
    for language in LANGUAGES:
        config = configs[language]
        connection, next_row = open_state(output_dir / language, config)
        try:
            if next_row != config["dataset_rows"]:
                raise ValueError(f"{language}: only {next_row}/{config['dataset_rows']} rows scored")
            sheet = workbook.create_sheet(language)
            sheet.freeze_panes = "A2"
            sheet.append(OUTPUT_COLUMNS)
            for row in result_rows(connection, language, config):
                cells = []
                for column in OUTPUT_COLUMNS:
                    value = row[column]
                    if isinstance(value, str):
                        cell = WriteOnlyCell(sheet, value=value)
                        cell.data_type = "s"
                        cells.append(cell)
                    else:
                        cells.append(value)
                sheet.append(cells)
        finally:
            connection.close()
    path = output_dir / "all_languages.xlsx"
    temporary = path.with_suffix(".tmp.xlsx")
    workbook.save(temporary)
    temporary.replace(path)
    from explore.membership_score_charts import add_charts_to_file

    add_charts_to_file(path)
    return path


def sorted_class_scores(rows, language: str) -> dict[str, list[float]]:
    """Collect finite scores in ascending order within each class."""
    scores = {"member": [], "non-member": []}
    for row in rows:
        score = row["score"]
        if row["status"] == "ok" and isinstance(score, (int, float)) and math.isfinite(score):
            if row["membership"] not in scores:
                raise ValueError(f"Unexpected {language} membership: {row['membership']!r}")
            scores[row["membership"]].append(float(score))
    for values in scores.values():
        values.sort()
    return scores


def load_model(model_id: str, model_revision: str, device, dtype):
    """Load the pinned tokenizer and model once for all five languages."""
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    revision = None if Path(model_id).is_dir() else model_revision
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    dtype_key = "dtype" if int(transformers.__version__.split(".", 1)[0]) >= 5 else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, low_cpu_mem_usage=True,
        **{dtype_key: dtype},
    ).to(device).eval()
    return model, tokenizer


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "data/results/full_membership_scores")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"),
                        default="auto")
    parser.add_argument("--max-length", type=int, default=16384)
    parser.add_argument("--model-id", default=local.MODEL_ID)
    parser.add_argument("--model-revision", default=local.MODEL_REVISION)
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args(argv)
    if not 2 <= args.max_length <= 16384:
        parser.error("--max-length must be between 2 and 16384")

    import torch
    from datasets import load_dataset

    device_name = args.device
    if device_name == "auto":
        device_name = ("cuda" if torch.cuda.is_available() else
                       "mps" if torch.backends.mps.is_available() else "cpu")
    if device_name == "cuda":
        local.check_cuda_compatibility()
    elif device_name == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    dtype_name = args.dtype
    if dtype_name == "auto":
        dtype_name = "float32" if device_name == "cpu" else "float16"
    device = torch.device(device_name)
    dtype = getattr(torch, dtype_name)
    model = tokenizer = None
    configs = {}
    status = {"state": "starting", "language": None, "completed_rows": 0}
    write_status(args.output_dir, status)
    try:
        for language in LANGUAGES:
            status.update(state="loading_dataset", language=language, completed_rows=0)
            write_status(args.output_dir, status)
            dataset = load_dataset(local.DATASET_ID, language, split=SPLIT,
                                   revision=local.DATASET_REVISION, cache_dir=args.cache_dir)
            config = {"dataset_id": local.DATASET_ID,
                      "dataset_revision": local.DATASET_REVISION,
                      "dataset_rows": len(dataset), "split": SPLIT,
                      "model_id": args.model_id, "model_revision": args.model_revision,
                      "max_length": args.max_length, "device": device_name,
                      "dtype": dtype_name}
            configs[language] = config
            folder = args.output_dir / language
            connection, next_row = open_state(folder, config)
            status.update(state="scoring", completed_rows=next_row,
                          total_rows=len(dataset))
            write_status(args.output_dir, status)
            log_event("language-start", language=language, split=SPLIT,
                      total_rows=len(dataset), resume_at=next_row)
            try:
                if next_row < len(dataset):
                    if model is None:
                        model, tokenizer = load_model(args.model_id, args.model_revision,
                                                      device, dtype)

                    def checkpoint(completed_rows, total_rows):
                        status["completed_rows"] = completed_rows
                        if completed_rows % 100 == 0 or completed_rows == total_rows:
                            write_status(args.output_dir, status)

                    score_language(
                        dataset, language, connection, next_row,
                        lambda content: score_source(content, model, tokenizer,
                                                     device, args.max_length),
                        on_commit=checkpoint,
                    )
                status.update(state="exporting_csv", completed_rows=len(dataset))
                write_status(args.output_dir, status)
                summary = export_language_csv(folder, language, connection, config)
                log_event("language-complete", language=language,
                          total_rows=len(dataset), status_counts=summary["status_counts"])
            finally:
                connection.close()
        status.update(state="exporting_workbook", language=None)
        write_status(args.output_dir, status)
        workbook = export_workbook(args.output_dir, configs)
        status.update(state="complete", workbook=str(workbook))
        write_status(args.output_dir, status)
        log_event("run-complete", workbook=str(workbook), languages=LANGUAGES)
    except Exception as error:
        status.update(state="failed", error_type=type(error).__name__,
                      error_message=str(error))
        write_status(args.output_dir, status)
        log_event("run-failed", language=status["language"],
                  completed_rows=status["completed_rows"],
                  error_type=type(error).__name__, error_message=str(error))
        raise


if __name__ == "__main__":
    main()
