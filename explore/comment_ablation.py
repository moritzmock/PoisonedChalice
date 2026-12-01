"""Score the original and comment-ablated NLBSE functions from the earlier run.

The SATD-labelled (``mat``) group has three variants: original, SATD-marker
comments removed, and all comments removed. The ``vulnerable`` comparison
group has original and all-comments-removed variants. Only the pinned NLBSE
train split is loaded. Completed functions are checkpointed for cluster resume.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
from importlib import metadata
from pathlib import Path

from explore import local

PEOPLE = local.PEOPLE
GROUPS = ("mat", "vulnerable")
VARIANTS = {
    "mat": ("original", "satd_removed", "all_comments_removed"),
    "vulnerable": ("original", "all_comments_removed"),
}
SATD_PATTERN = re.compile(r"\b(?:TODO|FIXME|HACK|XXX|TBD|WORKAROUND)\b", re.I)
TRANSFORM_VERSION = "delete-comments-preserve-newlines-v1"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_COLUMNS = (
    "person", "group", "variant", "sample_id", "source_row", "project", "filepath",
    "original_label", "source_dataset", "source_split", "source_revision",
    "original_sha256", "variant_sha256", "source_file", "source_changed",
    "total_comments", "satd_candidate_comments", "removed_comments", "comment_status",
    "parse_has_error", "score", "delta_score_from_original", "confidence", "token_count",
    "forward_time_s", "forward_time_per_token_s", "forward_gflops",
    "forward_gflops_per_token", "model_id", "model_revision", "max_length",
    "device", "dtype", "seed",
)
COMPARISON_COLUMNS = (
    "person", "group", "sample_id", "source_row", "project", "filepath",
    "original_label", "total_comments", "satd_candidate_comments",
    "score_original", "score_without_satd_comments", "score_without_all_comments",
    "delta_score_without_satd_comments", "delta_score_without_all_comments",
    "confidence_original", "confidence_without_satd_comments",
    "confidence_without_all_comments", "token_count_original",
    "token_count_without_satd_comments", "token_count_without_all_comments",
    "removed_satd_comments", "removed_all_comments",
    "status_without_satd_comments", "status_without_all_comments",
    "source_changed_without_satd_comments", "source_changed_without_all_comments",
    "source_file_original", "source_file_without_satd_comments",
    "source_file_without_all_comments",
)
METRIC_COLUMNS = ("score", "confidence", "token_count", "forward_time_s",
                  "forward_time_per_token_s", "forward_gflops", "forward_gflops_per_token")


def prepare_nlbse_allocations(rows, *, seed: int = local.SEED,
                              samples_per_group: int = local.SAMPLES_PER_GROUP) -> dict:
    """Repeat the earlier NLBSE selections without loading Python validation."""
    if samples_per_group < 1:
        raise ValueError("samples_per_group must be positive")
    pools = {group: {} for group in GROUPS}
    for source_row, row in enumerate(rows):
        if "Function" not in row or "Label" not in row:
            raise ValueError("NLBSE rows must contain Function and Label")
        label = row["Label"]
        if hasattr(label, "tolist"):
            label = label.tolist()
        group = "mat" if label == [0, 1] else "vulnerable" if label == [1, 0] else None
        text = row["Function"]
        if group is None or not isinstance(text, str) or not text.strip():
            continue
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        record = {
            "sample_id": f"nlbse-{digest}", "source_row": source_row,
            "content": text, "original_sha256": digest,
            "original_label": json.dumps(label), "project": row.get("Projectname", ""),
            "filepath": row.get("Filepath", ""),
        }
        previous = pools[group].get(digest)
        if previous is None or (record["sample_id"], source_row) < (
                previous["sample_id"], previous["source_row"]):
            pools[group][digest] = record

    shared = set(pools["mat"]) & set(pools["vulnerable"])
    allocations = {person: {} for person in PEOPLE}
    required = len(PEOPLE) * samples_per_group
    for group in GROUPS:
        candidates = [pools[group][digest] for digest in sorted(pools[group])
                      if digest not in shared]
        if len(candidates) < required:
            raise ValueError(f"{group}: need {required} unique functions; found {len(candidates)}")
        random.Random(seed).shuffle(candidates)
        for index, person in enumerate(PEOPLE):
            start = index * samples_per_group
            allocations[person][group] = candidates[start:start + samples_per_group]
    return allocations


def comment_spans(text: str, parser) -> tuple[list[dict], bool]:
    """Find real C/C++ comment nodes, leaving comment-looking strings alone."""
    encoded = text.encode("utf-8")
    tree = parser.parse(encoded)
    nodes = [tree.root_node]
    comments = []
    while nodes:
        node = nodes.pop()
        nodes.extend(reversed(node.children))
        if node.type == "comment":
            value = encoded[node.start_byte:node.end_byte].decode("utf-8")
            comments.append({"start_byte": node.start_byte, "end_byte": node.end_byte,
                             "text": value, "satd_marker": bool(SATD_PATTERN.search(value))})
    comments.sort(key=lambda item: item["start_byte"])
    return comments, bool(tree.root_node.has_error)


def remove_comments(text: str, comments: list[dict]) -> str:
    """Delete comment text while preserving line breaks and code separation."""
    encoded = text.encode("utf-8")
    parts = []
    last_end = 0
    for comment in comments:
        start, end = comment["start_byte"], comment["end_byte"]
        if start < last_end or end > len(encoded):
            raise ValueError("Overlapping or invalid comment spans")
        parts.append(encoded[last_end:start])
        parts.append(b" " + bytes(byte for byte in encoded[start:end] if byte in (10, 13)))
        last_end = end
    parts.append(encoded[last_end:])
    return b"".join(parts).decode("utf-8")


def make_variants(text: str, filepath: str, group: str, parsers: dict) -> tuple[dict, list[dict], bool]:
    """Build the variants for one function and retain all detected spans."""
    extension = Path(filepath).suffix.lower()
    parser = parsers["cpp"] if extension in (".cc", ".cpp", ".cxx", ".hpp", ".hh", ".h") else parsers["c"]
    comments, parse_has_error = comment_spans(text, parser)
    marked = [comment for comment in comments if comment["satd_marker"]]
    variants = {"original": (text, [], "original")}
    if group == "mat":
        variants["satd_removed"] = (
            remove_comments(text, marked), marked,
            "removed" if marked else "no_satd_marker_comment",
        )
    variants["all_comments_removed"] = (
        remove_comments(text, comments), comments,
        "removed" if comments else "no_comments",
    )
    return variants, comments, parse_has_error


def clean_metrics(metrics: dict) -> dict:
    result = {}
    for key in METRIC_COLUMNS:
        value = metrics[key]
        if isinstance(value, float) and not math.isfinite(value):
            value = None
        result[key] = value
    return result


def write_json_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def score_function(person: str, group: str, record: dict, output_dir: Path,
                   scorer, parsers: dict, config: dict) -> list[dict]:
    """Score all variants before committing one function's checkpoint."""
    text = record["content"]
    variants, comments, parse_has_error = make_variants(
        text, record["filepath"], group, parsers)
    source_dir = output_dir / "sources" / person / group / record["sample_id"]
    source_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(source_dir / "comments.json", {
        "sample_id": record["sample_id"], "comments": comments,
        "parse_has_error": parse_has_error,
    })
    result_rows = []
    original_score = None
    for variant in VARIANTS[group]:
        source, removed, status = variants[variant]
        source_path = source_dir / f"{variant}.txt"
        source_path.write_text(source, encoding="utf-8")
        metrics = clean_metrics(scorer(source))
        if variant == "original":
            original_score = metrics["score"]
        score = metrics["score"]
        delta = (score - original_score if score is not None and original_score is not None
                 else None)
        result_rows.append({
            "person": person, "group": group, "variant": variant,
            "sample_id": record["sample_id"], "source_row": record["source_row"],
            "project": record["project"], "filepath": record["filepath"],
            "original_label": record["original_label"],
            "source_dataset": local.NLBSE_DATASET_ID,
            "source_split": local.NLBSE_SPLIT, "source_revision": local.NLBSE_REVISION,
            "original_sha256": record["original_sha256"],
            "variant_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
            "source_file": source_path.relative_to(output_dir).as_posix(),
            "source_changed": int(source != text),
            "total_comments": len(comments),
            "satd_candidate_comments": sum(comment["satd_marker"] for comment in comments),
            "removed_comments": len(removed), "comment_status": status,
            "parse_has_error": int(parse_has_error),
            **metrics, "delta_score_from_original": delta,
            "model_id": config["model_id"], "model_revision": config["model_revision"],
            "max_length": config["max_length"], "device": config["device"],
            "dtype": config["dtype"], "seed": config["seed"],
        })
    return result_rows


def make_comparison_rows(rows: list[dict]) -> list[dict]:
    """Place scores for a function side by side for direct paired comparison."""
    grouped = {}
    for row in rows:
        key = (row["person"], row["group"], row["sample_id"])
        grouped.setdefault(key, {})[row["variant"]] = row
    comparisons = []
    for variants in grouped.values():
        original = variants["original"]
        satd = variants.get("satd_removed")
        all_comments = variants["all_comments_removed"]
        comparisons.append({
            "person": original["person"], "group": original["group"],
            "sample_id": original["sample_id"], "source_row": original["source_row"],
            "project": original["project"], "filepath": original["filepath"],
            "original_label": original["original_label"],
            "total_comments": original["total_comments"],
            "satd_candidate_comments": original["satd_candidate_comments"],
            "score_original": original["score"],
            "score_without_satd_comments": satd["score"] if satd else None,
            "score_without_all_comments": all_comments["score"],
            "delta_score_without_satd_comments": (
                satd["delta_score_from_original"] if satd else None),
            "delta_score_without_all_comments": all_comments["delta_score_from_original"],
            "confidence_original": original["confidence"],
            "confidence_without_satd_comments": satd["confidence"] if satd else None,
            "confidence_without_all_comments": all_comments["confidence"],
            "token_count_original": original["token_count"],
            "token_count_without_satd_comments": satd["token_count"] if satd else None,
            "token_count_without_all_comments": all_comments["token_count"],
            "removed_satd_comments": satd["removed_comments"] if satd else None,
            "removed_all_comments": all_comments["removed_comments"],
            "status_without_satd_comments": satd["comment_status"] if satd else None,
            "status_without_all_comments": all_comments["comment_status"],
            "source_changed_without_satd_comments": satd["source_changed"] if satd else None,
            "source_changed_without_all_comments": all_comments["source_changed"],
            "source_file_original": original["source_file"],
            "source_file_without_satd_comments": satd["source_file"] if satd else None,
            "source_file_without_all_comments": all_comments["source_file"],
        })
    return comparisons


def export_results(output_dir: Path, allocations: dict, people: tuple[str, ...]) -> list[dict]:
    rows = []
    for person in people:
        for group in GROUPS:
            for record in allocations[person][group]:
                path = output_dir / "records" / person / group / f"{record['sample_id']}.json"
                rows.extend(json.loads(path.read_text(encoding="utf-8"))["rows"])
    comparisons = make_comparison_rows(rows)
    csv_path = output_dir / "scores.csv"
    csv_temp = csv_path.with_suffix(".csv.tmp")
    with csv_temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    csv_temp.replace(csv_path)
    comparison_csv_path = output_dir / "comparison.csv"
    comparison_csv_temp = comparison_csv_path.with_suffix(".csv.tmp")
    with comparison_csv_temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COMPARISON_COLUMNS, delimiter=";")
        writer.writeheader()
        writer.writerows(comparisons)
    comparison_csv_temp.replace(comparison_csv_path)
    from openpyxl import Workbook
    from explore.comment_score_distributions import add_distribution_sheets

    workbook = Workbook()
    comparison_sheet = workbook.active
    comparison_sheet.title = "Comparison"
    comparison_sheet.freeze_panes = "A2"
    comparison_sheet.append(COMPARISON_COLUMNS)
    for row in comparisons:
        comparison_sheet.append([row[column] for column in COMPARISON_COLUMNS])
    sheet = workbook.create_sheet("Variants")
    sheet.freeze_panes = "A2"
    sheet.append(OUTPUT_COLUMNS)
    for row in rows:
        sheet.append([row[column] for column in OUTPUT_COLUMNS])
    add_distribution_sheets(workbook, output_dir / "plots")
    xlsx_path = output_dir / "scores.xlsx"
    xlsx_temp = xlsx_path.with_suffix(".tmp.xlsx")
    workbook.save(xlsx_temp)
    xlsx_temp.replace(xlsx_path)
    return rows


def run_analysis(allocations: dict, output_dir: Path, scorer, parsers: dict,
                 config: dict, people: tuple[str, ...] = PEOPLE) -> list[dict]:
    """Resume saved functions, then export one paired table for selected people."""
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Existing output uses different settings: {config_path}")
    else:
        write_json_atomic(config_path, config)
    from tqdm.auto import tqdm

    selected = [(person, group, record) for person in people for group in GROUPS
                for record in allocations[person][group]]
    for person, group, record in tqdm(selected, desc="Comment ablation", unit="function"):
        path = output_dir / "records" / person / group / f"{record['sample_id']}.json"
        if path.is_file():
            continue
        rows = score_function(person, group, record, output_dir, scorer, parsers, config)
        write_json_atomic(path, {"rows": rows})
    return export_results(output_dir, allocations, people)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--person", choices=(*PEOPLE, "all"), default="all")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "data/results/comment_ablation")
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
    from tree_sitter_language_pack import get_parser

    device = args.device
    if device == "auto":
        device = ("cuda" if torch.cuda.is_available() else
                  "mps" if torch.backends.mps.is_available() else "cpu")
    if device == "cuda":
        local.check_cuda_compatibility()
    elif device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    dtype_name = args.dtype
    if dtype_name == "auto":
        dtype_name = "float32" if device == "cpu" else "float16"
    config = {
        "dataset_id": local.NLBSE_DATASET_ID, "dataset_revision": local.NLBSE_REVISION,
        "dataset_split": local.NLBSE_SPLIT, "model_id": args.model_id,
        "model_revision": args.model_revision, "max_length": args.max_length,
        "device": device, "dtype": dtype_name, "seed": local.SEED,
        "samples_per_group_per_person": local.SAMPLES_PER_GROUP,
        "satd_pattern": SATD_PATTERN.pattern,
        "transform_version": TRANSFORM_VERSION,
        "parser_version": metadata.version("tree-sitter-language-pack"),
    }
    config_path = args.output_dir / "config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        parser.error(f"Existing output uses different settings: {config_path}")
    dataset = load_dataset(local.NLBSE_DATASET_ID, split=local.NLBSE_SPLIT,
                           revision=local.NLBSE_REVISION, cache_dir=args.cache_dir)
    allocations = prepare_nlbse_allocations(dataset)
    people = PEOPLE if args.person == "all" else (args.person,)
    selected = [(person, group, record) for person in people for group in GROUPS
                for record in allocations[person][group]]
    print(f"Selected {len(selected)} NLBSE train functions; output: {args.output_dir}", flush=True)
    parsers = {language: get_parser(language) for language in ("c", "cpp")}

    missing = [record for person, group, record in selected
               if not (args.output_dir / "records" / person / group /
                       f"{record['sample_id']}.json").is_file()]
    if missing:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        revision = None if Path(args.model_id).is_dir() else args.model_revision
        local.DEVICE = torch.device(device)
        local.DTYPE = getattr(torch, dtype_name)
        local.MAX_LENGTH = args.max_length
        local.MODEL_ID = args.model_id
        local.MODEL_REVISION = args.model_revision
        local.tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=revision)
        local.model = AutoModelForCausalLM.from_pretrained(
            args.model_id, revision=revision, torch_dtype=local.DTYPE,
            low_cpu_mem_usage=True).to(local.DEVICE).eval()
    rows = run_analysis(allocations, args.output_dir, local.membership_score,
                        parsers, config, people)
    print(f"Saved {len(rows)} variant scores to {args.output_dir / 'scores.csv'}; "
          f"paired comparison: {args.output_dir / 'comparison.csv'} "
          f"and {args.output_dir / 'scores.xlsx'}", flush=True)


if __name__ == "__main__":
    main()
