#!/usr/bin/env python3
"""Full language-specific StarCoder2-3B extraction with resumable artifacts."""

import argparse
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

from schema import DATASET_ID, FEATURES, MODEL_ID, PREFIXES, extraction_profiles, label_value
from storage import FeatureStore, ROOT, environment, sha256_file, write_json, write_parquet


LANGUAGES = ("Go", "Java", "Python", "Ruby", "Rust")


def snapshot_frame(dataset, split, language="Python"):
    import pandas as pd

    records = []
    for index, row in enumerate(dataset):
        text = row["content"]
        if not isinstance(text, str):
            raise ValueError(f"Non-text content in {split}:{index}")
        records.append({
            "sample_key": f"{language}:{split}:{index:08d}",
            "sample_id": str(row.get("sample_id", f"{split}:{index}")),
            "language": language, "split": split, "row": index,
            "content_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "membership": None if row.get("membership") is None else str(row["membership"]),
            "y": label_value(row.get("membership")), "content": text,
        })
    if not records:
        raise ValueError(f"Empty {split} split")
    return pd.DataFrame(records)


def duplicate_report(frame):
    train = frame[frame.split == "train"]
    validation = frame[frame.split == "validation"]
    labelled = frame[frame.y.notna()]
    conflicts = labelled.groupby("content_sha256").y.nunique()
    overlap = validation.content_sha256.isin(set(train.content_sha256))
    return {
        "exact_hashes_in_both_splits": int(validation.loc[overlap, "content_sha256"].nunique()),
        "validation_rows_overlapping_train": int(overlap.sum()),
        "duplicate_rows_within_train": int(train.content_sha256.duplicated().sum()),
        "duplicate_rows_within_validation": int(validation.content_sha256.duplicated().sum()),
        "conflicting_label_hashes": conflicts[conflicts > 1].index.tolist(),
        "note": "Exact UTF-8 SHA256 matches only; near-duplicates are not detected.",
    }


def extract_pending(snapshot, store, scorer, checkpoint_every=100, max_failures=5):
    """No label or split metadata is passed to the scorer. Flush on interruption."""
    pending = []
    hard_failures = 0
    try:
        for row in snapshot.to_dict("records"):
            if row["sample_key"] in store.completed:
                continue
            text = row.pop("content")
            measurements = scorer(text)
            if not set(FEATURES).issubset(measurements):
                raise ValueError("Scorer returned an incomplete feature schema")
            pending.append({**row, **measurements})
            if measurements["status"] in ("error", "oom", "nonfinite"):
                hard_failures += 1
            if len(pending) >= checkpoint_every or hard_failures >= max_failures:
                store.append(pending)
                pending.clear()
                print(f"Committed {len(store.completed)}/{len(snapshot)} rows; statuses={store.status_counts}", flush=True)
            if hard_failures >= max_failures:
                raise RuntimeError("Repeated extraction failures; inspect feature rows and the job log before resuming.")
    finally:
        store.append(pending)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-id", default=DATASET_ID)
    parser.add_argument("--dataset-revision", default="main")
    parser.add_argument("--language", choices=LANGUAGES, default="Python")
    parser.add_argument("--model-revision", default="main")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "python_full")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--profile", choices=tuple(extraction_profiles()), default="full",
                        help="Feature/runtime profile; forward profiles never enable gradients")
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--max-failures", type=int, default=5)
    parser.add_argument("--snapshot-only", action="store_true", help="Save the complete input dataset/manifest without loading the model")
    parser.add_argument("--limit", type=int, help="SMOKE TEST ONLY: rows per split; requires a separate output directory")
    args = parser.parse_args(argv)
    if args.checkpoint_every < 1 or args.max_failures < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Counts must be positive")
    args.output_dir = args.output_dir.resolve()
    args.cache_dir = args.cache_dir.resolve()
    os.environ["HF_HOME"] = str(args.cache_dir)
    os.environ["HF_HUB_CACHE"] = str(args.cache_dir / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(args.cache_dir / "datasets")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Prevent concurrent sbatch submissions from corrupting one shared checkpoint.
    with (args.output_dir / ".extract.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another extraction owns this output directory")
        run(args)


def run(args):
    import pandas as pd
    import torch
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from features import configure_model, context_cap, coverage, featurize

    manifest_path = args.output_dir / "extraction.json"
    code = {name: sha256_file(ROOT / name) for name in ("schema.py", "storage.py", "features.py", "extract_python.py")}
    requested = {
        "dataset_id": args.dataset_id, "dataset_revision": args.dataset_revision,
        "model_id": MODEL_ID, "model_revision": args.model_revision, "language": args.language,
        "splits": ["train", "validation"], "prefixes": list(PREFIXES), "dtype": args.dtype,
        "device": args.device, "limit_per_split": args.limit, "code_sha256": code,
        "profile": args.profile,
    }
    profile = extraction_profiles()[args.profile]
    requested["profile_features"] = list(profile["features"])
    requested["profile_maximum_prefix"] = profile["maximum_prefix"]
    requested["profile_gradient"] = profile["gradient"]
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["requested"] != requested:
            raise ValueError("Run settings or extraction code changed. Use a new output directory.")
    else:
        api = HfApi()
        manifest = {
            "requested": requested, "dataset_commit": api.dataset_info(args.dataset_id, revision=args.dataset_revision).sha,
            "model_commit": api.model_info(MODEL_ID, revision=args.model_revision).sha,
            "environment": None, "snapshot_environment": environment(), "complete": False, "dataset_files": {},
        }
        write_json(manifest_path, manifest)
    snapshots = []
    for split in ("train", "validation"):
        path = args.output_dir / "dataset" / f"{split}.parquet"
        info = manifest["dataset_files"].get(split)
        if info is not None:
            if not path.exists() or sha256_file(path) != info["sha256"]:
                raise ValueError(f"Dataset snapshot changed or missing: {path}")
            frame = pd.read_parquet(path)
        else:
            dataset = load_dataset(
                args.dataset_id, args.language, split=split,
                revision=manifest["dataset_commit"],
            )
            available = len(dataset)
            if args.limit is not None:
                dataset = dataset.select(range(min(args.limit, available)))
            frame = snapshot_frame(dataset, split, args.language)
            write_parquet(path, frame)
            manifest["dataset_files"][split] = {
                "path": str(path.relative_to(args.output_dir)), "sha256": sha256_file(path),
                "available_rows": available, "selected_rows": len(frame),
                "visible_labels": int(frame.y.notna().sum()),
                "label_counts": {str(k): int(v) for k, v in frame.membership.fillna("<missing>").value_counts().items()},
            }
            write_json(manifest_path, manifest)
        snapshots.append(frame)
    snapshot = pd.concat(snapshots, ignore_index=True)
    write_json(args.output_dir / "duplicates.json", duplicate_report(snapshot))
    if args.snapshot_only:
        print(f"Dataset snapshot saved: {len(snapshot)} rows in {args.output_dir / 'dataset'}", flush=True)
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; submit run_python.batch on the GPU cluster")
    # A CPU host can prepare inputs for a GPU host. Pin the extraction environment
    # only when extraction actually starts, not when saving the input snapshot.
    if manifest["environment"] is None:
        manifest["environment"] = environment()
        write_json(manifest_path, manifest)
    identity = {"requested": requested, "model_commit": manifest["model_commit"], "dataset_commit": manifest["dataset_commit"],
                "dataset_files": manifest["dataset_files"], "environment": manifest["environment"]}
    store = FeatureStore(args.output_dir / "features", identity)
    if not store.completed.issubset(set(snapshot.sample_key)):
        raise ValueError("Checkpoint includes samples outside the pinned dataset")
    # All artifacts remain useful without another model load on a completed resume.
    if len(store.completed) < len(snapshot):
        if environment() != manifest["environment"]:
            raise ValueError("Environment changed since the first extraction; use a new run directory")
        print(json.dumps(manifest["dataset_files"], indent=2), flush=True)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=manifest["model_commit"])
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, revision=manifest["model_commit"], torch_dtype=getattr(torch, args.dtype),
        ).to(args.device)
        params = configure_model(model, profile["gradient"])
        manifest["effective_context_cap"] = context_cap(tokenizer, model, profile["maximum_prefix"])
        manifest["gradient_parameter_count"] = sum(p.numel() for p in params)
        manifest["gpu"] = torch.cuda.get_device_name(0) if args.device == "cuda" else None
        write_json(manifest_path, manifest)
        def scorer(text):
            row = featurize(
                text, tokenizer, model, params, args.device,
                selected_features=profile["features"], maximum_prefix=profile["maximum_prefix"],
                compute_gradient=profile["gradient"],
            )
            if row["status"] == "oom":
                torch.cuda.empty_cache()
            return row
        started = time.perf_counter()
        try:
            extract_pending(snapshot, store, scorer, args.checkpoint_every, args.max_failures)
        finally:
            current = store.read() if store.parts else None
            if current is not None:
                write_json(args.output_dir / "coverage.json", coverage(current))
            write_json(args.output_dir / "last_session.json", {
                "environment": environment(), "wall_seconds": time.perf_counter() - started,
                "committed_rows": len(store.completed), "expected_rows": len(snapshot),
            })
    frame = store.read()
    write_json(args.output_dir / "coverage.json", coverage(frame))
    manifest["complete"] = len(store.completed) == len(snapshot)
    manifest["full_dataset"] = args.limit is None
    write_json(manifest_path, manifest)
    print(f"Extraction complete: {len(frame)} rows in {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
