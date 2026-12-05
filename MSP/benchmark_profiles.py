#!/usr/bin/env python3
"""Controlled GPU benchmark for full and forward-only M2 extraction profiles."""

import argparse
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from features import configure_model, featurize
from schema import MODEL_ID, extraction_profiles
from storage import ROOT, environment, write_json, write_parquet


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "python_full")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache")
    parser.add_argument("--profiles", default="full,forward_20,forward_10,forward_512")
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    args = parser.parse_args(argv)
    profiles = tuple(dict.fromkeys(value for value in args.profiles.split(",") if value))
    contracts = extraction_profiles()
    if not profiles or not set(profiles).issubset(contracts):
        parser.error(f"profiles must come from: {', '.join(contracts)}")
    if args.sample_size < 1 or args.repeats < 1 or args.warmup < 1:
        parser.error("sample-size, repeats and warmup must be positive")
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit("Benchmark output is not empty")
    output.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the profile benchmark")

    manifest = json.loads((args.run_dir / "extraction.json").read_text())
    snapshot = pd.read_parquet(args.run_dir / "dataset" / "train.parquet")
    if args.sample_size > len(snapshot):
        parser.error("sample-size exceeds the training snapshot")
    sample = snapshot.sample(n=args.sample_size, random_state=args.seed).reset_index(drop=True)
    os.environ["HF_HOME"] = str(args.cache_dir.resolve())
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=manifest["model_commit"])
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=manifest["model_commit"], torch_dtype=getattr(torch, args.dtype),
    ).to("cuda")

    rng = random.Random(args.seed)
    rows, first_outputs, memory_rows = [], {}, []
    for repeat in range(args.repeats):
        profile_order = list(profiles)
        rng.shuffle(profile_order)
        file_order = list(range(len(sample)))
        rng.shuffle(file_order)
        for profile_name in profile_order:
            contract = contracts[profile_name]
            params = configure_model(model, contract["gradient"])
            for index in file_order[:args.warmup]:
                featurize(
                    sample.iloc[index].content, tokenizer, model, params, "cuda",
                    selected_features=contract["features"], maximum_prefix=contract["maximum_prefix"],
                    compute_gradient=contract["gradient"],
                )
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            for sequence, index in enumerate(file_order):
                record = sample.iloc[index]
                torch.cuda.synchronize()
                started = time.perf_counter()
                result = featurize(
                    record.content, tokenizer, model, params, "cuda",
                    selected_features=contract["features"], maximum_prefix=contract["maximum_prefix"],
                    compute_gradient=contract["gradient"],
                )
                torch.cuda.synchronize()
                duration = time.perf_counter() - started
                if result["status"] != "ok":
                    raise RuntimeError(f"{profile_name} failed for {record.sample_key}: {result['error']}")
                rows.append({
                    "profile": profile_name, "repeat": repeat, "sequence": sequence,
                    "sample_key": record.sample_key, "context_tokens": result["context_tokens"],
                    "duration_seconds": duration,
                })
                if repeat == 0:
                    first_outputs[(profile_name, record.sample_key)] = result
            memory_rows.append({
                "profile": profile_name, "repeat": repeat,
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            })

    timing = pd.DataFrame(rows)
    summary = timing.groupby("profile").duration_seconds.agg(
        observations="count", mean_seconds="mean", median_seconds="median",
        p25_seconds=lambda values: values.quantile(.25),
        p75_seconds=lambda values: values.quantile(.75),
        p95_seconds=lambda values: values.quantile(.95),
    ).reset_index()
    summary["files_per_second"] = 1 / summary.mean_seconds
    memory = pd.DataFrame(memory_rows)
    memory_summary = memory.groupby("profile")[["peak_allocated_bytes", "peak_reserved_bytes"]].max().reset_index()
    summary = summary.merge(memory_summary, on="profile")

    agreement = []
    if "full" in profiles:
        for profile_name in profiles:
            if profile_name == "full":
                continue
            contract = contracts[profile_name]
            for feature in contract["features"]:
                differences, failures = [], 0
                for sample_key in sample.sample_key:
                    expected = first_outputs[("full", sample_key)][feature]
                    actual = first_outputs[(profile_name, sample_key)][feature]
                    differences.append(abs(actual - expected))
                    failures += int(not np.isclose(actual, expected, rtol=1e-3, atol=1e-4))
                agreement.append({
                    "profile": profile_name, "feature": feature,
                    "maximum_absolute_difference": max(differences), "mismatched_rows": failures,
                    "blocking_same_context_check":
                        contracts[profile_name]["maximum_prefix"] == contracts["full"]["maximum_prefix"],
                })
    agreement = pd.DataFrame(agreement)
    write_parquet(output / "timings.parquet", timing)
    timing.to_csv(output / "timings.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    memory.to_csv(output / "memory_repeats.csv", index=False)
    agreement.to_csv(output / "feature_agreement.csv", index=False)
    write_json(output / "benchmark.json", {
        "profiles": {name: {**contracts[name], "features": list(contracts[name]["features"])} for name in profiles},
        "sample_size": args.sample_size, "repeats": args.repeats, "warmup_per_profile_repeat": args.warmup,
        "seed": args.seed, "dtype": args.dtype, "model_commit": manifest["model_commit"],
        "dataset_commit": manifest["dataset_commit"], "gpu": torch.cuda.get_device_name(0),
        "environment": environment(), "platform": platform.platform(),
        "timing_scope": "Tokenization, model execution and selected statistic computation; CUDA synchronized before and after each file.",
        "ordering": "Profile order and file order randomized independently for each repeat.",
        "labels_used": False,
        "agreement_tolerance": {"relative": 1e-3, "absolute": 1e-4},
    })
    if len(agreement) and agreement.loc[agreement.blocking_same_context_check, "mismatched_rows"].sum():
        raise AssertionError("Same-context forward profiles exceed the recorded feature-agreement tolerance")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
