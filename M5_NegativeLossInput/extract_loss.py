"""Extract full-available StarCoder2 loss for M5, resumably by dataset split."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd


MODEL_ID = "bigcode/starcoder2-3b"
MODEL_REVISION = "733247c55e3f73af49ce8e9c7949bf14af205928"


def mean_next_token_loss(logits, input_ids) -> tuple[float, int]:
    """Return mean NLL over every next-token position present in ``logits``."""
    import torch

    if logits.ndim != 3 or input_ids.ndim != 2 or logits.shape[:2] != (
        input_ids.shape[0], input_ids.shape[1] - 1
    ):
        raise ValueError("Logits must contain one prediction for every next token")
    targets = input_ids[:, 1:]
    loss = torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1)
    )
    return float(loss), int(targets.numel())


def context_limit(tokenizer, model) -> int:
    candidates = []
    for value in (
        getattr(model.config, "max_position_embeddings", None),
        getattr(tokenizer, "model_max_length", None),
    ):
        if isinstance(value, int) and 1 < value < 10**8:
            candidates.append(value)
    if not candidates:
        raise ValueError("Cannot determine the target model context limit")
    return min(candidates)


def score_text(text: str, tokenizer, model, device: str, limit: int) -> dict:
    import torch

    raw_ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
    encoded = tokenizer(
        text, add_special_tokens=False, truncation=True, max_length=limit,
        return_tensors="pt",
    )["input_ids"].to(device)
    if encoded.shape[1] < 2:
        raise ValueError("At least two source tokens are required to calculate loss")
    with torch.inference_mode():
        logits = model(input_ids=encoded, use_cache=False).logits[:, :-1]
        loss, scored_tokens = mean_next_token_loss(logits, encoded)
    return {
        "loss": loss,
        "a_score": -loss,
        "total_tokens": len(raw_ids),
        "available_tokens": int(encoded.shape[1]),
        "scored_tokens": scored_tokens,
        "truncated": len(raw_ids) > int(encoded.shape[1]),
    }


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def extract_split(
    dataset_path: Path, output_path: Path, tokenizer, model, device: str,
    limit: int, checkpoint_every: int,
) -> pd.DataFrame:
    dataset = pd.read_parquet(dataset_path)
    required = {"sample_key", "sample_id", "content"}
    missing = required - set(dataset.columns)
    if missing:
        raise ValueError(f"Dataset split is missing columns: {sorted(missing)}")
    if dataset.sample_key.duplicated().any():
        raise ValueError("Dataset sample_key values must be unique")
    completed = pd.read_parquet(output_path) if output_path.is_file() else pd.DataFrame()
    done = set(completed.sample_key.astype(str)) if len(completed) else set()
    records = completed.to_dict("records") if len(completed) else []
    for row in dataset.to_dict("records"):
        if str(row["sample_key"]) in done:
            continue
        measurement = score_text(str(row["content"]), tokenizer, model, device, limit)
        records.append({
            "sample_key": str(row["sample_key"]),
            "sample_id": str(row["sample_id"]),
            **measurement,
        })
        if len(records) % checkpoint_every == 0:
            _atomic_parquet(pd.DataFrame(records), output_path)
            print(f"Committed {len(records)}/{len(dataset)} to {output_path}", flush=True)
    result = pd.DataFrame(records)
    if len(result) != len(dataset):
        raise ValueError("Loss extraction did not cover the complete split")
    _atomic_parquet(result, output_path)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--checkpoint-every", type=int, default=100)
    args = parser.parse_args(argv)
    if args.checkpoint_every < 1:
        parser.error("checkpoint-every must be positive")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id, revision=args.model_revision, cache_dir=args.cache_dir
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, revision=args.model_revision, cache_dir=args.cache_dir,
        torch_dtype=getattr(torch, args.dtype),
    ).to(args.device).eval()
    limit = context_limit(tokenizer, model)
    summary = {"model_id": args.model_id, "model_revision": args.model_revision,
               "context_limit": limit, "splits": {}}
    for split in ("train", "validation"):
        result = extract_split(
            args.dataset_dir / f"{split}.parquet",
            args.output_dir / f"{split}_a_scores.parquet",
            tokenizer, model, args.device, limit, args.checkpoint_every,
        )
        summary["splits"][split] = {
            "rows": len(result), "truncated_rows": int(result.truncated.sum()),
            "mean_available_tokens": float(result.available_tokens.mean()),
        }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
