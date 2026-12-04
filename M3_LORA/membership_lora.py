"""Train a LoRA membership classifier on one public language configuration.

The training split contains visible membership labels. Predictions are written
for every validation row, while metrics use only validation rows whose labels
are public. The final adapter, tokenizer, predictions, metrics, and run status
are persisted below ``--output-dir``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import inspect
import json
import math
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)


DATASET_ID = "Poisoned-Chalice/ICSE-2027-public"
DATASET_REVISION = "65da2b20d2460959d387bb4b54763f4cf0b6c022"
DATASET_CONFIG = "Python"
DATASET_CONFIGS = ("Go", "Java", "Python", "Ruby", "Rust")
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"  # Detector, not target model A.
MODEL_REVISION = "2b01de6d1108f9b2b5e46a726aa678a359b6c03b"
LABELS = {"non-member": 0, "member": 1}
OUTPUT_COLUMNS = (
    "sample_key", "sample_id", "source_row", "membership", "label_visible",
    "p_non_member", "p_member", "prediction", "content_sha256",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def persist_run_config(path: Path, config: dict[str, Any]) -> None:
    """Write a new config or reject an incompatible checkpoint resume."""
    if not path.exists():
        atomic_write_json(path, config)
        return
    existing = json.loads(path.read_text(encoding="utf-8"))
    compatibility_keys = (
        "source", "data_manifest", "model", "training", "implementation"
    )
    existing_signature = {key: existing.get(key) for key in compatibility_keys}
    requested_signature = {key: config.get(key) for key in compatibility_keys}
    if existing_signature != requested_signature:
        raise ValueError(
            f"Existing output uses incompatible data/model/training settings: {path}"
        )


def write_status(output_dir: Path, stage: str, **fields: Any) -> None:
    atomic_write_json(
        output_dir / "status.json",
        {"stage": stage, "updated_at_utc": utc_now(), **fields},
    )


def run_is_complete(output_dir: Path) -> bool:
    required = (
        output_dir / "metrics.json",
        output_dir / "validation_predictions.csv",
        output_dir / "final_adapter" / "adapter_config.json",
        output_dir / "final_adapter" / "adapter_model.safetensors",
    )
    return all(path.is_file() and path.stat().st_size > 0 for path in required)


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def normalize_membership(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    label = str(value).strip().lower()
    if label in LABELS:
        return label
    if label in {"", "masked", "unknown", "none", "nan"}:
        return None
    raise ValueError(f"Unexpected membership label: {value!r}")


def content_hash(row: dict[str, Any]) -> str:
    computed = hashlib.sha256(str(row["content"]).encode("utf-8")).hexdigest()
    stored = row.get("content_sha256") or row.get("content_hash")
    if stored and str(stored) != computed:
        raise ValueError("Stored content hash does not match the source text")
    return computed


def row_identifier(
    row: dict[str, Any], split: str, index: int,
    language: str = DATASET_CONFIG,
) -> dict[str, Any]:
    digest = content_hash(row)
    language = str(row.get("language") or language)
    return {
        "sample_key": str(row.get("sample_key") or f"{language}:{split}:{index:08d}"),
        "sample_id": str(row.get("sample_id") or f"{language.lower()}-{digest}"),
        "source_row": int(row.get("row", index)),
        "content_sha256": digest,
    }


def validate_splits(train, validation) -> dict[str, Any]:
    """Validate the full-split contract and return a compact data manifest."""
    if not len(train) or not len(validation):
        raise ValueError("Both train and validation splits must be non-empty")

    split_hashes: dict[str, set[str]] = {}
    label_counts: dict[str, dict[str, int]] = {}
    for split, dataset in (("train", train), ("validation", validation)):
        hashes: list[str] = []
        counts = {"member": 0, "non-member": 0, "masked": 0}
        for index, row in enumerate(dataset):
            content = row.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"{split} row {index} has empty content")
            membership = normalize_membership(row.get("membership"))
            counts[membership or "masked"] += 1
            hashes.append(content_hash(row))
        if len(set(hashes)) != len(hashes):
            raise ValueError(f"Duplicate exact content detected within {split}")
        split_hashes[split] = set(hashes)
        label_counts[split] = counts

    if label_counts["train"]["masked"]:
        raise ValueError("Every training row must have a visible membership label")
    if not all(label_counts["train"][name] for name in LABELS):
        raise ValueError("Training data must contain both membership classes")
    if not all(label_counts["validation"][name] for name in LABELS):
        raise ValueError("Visible validation data must contain both membership classes")
    overlap = split_hashes["train"] & split_hashes["validation"]
    if overlap:
        raise ValueError(f"Exact train/validation overlap detected ({len(overlap)} hashes)")
    return {
        "rows": {"train": len(train), "validation": len(validation)},
        "label_counts": label_counts,
        "ordered_content_hashes_sha256": {
            split: hashlib.sha256("\n".join(
                content_hash(row) for row in dataset
            ).encode("ascii")).hexdigest()
            for split, dataset in (("train", train), ("validation", validation))
        },
        "exact_train_validation_overlap": 0,
    }


def load_splits(args):
    from datasets import load_dataset

    language = getattr(args, "language", DATASET_CONFIG)

    if args.input_dir is not None:
        files = {
            split: str(args.input_dir / f"{split}.parquet")
            for split in ("train", "validation")
        }
        missing = [path for path in files.values() if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing input snapshot(s): {missing}")
        dataset = load_dataset("parquet", data_files=files, cache_dir=args.cache_dir)
        source = {
            "kind": "parquet", "input_dir": str(args.input_dir.resolve()),
            "configuration": language,
        }
    else:
        dataset = load_dataset(
            args.dataset_id, language, revision=args.dataset_revision,
            cache_dir=args.cache_dir,
        )
        source = {
            "kind": "huggingface", "dataset_id": args.dataset_id,
            "configuration": language, "revision": args.dataset_revision,
        }
    if "train" not in dataset or "validation" not in dataset:
        raise ValueError("Dataset must expose train and validation splits")
    train, validation = dataset["train"], dataset["validation"]
    for split_name, split_data in (("train", train), ("validation", validation)):
        if "language" in split_data.column_names:
            observed = {str(value) for value in split_data["language"]}
            if observed != {language}:
                raise ValueError(
                    f"{split_name} language values {sorted(observed)} do not match "
                    f"--language {language}"
                )
    if args.limit_train is not None:
        train = train.select(range(min(args.limit_train, len(train))))
    if args.limit_validation is not None:
        validation = validation.select(range(min(args.limit_validation, len(validation))))
    return train, validation, source


def aligned_auxiliary_scores(dataset, path: Path, column: str) -> list[float]:
    """Align one external prediction column to a dataset by stable sample key."""
    import pandas as pd

    frame = pd.read_parquet(path, columns=["sample_key", column])
    if frame.sample_key.duplicated().any():
        raise ValueError(f"Duplicate sample_key values in auxiliary predictions: {path}")
    lookup = frame.set_index("sample_key")[column]
    keys = [str(row["sample_key"]) for row in dataset]
    missing = [key for key in keys if key not in lookup.index]
    if missing:
        raise ValueError(f"Auxiliary predictions miss {len(missing)} dataset rows: {path}")
    scores = [float(lookup.loc[key]) for key in keys]
    if not all(math.isfinite(score) for score in scores):
        raise ValueError(f"Auxiliary predictions contain non-finite scores: {path}")
    return scores


def input_prefix(
    auxiliary_score: float | None = None,
    language: str = DATASET_CONFIG,
    auxiliary_score_name: str = "M2 target-model attack score",
) -> str:
    prefix = (
        f"Classify whether the following {language} source was a member of the target "
        "bigcode/starcoder2-3b training corpus. Class 0 is non-member and class "
        "1 is member.\n"
    )
    if auxiliary_score is not None:
        prefix += f"{auxiliary_score_name}: {auxiliary_score:.6f}\n"
    return prefix + f"\n{language} source:\n"


def make_input(
    content: str, auxiliary_score: float | None = None,
    language: str = DATASET_CONFIG,
    auxiliary_score_name: str = "M2 target-model attack score",
) -> str:
    return input_prefix(auxiliary_score, language, auxiliary_score_name) + content


def truncate_token_ids(
    prefix_ids: list[int], code_ids: list[int], max_length: int, strategy: str
) -> list[int]:
    """Fit prompt and source tokens while optionally retaining both code ends."""
    if len(prefix_ids) >= max_length:
        return prefix_ids[:max_length]
    budget = max_length - len(prefix_ids)
    if len(code_ids) <= budget or strategy == "head":
        selected = code_ids[:budget]
    elif strategy == "head-tail":
        head = (budget + 1) // 2
        tail = budget - head
        selected = code_ids[:head] + (code_ids[-tail:] if tail else [])
    else:
        raise ValueError(f"Unknown truncation strategy: {strategy}")
    return prefix_ids + selected


def encode_input(
    tokenizer, content: str, max_length: int, strategy: str, *, prefix: str
) -> dict[str, list[int]]:
    """Tokenize one detector input with an explicit source truncation policy."""
    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    code_ids = tokenizer(content, add_special_tokens=False)["input_ids"]
    input_ids = truncate_token_ids(prefix_ids, code_ids, max_length, strategy)
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids)}


def tokenize_splits(
    train, validation, tokenizer, max_length: int, truncation_strategy: str,
    language: str = DATASET_CONFIG,
    auxiliary_score_name: str = "M2 target-model attack score",
):
    train_columns = train.column_names
    validation_columns = validation.column_names

    def tokenize_batch(batch):
        scores = batch.get("auxiliary_score", [None] * len(batch["content"]))
        prefixes = [input_prefix(score, language, auxiliary_score_name) for score in scores]
        prefix_ids = tokenizer(prefixes, add_special_tokens=False)["input_ids"]
        code_ids = tokenizer(batch["content"], add_special_tokens=False)["input_ids"]
        input_ids = [
            truncate_token_ids(prefix, code, max_length, truncation_strategy)
            for prefix, code in zip(prefix_ids, code_ids)
        ]
        return {"input_ids": input_ids,
                "attention_mask": [[1] * len(values) for values in input_ids]}

    def tokenize_train(batch):
        encoded = tokenize_batch(batch)
        encoded["labels"] = [
            LABELS[normalize_membership(value)] for value in batch["membership"]
        ]
        return encoded

    def tokenize_validation(batch):
        return tokenize_batch(batch)

    return (
        train.map(tokenize_train, batched=True, remove_columns=train_columns,
                  desc="Tokenize train"),
        validation.map(tokenize_validation, batched=True,
                       remove_columns=validation_columns,
                       desc="Tokenize validation"),
    )


def probabilities_from_logits(logits: Any) -> np.ndarray:
    if isinstance(logits, tuple):
        logits = logits[0]
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError(f"Expected N x 2 logits, received {values.shape}")
    values -= values.max(axis=1, keepdims=True)
    exponentials = np.exp(values)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def measurements(labels: Iterable[int], p_member: Iterable[float]) -> dict[str, Any]:
    labels_array = np.asarray(list(labels), dtype=int)
    scores = np.asarray(list(p_member), dtype=float)
    if len(labels_array) != len(scores) or not len(labels_array):
        raise ValueError("Metrics require equally sized, non-empty labels and scores")
    predictions = (scores >= 0.5).astype(int)
    return {
        "n": int(len(labels_array)),
        "members": int(labels_array.sum()),
        "non_members": int(len(labels_array) - labels_array.sum()),
        "roc_auc": float(roc_auc_score(labels_array, scores)),
        "average_precision": float(average_precision_score(labels_array, scores)),
        "balanced_accuracy_at_0_5": float(
            balanced_accuracy_score(labels_array, predictions)
        ),
        "confusion_matrix_at_0_5": confusion_matrix(
            labels_array, predictions, labels=[0, 1]
        ).tolist(),
    }


def write_predictions(
    path: Path, validation, probabilities: np.ndarray,
    language: str = DATASET_CONFIG,
) -> None:
    if len(validation) != len(probabilities):
        raise ValueError("Prediction count does not match validation rows")
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for index, (row, probability) in enumerate(zip(validation, probabilities)):
            membership = normalize_membership(row.get("membership"))
            writer.writerow({
                **row_identifier(row, "validation", index, language),
                "membership": membership or "masked",
                "label_visible": "" if membership is None else LABELS[membership],
                "p_non_member": float(probability[0]),
                "p_member": float(probability[1]),
                "prediction": "member" if probability[1] >= 0.5 else "non-member",
            })
    temporary.replace(path)


def resolve_dtype(name: str, torch):
    if name == "auto":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return "bfloat16", torch.bfloat16
        if torch.cuda.is_available():
            return "float16", torch.float16
        return "float32", torch.float32
    return name, {
        "bfloat16": torch.bfloat16, "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def warmup_kwargs(training_arguments_class, ratio: float) -> dict[str, float]:
    """Bridge Transformers 4's warmup_ratio and 5's fractional warmup_steps."""
    parameters = inspect.signature(training_arguments_class).parameters
    argument = "warmup_ratio" if "warmup_ratio" in parameters else "warmup_steps"
    return {argument: ratio}


def train_and_predict(args, train, validation, output_dir: Path) -> np.ndarray:
    import torch
    import transformers
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (
        AutoModelForSequenceClassification, AutoTokenizer,
        DataCollatorWithPadding, Trainer, TrainingArguments,
    )
    from transformers.trainer_utils import get_last_checkpoint

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    dtype_name, dtype = resolve_dtype(args.dtype, torch)
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model, revision=args.model_revision
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenized_train, tokenized_validation = tokenize_splits(
        train, validation, tokenizer, args.max_length, args.truncation_strategy,
        args.language, args.auxiliary_score_name,
    )

    dtype_argument = (
        "dtype" if int(transformers.__version__.split(".", 1)[0]) >= 5
        else "torch_dtype"
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, revision=args.model_revision, num_labels=2,
        **{dtype_argument: dtype},
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.target_modules,
        modules_to_save=["score"],
    ))
    model.print_trainable_parameters()

    checkpoint_dir = output_dir / "checkpoints"
    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        lr_scheduler_type="cosine",
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        bf16=dtype_name == "bfloat16",
        fp16=dtype_name == "float16",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=args.dataloader_workers,
        remove_unused_columns=True,
        **warmup_kwargs(TrainingArguments, args.warmup_ratio),
    )
    trainer = Trainer(
        model=model, args=training_args, train_dataset=tokenized_train,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    )
    checkpoint = get_last_checkpoint(str(checkpoint_dir)) if args.resume else None
    if args.resume and checkpoint:
        print(f"Resuming from {checkpoint}", flush=True)
    write_status(output_dir, "training", checkpoint=checkpoint,
                 device=str(training_args.device), dtype=dtype_name)
    trainer.train(resume_from_checkpoint=checkpoint)

    adapter_dir = output_dir / "final_adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(adapter_dir)
    write_status(output_dir, "predicting", adapter_dir=str(adapter_dir))
    prediction_output = trainer.predict(tokenized_validation)
    return probabilities_from_logits(prediction_output.predictions)


def build_run_config(args, source: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    return {
        "created_at_utc": utc_now(),
        "source": source,
        "data_manifest": manifest,
        "model": {
            "base_model": args.base_model,
            "model_revision": args.model_revision,
            "max_length": args.max_length,
            "truncation_strategy": args.truncation_strategy,
            "target_modules": args.target_modules,
            "dtype": args.dtype,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "seed": args.seed,
        },
        "implementation": {
            "membership_lora_sha256": file_sha256(Path(__file__).resolve()),
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "packages": {
                name: package_version(name)
                for name in (
                    "torch", "transformers", "datasets", "peft", "numpy",
                    "scikit-learn",
                )
            },
        },
    }


def parse_args(argv: list[str] | None = None):
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--input-dir", type=Path,
        help="Directory containing train.parquet and validation.parquet snapshots",
    )
    source.add_argument("--dataset-id", default=DATASET_ID)
    parser.add_argument("--dataset-revision", default=DATASET_REVISION)
    parser.add_argument("--language", choices=DATASET_CONFIGS, default=DATASET_CONFIG)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--output-dir", type=Path, default=script_dir / "membership_results"
    )
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument(
        "--truncation-strategy", choices=("head", "head-tail"), default="head"
    )
    parser.add_argument(
        "--target-modules", default="q_proj,v_proj",
        help="Comma-separated LoRA target-module suffixes",
    )
    parser.add_argument("--aux-train-predictions", type=Path)
    parser.add_argument("--aux-validation-predictions", type=Path)
    parser.add_argument("--aux-train-column", default="gbm_depth3_length")
    parser.add_argument("--aux-validation-column", default="full")
    parser.add_argument(
        "--auxiliary-score-name", default="M2 target-model attack score",
        help="Label written before the auxiliary scalar in the detector prompt",
    )
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--dtype", choices=("auto", "bfloat16", "float16", "float32"),
        default="auto",
    )
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--logging-steps", type=int, default=25)
    parser.add_argument("--save-steps", type=int, default=250)
    parser.add_argument("--dataloader-workers", type=int, default=4)
    parser.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--limit-train", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--limit-validation", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.target_modules = [value for value in args.target_modules.split(",") if value]
    if not args.target_modules:
        parser.error("--target-modules must contain at least one module")
    if (args.aux_train_predictions is None) != (args.aux_validation_predictions is None):
        parser.error("both auxiliary prediction paths must be supplied together")
    for name in (
        "max_length", "batch_size", "eval_batch_size",
        "gradient_accumulation_steps",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.epochs <= 0 or args.learning_rate <= 0:
        parser.error("--epochs and --learning-rate must be positive")
    return args


def run(args) -> dict[str, Any]:
    started = time.time()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    train, validation, source = load_splits(args)
    if args.aux_train_predictions is not None:
        train_scores = aligned_auxiliary_scores(
            train, args.aux_train_predictions, args.aux_train_column
        )
        validation_scores = aligned_auxiliary_scores(
            validation, args.aux_validation_predictions, args.aux_validation_column
        )
        train = train.add_column("auxiliary_score", train_scores)
        validation = validation.add_column("auxiliary_score", validation_scores)
        source["auxiliary_predictions"] = {
            "train_path": str(args.aux_train_predictions.resolve()),
            "train_column": args.aux_train_column,
            "train_sha256": file_sha256(args.aux_train_predictions),
            "validation_path": str(args.aux_validation_predictions.resolve()),
            "validation_column": args.aux_validation_column,
            "validation_sha256": file_sha256(args.aux_validation_predictions),
        }
    manifest = validate_splits(train, validation)
    persist_run_config(
        output_dir / "run_config.json", build_run_config(args, source, manifest)
    )
    if args.resume and run_is_complete(output_dir):
        metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
        print(json.dumps({"event": "already_complete", **metrics}, sort_keys=True),
              flush=True)
        return metrics
    write_status(output_dir, "preparing", data_manifest=manifest)
    print(json.dumps({"event": "data_ready", **manifest}), flush=True)

    probabilities = train_and_predict(args, train, validation, output_dir)
    write_predictions(
        output_dir / "validation_predictions.csv", validation, probabilities,
        args.language,
    )
    visible_indexes = [
        index for index, row in enumerate(validation)
        if normalize_membership(row.get("membership")) is not None
    ]
    visible_labels = [
        LABELS[normalize_membership(validation[index].get("membership"))]
        for index in visible_indexes
    ]
    metrics = {
        "validation_visible": measurements(
            visible_labels, probabilities[visible_indexes, 1]
        ),
        "validation_rows_predicted": len(validation),
        "validation_masked_rows": len(validation) - len(visible_indexes),
        "elapsed_seconds": time.time() - started,
        "warning": (
            "Validation metrics use only public labels. Masked validation rows receive "
            "predictions but do not contribute to metrics."
        ),
    }
    atomic_write_json(output_dir / "metrics.json", metrics)
    write_status(
        output_dir, "complete",
        metrics_path=str(output_dir / "metrics.json"),
        predictions_path=str(output_dir / "validation_predictions.csv"),
        adapter_path=str(output_dir / "final_adapter"),
        elapsed_seconds=metrics["elapsed_seconds"],
    )
    print(json.dumps({"event": "complete", **metrics}, sort_keys=True), flush=True)
    return metrics


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run(args)
    except Exception as error:
        output_dir = args.output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        write_status(
            output_dir, "failed", error_type=type(error).__name__, error=str(error)
        )
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
