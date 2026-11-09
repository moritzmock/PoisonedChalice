"""Compare negative-loss scores and forward-pass costs on three disjoint groups."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode
from tqdm.auto import tqdm

PEOPLE = ("Moritz", "Refat", "Barbara")
GROUPS = ("mat", "vulnerable", "python")
SEED = 42
SAMPLES_PER_GROUP = 30
NLBSE_DATASET_ID = "NLBSE/nlbse27-code-comment-classification"
NLBSE_REVISION = "feca19b90d1cc9fcf8ba5d6e693c4a94e249585c"
NLBSE_SPLIT = "train"
DATASET_ID = "Poisoned-Chalice/ICSE-2027-public"
DATASET_REVISION = "65da2b20d2460959d387bb4b54763f4cf0b6c022"
LANGUAGE = "Python"
SPLIT = "validation"
MODEL_ID = "bigcode/starcoder2-3b"
MODEL_REVISION = "733247c55e3f73af49ce8e9c7949bf14af205928"
MAX_LENGTH = 1024
OUTPUT_DIR = Path(__file__).resolve().parent
DEVICE = torch.device("cpu")
DTYPE = torch.float32
tokenizer = None
model = None


def synchronize_device():
    """Wait for accelerator work so the timer measures completed inference."""
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)
    elif DEVICE.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def membership_score(text):
    """Return the score, confidence, token count, and forward costs.

    A score closer to zero means the model predicts this text more easily.
    Confidence is exp(score), the geometric mean probability assigned to the
    observed next tokens.
    It is not a probability of membership or a vulnerability prediction.
    Timing excludes tokenization, transfer, loss.item(), and FLOP counting.
    GFLOPs are PyTorch's theoretical counts for supported operators, measured
    in a second forward pass outside the timer. Normalize both costs by the
    input token count after truncation to MAX_LENGTH.
    """
    tokens = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH
    ).to(DEVICE)
    token_count = tokens["input_ids"].shape[1]
    if token_count < 2:
        return {"score": np.nan, "confidence": np.nan, "token_count": token_count,
                "forward_time_s": np.nan, "forward_time_per_token_s": np.nan,
                "forward_gflops": np.nan, "forward_gflops_per_token": np.nan}

    synchronize_device()
    started = perf_counter()
    loss = model(**tokens, labels=tokens["input_ids"], use_cache=False).loss
    synchronize_device()
    forward_time_s = perf_counter() - started
    score = -loss.item()

    # Optional token-level predictions (uncomment to run outside the timer).
    # Each position predicts the next token using the actual preceding tokens.
    # This uses the same truncated input and performs an additional forward pass.
    # with torch.inference_mode():
    #     outputs = model(**tokens, use_cache=False)
    #
    # # Position i predicts the actual token at position i + 1.
    # probs = outputs.logits[0, :-1].float().softmax(dim=-1)
    # actual_ids = tokens["input_ids"][0, 1:]
    #
    # predicted_probs, predicted_ids = probs.max(dim=-1)
    # actual_probs = probs.gather(1, actual_ids[:, None]).squeeze(1)
    #
    # token_predictions = [
    #     {
    #         "position": i + 1,
    #         "actual_token": tokenizer.decode([actual_id]),
    #         "predicted_token": tokenizer.decode([predicted_id]),
    #         "actual_token_probability": actual_probability,
    #         "predicted_token_probability": predicted_probability,
    #     }
    #     for i, (actual_id, predicted_id, actual_probability, predicted_probability)
    #     in enumerate(zip(
    #         actual_ids.tolist(),
    #         predicted_ids.tolist(),
    #         actual_probs.tolist(),
    #         predicted_probs.tolist(),
    #     ))
    # ]

    with FlopCounterMode(display=False) as flop_counter:
        model(**tokens, labels=tokens["input_ids"], use_cache=False).loss
    forward_gflops = flop_counter.get_total_flops() / 1e9

    return {"score": score, "confidence": float(np.exp(score)),
            "token_count": token_count,
            "forward_time_s": forward_time_s,
            "forward_time_per_token_s": forward_time_s / token_count,
            "forward_gflops": forward_gflops,
            "forward_gflops_per_token": forward_gflops / token_count}


def prepare_allocations(nlbse_rows, python_rows, seed=SEED,
                        samples_per_group=SAMPLES_PER_GROUP):
    """Allocate distinct inputs, with equal Python membership classes per person."""
    if samples_per_group < 1 or samples_per_group % 2:
        raise ValueError("samples_per_group must be a positive even number")
    pools = {group: {} for group in GROUPS}

    def add(group, text, record):
        if not isinstance(text, str) or not text.strip():
            return
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        record.update(group=group, content=text, content_hash=digest)
        previous = pools[group].get(digest)
        if previous is None or (
            str(record["sample_id"]), record["source_row"]
        ) < (str(previous["sample_id"]), previous["source_row"]):
            pools[group][digest] = record

    for index, row in enumerate(nlbse_rows):
        if "Function" not in row or "Label" not in row:
            raise ValueError("NLBSE rows must contain Function and Label")
        label = row["Label"]
        if hasattr(label, "tolist"):
            label = label.tolist()
        if not isinstance(label, (list, tuple)):
            continue
        label = list(label)
        if label == [0, 1]:
            group = "mat"
        elif label == [1, 0]:
            group = "vulnerable"
        else:
            continue
        text = row["Function"]
        if not isinstance(text, str) or not text.strip():
            continue
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        add(group, text, {
            "sample_id": f"nlbse-{digest}",
            "original_label": json.dumps(label),
            "membership": None,
            "project": row.get("Projectname", ""),
            "filepath": row.get("Filepath", ""),
            "source_dataset": NLBSE_DATASET_ID,
            "source_config": "default",
            "source_split": NLBSE_SPLIT,
            "source_revision": NLBSE_REVISION,
            "source_row": index,
        })

    python_memberships = defaultdict(set)
    for index, row in enumerate(python_rows):
        if any(key not in row for key in ("content", "sample_id", "membership")):
            raise ValueError("Python rows must contain content, sample_id and membership")
        membership = row["membership"]
        if membership not in ("member", "non-member"):
            continue
        text = row["content"]
        if not isinstance(text, str) or not text.strip():
            continue
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        python_memberships[digest].add(membership)
        add("python", text, {
            "sample_id": row["sample_id"],
            "original_label": "",
            "membership": membership,
            "project": "",
            "filepath": "",
            "source_dataset": DATASET_ID,
            "source_config": LANGUAGE,
            "source_split": SPLIT,
            "source_revision": DATASET_REVISION,
            "source_row": index,
        })

    locations = defaultdict(set)
    for group, pool in pools.items():
        for digest in pool:
            locations[digest].add(group)
    # Exclude cross-group duplicates, including conflicting MAT/vulnerable labels.
    shared = {digest for digest, groups in locations.items() if len(groups) > 1}
    shared.update(digest for digest, labels in python_memberships.items()
                  if len(labels) > 1)
    allocations = {person: {} for person in PEOPLE}
    required = len(PEOPLE) * samples_per_group
    for group, pool in pools.items():
        candidates = [pool[digest] for digest in sorted(pool) if digest not in shared]
        if group == "python":
            per_class = samples_per_group // 2
            class_pools = {
                label: [row for row in candidates if row["membership"] == label]
                for label in ("member", "non-member")
            }
            for label, records in class_pools.items():
                class_required = len(PEOPLE) * per_class
                if len(records) < class_required:
                    raise ValueError(
                        f"python/{label}: need {class_required} unique inputs "
                        f"for all three people; only {len(records)} remain "
                        "after deduplication"
                    )
                random.Random(seed).shuffle(records)
            for index, person in enumerate(PEOPLE):
                start = index * per_class
                records = [row for pool in class_pools.values()
                           for row in pool[start:start + per_class]]
                random.Random(seed).shuffle(records)
                allocations[person][group] = records
            continue
        if len(candidates) < required:
            raise ValueError(
                f"{group}: need {required} unique inputs for all three people; "
                f"only {len(candidates)} remain after deduplication"
            )
        random.Random(seed).shuffle(candidates)
        for index, person in enumerate(PEOPLE):
            start = index * samples_per_group
            allocations[person][group] = candidates[start:start + samples_per_group]

    selected = [row["content_hash"] for groups in allocations.values()
                for records in groups.values() for row in records]
    if len(selected) != len(set(selected)):
        raise ValueError("Sample allocation contains duplicate inputs")
    return allocations


def run_experiment(person, allocations, output_root, scorer, seed=SEED):
    """Score one person's allocation and atomically save each Excel workbook."""
    if person not in PEOPLE:
        raise ValueError(f"Unknown person: {person}")
    output_dir = Path(output_root) / person
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for group in GROUPS:
        records = allocations[person][group]
        rows = []
        for record in tqdm(records, desc=f"{person}/{group}"):
            metrics = scorer(record["content"])
            rows.append({**record, "person": person, "seed": seed,
                         **metrics,
                         "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
                         "max_length": MAX_LENGTH,
                         "device": str(DEVICE), "dtype": str(DTYPE)})
        destination = output_dir / f"{group}.xlsx"
        frame = pd.DataFrame(rows)
        frame["content_file"] = ""
        for index, record in enumerate(rows):
            content = record["content"]
            # Preserve inputs that exceed Excel's per-cell text or line limits.
            if len(content.encode("utf-16-le")) > 65534 or content.count("\n") > 253:
                source = output_dir / f"{group}_sources" / f"{record['content_hash']}.txt"
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_bytes(content.encode("utf-8"))
                frame.at[index, "content_file"] = source.relative_to(output_dir).as_posix()
                frame.at[index, "content"] = (
                    "\n".join(content.splitlines()[:250])[:16000]
                    + "\n[Preview only; full input is in content_file.]"
                )
        temporary = destination.with_suffix(".tmp.xlsx")
        frame.to_excel(temporary, index=False, engine="openpyxl",
                       sheet_name="Scores", freeze_panes=(1, 0))
        temporary.replace(destination)
        paths.append(destination)
        print(f"Saved {len(rows)} scores to {destination}", flush=True)
    return paths


def load_inputs(cache_dir=None):
    """Load only the approved splits at immutable dataset revisions."""
    from datasets import load_dataset

    nlbse = load_dataset(NLBSE_DATASET_ID, split=NLBSE_SPLIT,
                         revision=NLBSE_REVISION, cache_dir=cache_dir)
    python = load_dataset(DATASET_ID, LANGUAGE, split=SPLIT,
                          revision=DATASET_REVISION, cache_dir=cache_dir)
    return nlbse, python


def check_cuda_compatibility():
    """Launch a tiny kernel before downloads to check the allocated GPU."""
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access the allocated GPU")
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    print(f"PyTorch: {torch.__version__}; CUDA runtime: {torch.version.cuda}", flush=True)
    print(f"GPU: {name}; compute capability: {major}.{minor}; "
          f"compiled architectures: {torch.cuda.get_arch_list()}", flush=True)
    try:
        # Availability and memory copies can succeed even without usable kernels.
        torch.ones(1, device="cuda").add_(1)
        torch.cuda.synchronize()
    except RuntimeError as error:
        raise RuntimeError(
            f"CUDA kernel check failed on {name} (compute capability {major}.{minor}) "
            f"with torch {torch.__version__}: {error}. "
            "For a V100, install the CUDA 12.6 build in the cluster environment: "
            'python -m pip install --force-reinstall "torch==2.14.1+cu126" '
            "--index-url https://download.pytorch.org/whl/cu126"
        ) from error
    print("CUDA kernel check passed", flush=True)


def main(argv=None):
    global DEVICE, DTYPE, MAX_LENGTH, MODEL_ID, MODEL_REVISION, tokenizer, model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--person", required=True, choices=(*PEOPLE, "all"),
                        help="Select a person, or score everyone with one model load")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="Parent directory of Moritz/, Refat/, and Barbara/")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"),
                        default="auto")
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--model-id", default=MODEL_ID,
                        help="StarCoder2 model ID or a local copy of its weights")
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--cache-dir", type=str, default=None,
                        help="Optional dataset cache directory; model cache uses HF_HOME")
    args = parser.parse_args(argv)
    if not 2 <= args.max_length <= 16384:
        parser.error("--max-length must be between 2 and 16384")

    device = args.device
    if device == "auto":
        device = ("cuda" if torch.cuda.is_available() else
                  "mps" if torch.backends.mps.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    DEVICE = torch.device(device)
    dtype_name = args.dtype
    if dtype_name == "auto":
        dtype_name = "float32" if device == "cpu" else "float16"
    DTYPE = getattr(torch, dtype_name)
    MAX_LENGTH = args.max_length
    MODEL_ID, MODEL_REVISION = args.model_id, args.model_revision

    if DEVICE.type == "cuda":
        check_cuda_compatibility()
    if find_spec("openpyxl") is None:
        parser.error("Excel output requires: python -m pip install openpyxl")
    nlbse, python = load_inputs(args.cache_dir)
    allocations = prepare_allocations(nlbse, python)
    print("Verified: 270 unique inputs; each person has 30 MAT, 30 vulnerable, "
          "and 30 Python instances (15 members and 15 non-members; seed=42).",
          flush=True)
    print(f"Using {DEVICE} with {DTYPE}; output root: {args.output_dir.resolve()}",
          flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    revision = None if Path(MODEL_ID).is_dir() else MODEL_REVISION
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=revision, torch_dtype=DTYPE, low_cpu_mem_usage=True
    ).to(DEVICE).eval()
    people = PEOPLE if args.person == "all" else (args.person,)
    for person in people:
        run_experiment(person, allocations, args.output_dir, membership_score)


if __name__ == "__main__":
    main()
