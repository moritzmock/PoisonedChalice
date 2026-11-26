"""M2's raw signals, extracted without labels or updates to the target model.

Formulas follow ../PoisonedChalice_Submission/pc_attack/features.py. Distribution
statistics are accumulated in chunks to bound float32 vocabulary-sized temporaries.
"""

import math
import time
import zlib

import numpy as np
import torch

from schema import FEATURES, KPP, KS, PREFIXES


def last_block_params(model):
    # StarCoder2's architecture is deliberately explicit: this experiment targets 3B only.
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None or len(layers) == 0:
        return []
    return list(layers[-1].parameters())


def configure_model(model):
    model.eval()
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    params = last_block_params(model)
    for parameter in params:
        parameter.requires_grad_(True)
    return params


def context_cap(tokenizer, model):
    caps = [max(PREFIXES)]
    for value in (getattr(model.config, "max_position_embeddings", None),
                  getattr(tokenizer, "model_max_length", None)):
        if isinstance(value, int) and 1 < value < 10**8:
            caps.append(value)
    return min(caps)


def _low_mean(values, percent):
    count = max(1, math.ceil(len(values) * percent / 100))
    return float(torch.topk(values, count, largest=False).values.mean())


def statistics(logits, targets, ids, tokenizer, chunk_size=128):
    buffers = {key: [] for key in ("lp", "z", "entropy", "top1", "top5")}
    with torch.no_grad():
        for start in range(0, len(targets), chunk_size):
            chunk = logits[start:start + chunk_size].detach().float()
            target = targets[start:start + chunk_size]
            logp = torch.log_softmax(chunk, dim=-1)
            lp = logp.gather(1, target[:, None]).squeeze(1)
            p = logp.exp()
            mean = (p * logp).sum(-1)
            var = (p * logp * logp).sum(-1) - mean * mean
            buffers["lp"].append(lp.cpu())
            buffers["z"].append(((lp - mean) / var.clamp_min(1e-8).sqrt()).cpu())
            buffers["entropy"].append((-mean).cpu())
            buffers["top1"].append((chunk.argmax(-1) == target).float().cpu())
            buffers["top5"].append((chunk.topk(min(5, chunk.shape[-1]), dim=-1).indices == target[:, None]).any(-1).float().cpu())
        values = {key: torch.cat(parts) for key, parts in buffers.items()}
        result = {}
        for length in PREFIXES:
            count = min(length, len(ids)) - 1
            lp, z = values["lp"][:count], values["z"][:count]
            suffix = f"_{length}"
            result["loss" + suffix] = float(-lp.mean())
            for k in KS:
                result[f"mink{k}" + suffix] = _low_mean(lp, k)
            for k in KPP:
                result[f"minkpp{k}" + suffix] = _low_mean(z, k)
            result["zscore" + suffix] = float(z.mean())
            result["ent" + suffix] = float(values["entropy"][:count].mean())
            result["top1" + suffix] = float(values["top1"][:count].mean())
            result["top5" + suffix] = float(values["top5"][:count].mean())
            result["lpstd" + suffix] = float(lp.std()) if count > 1 else 0.0
            result["lpq10" + suffix] = float(torch.quantile(lp, 0.1))
            result["lpq50" + suffix] = float(torch.quantile(lp, 0.5))
            text = tokenizer.decode(ids[:count + 1].tolist(), skip_special_tokens=True)
            bits = 8 * max(1, len(zlib.compress(text.encode("utf-8", "ignore"))))
            result["zlib" + suffix] = float(-lp.sum()) / bits
            result["ntok" + suffix] = count + 1
        return result


def featurize(text, tokenizer, model, params, device="cuda", chunk_size=128):
    started = time.perf_counter()
    result = {column: float("nan") for column in FEATURES}
    result.update(nchar=len(text), status="ok", error="", gradient_status="unavailable", gradient_error="")
    try:
        # Full length excludes special tokens, even when the model context is shorter.
        raw_ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        result["ntok_total"] = len(raw_ids)
        encoded = tokenizer(text, truncation=True, max_length=context_cap(tokenizer, model), return_tensors="pt")
        ids = encoded["input_ids"].to(device)
        result["context_tokens"] = int(ids.shape[1])
        for length in PREFIXES:
            result[f"ntok_{length}"] = min(length, ids.shape[1])
        if ids.shape[1] < 2:
            result["status"] = "too_short"
            return result
        with torch.enable_grad():
            logits = model(input_ids=ids, use_cache=False).logits[0, :-1]
            targets = ids[0, 1:]
            if params and logits.requires_grad:
                try:
                    loss = torch.nn.functional.cross_entropy(logits.float(), targets)
                    grads = torch.autograd.grad(loss, params, allow_unused=True)
                    present = [g for g in grads if g is not None]
                    if present:
                        norm = math.sqrt(sum(float(g.detach().float().square().sum()) for g in present))
                        if not math.isfinite(norm):
                            raise RuntimeError("Nonfinite gradient norm")
                        result["gnorm"] = norm
                        result["gradient_status"] = "ok"
                    del grads, present, loss
                except torch.cuda.OutOfMemoryError:
                    raise
                except RuntimeError as exc:
                    result["gradient_status"] = "failed"
                    result["gradient_error"] = str(exc)[:2000]
        result.update(statistics(logits, targets, ids[0], tokenizer, chunk_size))
        if any(not math.isfinite(result[c]) for c in FEATURES if c != "gnorm"):
            result["status"] = "nonfinite"
    except torch.cuda.OutOfMemoryError as exc:
        result.update(status="oom", error=str(exc)[:2000])
    except Exception as exc:
        # Preserve the row and diagnostic; the driver stops after repeated hard failures.
        result.update(status="error", error=f"{type(exc).__name__}: {exc}"[:2000])
    finally:
        result["seconds"] = time.perf_counter() - started
    return result


def coverage(frame):
    return {
        "rows": len(frame),
        "status_counts": {str(k): int(v) for k, v in frame.status.value_counts().items()},
        "gradient_status_counts": {str(k): int(v) for k, v in frame.gradient_status.value_counts().items()},
        "missing_by_feature": {c: int((~np.isfinite(frame[c].astype(float))).sum()) for c in FEATURES},
        "total_extraction_seconds": float(frame.seconds.sum()),
    }
