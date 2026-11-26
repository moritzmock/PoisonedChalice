"""Explicit feature contract; metadata and labels can never become predictors."""

import math

MODEL_ID = "bigcode/starcoder2-3b"
DATASET_ID = "Poisoned-Chalice/ICSE-2027-public"
PREFIXES = (512, 1024, 2048)
KS = (5, 10, 20, 30, 50)
KPP = (10, 20, 50)
PREFIX_SIGNALS = (
    "loss", *(f"mink{k}" for k in KS), *(f"minkpp{k}" for k in KPP),
    "zscore", "zlib", "ent", "top1", "top5", "lpstd", "lpq10", "lpq50",
)
SIGNALS = tuple(f"{name}_{length}" for length in PREFIXES for name in PREFIX_SIGNALS) + ("gnorm",)
LENGTHS = ("nchar", "ntok_total", *(f"ntok_{length}" for length in PREFIXES))
FEATURES = SIGNALS + LENGTHS
LOG_COLUMNS = ("gnorm",) + LENGTHS
GROUPS = {
    "loss": tuple(c for c in SIGNALS if c.startswith("loss_")),
    "mink": tuple(c for c in SIGNALS if c.startswith("mink") and not c.startswith("minkpp")),
    "minkpp": tuple(c for c in SIGNALS if c.startswith(("minkpp", "zscore"))),
    "zlib": tuple(c for c in SIGNALS if c.startswith("zlib_")),
    "distribution": tuple(c for c in SIGNALS if c.startswith(("ent_", "top1_", "top5_", "lpstd_", "lpq"))),
    "gradient": ("gnorm",),
    "length": LENGTHS,
}
BASELINES = {
    "loss": ("loss_1024", -1), "min_k20": ("mink20_1024", 1),
    "min_kpp20": ("minkpp20_1024", 1), "zlib": ("zlib_1024", -1),
    "length": ("ntok_total", None),
}


def label_value(value):
    """Keep masked labels out of fitting/metrics; reject unrecognised encodings."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return float("nan")
    text = str(value).strip().lower()
    if text in ("member", "1", "1.0"):
        return 1.0
    if text in ("non-member", "0", "0.0"):
        return 0.0
    if text in ("", "masked", "unknown", "hidden", "none", "null", "nan", "-1", "-1.0"):
        return float("nan")
    raise ValueError(f"Unrecognised membership label: {value!r}")


def ablation_sets():
    sets = {"full": FEATURES}
    for group, columns in GROUPS.items():
        sets[f"only_{group}"] = columns
        sets[f"without_{group}"] = tuple(c for c in FEATURES if c not in columns)
    for length in PREFIXES:
        columns = tuple(c for c in SIGNALS if c.endswith(f"_{length}"))
        sets[f"prefix_{length}"] = columns + ("gnorm", "nchar", "ntok_total", f"ntok_{length}")
        sets[f"prefix_{length}_no_gradient"] = columns + ("nchar", "ntok_total", f"ntok_{length}")
    return sets
