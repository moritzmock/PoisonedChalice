"""Data-driven tokenizer n-gram weighting for activation probes."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import math
import re

import numpy as np


_PROVENANCE_PATTERN = re.compile(
    r"apache|gnu|license|copyright|warrant|redistribut|free software|"
    r"foundation|merchantability|fitness for a particular purpose|"
    r"all rights reserved|franklin street",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NgramWeightConfig:
    min_n: int = 1
    max_n: int = 10
    min_documents: int = 8
    min_documents_per_class: int = 2
    max_features_per_class: int = 5_000
    smoothing: float = 0.5
    support_prior: float = 20.0
    baseline_weight: float = 0.1
    max_weight: float = 10.0
    exclude_provenance: bool = True

    def __post_init__(self) -> None:
        if self.min_n < 1 or self.max_n < self.min_n:
            raise ValueError("n-gram sizes must satisfy 1 <= min_n <= max_n")
        if self.min_documents < 1 or self.min_documents_per_class < 0:
            raise ValueError("document support thresholds are invalid")
        if self.max_features_per_class < 1:
            raise ValueError("max_features_per_class must be positive")
        if self.smoothing <= 0 or self.support_prior < 0:
            raise ValueError("smoothing must be positive and support_prior non-negative")
        if not 0 <= self.baseline_weight < self.max_weight:
            raise ValueError("weights must satisfy 0 <= baseline_weight < max_weight")


@dataclass
class NgramTokenWeighter:
    """Apply learned member- and non-member-enriched token-window weights."""

    config: NgramWeightConfig
    member_weights: dict[tuple[int, ...], float]
    non_member_weights: dict[tuple[int, ...], float]

    def weights_for_token_ids(self, token_ids: Sequence[int]) -> np.ndarray:
        weights = np.full(
            (len(token_ids), 2), self.config.baseline_weight, dtype=np.float32
        )
        features = {
            **{window: (0, value) for window, value in self.member_weights.items()},
            **{window: (1, value) for window, value in self.non_member_weights.items()},
        }
        start = 0
        while start < len(token_ids):
            match = None
            largest = min(self.config.max_n, len(token_ids) - start)
            for size in range(largest, self.config.min_n - 1, -1):
                window = tuple(int(value) for value in token_ids[start : start + size])
                if window in features:
                    match = (size, *features[window])
                    break
            if match is None:
                start += 1
                continue
            size, channel, value = match
            weights[start : start + size, channel] = value
            start += size
        return weights

    def token_weights(self, _source, _offsets, token_ids) -> np.ndarray:
        return self.weights_for_token_ids(token_ids)


def fit_ngram_weighter(
    texts: Sequence[str],
    labels: Sequence[int],
    tokenizer,
    *,
    config: NgramWeightConfig | None = None,
    max_length: int = 1024,
) -> NgramTokenWeighter:
    """Learn directional n-gram weights from labeled probe-fitting documents."""
    config = config or NgramWeightConfig()
    if len(texts) != len(labels):
        raise ValueError("texts and labels must have equal length")
    if set(labels) - {0, 1}:
        raise ValueError("labels must contain only 0 and 1")
    class_sizes = Counter(int(label) for label in labels)
    counts: dict[tuple[int, ...], list[int]] = {}
    for text, label in zip(texts, labels, strict=True):
        encoded = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            add_special_tokens=False,
        )
        token_ids = encoded["input_ids"]
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        if token_ids and isinstance(token_ids[0], list):
            token_ids = token_ids[0]
        present: set[tuple[int, ...]] = set()
        for size in range(config.min_n, config.max_n + 1):
            present.update(
                tuple(int(value) for value in token_ids[start : start + size])
                for start in range(len(token_ids) - size + 1)
            )
        for window in present:
            counts.setdefault(window, [0, 0])[int(label)] += 1

    ranked = {0: [], 1: []}
    for window, (non_member_count, member_count) in counts.items():
        if member_count + non_member_count < config.min_documents:
            continue
        if min(member_count, non_member_count) < config.min_documents_per_class:
            continue
        if config.exclude_provenance:
            decoded = tokenizer.decode(
                list(window),
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            if _PROVENANCE_PATTERN.search(decoded):
                continue
        member_odds = (member_count + config.smoothing) / (
            class_sizes[1] - member_count + config.smoothing
        )
        non_member_odds = (non_member_count + config.smoothing) / (
            class_sizes[0] - non_member_count + config.smoothing
        )
        log_odds = math.log(member_odds / non_member_odds)
        support = member_count + non_member_count
        log_odds *= support / (support + config.support_prior)
        channel = 1 if log_odds > 0 else 0
        ranked[channel].append((abs(log_odds), window))

    selected: dict[int, dict[tuple[int, ...], float]] = {0: {}, 1: {}}
    for channel in (0, 1):
        rows = sorted(ranked[channel], reverse=True)[: config.max_features_per_class]
        if not rows:
            continue
        maximum = max(score for score, _window in rows)
        scale = (config.max_weight - 1.0) / maximum if maximum else 0.0
        selected[channel] = {
            window: 1.0 + score * scale for score, window in rows
        }
    return NgramTokenWeighter(config, selected[1], selected[0])
