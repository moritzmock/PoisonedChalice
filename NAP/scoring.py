"""Competition-facing scoring interface."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from .activations import ActivationFeatureExtractor
from .probes import WeightedProbeArtifact
from .syntax import PythonSyntaxWeighter, WeightConfig


class WeightedActivationScorer:
    """Apply a fitted artifact while keeping labels outside the scoring API."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer,
        artifact: WeightedProbeArtifact,
        weighter: PythonSyntaxWeighter | None = None,
    ) -> None:
        self.artifact = artifact
        stored_weighter = getattr(artifact, "token_weighter", None)
        artifact_weighter = (
            stored_weighter
            if stored_weighter is not None
            else PythonSyntaxWeighter(WeightConfig(**artifact.weight_config))
        )
        self.extractor = ActivationFeatureExtractor(
            model=model,
            tokenizer=tokenizer,
            layer_indices=artifact.selected_layers,
            max_length=artifact.max_length,
            weighter=weighter or artifact_weighter,
        )

    def score(self, text: str) -> float:
        """Return one score where larger values mean more member-like."""
        return float(self.score_many([text])[0])

    def score_many(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty(0, dtype=np.float64)
        features = self.extractor.extract(texts)
        return self.artifact.predict_scores(features)
