"""Python weighted-activation probes for membership inference."""

from .activations import (
    ActivationFeatureExtractor,
    choose_candidate_layers,
    pool_activation_features,
    transformer_layers,
)
from .probes import (
    ContentSplit,
    WeightedProbeArtifact,
    fit_weighted_probes,
    make_content_disjoint_split,
)
from .scoring import WeightedActivationScorer
from .syntax import PythonSyntaxWeighter, WeightConfig

__all__ = [
    "ActivationFeatureExtractor",
    "ContentSplit",
    "PythonSyntaxWeighter",
    "WeightConfig",
    "WeightedProbeArtifact",
    "WeightedActivationScorer",
    "fit_weighted_probes",
    "choose_candidate_layers",
    "make_content_disjoint_split",
    "pool_activation_features",
    "transformer_layers",
]
