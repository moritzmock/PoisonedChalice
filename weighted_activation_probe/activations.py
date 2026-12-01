"""Activation pooling and extraction for causal language models."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import torch

from .syntax import PythonSyntaxWeighter


def transformer_layers(model: torch.nn.Module) -> list[torch.nn.Module]:
    """Return decoder blocks for StarCoder-like and GPT-like causal models."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h)
    raise ValueError("unsupported model: expected model.layers or transformer.h")


def choose_candidate_layers(num_layers: int, count: int = 8) -> tuple[int, ...]:
    """Choose deterministic, approximately even depth coverage including endpoints."""
    if num_layers < 1:
        raise ValueError("num_layers must be positive")
    if count < 1:
        raise ValueError("count must be positive")
    count = min(count, num_layers)
    return tuple(
        dict.fromkeys(np.rint(np.linspace(0, num_layers - 1, count)).astype(int).tolist())
    )


def pool_activation_features(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    token_weights: torch.Tensor,
) -> torch.Tensor:
    """Concatenate attention-masked ordinary and syntax-weighted token means."""
    if hidden_states.ndim != 3:
        raise ValueError("hidden_states must have shape [batch, sequence, hidden]")
    if attention_mask.shape != hidden_states.shape[:2]:
        raise ValueError("attention_mask must match hidden-state batch and sequence axes")
    if token_weights.ndim not in (2, 3) or token_weights.shape[:2] != hidden_states.shape[:2]:
        raise ValueError("token_weights must match hidden-state batch and sequence axes")

    # Probe features are small compared with the model activations. Accumulating
    # them in float32 avoids precision loss across long BF16/FP16 sequences.
    hidden_states = hidden_states.float()
    mask = attention_mask.to(device=hidden_states.device, dtype=torch.float32)
    weights = token_weights.to(device=hidden_states.device, dtype=torch.float32)
    if weights.ndim == 2:
        weights = weights.unsqueeze(-1)
    weights = weights * mask.unsqueeze(-1)

    plain_denominator = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    plain = (hidden_states * mask.unsqueeze(-1)).sum(dim=1) / plain_denominator

    weighted_denominator = weights.sum(dim=1).clamp_min(1e-8)
    weighted = torch.einsum("bsh,bsc->bch", hidden_states, weights)
    weighted = weighted / weighted_denominator.unsqueeze(-1)
    return torch.cat((plain, weighted.flatten(start_dim=1)), dim=-1)


class ActivationFeatureExtractor:
    """Extract plain and Python-syntax-weighted features from selected layers."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer,
        layer_indices: Sequence[int],
        max_length: int = 1024,
        weighter: PythonSyntaxWeighter | None = None,
    ) -> None:
        if not layer_indices:
            raise ValueError("at least one layer index is required")
        if max_length < 1:
            raise ValueError("max_length must be positive")
        self.model = model
        self.tokenizer = tokenizer
        self.layer_indices = tuple(dict.fromkeys(int(index) for index in layer_indices))
        self.max_length = max_length
        self.weighter = weighter or PythonSyntaxWeighter()

        layers = transformer_layers(model)
        invalid = [index for index in self.layer_indices if index < 0 or index >= len(layers)]
        if invalid:
            raise ValueError(f"layer indices out of range: {invalid}; model has {len(layers)} layers")
        self._layers = layers

    def extract(self, texts: Iterable[str]) -> dict[int, np.ndarray]:
        """Return a `[samples, 2 * hidden]` feature matrix for every layer."""
        collected: dict[int, list[np.ndarray]] = {
            index: [] for index in self.layer_indices
        }
        current: dict[str, torch.Tensor | None] = {
            "attention_mask": None,
            "token_weights": None,
        }

        def hook_for(index: int):
            def capture(_module, _inputs, output):
                hidden = output[0] if isinstance(output, tuple) else output
                attention_mask = current["attention_mask"]
                token_weights = current["token_weights"]
                if attention_mask is None or token_weights is None:
                    raise RuntimeError("activation hook ran without pooling inputs")
                features = pool_activation_features(hidden, attention_mask, token_weights)
                collected[index].append(features.detach().float().cpu().numpy())

            return capture

        handles = [
            self._layers[index].register_forward_hook(hook_for(index))
            for index in self.layer_indices
        ]
        try:
            self.model.eval()
            for text in texts:
                encoded = self.tokenizer(
                    text,
                    return_tensors="pt",
                    return_offsets_mapping=True,
                    truncation=True,
                    max_length=self.max_length,
                    add_special_tokens=False,
                )
                offsets_tensor = encoded.pop("offset_mapping")
                offsets = [tuple(pair) for pair in offsets_tensor[0].tolist()]
                device = self._input_device()
                inputs = {
                    key: value.to(device)
                    for key, value in encoded.items()
                    if isinstance(value, torch.Tensor)
                }
                if inputs["input_ids"].shape[1] == 0:
                    raise ValueError("cannot extract activations from an empty token sequence")
                attention_mask = inputs.get(
                    "attention_mask", torch.ones_like(inputs["input_ids"])
                )
                token_ids = inputs["input_ids"][0].tolist()
                syntax_weights = self.weighter.token_weights(text, offsets, token_ids)
                current["attention_mask"] = attention_mask
                current["token_weights"] = torch.as_tensor(
                    syntax_weights, dtype=torch.float32, device=device
                ).unsqueeze(0)
                with torch.inference_mode():
                    self.model(**inputs, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
            current["attention_mask"] = None
            current["token_weights"] = None

        if not all(collected.values()):
            raise ValueError("no texts were supplied for activation extraction")
        return {index: np.concatenate(rows, axis=0) for index, rows in collected.items()}

    def _input_device(self) -> torch.device:
        try:
            return self.model.get_input_embeddings().weight.device
        except (AttributeError, TypeError):
            return next(self.model.parameters()).device
