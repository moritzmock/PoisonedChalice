"""Tree-sitter-based weighting for Python source code."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable

import numpy as np

try:
    import tree_sitter
    import tree_sitter_python
except ImportError as exc:  # pragma: no cover - exercised by installation failures
    raise ImportError(
        "Python syntax weighting requires tree-sitter and tree-sitter-python. "
        "Install the project's requirements before using this package."
    ) from exc


@dataclass(frozen=True)
class WeightConfig:
    boilerplate: float = 0.1
    identifier: float = 1.0
    long_identifier: float = 3.0
    long_identifier_chars: int = 11
    long_string: float = 5.0
    long_string_chars: int = 16
    comment: float = 10.0
    special_tag: float = 10.0


class PythonSyntaxWeighter:
    """Assign character and tokenizer-token weights to Python source regions."""

    _SPECIAL_TAG = re.compile(r"\b(?:TODO|FIXME|HACK|NOTE\s+TO\s+SELF)\b", re.I)

    def __init__(self, config: WeightConfig | None = None) -> None:
        self.config = config or WeightConfig()
        language = tree_sitter.Language(tree_sitter_python.language())
        self._parser = tree_sitter.Parser(language)

    def character_weights(self, source: str) -> np.ndarray:
        """Return one anomaly weight per Unicode character in *source*."""
        weights = np.full(len(source), self.config.boilerplate, dtype=np.float32)
        encoded = source.encode("utf-8")
        byte_to_char = self._byte_to_char_offsets(source)
        tree = self._parser.parse(encoded)

        for node in self._walk(tree.root_node):
            start = byte_to_char[node.start_byte]
            end = byte_to_char[node.end_byte]
            if end <= start:
                continue
            if node.type == "comment":
                weights[start:end] = self.config.comment
            elif "string" in node.type and end - start >= self.config.long_string_chars:
                weights[start:end] = np.maximum(weights[start:end], self.config.long_string)
            elif node.type == "identifier":
                value = (
                    self.config.long_identifier
                    if end - start >= self.config.long_identifier_chars
                    else self.config.identifier
                )
                weights[start:end] = np.maximum(weights[start:end], value)

        for match in self._SPECIAL_TAG.finditer(source):
            weights[match.start() : match.end()] = self.config.special_tag
        return weights

    def token_weights(
        self,
        source: str,
        offsets: Iterable[tuple[int, int]],
        _token_ids: Iterable[int] | None = None,
    ) -> np.ndarray:
        """Project character weights onto tokenizer character-offset spans."""
        character_weights = self.character_weights(source)
        projected = []
        for start, end in offsets:
            start = max(0, min(int(start), len(source)))
            end = max(start, min(int(end), len(source)))
            if start == end:
                projected.append(0.0)
            else:
                projected.append(float(character_weights[start:end].max()))
        return np.asarray(projected, dtype=np.float32)

    @staticmethod
    def _walk(root: tree_sitter.Node) -> Iterable[tree_sitter.Node]:
        stack = [root]
        while stack:
            node = stack.pop()
            yield node
            stack.extend(reversed(node.children))

    @staticmethod
    def _byte_to_char_offsets(source: str) -> list[int]:
        """Map every UTF-8 byte boundary to its Unicode character offset."""
        result = [0]
        char_offset = 0
        for character in source:
            encoded_length = len(character.encode("utf-8"))
            result.extend([char_offset] * (encoded_length - 1))
            char_offset += 1
            result.append(char_offset)
        return result
