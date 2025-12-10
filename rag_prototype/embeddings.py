"""文本向量化模块."""
from __future__ import annotations

import math
import random
from typing import List, Sequence

from .data import tokenize


class HashingEmbedder:
    """轻量级哈希向量编码器，避免外部模型依赖."""

    def __init__(self, dim: int = 128, seed: int = 42) -> None:
        self.dim = dim
        random.seed(seed)

    def encode(self, texts: Sequence[str]) -> List[List[float]]:
        vecs: List[List[float]] = [[0.0 for _ in range(self.dim)] for _ in texts]
        for i, text in enumerate(texts):
            for tok in tokenize(text):
                h = abs(hash(tok)) % self.dim
                vecs[i][h] += 1.0
            norm = math.sqrt(sum(v * v for v in vecs[i])) + 1e-6
            vecs[i] = [v / norm for v in vecs[i]]
        return vecs
