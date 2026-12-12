"""Embedders.

Real model: BAAI/bge-small-en-v1.5 via fastembed (ONNX, ~65 MB,
384 dimensions, CPU-fast). The larger candidates from the spec
(google/embeddinggemma-300m, Qwen/Qwen3-Embedding-0.6B via
sentence-transformers) pull in PyTorch (~GBs) and were not feasible
in this VM's memory; that fallback is documented in the README.

HashEmbedder is a deterministic stand-in for unit tests only — it has
no semantics and is never used for benchmark numbers.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np


class HashEmbedder:
    dim = 128

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                digest = hashlib.md5(token.encode()).digest()
                idx = int.from_bytes(digest[:2], "little") % self.dim
                vecs[row, idx] += 1.0
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.maximum(norms, 1e-9)


class FastEmbedEmbedder:
    model_name = "BAAI/bge-small-en-v1.5"

    def __init__(self) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=self.model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = np.array(list(self._model.embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.maximum(norms, 1e-9)


def cosine_scores(query_vec: np.ndarray, doc_vecs: np.ndarray) -> list[float]:
    return (doc_vecs @ query_vec).astype(float).tolist()
