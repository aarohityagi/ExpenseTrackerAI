"""Text embedders for Tier 2 of the categorizer.

SentenceTransformerEmbedder is the real one (all-MiniLM-L6-v2). It raises
EmbedderUnavailable when the library or the model files cannot be loaded, and
the categorizer then reports Tier 2 as not run.

CharNgramEmbedder is a STAND-IN for measuring and for demos where the model
cannot load. It hashes character trigrams, so it measures spelling overlap and
knows nothing about meaning. It is never picked automatically.

FakeEmbedder returns vectors you give it, so tests control every similarity.
"""
import zlib
from typing import Protocol

import numpy as np

MINILM = "sentence-transformers/all-MiniLM-L6-v2"


class EmbedderUnavailable(Exception):
    """The embedding model could not be loaded. The message says why and holds no user data."""


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """One L2-normalized row per text, so a dot product is the cosine similarity."""
        ...


def _unit(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1.0, norms)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = MINILM):
        self.name = model_name
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise EmbedderUnavailable("sentence-transformers is not installed") from None
        try:
            self._model = SentenceTransformer(model_name)
        except Exception as e:  # missing files, no network for the first download, bad cache
            raise EmbedderUnavailable(f"model {model_name} could not be loaded: {type(e).__name__}") from None

    def embed(self, texts: list[str]) -> np.ndarray:
        return _unit(np.asarray(self._model.encode(texts, show_progress_bar=False), dtype=float))


class CharNgramEmbedder:
    """Hashed character trigrams. Spelling overlap only, not meaning."""

    name = "char-ngram-standin"

    def __init__(self, dim: int = 512, n: int = 3):
        self.dim, self.n = dim, n

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim))
        for i, text in enumerate(texts):
            s = f" {text.lower()} "
            for j in range(max(len(s) - self.n + 1, 1)):
                out[i, zlib.crc32(s[j : j + self.n].encode()) % self.dim] += 1  # crc32: stable across runs
        return _unit(out)


class FakeEmbedder:
    """Fixed vectors per text, for tests. An unknown text is a test bug, so it raises."""

    name = "fake"

    def __init__(self, vectors: dict[str, list[float]]):
        self.vectors = {k.lower(): v for k, v in vectors.items()}
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        return _unit(np.array([self.vectors[t.lower()] for t in texts], dtype=float))
