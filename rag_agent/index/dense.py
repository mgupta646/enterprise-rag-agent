"""Vector side of hybrid retrieval.

Default: character n-gram TF-IDF vectors (robust to typos, plurals and
inflection, zero external calls, fine for air-gapped installs).
Optional: provider embeddings via an OpenAI-compatible /embeddings endpoint,
which can be the customer's own gateway.
"""

from __future__ import annotations

import os

import httpx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class Embedder:
    name = "base"

    def fit(self, texts: list[str]) -> None: ...

    def embed(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


class CharNgramEmbedder(Embedder):
    name = "char-ngram-tfidf"

    def __init__(self) -> None:
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)

    def fit(self, texts: list[str]) -> None:
        self.vec.fit(texts)

    def embed(self, texts: list[str]) -> np.ndarray:
        m = self.vec.transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norms == 0, 1, norms)


class OpenAICompatibleEmbedder(Embedder):
    name = "openai-compatible"

    def __init__(self, model: str | None = None):
        self.model = model or os.getenv("RAG_EMBED_MODEL", "text-embedding-3-small")
        self.base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.key = os.environ["OPENAI_API_KEY"]

    def embed(self, texts: list[str]) -> np.ndarray:
        r = httpx.post(f"{self.base}/embeddings", headers={"authorization": f"Bearer {self.key}"},
                       json={"model": self.model, "input": texts}, timeout=60)
        r.raise_for_status()
        m = np.array([d["embedding"] for d in r.json()["data"]], dtype=np.float32)
        return m / np.linalg.norm(m, axis=1, keepdims=True)


def get_embedder() -> Embedder:
    return OpenAICompatibleEmbedder() if os.getenv("RAG_EMBEDDER") == "openai" else CharNgramEmbedder()
