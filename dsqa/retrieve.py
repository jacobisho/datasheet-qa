"""Retrieval: BM25 (keyword), dense (embeddings), and hybrid (reciprocal rank fusion).

Datasheet questions are full of exact tokens like "VDD", "I2C", "tPD" and part numbers,
which keyword search handles well and embeddings often blur. Embeddings catch paraphrases
("supply voltage" vs "VCC"). Hybrid gets both.
"""
import math
import re
from collections import Counter

import numpy as np

from .ingest import Chunk

TOKEN = re.compile(r"[a-z0-9]+(?:[._][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class BM25:
    def __init__(self, chunks: list[Chunk], k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c.text)) for c in chunks]
        self.lens = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg = self.lens.mean() if len(self.lens) else 0.0
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.docs))
        for t in set(tokenize(query)):
            if t not in self.idf:
                continue
            tf = np.array([d.get(t, 0) for d in self.docs], dtype=float)
            s += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lens / self.avg))
        return s


class Dense:
    """Cosine similarity over embeddings from any embed(list[str]) -> np.ndarray function."""

    def __init__(self, chunks: list[Chunk], embed, vectors: np.ndarray | None = None):
        self.embed = embed
        v = vectors if vectors is not None else embed([c.text for c in chunks])
        self.vecs = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)

    def scores(self, query: str) -> np.ndarray:
        q = self.embed([query])[0]
        return self.vecs @ (q / (np.linalg.norm(q) + 1e-9))


def rrf(*score_arrays: np.ndarray, k=60) -> np.ndarray:
    """Reciprocal rank fusion: combine rankings without having to calibrate score scales."""
    fused = np.zeros(len(score_arrays[0]))
    for s in score_arrays:
        ranks = np.empty(len(s), dtype=int)
        ranks[np.argsort(-s)] = np.arange(len(s))
        fused += 1.0 / (k + ranks + 1)
    return fused


class Retriever:
    def __init__(self, chunks: list[Chunk], mode="bm25", embed=None, vectors=None):
        self.chunks, self.mode = chunks, mode
        self.bm25 = BM25(chunks)
        self.dense = Dense(chunks, embed, vectors) if mode in ("dense", "hybrid") else None

    def search(self, query: str, k=5, doc: str | None = None) -> list[tuple[Chunk, float]]:
        if self.mode == "bm25":
            s = self.bm25.scores(query)
        elif self.mode == "dense":
            s = self.dense.scores(query)
        else:
            s = rrf(self.bm25.scores(query), self.dense.scores(query))
        if doc:  # restrict to one datasheet when the question names the part
            s = np.where([c.doc == doc for c in self.chunks], s, -np.inf)
        top = np.argsort(-s)[:k]
        return [(self.chunks[i], float(s[i])) for i in top if np.isfinite(s[i])]
