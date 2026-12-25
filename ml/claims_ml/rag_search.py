"""Three ways to find passages: BM25 (words), vectors (meaning) and hybrid (both rankings merged)."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from functools import lru_cache

from claims_ml.db import connect
from claims_ml.ollama import EMBED_MODEL, embed
from claims_ml.rag_ingest import Chunk

COLUMNS = "chunk_id, doc_id, doc_title, url, section, section_title, page, text"
METHODS = ("bm25", "vector", "hybrid")
CANDIDATES = 50   # how deep each ranking goes before the hybrid merge
RRF_K = 60        # usual constant for reciprocal rank fusion

STOPWORDS = frozenset(
    "a an and are as at be been by can do does for from has have how if in is it its may must of on or "
    "shall should that the their these this to was were what when where which who will with would".split())


def tokenize(text: str) -> list[str]:
    """Lower-case words. Codes such as 'cms-1500' stay whole and are also indexed by part."""
    out = []
    for tok in re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text.lower()):
        parts = re.split(r"[-.]", tok)
        out += [t for t in ([tok, *parts] if len(parts) > 1 else [tok]) if t not in STOPWORDS]
    return out


class BM25:
    """Classic keyword ranking: rare query words count more, repeated words saturate (k1),
    and long passages are penalised (b)."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in docs]
        self.avg_len = (sum(self.lengths) / len(docs) if docs else 0) or 1.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            for tok, tf in d.items():
                self.postings[tok].append((i, tf))

    def rank(self, query: str, k: int) -> list[int]:
        """Positions of the k best texts. Texts that share no word with the query are left out."""
        scores: dict[int, float] = defaultdict(float)
        n = len(self.lengths)
        for tok in set(tokenize(query)):
            hits = self.postings.get(tok, [])
            idf = math.log(1 + (n - len(hits) + 0.5) / (len(hits) + 0.5))
            for i, tf in hits:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return sorted(scores, key=lambda i: (-scores[i], i))[:k]


def rrf(rankings: list[list[str]], k: int) -> list[str]:
    """Reciprocal rank fusion: merges rankings by position, since BM25 and cosine scores
    are not on the same scale."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for pos, item in enumerate(ranking, start=1):
            scores[item] += 1 / (RRF_K + pos)
    return sorted(scores, key=lambda c: (-scores[c], c))[:k]


class Retriever:
    def __init__(self) -> None:
        with connect() as conn:
            rows = conn.execute(f"SELECT {COLUMNS}, embed_model FROM ml.rag_chunk ORDER BY chunk_id").fetchall()
        if not rows:
            raise RuntimeError("ml.rag_chunk is empty: run python -m claims_ml.rag_ingest")
        if (stored := {r[-1] for r in rows}) != {EMBED_MODEL}:
            raise RuntimeError(f"index built with {stored}, but RAG_EMBED_MODEL is {EMBED_MODEL}: run rag_ingest")
        self.chunks = {r[0]: Chunk(*r[:-1]) for r in rows}
        self.ids = list(self.chunks)
        self.bm25 = BM25([c.embed_text for c in self.chunks.values()])

    def _bm25(self, query: str, k: int) -> list[str]:
        return [self.ids[i] for i in self.bm25.rank(query, k)]

    def _vector(self, query: str, k: int) -> list[str]:
        vector = str(embed([query], kind="query")[0])
        with connect() as conn:
            rows = conn.execute("SELECT chunk_id FROM ml.rag_chunk ORDER BY embedding <=> %s::vector, chunk_id "
                                "LIMIT %s", (vector, k)).fetchall()
        return [r[0] for r in rows]

    def search(self, query: str, k: int = 5, method: str = "hybrid") -> list[Chunk]:
        if method == "bm25":
            ids = self._bm25(query, k)
        elif method == "vector":
            ids = self._vector(query, k)
        elif method == "hybrid":
            ids = rrf([self._bm25(query, CANDIDATES), self._vector(query, CANDIDATES)], k)
        else:
            raise ValueError(f"unknown method {method!r}, use one of {METHODS}")
        return [self.chunks[i] for i in ids]


@lru_cache
def get_retriever() -> Retriever:
    return Retriever()
