"""Ways to rank passages for a query.

Every retriever has search(query, k) -> [(doc_id, score), ...], best first.
Ties are broken by the order the documents were indexed in, so results are
repeatable.
"""
from __future__ import annotations

import math
import zlib
from collections import Counter
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from .text import tokenize, words

Hit = Tuple[str, float]


def _top(ids: Sequence[str], scores: np.ndarray, k: int, matched_only: bool = False) -> List[Hit]:
    """The k best ids by score; a stable sort keeps index order on ties.

    If every score is zero, nothing in the query was recognised and the
    result is empty. With matched_only, documents that scored zero are left
    out, so a keyword search returns only documents that share a term with
    the query instead of padding the list with arbitrary ones.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    if not np.any(scores):
        return []
    order = np.argsort(-scores, kind="stable")[:k]
    return [(ids[i], float(scores[i])) for i in order if not matched_only or scores[i] > 0.0]


class BM25:
    """Okapi BM25: term-frequency saturation and length normalisation over an
    inverted index. The standard keyword baseline."""

    name = "BM25"

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError("k1 must be >= 0 and b in [0, 1]")
        self.k1, self.b = k1, b
        self.ids: List[str] = []

    def fit(self, ids: Sequence[str], texts: Sequence[str]) -> "BM25":
        if len(ids) != len(texts) or len(ids) == 0:
            raise ValueError("need one id per text, and at least one document")
        self.ids = list(ids)
        docs = [tokenize(t) for t in texts]
        self._lengths = np.array([len(d) for d in docs], dtype=float)
        self._mean_length = float(self._lengths.mean()) or 1.0
        self._postings: Dict[str, List[Tuple[int, int]]] = {}
        for index, doc in enumerate(docs):
            for term, count in Counter(doc).items():
                self._postings.setdefault(term, []).append((index, count))
        n = len(docs)
        # The "+ 1" keeps the weight positive even for a term in most documents.
        self._idf = {term: math.log((n - len(p) + 0.5) / (len(p) + 0.5) + 1.0) for term, p in self._postings.items()}
        return self

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.ids))
        for term in set(tokenize(query)):
            for index, count in self._postings.get(term, ()):
                norm = self.k1 * (1.0 - self.b + self.b * self._lengths[index] / self._mean_length)
                out[index] += self._idf[term] * count * (self.k1 + 1.0) / (count + norm)
        return out

    def search(self, query: str, k: int = 10) -> List[Hit]:
        return _top(self.ids, self.scores(query), k, matched_only=True)


class LSA:
    """Latent semantic analysis: TF-IDF vectors projected onto the top
    singular directions of the corpus. Words that occur in the same passages
    end up close together, so a query can match a passage that shares none of
    its words. It learns only from the corpus it is given."""

    name = "LSA (dense)"

    def __init__(self, dimensions: int = 60):
        if dimensions < 1:
            raise ValueError("dimensions must be at least 1")
        self.dimensions = dimensions
        self.ids: List[str] = []

    def _tfidf(self, token_lists: Sequence[List[str]]) -> np.ndarray:
        matrix = np.zeros((len(token_lists), len(self._vocabulary)))
        for row, tokens in enumerate(token_lists):
            for term, count in Counter(tokens).items():
                column = self._vocabulary.get(term)
                if column is not None:
                    matrix[row, column] = (1.0 + math.log(count)) * self._idf[column]
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.where(norms == 0.0, 1.0, norms)

    def fit(self, ids: Sequence[str], texts: Sequence[str]) -> "LSA":
        if len(ids) != len(texts) or len(ids) == 0:
            raise ValueError("need one id per text, and at least one document")
        self.ids = list(ids)
        docs = [tokenize(t) for t in texts]
        terms = sorted({term for doc in docs for term in doc})
        self._vocabulary = {term: i for i, term in enumerate(terms)}
        df = np.zeros(len(terms))
        for doc in docs:
            for term in set(doc):
                df[self._vocabulary[term]] += 1
        self._idf = np.log((1.0 + len(docs)) / (1.0 + df)) + 1.0
        matrix = self._tfidf(docs)
        _, _, vt = np.linalg.svd(matrix, full_matrices=False)
        self._basis = vt[:min(self.dimensions, vt.shape[0])].T          # terms x dimensions
        self._doc_vectors = _unit_rows(matrix @ self._basis)
        return self

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return _unit_rows(self._tfidf([tokenize(t) for t in texts]) @ self._basis)

    def scores(self, query: str) -> np.ndarray:
        return self._doc_vectors @ self.embed([query])[0]

    def search(self, query: str, k: int = 10) -> List[Hit]:
        return _top(self.ids, self.scores(query), k)


class CharNGram:
    """Character n-gram vectors with the hashing trick. No vocabulary and no
    training: it matches on word fragments, so 'localisation', 'localization'
    and 'localise' still overlap."""

    name = "Char n-gram (dense)"

    def __init__(self, dimensions: int = 4096, n_min: int = 3, n_max: int = 5):
        if dimensions < 1 or not 1 <= n_min <= n_max:
            raise ValueError("dimensions must be positive and 1 <= n_min <= n_max")
        self.dimensions, self.n_min, self.n_max = dimensions, n_min, n_max
        self.ids: List[str] = []

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimensions))
        for row, text in enumerate(texts):
            for word in words(text):
                padded = "<%s>" % word
                for n in range(self.n_min, self.n_max + 1):
                    for i in range(len(padded) - n + 1):
                        # crc32 is stable across runs and machines; Python's hash() is not.
                        h = zlib.crc32(padded[i:i + n].encode("utf-8"))
                        matrix[row, h % self.dimensions] += 1.0 if (h >> 31) & 1 else -1.0
        return _unit_rows(matrix)

    def fit(self, ids: Sequence[str], texts: Sequence[str]) -> "CharNGram":
        if len(ids) != len(texts) or len(ids) == 0:
            raise ValueError("need one id per text, and at least one document")
        self.ids = list(ids)
        self._doc_vectors = self.embed(texts)
        return self

    def scores(self, query: str) -> np.ndarray:
        return self._doc_vectors @ self.embed([query])[0]

    def search(self, query: str, k: int = 10) -> List[Hit]:
        return _top(self.ids, self.scores(query), k)


class Dense:
    """Cosine-similarity search over vectors from any embedding function.

    `embed` takes a list of strings and returns one row per string. This is
    the place to plug in a pretrained embedding model.
    """

    def __init__(self, embed: Callable[[Sequence[str]], np.ndarray], name: str = "Dense"):
        self._embed = embed
        self.name = name
        self.ids: List[str] = []

    def fit(self, ids: Sequence[str], texts: Sequence[str]) -> "Dense":
        if len(ids) != len(texts) or len(ids) == 0:
            raise ValueError("need one id per text, and at least one document")
        self.ids = list(ids)
        vectors = np.asarray(self._embed(list(texts)), dtype=float)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError("embed must return one row per text")
        self._doc_vectors = _unit_rows(vectors)
        return self

    def scores(self, query: str) -> np.ndarray:
        vector = np.asarray(self._embed([query]), dtype=float)
        return self._doc_vectors @ _unit_rows(vector)[0]

    def search(self, query: str, k: int = 10) -> List[Hit]:
        return _top(self.ids, self.scores(query), k)


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60) -> List[Hit]:
    """Merge ranked lists: each list gives a document 1 / (k + rank).

    Only ranks are used, so retrievers whose scores are on different scales
    can be combined without calibration (Cormack et al., 2009).
    """
    if k < 0:
        raise ValueError("k must be non-negative")
    scores: Dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    # Python's sort is stable, so equal scores keep first-seen order.
    return sorted(scores.items(), key=lambda item: -item[1])


class Hybrid:
    """Run several retrievers and fuse their rankings."""

    def __init__(self, retrievers: Sequence, depth: int = 50, k: int = 60, name: str = ""):
        if len(retrievers) < 2:
            raise ValueError("a hybrid needs at least two retrievers")
        self.retrievers = list(retrievers)
        self.depth, self.k = depth, k
        self.name = name or "Hybrid (" + " + ".join(r.name for r in self.retrievers) + ")"

    def fit(self, ids: Sequence[str], texts: Sequence[str]) -> "Hybrid":
        for retriever in self.retrievers:
            retriever.fit(ids, texts)
        return self

    def search(self, query: str, k: int = 10) -> List[Hit]:
        if k < 1:
            raise ValueError("k must be at least 1")
        rankings = [[doc_id for doc_id, _ in r.search(query, self.depth)] for r in self.retrievers]
        return reciprocal_rank_fusion(rankings, self.k)[:k]


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0.0, 1.0, norms)
