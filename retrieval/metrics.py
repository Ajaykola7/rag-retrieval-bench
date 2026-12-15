"""Ranking metrics, and a paired bootstrap to tell a real difference from noise.

`ranked` is a list of document ids, best first. `relevant` is the set of ids
judged relevant to the query.
"""
from __future__ import annotations

import math
import random
from typing import Callable, Collection, Dict, List, Sequence, Tuple


def recall_at_k(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    """Share of the relevant documents that appear in the top k."""
    if not relevant:
        raise ValueError("a query needs at least one relevant document")
    return len(set(ranked[:k]) & set(relevant)) / len(set(relevant))


def precision_at_k(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    """Share of the top k that is relevant. Missing results count as misses."""
    if k < 1:
        raise ValueError("k must be at least 1")
    return len(set(ranked[:k]) & set(relevant)) / k


def reciprocal_rank(ranked: Sequence[str], relevant: Collection[str], k: int = 10) -> float:
    """1 / rank of the first relevant document in the top k, or 0."""
    for rank, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: Collection[str], k: int = 10) -> float:
    """Normalised discounted cumulative gain with binary relevance.

    A relevant document at rank r earns 1 / log2(r + 1). The total is divided
    by the best total possible, so 1.0 means a perfect ranking.
    """
    if not relevant:
        raise ValueError("a query needs at least one relevant document")
    gain = sum(1.0 / math.log2(rank + 1) for rank, doc_id in enumerate(ranked[:k], start=1) if doc_id in relevant)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(set(relevant)), k) + 1))
    return gain / ideal


def average_precision(ranked: Sequence[str], relevant: Collection[str]) -> float:
    """Mean of precision at each rank where a relevant document appears."""
    if not relevant:
        raise ValueError("a query needs at least one relevant document")
    found, total = 0, 0.0
    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            found += 1
            total += found / rank
    return total / len(set(relevant))


METRICS: Dict[str, Callable[[Sequence[str], Collection[str]], float]] = {
    "recall@1": lambda ranked, relevant: recall_at_k(ranked, relevant, 1),
    "recall@3": lambda ranked, relevant: recall_at_k(ranked, relevant, 3),
    "recall@5": lambda ranked, relevant: recall_at_k(ranked, relevant, 5),
    "mrr@10": lambda ranked, relevant: reciprocal_rank(ranked, relevant, 10),
    "ndcg@10": lambda ranked, relevant: ndcg_at_k(ranked, relevant, 10),
}


def evaluate(retriever, queries: Sequence[dict], depth: int = 10) -> Dict[str, List[float]]:
    """Per-query scores for every metric. Each query is a dict with "text"
    and "relevant" (a list of ids)."""
    scores: Dict[str, List[float]] = {name: [] for name in METRICS}
    for query in queries:
        ranked = [doc_id for doc_id, _ in retriever.search(query["text"], depth)]
        relevant = set(query["relevant"])
        for name, metric in METRICS.items():
            scores[name].append(metric(ranked, relevant))
    return scores


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("no values")
    return sum(values) / len(values)


def paired_bootstrap(a: Sequence[float], b: Sequence[float], resamples: int = 10000,
                     confidence: float = 0.95, seed: int = 0) -> Tuple[float, float, float]:
    """Difference in mean score, a minus b, with a confidence interval.

    a and b are per-query scores of two systems on the same queries. Queries
    are resampled with replacement, keeping each query's pair together, which
    removes the query-to-query variation the two systems share. If the
    interval excludes zero, the difference is unlikely to be chance.
    Returns (difference, low, high).
    """
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("need two equal-length, non-empty score lists")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if resamples < 1:
        raise ValueError("resamples must be at least 1")
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    tail = (1.0 - confidence) / 2.0
    low = means[int(math.floor(tail * (resamples - 1)))]
    high = means[int(math.ceil((1.0 - tail) * (resamples - 1)))]
    return sum(diffs) / n, low, high
