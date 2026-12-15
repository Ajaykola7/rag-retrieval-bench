"""Keyword, dense and hybrid retrieval, with the metrics to compare them."""
from .data import check_labels, ids_and_texts, load_corpus, load_queries
from .metrics import (
    METRICS,
    average_precision,
    evaluate,
    mean,
    ndcg_at_k,
    paired_bootstrap,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from .retrievers import BM25, LSA, CharNGram, Dense, Hybrid, reciprocal_rank_fusion
from .text import STOP_WORDS, chunk_words, stem, tokenize, words

__all__ = [
    "BM25",
    "CharNGram",
    "Dense",
    "Hybrid",
    "LSA",
    "METRICS",
    "STOP_WORDS",
    "average_precision",
    "check_labels",
    "chunk_words",
    "evaluate",
    "ids_and_texts",
    "load_corpus",
    "load_queries",
    "mean",
    "ndcg_at_k",
    "paired_bootstrap",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "reciprocal_rank_fusion",
    "stem",
    "tokenize",
    "words",
]
