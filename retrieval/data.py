"""Loading the corpus and the labelled queries."""
from __future__ import annotations

import json
import os
from typing import List, Tuple

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def _read_jsonl(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpus(path: str = os.path.join(DATA_DIR, "corpus.jsonl")) -> List[dict]:
    """Passages: {"id", "topic", "text"}."""
    passages = _read_jsonl(path)
    ids = [p["id"] for p in passages]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate passage ids in %s" % path)
    return passages


def load_queries(path: str = os.path.join(DATA_DIR, "queries.jsonl")) -> List[dict]:
    """Queries: {"text", "relevant": [ids], "kind": "keyword" or "paraphrase"}."""
    return _read_jsonl(path)


def check_labels(corpus: List[dict], queries: List[dict]) -> None:
    """Every query must point at passages that exist."""
    known = {p["id"] for p in corpus}
    for query in queries:
        if not query["relevant"]:
            raise ValueError("query %r has no relevant passage" % query["text"])
        missing = set(query["relevant"]) - known
        if missing:
            raise ValueError("query %r points at unknown passages %s" % (query["text"], sorted(missing)))
        if query["kind"] not in ("keyword", "paraphrase"):
            raise ValueError("query %r has unknown kind %r" % (query["text"], query["kind"]))


def ids_and_texts(corpus: List[dict]) -> Tuple[List[str], List[str]]:
    return [p["id"] for p in corpus], [p["text"] for p in corpus]
