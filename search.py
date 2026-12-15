"""Search the corpus from the command line.

    python3 search.py "robot slows down when a person comes close"
    python3 search.py --retriever bm25 --top 3 "kalman filter"
"""
from __future__ import annotations

import argparse
import textwrap

from retrieval import BM25, LSA, CharNGram, Hybrid, ids_and_texts, load_corpus

RETRIEVERS = {
    "bm25": lambda: BM25(),
    "lsa": lambda: LSA(),
    "ngram": lambda: CharNGram(),
    "hybrid": lambda: Hybrid([BM25(), LSA(), CharNGram()], name="Hybrid: all three"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query")
    parser.add_argument("--retriever", choices=sorted(RETRIEVERS), default="hybrid")
    parser.add_argument("--top", type=int, default=5, help="number of results (default 5)")
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be at least 1")

    corpus = load_corpus()
    ids, texts = ids_and_texts(corpus)
    by_id = {p["id"]: p for p in corpus}
    retriever = RETRIEVERS[args.retriever]().fit(ids, texts)
    print("%s, top %d for: %s\n" % (retriever.name, args.top, args.query))
    hits = retriever.search(args.query, args.top)
    if not hits:
        print("No passage matched.")
    for rank, (doc_id, score) in enumerate(hits, start=1):
        print("%d. %s  (score %.4f)" % (rank, doc_id, score))
        print(textwrap.indent(textwrap.fill(by_id[doc_id]["text"], 96), "   "))
        print()


if __name__ == "__main__":
    main()
