"""Evaluate every retriever on the labelled queries.

    python3 run_bench.py

Prints the tables in the README and writes them to results/benchmark.md.
"""
from __future__ import annotations

import os

from retrieval import (
    BM25,
    LSA,
    CharNGram,
    Hybrid,
    check_labels,
    evaluate,
    ids_and_texts,
    load_corpus,
    load_queries,
    mean,
    paired_bootstrap,
)

HERE = os.path.dirname(os.path.abspath(__file__))
COLUMNS = ["recall@1", "recall@3", "recall@5", "mrr@10", "ndcg@10"]


def systems():
    return [
        BM25(),
        LSA(),
        CharNGram(),
        Hybrid([BM25(), LSA()], name="Hybrid: BM25 + LSA"),
        Hybrid([BM25(), CharNGram()], name="Hybrid: BM25 + char n-gram"),
        Hybrid([BM25(), LSA(), CharNGram()], name="Hybrid: all three"),
    ]


def table(title, names, scores, picks):
    lines = ["### %s (%d queries)" % (title, len(picks)), "",
             "| Retriever | " + " | ".join(c.capitalize().replace("Mrr", "MRR").replace("Ndcg", "nDCG") for c in COLUMNS) + " |",
             "|---|" + "---|" * len(COLUMNS)]
    for name in names:
        cells = ["%.3f" % mean([scores[name][c][i] for i in picks]) for c in COLUMNS]
        lines.append("| %s | %s |" % (name, " | ".join(cells)))
    return lines


def main() -> None:
    corpus, queries = load_corpus(), load_queries()
    check_labels(corpus, queries)
    ids, texts = ids_and_texts(corpus)
    by_id = {p["id"]: p for p in corpus}

    scores, top1 = {}, {}
    names = []
    for system in systems():
        system.fit(ids, texts)
        names.append(system.name)
        scores[system.name] = evaluate(system, queries)
        top1[system.name] = [system.search(q["text"], 1)[0][0] for q in queries]

    everything = list(range(len(queries)))
    keyword = [i for i, q in enumerate(queries) if q["kind"] == "keyword"]
    paraphrase = [i for i, q in enumerate(queries) if q["kind"] == "paraphrase"]

    out = ["Corpus: %d passages. Queries: %d (%d keyword, %d paraphrase)." % (
        len(corpus), len(queries), len(keyword), len(paraphrase)), ""]
    out += table("All queries", names, scores, everything) + [""]
    out += table("Keyword queries", names, scores, keyword) + [""]
    out += table("Paraphrase queries", names, scores, paraphrase) + [""]

    out += ["### Is any of them really better than BM25?", "",
            "Difference in nDCG@10 on the paraphrase queries, with a 95% paired bootstrap interval.", "",
            "| Retriever | Difference from BM25 | 95% interval | Verdict |", "|---|---|---|---|"]
    base = [scores["BM25"]["ndcg@10"][i] for i in paraphrase]
    for name in names[1:]:
        other = [scores[name]["ndcg@10"][i] for i in paraphrase]
        diff, low, high = paired_bootstrap(other, base)
        verdict = "better" if low > 0 else "worse" if high < 0 else "no clear difference"
        out.append("| %s | %+.3f | %+.3f to %+.3f | %s |" % (name, diff, low, high, verdict))
    out.append("")

    missed = [i for i in paraphrase if all(top1[name][i] not in queries[i]["relevant"] for name in names)]
    out += ["### Paraphrase queries that every retriever got wrong at rank 1: %d of %d" % (len(missed), len(paraphrase)),
            "", "| Query | Wanted | BM25 returned |", "|---|---|---|"]
    for i in missed[:8]:
        out.append("| %s | %s | %s |" % (queries[i]["text"], ", ".join(queries[i]["relevant"]), top1["BM25"][i]))
    out.append("")

    text = "\n".join(out)
    print(text)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "benchmark.md"), "w") as f:
        f.write(text)
    assert all(doc_id in by_id for name in names for doc_id in top1[name])


if __name__ == "__main__":
    main()
