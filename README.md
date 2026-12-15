# rag-retrieval-bench

The retrieval half of a RAG system, built from scratch and measured properly: BM25, two dense retrievers, reciprocal rank fusion, the standard ranking metrics, and a paired bootstrap to tell a real improvement from noise.

It comes with a small test set written for this repo: 81 short passages on robotics and 118 labelled questions. NumPy is the only dependency.

## The result, and why the significance test matters

Every retriever is scored on the same 118 queries.

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| BM25 | 0.712 | 0.792 | 0.869 | 0.779 | 0.810 |
| LSA (dense) | 0.703 | 0.801 | 0.852 | 0.773 | 0.806 |
| Char n-gram (dense) | 0.712 | 0.797 | 0.869 | 0.779 | 0.807 |
| Hybrid: BM25 + LSA | 0.712 | 0.792 | 0.860 | 0.778 | 0.810 |
| Hybrid: BM25 + char n-gram | 0.695 | 0.835 | 0.890 | 0.782 | 0.818 |
| Hybrid: all three | 0.720 | 0.826 | 0.886 | 0.791 | 0.822 |

Read as a leaderboard, the three-way hybrid wins. It does not. The queries come in two kinds, and the split shows where the difficulty is:

- **Keyword queries** (44) reuse words from the passage they want. Every retriever scores 1.000 on every metric.
- **Paraphrase queries** (74) ask for the same passages in other words, for example "big red button that cuts motor power" for the emergency stop passage. Scores drop for everyone:

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| BM25 | 0.541 | 0.669 | 0.791 | 0.648 | 0.697 |
| LSA (dense) | 0.527 | 0.682 | 0.764 | 0.638 | 0.690 |
| Char n-gram (dense) | 0.541 | 0.676 | 0.791 | 0.647 | 0.692 |
| Hybrid: BM25 + LSA | 0.541 | 0.669 | 0.777 | 0.646 | 0.696 |
| Hybrid: BM25 + char n-gram | 0.514 | 0.736 | 0.824 | 0.652 | 0.709 |
| Hybrid: all three | 0.554 | 0.723 | 0.818 | 0.667 | 0.715 |

Is the hybrid's lead on these real? A paired bootstrap over the 74 paraphrase queries gives the difference in nDCG@10 from BM25 with a 95% interval:

| Retriever | Difference from BM25 | 95% interval | Verdict |
|---|---|---|---|
| LSA (dense) | -0.007 | -0.032 to +0.017 | no clear difference |
| Char n-gram (dense) | -0.005 | -0.073 to +0.062 | no clear difference |
| Hybrid: BM25 + LSA | -0.001 | -0.012 to +0.011 | no clear difference |
| Hybrid: BM25 + char n-gram | +0.012 | -0.031 to +0.050 | no clear difference |
| Hybrid: all three | +0.018 | -0.012 to +0.046 | no clear difference |

Every interval contains zero. On this test set, none of these methods can be shown to beat plain BM25.

**Why.** All three retrievers work from the surface of the text. BM25 matches words. The char n-gram retriever matches fragments of words. LSA does learn which words keep the same company, but only from these 81 passages, which is far too little text to learn that "big red button" means "emergency stop". Fusing three views of the same surface adds little. 26 of the 74 paraphrase queries are missed at rank 1 by every retriever, and they are vocabulary gaps:

| Query | Passage wanted | BM25 returned |
|---|---|---|
| laser scanner that is fooled by windows but fine at night | sens-lidar | est-amcl |
| cheap rangefinder that can see clear plastic | sens-ultrasonic | sens-encoder |
| drawing a floor plan while working out where you are in it | est-slam | sens-depthcam |
| working out how far you moved from video alone | est-vo | sens-depthcam |

Closing that gap takes knowledge from outside the corpus, which is what a pretrained embedding model brings. This repo does not include one (see Limits). It gives you the baselines such a model has to beat, and the test that says whether it did.

## Quick start

```bash
pip install -r requirements.txt               # numpy
python3 -m unittest discover -s tests -t .    # 87 tests, about 2 seconds
python3 run_bench.py                          # the tables above, also written to results/benchmark.md
python3 search.py "robot slows down when a person comes close"
```

```python
from retrieval import BM25, LSA, Hybrid, evaluate, ids_and_texts, load_corpus, load_queries, mean, paired_bootstrap

ids, texts = ids_and_texts(load_corpus())
queries = load_queries()

bm25 = BM25().fit(ids, texts)
hybrid = Hybrid([BM25(), LSA()]).fit(ids, texts)
print([doc_id for doc_id, _ in hybrid.search("robot slows down when a person comes close", k=3)])
# ['safe-ssm', 'safe-risk', 'mob-slip']

a, b = evaluate(hybrid, queries)["ndcg@10"], evaluate(bm25, queries)["ndcg@10"]
print(tuple(round(x, 3) for x in paired_bootstrap(a, b)))
# (-0.001, -0.007, 0.007)   difference, low, high: no clear difference
```

### Plugging in an embedding model

`Dense` wraps any function that turns a list of strings into a matrix, one row per string:

```python
from sentence_transformers import SentenceTransformer
from retrieval import Dense

model = SentenceTransformer("all-MiniLM-L6-v2")
dense = Dense(model.encode, name="MiniLM").fit(ids, texts)
```

`Dense` itself is tested with a stand-in embedding function. The snippet above was not run for this repo, because `sentence-transformers` is not a dependency.

## What is implemented

| Piece | File | Notes |
|---|---|---|
| BM25 | `retrieval/retrievers.py` | Inverted index, Okapi weighting. Returns only passages that share a term with the query. |
| LSA | `retrieval/retrievers.py` | TF-IDF projected onto the top 60 singular directions of the corpus. |
| Char n-gram | `retrieval/retrievers.py` | 3- to 5-letter fragments, hashed into 4096 dimensions with CRC32 so results are the same on every run. |
| Dense | `retrieval/retrievers.py` | Cosine search over any embedding function. |
| Reciprocal rank fusion | `retrieval/retrievers.py` | Merges rankings by rank alone, so no score calibration is needed. |
| Metrics | `retrieval/metrics.py` | Recall@k, precision@k, MRR, nDCG, average precision, paired bootstrap. |
| Text handling | `retrieval/text.py` | Tokeniser, stop words, a small stemmer, an overlapping word chunker for long documents. |

## How it was checked

- **BM25** is compared with a second implementation that scores every passage straight from the formula with no index, and with a calculation done by hand on three documents.
- **LSA**: with every singular direction kept, nothing is thrown away, so the scores must equal plain TF-IDF cosine. A test checks that to 1e-10. Another builds a tiny corpus where "car" and "automobile" never appear together and checks that LSA links them while BM25 scores zero.
- **nDCG and average precision** are compared with scikit-learn on 200 random rankings (the test is skipped if scikit-learn is not installed).
- **Paired bootstrap**: with no true difference, the 95% interval should contain zero about 95% of the time. A test runs 300 such trials and checks the rate. Another checks that pairing detects a small steady gain that an unpaired comparison misses.
- **The numbers above**: BM25's paraphrase scores are pinned in a test to the digits printed here.
- Seven deliberate bugs (for example dropping length normalisation from BM25, or an off-by-one in fusion) were each caught by the tests.

## Limits

- **The test set is small and has a single author.** The passages, the questions and the labels were all written for this repo, with no second annotator. The paraphrase questions were written to avoid the passage's own words, so the gap between the two kinds is there by design. Treat the numbers as a comparison of methods on this set, not as general claims.
- **No pretrained embedding model is evaluated.** The "dense" retrievers here are LSA and hashed n-grams, both trained on nothing or on the corpus alone. A modern embedding model would very likely do better on the paraphrase queries; that is not measured here.
- **Retrieval only.** There is no generation step and no reranker.
- Search is a brute-force scan, which is right for hundreds of passages and wrong for millions.
- The stemmer is a handful of suffix rules, and the char n-gram retriever also matches on shared endings ("localization" pulls in a passage about "randomisation").

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT. See [LICENSE](LICENSE).
