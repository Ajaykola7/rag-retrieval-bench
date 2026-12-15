"""Checks on the data set, and on the headline numbers quoted in the README."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter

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
    tokenize,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class DataSet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus, cls.queries = load_corpus(), load_queries()

    def test_sizes(self):
        self.assertEqual(len(self.corpus), 81)
        self.assertEqual(Counter(q["kind"] for q in self.queries), {"keyword": 44, "paraphrase": 74})

    def test_labels_point_at_real_passages(self):
        check_labels(self.corpus, self.queries)

    def test_passages_are_unique_and_not_trivial(self):
        self.assertEqual(len({p["id"] for p in self.corpus}), len(self.corpus))
        self.assertEqual(len({p["text"] for p in self.corpus}), len(self.corpus))
        self.assertTrue(all(len(p["text"].split()) >= 20 for p in self.corpus))

    def test_queries_are_unique(self):
        self.assertEqual(len({q["text"] for q in self.queries}), len(self.queries))

    def test_every_query_can_be_tokenised(self):
        self.assertTrue(all(tokenize(q["text"]) for q in self.queries))

    def test_most_passages_are_asked_about(self):
        asked = {doc_id for q in self.queries for doc_id in q["relevant"]}
        self.assertGreaterEqual(len(asked), 75)

    def test_check_labels_catches_mistakes(self):
        good = {"text": "x", "relevant": [self.corpus[0]["id"]], "kind": "keyword"}
        for change in ({"relevant": ["no-such-passage"]}, {"relevant": []}, {"kind": "other"}):
            with self.assertRaises(ValueError):
                check_labels(self.corpus, [dict(good, **change)])

    def test_duplicate_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "corpus.jsonl")
            with open(path, "w") as f:
                for _ in range(2):
                    f.write(json.dumps({"id": "same", "topic": "t", "text": "x"}) + "\n")
            with self.assertRaises(ValueError):
                load_corpus(path)


class HeadlineNumbers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        corpus, cls.queries = load_corpus(), load_queries()
        cls.ids, cls.texts = ids_and_texts(corpus)
        cls.keyword = [q for q in cls.queries if q["kind"] == "keyword"]
        cls.paraphrase = [q for q in cls.queries if q["kind"] == "paraphrase"]

    def score(self, retriever, queries, metric):
        return mean(evaluate(retriever.fit(self.ids, self.texts), queries)[metric])

    def test_keyword_queries_are_easy_for_everyone(self):
        for retriever in (BM25(), LSA(), CharNGram(), Hybrid([BM25(), LSA(), CharNGram()])):
            self.assertEqual(self.score(retriever, self.keyword, "recall@1"), 1.0, retriever.name)

    def test_bm25_on_paraphrases_matches_the_readme(self):
        # BM25 is plain arithmetic, so these are pinned to the published digits.
        scores = evaluate(BM25().fit(self.ids, self.texts), self.paraphrase)
        self.assertEqual(round(mean(scores["recall@1"]), 3), 0.541)
        self.assertEqual(round(mean(scores["recall@5"]), 3), 0.791)
        self.assertEqual(round(mean(scores["ndcg@10"]), 3), 0.697)

    def test_paraphrases_are_hard_for_every_retriever(self):
        # LSA rests on an SVD, which may differ in the last bits between
        # machines, so the others are checked against a range.
        for retriever in (LSA(), CharNGram(), Hybrid([BM25(), LSA()]), Hybrid([BM25(), CharNGram()]),
                          Hybrid([BM25(), LSA(), CharNGram()])):
            recall = self.score(retriever, self.paraphrase, "recall@1")
            self.assertGreater(recall, 0.45, retriever.name)
            self.assertLess(recall, 0.65, retriever.name)


class Scripts(unittest.TestCase):
    def run_script(self, *args):
        return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, timeout=120)

    def test_search_command(self):
        done = self.run_script("search.py", "--retriever", "bm25", "--top", "2", "lidar laser pulses")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("1. sens-lidar", done.stdout)
        self.assertNotIn("3. ", done.stdout)

    def test_search_with_no_match_says_so(self):
        done = self.run_script("search.py", "--retriever", "bm25", "localization")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("No passage matched.", done.stdout)

    def test_search_rejects_bad_top(self):
        done = self.run_script("search.py", "--top", "0", "lidar")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("--top must be at least 1", done.stderr)


if __name__ == "__main__":
    unittest.main()
