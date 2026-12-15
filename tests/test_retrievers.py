import math
import unittest
from collections import Counter

import numpy as np

from retrieval import BM25, LSA, CharNGram, Dense, Hybrid, ids_and_texts, load_corpus, reciprocal_rank_fusion, tokenize

TOY_IDS = ["d0", "d1", "d2"]
TOY_TEXTS = ["lidar laser range", "camera image", "lidar camera fusion lidar"]

CARS_IDS = ["car1", "auto1", "car2", "fruit1", "fruit2", "auto2"]
CARS_TEXTS = [
    "car engine wheel road",
    "automobile engine wheel road",
    "car driver road",
    "banana apple fruit",
    "apple fruit juice",
    "automobile driver engine",
]


def brute_force_bm25(query, texts, k1=1.5, b=0.75):
    """BM25 straight from the formula, with no inverted index."""
    docs = [tokenize(t) for t in texts]
    n = len(docs)
    mean_length = sum(len(d) for d in docs) / n
    scores = []
    for doc in docs:
        counts = Counter(doc)
        total = 0.0
        for term in set(tokenize(query)):
            df = sum(1 for d in docs if term in d)
            if df == 0 or counts[term] == 0:
                continue
            idf = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
            tf = counts[term]
            total += idf * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * len(doc) / mean_length))
        scores.append(total)
    return scores


class Bm25(unittest.TestCase):
    def test_hand_calculation(self):
        bm25 = BM25().fit(TOY_IDS, TOY_TEXTS)
        idf = math.log(1.6)                       # 3 documents, 2 contain "lidar"
        scores = bm25.scores("lidar")
        self.assertAlmostEqual(scores[0], idf * 1.0, places=12)             # tf 1, average length
        self.assertAlmostEqual(scores[1], 0.0, places=12)
        self.assertAlmostEqual(scores[2], idf * 5.0 / 3.875, places=12)     # tf 2, longer document
        self.assertEqual([doc_id for doc_id, _ in bm25.search("lidar")], ["d2", "d0"])

    def test_matches_the_formula_on_the_real_corpus(self):
        ids, texts = ids_and_texts(load_corpus())
        bm25 = BM25().fit(ids, texts)
        for query in ("lidar laser pulses", "robot arm joint limits", "why does the map drift", "sensor"):
            np.testing.assert_allclose(bm25.scores(query), brute_force_bm25(query, texts), rtol=1e-12, atol=1e-12)

    def test_other_parameters_match_the_formula_too(self):
        bm25 = BM25(k1=0.9, b=0.4).fit(CARS_IDS, CARS_TEXTS)
        np.testing.assert_allclose(bm25.scores("car engine road"),
                                   brute_force_bm25("car engine road", CARS_TEXTS, k1=0.9, b=0.4), rtol=1e-12)

    def test_only_matching_documents_are_returned(self):
        bm25 = BM25().fit(TOY_IDS, TOY_TEXTS)
        self.assertEqual([doc_id for doc_id, _ in bm25.search("camera", 10)], ["d1", "d2"])
        self.assertEqual(bm25.search("gripper"), [])
        self.assertEqual(bm25.search("the of"), [])

    def test_a_rare_term_weighs_more_than_a_common_one(self):
        bm25 = BM25().fit(CARS_IDS, CARS_TEXTS)
        self.assertGreater(bm25._idf["banana"], bm25._idf["engin"])
        self.assertTrue(all(weight > 0 for weight in bm25._idf.values()))

    def test_repeating_a_query_word_changes_nothing(self):
        bm25 = BM25().fit(TOY_IDS, TOY_TEXTS)
        np.testing.assert_array_equal(bm25.scores("lidar lidar lidar"), bm25.scores("lidar"))

    def test_ties_keep_index_order(self):
        bm25 = BM25().fit(["b", "a", "c"], ["laser", "laser", "camera"])
        self.assertEqual([doc_id for doc_id, _ in bm25.search("laser")], ["b", "a"])

    def test_scores_are_sorted_and_k_is_respected(self):
        ids, texts = ids_and_texts(load_corpus())
        hits = BM25().fit(ids, texts).search("robot sensor distance", 5)
        self.assertEqual(len(hits), 5)
        self.assertEqual([s for _, s in hits], sorted((s for _, s in hits), reverse=True))

    def test_every_passage_finds_itself(self):
        ids, texts = ids_and_texts(load_corpus())
        bm25 = BM25().fit(ids, texts)
        self.assertTrue(all(bm25.search(text, 1)[0][0] == doc_id for doc_id, text in zip(ids, texts)))

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            BM25(k1=-1.0)
        with self.assertRaises(ValueError):
            BM25(b=1.5)
        with self.assertRaises(ValueError):
            BM25().fit(["a"], ["x", "y"])
        with self.assertRaises(ValueError):
            BM25().fit([], [])
        with self.assertRaises(ValueError):
            BM25().fit(TOY_IDS, TOY_TEXTS).search("lidar", 0)


class Lsa(unittest.TestCase):
    def test_finds_a_passage_that_shares_no_word_with_the_query(self):
        # "car" and "automobile" never appear together, but they keep the same company.
        lsa = LSA(dimensions=2).fit(CARS_IDS, CARS_TEXTS)
        bm25 = BM25().fit(CARS_IDS, CARS_TEXTS)
        scores = dict(zip(CARS_IDS, lsa.scores("automobile")))
        self.assertEqual(bm25.scores("automobile")[CARS_IDS.index("car2")], 0.0)
        self.assertGreater(scores["car2"], 0.5)
        self.assertGreater(scores["car2"], scores["fruit1"] + 0.4)
        self.assertGreater(scores["car1"], scores["fruit2"] + 0.4)

    def test_document_vectors_have_unit_length(self):
        ids, texts = ids_and_texts(load_corpus())
        lsa = LSA().fit(ids, texts)
        self.assertEqual(lsa._doc_vectors.shape, (len(ids), 60))
        np.testing.assert_allclose(np.linalg.norm(lsa._doc_vectors, axis=1), 1.0, atol=1e-12)

    def test_basis_is_orthonormal(self):
        ids, texts = ids_and_texts(load_corpus())
        lsa = LSA(dimensions=25).fit(ids, texts)
        np.testing.assert_allclose(lsa._basis.T @ lsa._basis, np.eye(25), atol=1e-10)

    def test_at_full_rank_it_is_exactly_tfidf_cosine(self):
        # Keeping every singular direction throws nothing away, so the scores
        # must equal plain TF-IDF cosine up to the length of the projected query.
        ids, texts = ids_and_texts(load_corpus())
        lsa = LSA(dimensions=len(ids)).fit(ids, texts)
        tfidf_docs = lsa._tfidf([tokenize(t) for t in texts])
        for query in ("laser range in the dark", "robot keeps a distance from people", "joint torque control"):
            tfidf_query = lsa._tfidf([tokenize(query)])[0]
            projected_length = np.linalg.norm(tfidf_query @ lsa._basis)
            np.testing.assert_allclose(lsa.scores(query) * projected_length, tfidf_docs @ tfidf_query, atol=1e-10)

    def test_dimensions_are_capped_by_the_corpus(self):
        lsa = LSA(dimensions=500).fit(CARS_IDS, CARS_TEXTS)
        self.assertEqual(lsa._doc_vectors.shape[1], len(CARS_IDS))

    def test_every_passage_finds_itself(self):
        ids, texts = ids_and_texts(load_corpus())
        lsa = LSA().fit(ids, texts)
        self.assertTrue(all(lsa.search(text, 1)[0][0] == doc_id for doc_id, text in zip(ids, texts)))

    def test_unknown_words_give_no_result(self):
        lsa = LSA(dimensions=2).fit(CARS_IDS, CARS_TEXTS)
        self.assertEqual(lsa.search("gripper torque"), [])

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            LSA(dimensions=0)
        with self.assertRaises(ValueError):
            LSA().fit(["a", "b"], ["x"])


class CharNGrams(unittest.TestCase):
    def test_spelling_variants_are_close(self):
        embedder = CharNGram()
        british, american, other = embedder.embed(["localisation", "localization", "gripper"])
        self.assertGreater(float(british @ american), 0.5)
        self.assertLess(abs(float(british @ other)), 0.2)

    def test_vectors_are_the_same_every_time(self):
        texts = ["wheel encoders count rotation", "a lidar measures distance"]
        np.testing.assert_array_equal(CharNGram().embed(texts), CharNGram().embed(texts))

    def test_known_hash_bucket(self):
        # Pins the hash function: a change of hash would silently change every result.
        vector = CharNGram(dimensions=64, n_min=3, n_max=3).embed(["ab"])[0]
        import zlib
        expected = np.zeros(64)
        for gram in ("<ab", "ab>"):
            h = zlib.crc32(gram.encode("utf-8"))
            expected[h % 64] += 1.0 if (h >> 31) & 1 else -1.0
        np.testing.assert_allclose(vector, expected / np.linalg.norm(expected))

    def test_unit_length_and_zero_for_empty(self):
        vectors = CharNGram().embed(["robot arm", "the of and", ""])
        self.assertAlmostEqual(float(np.linalg.norm(vectors[0])), 1.0, places=12)
        self.assertEqual(float(np.abs(vectors[1:]).sum()), 0.0)

    def test_search(self):
        ids, texts = ids_and_texts(load_corpus())
        ngram = CharNGram().fit(ids, texts)
        self.assertTrue(all(ngram.search(text, 1)[0][0] == doc_id for doc_id, text in zip(ids, texts)))
        self.assertEqual(ngram.search("the of and"), [])

    def test_american_spelling_finds_british_text(self):
        # The corpus says "localisation". Keyword search finds nothing for the
        # other spelling; word fragments still match.
        corpus = load_corpus()
        ids, texts = ids_and_texts(corpus)
        self.assertFalse(any("localization" in text.lower() for text in texts))
        self.assertEqual(BM25().fit(ids, texts).search("localization"), [])
        wanted = {p["id"] for p in corpus if "localis" in p["text"].lower()}
        self.assertEqual(wanted, {"est-ekf", "est-slam", "est-amcl"})
        top = [doc_id for doc_id, _ in CharNGram().fit(ids, texts).search("localization", 6)]
        self.assertTrue(wanted <= set(top))
        # Fragments cut both ways: a passage about "randomisation" shares the
        # ending and ranks first. That weakness is part of the method.
        self.assertEqual(top[0], "ai-sim2real")

    def test_bad_arguments(self):
        for kwargs in ({"dimensions": 0}, {"n_min": 0}, {"n_min": 4, "n_max": 3}):
            with self.assertRaises(ValueError):
                CharNGram(**kwargs)


class DenseRetriever(unittest.TestCase):
    @staticmethod
    def letter_counts(texts):
        return np.array([[text.count(letter) for letter in "abcdefghijklmnopqrstuvwxyz"] for text in texts], dtype=float)

    def test_any_embedding_function_can_be_used(self):
        dense = Dense(self.letter_counts, name="letters").fit(["x", "y", "z"], ["aaaa", "bbbb", "abab"])
        self.assertEqual(dense.name, "letters")
        hits = dense.search("aab")
        self.assertEqual([doc_id for doc_id, _ in hits], ["z", "x", "y"])
        self.assertAlmostEqual(hits[0][1], 3.0 / math.sqrt(5.0) / math.sqrt(2.0), places=12)

    def test_scale_of_the_vectors_does_not_matter(self):
        small = Dense(self.letter_counts).fit(["x", "y"], ["aab", "abb"])
        large = Dense(lambda texts: 1000.0 * self.letter_counts(texts)).fit(["x", "y"], ["aab", "abb"])
        np.testing.assert_allclose(small.scores("ab"), large.scores("ab"))

    def test_wrong_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            Dense(lambda texts: np.zeros(4)).fit(["x", "y"], ["a", "b"])
        with self.assertRaises(ValueError):
            Dense(lambda texts: np.zeros((1, 4))).fit(["x", "y"], ["a", "b"])


class Fusion(unittest.TestCase):
    def test_hand_calculation(self):
        fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
        self.assertEqual([doc_id for doc_id, _ in fused], ["a", "b", "c", "d"])     # ties keep first-seen order
        scores = dict(fused)
        self.assertAlmostEqual(scores["a"], 1 / 61 + 1 / 62, places=15)
        self.assertAlmostEqual(scores["b"], 1 / 62 + 1 / 61, places=15)
        self.assertAlmostEqual(scores["c"], 1 / 63, places=15)
        self.assertAlmostEqual(scores["d"], 1 / 63, places=15)

    def test_agreement_beats_one_first_place(self):
        fused = reciprocal_rank_fusion([["a", "x"], ["b", "x"]])
        self.assertEqual(fused[0][0], "x")

    def test_k_zero_is_plain_reciprocal_rank(self):
        self.assertEqual(reciprocal_rank_fusion([["a", "b"]], k=0), [("a", 1.0), ("b", 0.5)])

    def test_one_list_keeps_its_order(self):
        ranking = ["q", "w", "e", "r"]
        self.assertEqual([doc_id for doc_id, _ in reciprocal_rank_fusion([ranking])], ranking)

    def test_empty_and_bad_input(self):
        self.assertEqual(reciprocal_rank_fusion([]), [])
        self.assertEqual(reciprocal_rank_fusion([[], []]), [])
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([["a"]], k=-1)


class HybridRetriever(unittest.TestCase):
    def test_fuses_the_two_rankings(self):
        hybrid = Hybrid([BM25(), LSA(dimensions=2)]).fit(CARS_IDS, CARS_TEXTS)
        self.assertEqual(hybrid.name, "Hybrid (BM25 + LSA (dense))")
        bm25_ranking = [d for d, _ in hybrid.retrievers[0].search("automobile", 50)]
        lsa_ranking = [d for d, _ in hybrid.retrievers[1].search("automobile", 50)]
        expected = reciprocal_rank_fusion([bm25_ranking, lsa_ranking])
        self.assertEqual(hybrid.search("automobile", 10), expected[:10])
        # Keyword search alone finds two passages; the hybrid also brings in the "car" ones.
        self.assertEqual(set(bm25_ranking), {"auto1", "auto2"})
        self.assertIn("car2", [d for d, _ in hybrid.search("automobile", 4)])

    def test_falls_back_to_the_retriever_that_found_something(self):
        hybrid = Hybrid([BM25(), CharNGram()]).fit(CARS_IDS, CARS_TEXTS)
        self.assertEqual({d for d, _ in hybrid.retrievers[0].search("automobiles")}, {"auto1", "auto2"})
        self.assertEqual(hybrid.retrievers[0].search("automotive"), [])        # no shared stem
        ngram_only = [d for d, _ in hybrid.retrievers[1].search("automotive", 3)]
        self.assertEqual([d for d, _ in hybrid.search("automotive", 3)], ngram_only)
        self.assertIn(ngram_only[0], ("auto1", "auto2"))

    def test_nothing_found_anywhere(self):
        hybrid = Hybrid([BM25(), LSA(dimensions=2)]).fit(CARS_IDS, CARS_TEXTS)
        self.assertEqual(hybrid.search("the of and"), [])

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            Hybrid([BM25()])
        with self.assertRaises(ValueError):
            Hybrid([BM25(), LSA(dimensions=2)]).fit(CARS_IDS, CARS_TEXTS).search("car", 0)


if __name__ == "__main__":
    unittest.main()
