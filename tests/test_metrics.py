import math
import random
import unittest

from retrieval import (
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

try:
    from sklearn.metrics import average_precision_score, ndcg_score
except ImportError:                                   # scikit-learn is optional
    ndcg_score = None

RANKED = ["a", "b", "c", "d"]
RELEVANT = {"b", "d"}


class HandCalculations(unittest.TestCase):
    def test_recall(self):
        self.assertEqual(recall_at_k(RANKED, RELEVANT, 1), 0.0)
        self.assertEqual(recall_at_k(RANKED, RELEVANT, 2), 0.5)
        self.assertEqual(recall_at_k(RANKED, RELEVANT, 3), 0.5)
        self.assertEqual(recall_at_k(RANKED, RELEVANT, 4), 1.0)
        self.assertEqual(recall_at_k(RANKED, RELEVANT, 99), 1.0)

    def test_precision(self):
        self.assertEqual(precision_at_k(RANKED, RELEVANT, 2), 0.5)
        self.assertEqual(precision_at_k(RANKED, RELEVANT, 4), 0.5)
        self.assertEqual(precision_at_k(RANKED, RELEVANT, 8), 0.25)      # missing results count as misses
        with self.assertRaises(ValueError):
            precision_at_k(RANKED, RELEVANT, 0)

    def test_reciprocal_rank(self):
        self.assertEqual(reciprocal_rank(RANKED, RELEVANT), 0.5)
        self.assertEqual(reciprocal_rank(RANKED, {"a"}), 1.0)
        self.assertEqual(reciprocal_rank(RANKED, {"d"}), 0.25)
        self.assertEqual(reciprocal_rank(RANKED, {"d"}, k=3), 0.0)       # outside the cut-off
        self.assertEqual(reciprocal_rank(RANKED, {"z"}), 0.0)

    def test_ndcg(self):
        gain = 1 / math.log2(3) + 1 / math.log2(5)        # relevant at ranks 2 and 4
        ideal = 1 / math.log2(2) + 1 / math.log2(3)       # best case: ranks 1 and 2
        self.assertAlmostEqual(ndcg_at_k(RANKED, RELEVANT, 10), gain / ideal, places=15)
        self.assertAlmostEqual(ndcg_at_k(RANKED, RELEVANT, 10), 0.650921, places=6)
        self.assertAlmostEqual(ndcg_at_k(RANKED, RELEVANT, 2), (1 / math.log2(3)) / ideal, places=15)

    def test_ndcg_ideal_is_capped_by_k(self):
        # Three relevant documents but only two slots: filling both is a perfect score.
        self.assertAlmostEqual(ndcg_at_k(["a", "b"], {"a", "b", "c"}, 2), 1.0, places=15)

    def test_average_precision(self):
        self.assertAlmostEqual(average_precision(RANKED, RELEVANT), (1 / 2 + 2 / 4) / 2, places=15)
        self.assertEqual(average_precision(["b", "d", "a"], RELEVANT), 1.0)
        self.assertAlmostEqual(average_precision(["b", "a"], RELEVANT), 0.5, places=15)   # the missing one counts

    def test_perfect_and_empty_rankings(self):
        perfect = ["b", "d", "a", "c"]
        for name, metric in METRICS.items():
            expected = 0.5 if name == "recall@1" else 1.0      # one slot cannot hold two documents
            self.assertAlmostEqual(metric(perfect, RELEVANT), expected, places=15, msg=name)
            self.assertEqual(metric([], RELEVANT), 0.0, msg=name)
            self.assertEqual(metric(["a", "c"], RELEVANT), 0.0, msg=name)

    def test_a_query_without_labels_is_an_error(self):
        for metric in (lambda: recall_at_k(RANKED, set(), 3), lambda: ndcg_at_k(RANKED, set()),
                       lambda: average_precision(RANKED, set())):
            with self.assertRaises(ValueError):
                metric()


@unittest.skipIf(ndcg_score is None, "scikit-learn is not installed")
class AgainstScikitLearn(unittest.TestCase):
    def test_ndcg_and_average_precision(self):
        rng = random.Random(1)
        for _ in range(200):
            n = rng.randint(5, 30)
            docs = ["d%d" % i for i in range(n)]
            ranked = docs[:]
            rng.shuffle(ranked)
            relevant = set(rng.sample(docs, rng.randint(1, 4)))
            truth = [[1.0 if d in relevant else 0.0 for d in docs]]
            position = {d: i for i, d in enumerate(ranked)}
            scores = [[float(n - position[d]) for d in docs]]
            for k in (1, 3, 10):
                self.assertAlmostEqual(ndcg_at_k(ranked, relevant, k), ndcg_score(truth, scores, k=k), places=12)
            self.assertAlmostEqual(average_precision(ranked, relevant),
                                   average_precision_score(truth[0], scores[0]), places=12)


class Evaluate(unittest.TestCase):
    class Fixed:
        def __init__(self, answers):
            self.answers = answers
            self.depths = []

        def search(self, query, k):
            self.depths.append(k)
            return [(doc_id, 1.0) for doc_id in self.answers[query]][:k]

    def test_per_query_scores(self):
        retriever = self.Fixed({"q1": ["a", "b"], "q2": ["c", "a"], "q3": []})
        queries = [{"text": "q1", "relevant": ["a"]}, {"text": "q2", "relevant": ["a"]}, {"text": "q3", "relevant": ["a"]}]
        scores = evaluate(retriever, queries, depth=7)
        self.assertEqual(set(scores), set(METRICS))
        self.assertEqual(scores["recall@1"], [1.0, 0.0, 0.0])
        self.assertEqual(scores["recall@3"], [1.0, 1.0, 0.0])
        self.assertEqual(scores["mrr@10"], [1.0, 0.5, 0.0])
        self.assertAlmostEqual(scores["ndcg@10"][1], 1 / math.log2(3), places=15)
        self.assertEqual(retriever.depths, [7, 7, 7])

    def test_mean(self):
        self.assertEqual(mean([1.0, 0.0, 0.5]), 0.5)
        with self.assertRaises(ValueError):
            mean([])


class PairedBootstrap(unittest.TestCase):
    def test_identical_systems(self):
        scores = [0.0, 1.0, 0.5, 1.0, 0.0]
        self.assertEqual(paired_bootstrap(scores, scores, resamples=200), (0.0, 0.0, 0.0))

    def test_constant_improvement_has_no_uncertainty(self):
        b = [0.1, 0.4, 0.2, 0.7]
        a = [x + 0.25 for x in b]
        diff, low, high = paired_bootstrap(a, b, resamples=300)
        for value in (diff, low, high):
            self.assertAlmostEqual(value, 0.25, places=12)

    def test_difference_is_the_mean_difference_and_sign_flips(self):
        rng = random.Random(3)
        a = [rng.random() for _ in range(40)]
        b = [rng.random() for _ in range(40)]
        diff, low, high = paired_bootstrap(a, b, resamples=2000, seed=5)
        self.assertAlmostEqual(diff, mean(a) - mean(b), places=12)
        self.assertLess(low, diff)
        self.assertLess(diff, high)
        flipped = paired_bootstrap(b, a, resamples=2000, seed=5)
        self.assertAlmostEqual(flipped[0], -diff, places=12)
        self.assertAlmostEqual(flipped[1], -high, places=12)
        self.assertAlmostEqual(flipped[2], -low, places=12)

    def test_same_seed_same_answer(self):
        rng = random.Random(8)
        a = [rng.random() for _ in range(25)]
        b = [rng.random() for _ in range(25)]
        self.assertEqual(paired_bootstrap(a, b, seed=9, resamples=500), paired_bootstrap(a, b, seed=9, resamples=500))
        self.assertNotEqual(paired_bootstrap(a, b, seed=9, resamples=500)[1:],
                            paired_bootstrap(a, b, seed=10, resamples=500)[1:])

    def test_a_clear_winner_is_detected_and_a_wider_interval_costs_confidence(self):
        rng = random.Random(4)
        b = [rng.random() for _ in range(60)]
        a = [x + 0.2 + rng.gauss(0.0, 0.1) for x in b]
        diff, low, high = paired_bootstrap(a, b, resamples=2000)
        self.assertGreater(low, 0.0)
        _, low99, high99 = paired_bootstrap(a, b, resamples=2000, confidence=0.99)
        self.assertLess(low99, low)
        self.assertGreater(high99, high)

    def test_pairing_removes_shared_variation(self):
        # Query difficulty varies a lot; system a is better by a small, steady amount.
        rng = random.Random(6)
        difficulty = [rng.random() for _ in range(50)]
        b = difficulty
        a = [d + 0.03 + rng.gauss(0.0, 0.01) for d in difficulty]
        _, low, _ = paired_bootstrap(a, b, resamples=2000)
        self.assertGreater(low, 0.0)                     # paired: clearly better
        shuffled = b[:]
        rng.shuffle(shuffled)                            # break the pairing
        _, low_unpaired, high_unpaired = paired_bootstrap(a, shuffled, resamples=2000)
        self.assertLess(low_unpaired, 0.0)
        self.assertGreater(high_unpaired, 0.0)

    def test_coverage_when_there_is_no_real_difference(self):
        # With no true difference, a 95% interval should contain zero about 95% of the time.
        rng = random.Random(7)
        trials, covered = 300, 0
        for trial in range(trials):
            a = [rng.gauss(0.0, 1.0) for _ in range(30)]
            b = [rng.gauss(0.0, 1.0) for _ in range(30)]
            _, low, high = paired_bootstrap(a, b, resamples=300, seed=trial)
            covered += low <= 0.0 <= high
        self.assertGreater(covered / trials, 0.88)
        self.assertLess(covered / trials, 0.99)

    def test_bad_arguments(self):
        for call in (lambda: paired_bootstrap([1.0], [1.0, 2.0]), lambda: paired_bootstrap([], []),
                     lambda: paired_bootstrap([1.0], [1.0], confidence=1.0),
                     lambda: paired_bootstrap([1.0], [1.0], resamples=0)):
            with self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()
