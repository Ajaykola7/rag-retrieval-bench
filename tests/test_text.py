import random
import unittest

from retrieval import STOP_WORDS, chunk_words, stem, tokenize, words


class Stemming(unittest.TestCase):
    def test_plurals(self):
        self.assertEqual(stem("robots"), "robot")
        self.assertEqual(stem("batteries"), "battery")
        self.assertEqual(stem("classes"), "class")
        self.assertEqual(stem("poses"), stem("pose"))

    def test_endings_that_look_like_plurals_are_kept(self):
        for word in ("glass", "radius", "analysis", "axis", "bus", "gps"):
            self.assertEqual(stem(word), word)

    def test_verb_forms_meet(self):
        self.assertEqual({stem(w) for w in ("tracks", "tracked", "tracking")}, {"track"})
        self.assertEqual(stem("sensing"), stem("sense"))
        self.assertEqual(stem("localisation"), stem("localise"))
        self.assertEqual(stem("quickly"), "quick")

    def test_short_words_are_left_alone(self):
        # Stripping "ed" or "ing" here would leave fewer than four letters.
        self.assertEqual(stem("moved"), "moved")
        self.assertEqual(stem("moving"), "moving")

    def test_known_limit(self):
        # The docstring admits this: a crude stemmer, not Porter.
        self.assertNotEqual(stem("estimate"), stem("estimation"))


class Tokenising(unittest.TestCase):
    def test_lowercase_stop_words_removed_and_stemmed(self):
        self.assertEqual(tokenize("The robots are moving quickly"), ["robot", "moving", "quick"])

    def test_punctuation_splits_words(self):
        self.assertEqual(words("force-torque sensor, 6-axis!"), ["force", "torque", "sensor", "6", "axis"])

    def test_words_keeps_the_original_form(self):
        self.assertEqual(words("Tracking robots"), ["tracking", "robots"])

    def test_nothing_left(self):
        self.assertEqual(tokenize("the of and"), [])
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("?!"), [])

    def test_stop_words_are_lowercase_words(self):
        self.assertTrue(all(w == w.lower() and w.isalpha() for w in STOP_WORDS))


class Chunking(unittest.TestCase):
    def test_empty_text(self):
        self.assertEqual(chunk_words(""), [])
        self.assertEqual(chunk_words("   \n "), [])

    def test_short_text_is_one_chunk(self):
        self.assertEqual(chunk_words("a  b\nc", size=10, overlap=2), ["a b c"])

    def test_windows_and_overlap(self):
        text = " ".join(str(i) for i in range(10))
        self.assertEqual(chunk_words(text, size=4, overlap=1), ["0 1 2 3", "3 4 5 6", "6 7 8 9"])

    def test_last_chunk_may_be_short_but_is_never_redundant(self):
        text = " ".join(str(i) for i in range(11))
        self.assertEqual(chunk_words(text, size=4, overlap=1), ["0 1 2 3", "3 4 5 6", "6 7 8 9", "9 10"])

    def test_exact_fit_does_not_add_an_extra_chunk(self):
        text = " ".join(str(i) for i in range(8))
        self.assertEqual(chunk_words(text, size=4, overlap=0), ["0 1 2 3", "4 5 6 7"])

    def test_random_inputs(self):
        rng = random.Random(0)
        for _ in range(300):
            n = rng.randint(1, 60)
            size = rng.randint(1, 20)
            overlap = rng.randint(0, size - 1)
            tokens = [str(i) for i in range(n)]
            chunks = [c.split() for c in chunk_words(" ".join(tokens), size, overlap)]
            self.assertTrue(all(1 <= len(c) <= size for c in chunks))
            # Stitching the chunks back together, minus the overlaps, gives the text.
            rebuilt = chunks[0] + [w for c in chunks[1:] for w in c[overlap:]]
            self.assertEqual(rebuilt, tokens)
            for before, after in zip(chunks, chunks[1:]):
                self.assertEqual(before[len(before) - overlap:], after[:overlap])
                self.assertGreater(len(after), overlap)

    def test_bad_arguments(self):
        for size, overlap in ((0, 0), (5, 5), (5, 6), (5, -1)):
            with self.assertRaises(ValueError):
                chunk_words("a b c", size=size, overlap=overlap)


if __name__ == "__main__":
    unittest.main()
