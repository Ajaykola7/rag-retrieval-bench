"""Tokenising: lowercase words, stop words removed, a light stemmer."""
from __future__ import annotations

import re
from typing import List

_WORD = re.compile(r"[a-z0-9]+")

STOP_WORDS = frozenset("""
a about after all also an and any are as at be because been before being both but by can cannot could
did do does each either for from had has have how i if in into is it its just may more most much must
no nor not of on one only or other our over so some such than that the their them then there these
they this those through to too under up use used uses using very was we were what when where which
while who why will with without would you your
""".split())


def stem(word: str) -> str:
    """Strip common English endings, so that 'tracks', 'tracked' and
    'tracking' all become 'track'. This is deliberately crude: a handful of
    suffix rules, not a full Porter stemmer, and some related words still
    end up apart ('estimate' and 'estimation')."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("sses"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    for suffix in ("ation", "ing", "ed", "ly"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            word = word[:-len(suffix)]
            break
    if len(word) > 4 and word.endswith("e"):
        word = word[:-1]
    return word


def words(text: str) -> List[str]:
    """Lowercase alphanumeric words, stop words removed, not stemmed."""
    return [w for w in _WORD.findall(text.lower()) if w not in STOP_WORDS]


def tokenize(text: str) -> List[str]:
    """Words with stop words removed and endings stripped."""
    return [stem(w) for w in words(text)]


def chunk_words(text: str, size: int = 120, overlap: int = 30) -> List[str]:
    """Split text into windows of `size` words that overlap by `overlap` words.

    Every word lands in at least one chunk, and every chunk after the first
    holds at least one word the chunk before it did not.
    """
    if size < 1:
        raise ValueError("size must be at least 1")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be between 0 and size - 1")
    tokens = text.split()
    if not tokens:
        return []
    step = size - overlap
    chunks = []
    start = 0
    while True:
        chunks.append(" ".join(tokens[start:start + size]))
        if start + size >= len(tokens):
            break
        start += step
    return chunks
