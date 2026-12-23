import pytest

from dnd_ai.rag.bm25 import BM25Index, tokenize
from dnd_ai.rag.chunker import Chunk


def chunk(title, text):
    return Chunk(id=title, path=[title], text=text, page_start=1, page_end=1)


CHUNKS = [
    chunk("Grappled", "Your Speed is 0 while you are grappled."),
    chunk("Prone", "You can crawl. Attacks against you have Advantage."),
    chunk("Fireball", "Each creature takes fire damage. Fire spreads."),
]


# Words are lowercased, punctuation and stopwords dropped
def test_tokenize():
    assert tokenize("Grappled [Condition]: Your Speed is 0.") == ["grappled", "condition", "speed", "0"]


# Rare words are worth more than common ones
def test_idf_rare_word_beats_common_word():
    # "speed" is in two chunks (Grappled, Restrained), "grappled" in only one
    index = BM25Index(CHUNKS + [chunk("Restrained", "Your Speed is 0.")])
    assert index.idf["grappled"] > index.idf["speed"]
    assert all(value > 0 for value in index.idf.values())


# The chunk with the query words comes first
def test_search_finds_matching_chunk():
    hits = BM25Index(CHUNKS).search("grappled speed")
    assert hits[0].chunk.id == "Grappled"


# Headings count too: they are part of embed_text
def test_search_matches_headings():
    hits = BM25Index(CHUNKS).search("prone")
    assert hits[0].chunk.id == "Prone"


# Unknown words and stopwords find nothing, instead of returning junk
@pytest.mark.parametrize("query", ["dragon", "how do you", ""])
def test_search_returns_nothing_without_known_words(query):
    assert BM25Index(CHUNKS).search(query) == []


# Repeating a word helps, but less each time (K1)
def test_repeated_word_has_diminishing_returns():
    once = chunk("Once", "fire alpha beta gamma")
    twice = chunk("Twice", "fire fire alpha beta")
    other = chunk("Other", "delta epsilon zeta eta")  # so "fire" is not in every chunk
    index = BM25Index([once, twice, other])

    scores = index.score("fire")
    assert scores[1] > scores[0]
    assert scores[1] < 2 * scores[0]


# A long chunk scores lower than a short one with the same match (B)
def test_long_chunks_are_scaled_down():
    short = chunk("Short", "fire alpha")
    long = chunk("Long", "fire " + "filler " * 30)
    other = chunk("Other", "delta epsilon")
    scores = BM25Index([short, long, other]).score("fire")
    assert scores[0] > scores[1]
