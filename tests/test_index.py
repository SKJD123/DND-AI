import numpy as np
import pytest

from dnd_ai.rag.chunker import Chunk
from dnd_ai.rag.embed import embed_in_batches, normalize
from dnd_ai.rag.index import build_index, load_index, save_index, search

WORDS = ["grapple", "fire", "sneak"]


def fake_embed(texts):
    """One dimension per word in WORDS: counts how often the word appears."""
    return [[t.lower().count(w) for w in WORDS] for t in texts]


def chunk(title, text):
    return Chunk(id=title, path=[title], text=text, page_start=1, page_end=1)


CHUNKS = [
    chunk("Grappled", "You are held. A grapple ends when..."),
    chunk("Fireball", "A bright streak of fire. Fire damage."),
    chunk("Sneak Attack", "Once per turn, sneak and strike."),
]


# Normalizing keeps the direction and makes the length 1
def test_normalize_makes_unit_rows():
    out = normalize(np.array([[3.0, 4.0], [0.0, 2.0]]))
    assert np.allclose(out, [[0.6, 0.8], [0.0, 1.0]])


# Texts go to the model a batch at a time, and every row comes back with length 1
def test_embed_in_batches_calls_once_per_batch():
    calls = []

    def counting_embed(texts):
        calls.append(texts)
        return fake_embed(texts)

    texts = ["fire", "grapple", "sneak", "fire fire", "grapple sneak"]
    vectors = embed_in_batches(texts, counting_embed, batch_size=2)

    assert [len(batch) for batch in calls] == [2, 2, 1]
    assert vectors.shape == (5, 3)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)


# The chunk about the question comes first, with a cosine close to 1
def test_search_finds_the_matching_chunk():
    index = build_index(CHUNKS, fake_embed)
    hits = search(index, "fire", fake_embed)
    assert hits[0].chunk.path == ["Fireball"]
    assert hits[0].score == pytest.approx(1.0)
    assert type(hits[0].score) is float


# k limits the results, and they come best first
def test_search_returns_k_hits_best_first():
    index = build_index(CHUNKS, fake_embed)
    hits = search(index, "fire fire sneak", fake_embed, k=2)
    assert len(hits) == 2
    assert [h.chunk.path for h in hits] == [["Fireball"], ["Sneak Attack"]]
    assert hits[0].score > hits[1].score


# Saving and loading gives back the same index
def test_save_and_load_round_trip(tmp_path):
    index = build_index(CHUNKS, fake_embed)
    save_index(index, tmp_path)
    loaded = load_index(tmp_path)
    assert loaded.chunks == index.chunks
    assert np.allclose(loaded.vectors, index.vectors)
