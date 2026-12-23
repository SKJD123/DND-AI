import pytest

from dnd_ai.rag.chunker import Chunk
from dnd_ai.rag.fusion import RRF_K, fuse, rrf
from dnd_ai.rag.index import Hit


# An item near the top of two lists beats the top item of only one list
def test_rrf_rewards_agreement():
    ranked = rrf([["a", "b"], ["b", "c"]])
    assert [item for item, _ in ranked] == ["b", "a", "c"]


# Every vote is 1 / (k + rank)
def test_rrf_scores_follow_formula():
    ranked = dict(rrf([["a", "b"]], k=60))
    assert ranked["a"] == pytest.approx(1 / 61)
    assert ranked["b"] == pytest.approx(1 / 62)


# Votes from several lists add up
def test_rrf_adds_votes_across_lists():
    ranked = dict(rrf([["a"], ["b", "a"]]))
    assert ranked["a"] == pytest.approx(1 / (RRF_K + 1) + 1 / (RRF_K + 2))


# Empty input gives empty output, and an empty list just has no votes
def test_rrf_handles_empty_lists():
    assert rrf([]) == []
    assert rrf([[], ["x"]]) == [("x", pytest.approx(1 / (RRF_K + 1)))]


def hit(chunk_id, score=0.5):
    return Hit(Chunk(id=chunk_id, path=[chunk_id], text="", page_start=1, page_end=1), score)


# fuse merges Hits by rank, keeps at most `top`, and reports the RRF score
def test_fuse_returns_top_hits_with_rrf_scores():
    dense = [hit("Grappled", 0.6), hit("Prone", 0.55)]
    keyword = [hit("Grappled", 25.0), hit("Restrained", 3.0)]  # BM25 scale: ignored

    fused = fuse([dense, keyword], top=2)

    assert [h.chunk.id for h in fused] == ["Grappled", "Prone"]
    assert fused[0].score == pytest.approx(2 / (RRF_K + 1))
