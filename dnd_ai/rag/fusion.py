"""Reciprocal Rank Fusion (RRF): merge several ranked lists into one.

Each list votes for its items, and a vote is worth more near the top:
1 / (k + rank). Only the ranks matter, so lists whose scores are on
different scales (cosine 0.5-0.7, BM25 0-30) can be merged fairly.
"""
from dnd_ai.rag.index import Hit

# The usual constant from the original RRF paper. Bigger k = flatter votes,
# so being 1st instead of 5th matters less than appearing in more lists
RRF_K = 60


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Merge ranked lists of ids into (id, score) pairs, best first.

    [["a", "b"], ["b", "c"]] -> b first: it is in both lists
    """
    # Every list votes for each id it holds: 1 / (k + rank). Add the votes up
    # (get(..., 0.0) for an id's first vote), so ids several lists agree on win
    scores = dict()
    for ranking in rankings:
        for (rank, item_id) in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


def fuse(hit_lists: list[list[Hit]], top: int = 10, k: int = RRF_K) -> list[Hit]:
    """RRF over lists of Hits; the returned score is the RRF score."""
    chunks = {h.chunk.id: h.chunk for hits in hit_lists for h in hits}
    ranked = rrf([[h.chunk.id for h in hits] for hits in hit_lists], k)
    return [Hit(chunks[chunk_id], score) for chunk_id, score in ranked[:top]]
