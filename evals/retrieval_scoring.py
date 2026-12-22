"""Scores for the retrieval eval: did the right chunk come back, and how high?

A rank is the 1-based position of the first right chunk (1 = top result),
or None when no right chunk came back at all.
"""


def matches(path: list[str], expected: str) -> bool:
    """Does the path end with the expected heading(s)?

    "Fireball" checks the last heading. "Properties > Light" checks the last
    two, for names used more than once (the Light property, not the spell).
    """
    tail = expected.split(" > ")
    # A path shorter than the tail can't match; path[-0:] would be the whole list
    return len(path) >= len(tail) and path[-len(tail):] == tail


def first_hit_rank(paths: list[list[str]], expected: list[str]) -> int | None:
    """Rank of the first result whose path ends with one of `expected`.

    paths are the heading paths of the results, best first.
    [["Spells", "Light"], ["Spells", "Fireball"]], ["Fireball"] -> 2
    """
    # enumerate(..., start=1) counts like people do: the top result is rank 1
    for rank, path in enumerate(paths, start=1):
        # any(): one matching expected heading is enough
        if any(matches(path, e) for e in expected):
            return rank  # the first match wins, later ones don't matter
    return None  # the loop ended without a match


def hit_at_k(ranks: list[int | None], k: int) -> float:
    """Share of questions whose right chunk was in the top k (0.0 to 1.0)."""
    if not ranks:
        return 0.0  # avoid dividing by zero
    # True counts as 1 and False as 0, so sum() counts the hits.
    # Check None first: None <= k would raise a TypeError
    hits = sum(rank is not None and rank <= k for rank in ranks)
    return hits / len(ranks)


def mean_reciprocal_rank(ranks: list[int | None]) -> float:
    """Average of 1 / rank, counting a miss as 0. Rewards being near the top.

    [1, 2, None] -> (1 + 0.5 + 0) / 3 = 0.5
    """
    if not ranks:
        return 0.0
    # Misses add nothing to the sum but still count in len(ranks)
    return sum(1 / rank for rank in ranks if rank is not None) / len(ranks)

