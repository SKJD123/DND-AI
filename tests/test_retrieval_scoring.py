import pytest

from dnd_ai.rag.chunker import Chunk
from dnd_ai.rag.index import Hit
from evals.retrieval_eval import (
    HELDOUT_PATH,
    QUESTIONS_PATH,
    evaluate,
    load_questions,
    summary_table,
)
from evals.retrieval_scoring import first_hit_rank, hit_at_k, matches, mean_reciprocal_rank


# The rank counts from 1 and stops at the first right chunk
def test_first_hit_rank_finds_the_first_match():
    paths = [["Spells", "Light"], ["Spells", "Fireball"], ["Spells", "Fireball"]]
    assert first_hit_rank(paths, ["Fireball"]) == 2


# No match gives None, and an empty path is skipped instead of crashing
def test_first_hit_rank_none_when_missing():
    assert first_hit_rank([["Spells", "Light"]], ["Fireball"]) is None
    assert first_hit_rank([[], ["Spells", "Fireball"]], ["Fireball"]) == 2


# Only the last heading names the chunk
def test_first_hit_rank_uses_last_heading_only():
    paths = [["Fireball", "Casting Time"], ["Spells", "Delayed Blast Fireball"]]
    assert first_hit_rank(paths, ["Fireball"]) is None


# Any of several expected headings counts
def test_first_hit_rank_accepts_any_expected():
    paths = [["Spells", "Light"], ["Feats", "Two-Weapon Fighting"]]
    assert first_hit_rank(paths, ["Two-Weapon Fighting", "Properties > Light"]) == 2


# A longer expected tells apart chunks that share a last heading
@pytest.mark.parametrize("path, expected, result", [
    (["Equipment", "Weapons", "Properties", "Light"], "Properties > Light", True),
    (["Spells", "Spell Descriptions", "Light"], "Properties > Light", False),
    (["Spells", "Spell Descriptions", "Light"], "Light", True),
    (["Light"], "Properties > Light", False),
    ([], "Light", False),
])
def test_matches(path, expected, result):
    assert matches(path, expected) is result


@pytest.mark.parametrize("ranks, k, expected", [
    ([1, 3, None, 7], 5, 0.5),
    ([1, 3, None, 7], 1, 0.25),
    ([None, None], 5, 0.0),
    ([], 5, 0.0),
])
def test_hit_at_k(ranks, k, expected):
    assert hit_at_k(ranks, k) == pytest.approx(expected)


@pytest.mark.parametrize("ranks, expected", [
    ([1, 2, None], 0.5),
    ([1, 1, 1], 1.0),
    ([5, 5, 5], 0.2),
    ([], 0.0),
])
def test_mean_reciprocal_rank(ranks, expected):
    assert mean_reciprocal_rank(ranks) == pytest.approx(expected)


def hit(*path):
    return Hit(Chunk(id="x", path=list(path), text="", page_start=1, page_end=1), 0.5)


# evaluate gives each question its rank, using whatever retriever it is handed
def test_evaluate_ranks_each_question():
    questions = [
        {"id": "a", "lang": "en", "question": "fire", "expected": ["Fireball"]},
        {"id": "b", "lang": "zh", "question": "冰", "expected": ["Cone of Cold"]},
    ]

    def fake_retrieve(question):
        return [hit("Spells", "Light"), hit("Spells", "Fireball")]

    rows = evaluate(questions, fake_retrieve)
    assert [r["rank"] for r in rows] == [2, None]
    assert [r["lang"] for r in rows] == ["en", "zh"]
    assert rows[0]["results"][1]["path"] == ["Spells", "Fireball"]
    assert "zh" in summary_table(rows)


# The real question files are well formed
@pytest.mark.parametrize("path, at_least", [(QUESTIONS_PATH, 40), (HELDOUT_PATH, 15)])
def test_question_file_is_valid(path, at_least):
    questions = load_questions(path)
    assert len(questions) >= at_least
    for q in questions:
        assert q["lang"] in ("zh", "en")
        assert q["question"].strip()
        assert q["expected"]
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids))
