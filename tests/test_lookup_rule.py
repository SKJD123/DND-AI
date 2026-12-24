import json

import numpy as np
import pytest

from dnd_ai.agent.scene import new_game
from dnd_ai.agent.tools import (
    HANDLERS,
    MAX_RULE_CHARS,
    NO_RULES_FOUND,
    TOOLS,
    execute_tool,
)
from dnd_ai.rag.chunker import Chunk
from dnd_ai.rag.index import Hit, VectorIndex
from dnd_ai.rag.rulebook import RuleBook

GRAPPLED = Chunk(id="srd-0900", path=["Rules Glossary", "Grappled [Condition]"],
                 text="Speed 0. Your Speed is 0 and can't increase.",
                 page_start=182, page_end=182)


def fake_rulebook(*chunks):
    """A rulebook that answers every question with the given chunks."""
    asked = []

    def rulebook(question):
        asked.append(question)
        return [Hit(c, 0.7) for c in chunks]

    rulebook.asked = asked  # functions can carry attributes too
    return rulebook


# The model is offered the tool, and the code knows how to run it
def test_lookup_rule_is_a_tool():
    names = [t["function"]["name"] for t in TOOLS]
    assert "lookup_rule" in names
    assert "lookup_rule" in HANDLERS


def state_with(rulebook):
    state = new_game()
    state.rulebook = rulebook
    return state


# The tool passes on the player's question and returns each rule with its source
def test_lookup_rule_returns_sources_and_text():
    rulebook = fake_rulebook(GRAPPLED)
    result = json.loads(execute_tool(state_with(rulebook), "lookup_rule",
                                     {"question": "被擒抱了还能移动吗"}))

    assert rulebook.asked == ["被擒抱了还能移动吗"]
    assert result["question"] == "被擒抱了还能移动吗"
    assert result["results"] == [{
        "source": "Rules Glossary > Grappled [Condition]",
        "page": 182,
        "text": GRAPPLED.text,
    }]
    assert "note" not in result  # the note is only for empty results


# Chinese stays readable in the JSON the model gets
def test_lookup_rule_json_keeps_chinese():
    raw = execute_tool(state_with(fake_rulebook(GRAPPLED)), "lookup_rule",
                       {"question": "被擒抱了还能移动吗"})
    assert "被擒抱" in raw


# Long rules are cut so they don't fill the prompt
def test_lookup_rule_cuts_long_text():
    long_rule = Chunk(id="srd-0001", path=["Spells", "Wish"], text="x" * 5000,
                      page_start=170, page_end=171)
    result = json.loads(execute_tool(state_with(fake_rulebook(long_rule)),
                                     "lookup_rule", {"question": "wish"}))
    assert len(result["results"][0]["text"]) == MAX_RULE_CHARS


# Nothing found: no results, and a plain note not to invent a rule
def test_lookup_rule_says_when_nothing_found():
    result = json.loads(execute_tool(state_with(fake_rulebook()), "lookup_rule",
                                     {"question": "圣武士什么情况下会破誓"}))
    assert result["results"] == []
    assert result["note"] == NO_RULES_FOUND


# No rulebook, or a missing argument: an error for the model, not a crash
@pytest.mark.parametrize("rulebook, args", [
    (None, {"question": "how does grappling work"}),
    (fake_rulebook(GRAPPLED), {}),
    (fake_rulebook(GRAPPLED), {"questions": "typo in the argument name"}),
])
def test_lookup_rule_errors_instead_of_crashing(rulebook, args):
    result = json.loads(execute_tool(state_with(rulebook), "lookup_rule", args))
    assert "error" in result


# RuleBook searches with the question AND the rewrite (the expand setup)
def test_rulebook_searches_with_question_and_rewrite():
    embedded = []

    def recording_embed(texts):
        embedded.extend(texts)
        return [[1.0, 0.0] for _ in texts]

    index = VectorIndex([GRAPPLED], np.array([[1.0, 0.0]], dtype=np.float32))
    rulebook = RuleBook(index, recording_embed, rewrite=lambda q: "Grappled, Speed", k=4)

    hits = rulebook("被擒抱了还能移动吗")

    assert embedded == ["被擒抱了还能移动吗\nGrappled, Speed"]
    assert [h.chunk for h in hits] == [GRAPPLED]
