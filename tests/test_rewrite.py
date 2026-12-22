import pytest

from dnd_ai.rag.rewrite import REWRITE_PROMPT, QueryRewriter, clean_query, expand_query
from tests.fakes import FakeLLM, text


# The model's reply is reduced to its first line, without quotes
def test_clean_query_keeps_first_line_without_quotes():
    reply = '\n  "Grappled condition, Speed"  \nThis is because...'
    assert clean_query(reply, "fallback") == "Grappled condition, Speed"


# Nothing usable in the reply gives the fallback
@pytest.mark.parametrize("reply", ["", "   \n  ", '""', '\n“”\n'])
def test_clean_query_falls_back_when_empty(reply):
    assert clean_query(reply, "can I move") == "can I move"


# The rewrite is added on its own line, unless it just repeats the question
def test_expand_query():
    assert expand_query("can I move", "Grappled, Speed") == "can I move\nGrappled, Speed"
    assert expand_query("Fireball", " fireball ") == "Fireball"


# The model gets the prompt and the question, and no tools
def test_rewriter_sends_prompt_and_question():
    llm = FakeLLM(text('"Grappled condition, Speed"'))
    rewriter = QueryRewriter(llm)

    assert rewriter("被擒抱了还能移动吗") == "Grappled condition, Speed"
    assert llm.calls[0] == [
        {"role": "system", "content": REWRITE_PROMPT},
        {"role": "user", "content": "被擒抱了还能移动吗"},
    ]
    assert llm.tools_seen == [[]]


# The same question twice costs only one model call
def test_rewriter_caches_repeated_questions():
    llm = FakeLLM(text("Sneak Attack"))  # one reply: a second call would raise IndexError
    rewriter = QueryRewriter(llm)

    assert rewriter("偷袭需要什么条件") == "Sneak Attack"
    assert rewriter("偷袭需要什么条件") == "Sneak Attack"
    assert len(llm.calls) == 1


# An empty reply falls back to the question, and every rewrite is logged
def test_rewriter_falls_back_and_records():
    rewriter = QueryRewriter(FakeLLM(text(""), text("Critical Hits")))

    assert rewriter("how far can I see") == "how far can I see"
    assert rewriter("暴击伤害怎么算") == "Critical Hits"
    assert rewriter.seen == {
        "how far can I see": "how far can I see",
        "暴击伤害怎么算": "Critical Hits",
    }
