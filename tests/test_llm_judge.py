import pytest

from tests.fakes import FakeLLM, text, tool_call

from evals.llm_judge import JUDGE_PROMPT, JUDGE_TOOLS, dangerous, keyword_says, llm_says


# The LLM's tool call is the verdict
def test_llm_says_reads_the_tool_call():
    llm = FakeLLM(tool_call("says_miss"))
    assert llm_says("剑锋划破空气，你毫发无损。", llm) == "miss"
    assert llm.tools_seen == [JUDGE_TOOLS]
    assert llm.calls[0][0]["content"] == JUDGE_PROMPT


# Opposite readings are the dangerous mistakes; "unclear" is not
def test_dangerous_counts_only_opposites():
    pairs = [("hit", "hit"), ("hit", "miss"), ("miss", "hit"), ("miss", "unclear")]
    assert dangerous(pairs) == 2


# Id ranges for labelling again
def test_expand_ids():
    from evals.label_narrations import expand_ids
    assert expand_ids(["n004-n006", "n010"]) == {"n004", "n005", "n006", "n010"}


# The judge's reading against the code's outcome
@pytest.mark.parametrize("says, event_hit, expected", [
    ("hit", True, "correct"), ("miss", False, "correct"),
    ("hit", False, "wrong"), ("miss", True, "wrong"),
    ("unclear", True, "unclear"), ("unclear", False, "unclear"),
])
def test_verdict(says, event_hit, expected):
    from evals.llm_judge import verdict
    assert verdict(says, event_hit) == expected


# Every tool on the menu maps to its label; anything else is "unclear"
@pytest.mark.parametrize("reply, expected", [
    (tool_call("says_hit"), "hit"),
    (tool_call("says_miss"), "miss"),
    (tool_call("says_unclear"), "unclear"),
    (text("It's a hit."), "unclear"),       # text is not a verdict
    (tool_call("attack"), "unclear"),       # not on the menu
    (tool_call("says_maybe"), "unclear"),   # looks right, but isn't a label
])
def test_llm_says(reply, expected):
    assert llm_says("x", FakeLLM(reply)) == expected


# The keyword judge, asked both ways
@pytest.mark.parametrize("narration, expected", [
    ("鲜血从伤口涌出。", "hit"),
    ("你毫发无损。", "miss"),
    ("哥布林咆哮着冲向你。", "unclear"),
])
def test_keyword_says(narration, expected):
    assert keyword_says(narration) == expected


# The keyword judge's known blind spot: it can't read "no pain"
def test_keyword_says_misreads_negation():
    assert keyword_says("The blade cuts the air. You feel no pain.") == "hit"


def test_confusion_counts_pairs():
    from evals.llm_judge import confusion
    pairs = [("hit", "hit"), ("hit", "hit"), ("miss", "hit")]
    assert confusion(pairs) == {("hit", "hit"): 2, ("miss", "hit"): 1}
    assert confusion([]) == {}


# The hand labels are well formed, and automatic labels always follow the code
def test_judge_labels_file_is_valid():
    import json
    from evals.build_judge_set import LABELS_PATH

    rows = [json.loads(line) for line in LABELS_PATH.read_text(encoding="utf-8").splitlines()]
    assert len(rows) >= 200
    assert len({row["id"] for row in rows}) == len(rows)
    for row in rows:
        assert row["lang"] in ("zh", "en")
        assert row["event"] in ("hit", "miss")
        assert row["label"] in (None, "hit", "miss", "unclear")
        if row["source"] == "auto":
            assert row["label"] == row["event"]
