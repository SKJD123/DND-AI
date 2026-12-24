import pytest

from fakes import FakeLLM, text, tool_call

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


# TODO 1: llm_says gives "hit" for says_hit and "unclear" for says_unclear;
#         a text reply, or a tool that isn't one of the three, gives "unclear"
# TODO 2: keyword_says reads "鲜血从伤口涌出" as hit, "你毫发无损" as miss and
#         "哥布林咆哮着冲向你" as unclear
# TODO 3: confusion([("hit", "hit"), ("hit", "hit"), ("miss", "hit")]) ==
#         {("hit", "hit"): 2, ("miss", "hit"): 1}
# TODO 4: the judge-set file is valid: every row has a lang of zh or en, an
#         event of hit or miss, a label of None or hit/miss/unclear, and
#         "auto" rows always have label == event
