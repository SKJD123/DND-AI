"""Turn loop: accepting not_possible written as text, and replies in the wrong language."""
import json

import pytest

from tests.fakes import FakeLLM, SequenceDice, text

from dnd_ai.agent.loop import (LANGUAGE_CORRECTION, REWRITE_PROMPT, VOICE_CORRECTION, glossary,
                               run_turn, speaks_as_player, written_not_possible,
                               wrong_language)
from dnd_ai.agent.tools import execute_tool
from tests.test_round import make_state, start
from tests.test_table_talk import wizard_game


@pytest.mark.parametrize("reply, reason", [
    ("not_possible\n你并不知道冰锥术这个法术。", "你并不知道冰锥术这个法术。"),
    ("not_possible  \nYou don't know the spell *Lightning Bolt*.",
     "You don't know the spell Lightning Bolt."),  # markdown stars dropped
    ("NOT_POSSIBLE: no wings", "no wings"),
    ("not_possible.\nYou don't know Ray of Frost.", "You don't know Ray of Frost."),  # a stray "."
    ("not_possible", ""),
    ("The goblin laughs. not_possible", None),  # the name must open the reply
    ("You can't do that.", None),
])
def test_written_not_possible(reply, reason):
    assert written_not_possible(reply) == reason


@pytest.mark.parametrize("reply, language, wrong", [
    ("The goblin cries out.", "Chinese", True),
    ("哥布林惨叫一声。", "Chinese", False),
    ("哥布林 (Goblin) 惨叫。", "Chinese", False),
    ("哥布林惨叫一声。", "English", True),
    ("The goblin cries out.", "English", False),
])
def test_wrong_language(reply, language, wrong):
    assert wrong_language(reply, language) is wrong


# Only once: a rewrite that is still wrong is kept rather than looping
def test_wrong_language_gives_up_after_one_rewrite():
    llm = FakeLLM(text("You look around."), text("Still English."))
    assert run_turn(make_state(), start("我环顾四周"), llm) == "Still English."
    assert len(llm.calls) == 2


# The written call runs the real handler: the turn is refused, the tool marked as from text
def test_written_not_possible_runs_the_handler():
    state = make_state()
    messages = start("I fly")
    reply = run_turn(state, messages, FakeLLM(text("not_possible\nYou have no wings.")))
    assert reply == "You have no wings."  # its reason, as the DM wrote it
    assert state.action_refused is True
    assert messages[-1]["tool_name"] == "not_possible" and messages[-1]["from_text"] is True


# A spell result tells the story its damage type and what the spell looks like
def test_spell_result_has_damage_type_and_source():
    state = wizard_game()
    result = json.loads(execute_tool(
        state, "cast_spell", {"spell": "Fire Bolt", "target": "Goblin"},
        rng=SequenceDice(10, 5, 15, 7)))
    assert result["damage_type"] == "fire"
    assert result["comes_from"] == ""  # Fire Bolt needs no hint
    assert "fire never cuts or bleeds" in result["note"]


# Hints are bare facts, never sentences: the stories copied whole sentences
def test_spell_hints_are_short_facts():
    from dnd_ai.agent.tools import SPELL_SOURCE
    assert SPELL_SOURCE["Burning Hands"] == "player's hands (you)"  # not jargon like "caster"
    assert all(len(value.split()) <= 3 for value in SPELL_SOURCE.values())


@pytest.mark.parametrize("reply, as_player", [
    ("我用火焰箭击中了哥布林战士。", True),          # the eval's case
    ("你用火焰箭击中了哥布林战士。", False),
    ("哥布林战士吼道：“我要杀了你！”", False),       # the goblin may say 我 in quotes
    ("哥布林战士吼道：「我要杀了你！」", False),
    ("I hit the goblin with my fire bolt.", True),
    ("The goblin snarls. I see you flinch.", True),  # a sentence that opens with I
    ("You hit the goblin.", False),
    ('The goblin hisses, "I will eat you."', False),
    ("Its eyes widen. It is in pain.", False),       # "It is" is not "I"
])
def test_speaks_as_player(reply, as_player):
    assert speaks_as_player(reply) is as_player


# An English story for a Chinese player: one separate call fixes it. The call
# has no history and no tools - only the text and what to change
def test_wrong_language_is_rewritten_in_its_own_call():
    llm = FakeLLM(text("You look around."), text("你环顾四周。"))
    reply = run_turn(make_state(), start("我环顾四周"), llm)
    assert reply == "你环顾四周。"
    system, original = llm.calls[1]
    assert system["content"] == REWRITE_PROMPT.format(
        fixes=LANGUAGE_CORRECTION.format(language="Simplified Chinese"))
    assert original == {"role": "user", "content": "You look around."}
    assert llm.tools_seen[1] == []


# The case from the eval: written as the player, rewritten as "you"
def test_voice_is_rewritten():
    llm = FakeLLM(text("我用火焰箭击中了哥布林。"), text("你用火焰箭击中了哥布林。"))
    reply = run_turn(make_state(), start("我对哥布林放火焰箭"), llm)
    assert reply == "你用火焰箭击中了哥布林。"
    assert VOICE_CORRECTION in llm.calls[1][0]["content"]


# Wrong language AND wrong voice: one rewrite with both fixes
def test_two_problems_get_one_rewrite():
    llm = FakeLLM(text("I look around."), text("你环顾四周。"))
    run_turn(make_state(), start("我环顾四周"), llm)
    fixes = llm.calls[1][0]["content"]
    assert LANGUAGE_CORRECTION.format(language="Simplified Chinese") in fixes
    assert VOICE_CORRECTION in fixes
    assert len(llm.calls) == 2


# The history keeps what the player read, and the original for anyone checking
def test_history_keeps_the_fixed_reply_and_the_original():
    messages = start("我环顾四周")
    run_turn(make_state(), messages, FakeLLM(text("I look around."), text("你环顾四周。")))
    assert messages[-1]["content"] == "你环顾四周。"
    assert messages[-1]["rewritten_from"] == "I look around."
    assert not any(m["role"] == "system" and "Write it in" in m["content"] for m in messages)


# An empty rewrite doesn't leave the player with nothing
def test_empty_rewrite_keeps_the_original():
    llm = FakeLLM(text("I look around."), text("  "))
    assert run_turn(make_state(), start("我环顾四周"), llm) == "I look around."


# --- names for the rewrite ---------------------------------------------------

# A wizard: every known spell with its Chinese name, then the enemy (once, as "it")
def test_glossary_for_a_wizard():
    state = wizard_game()
    state.enemy_aliases = {"哥布林": "Goblin", "地精": "Goblin"}
    assert glossary(state) == (
        "Names, whatever English words the text uses for them: Fire Bolt = 火焰箭; "
        "Burning Hands = 燃烧之手; Magic Missile = 魔法飞弹; "
        "Goblin = 哥布林 (one creature: it / 它, never 它们).")


# A rogue knows no spells; the goblin is still named (only once), and its potion
def test_glossary_for_a_rogue():
    from dnd_ai.agent.scene import new_game
    assert glossary(new_game()) == ("Names, whatever English words the text uses for them: "
                                    "Goblin = 哥布林 (one creature: it / 它, never 它们); "
                                    "Potion of Healing = 治疗药水.")  # its one item, too


# Nothing to name: nothing added
def test_glossary_empty():
    assert glossary(make_state()) == ""


# The case from the eval: "fiery arrow" must come back as 火焰箭, so the rewrite gets the names
def test_rewrite_gets_the_names():
    state = wizard_game()
    state.enemy_aliases = {"哥布林": "Goblin"}
    llm = FakeLLM(text("The fiery arrow strikes the goblin."), text("火焰箭击中了哥布林。"))
    run_turn(state, start("我对哥布林放火焰箭"), llm)
    system = llm.calls[1][0]["content"]
    assert "Fire Bolt = 火焰箭" in system and "Goblin = 哥布林 (one creature: it / 它, never 它们)" in system


# An English nickname is no translation: only the Chinese name goes in
def test_glossary_skips_english_aliases():
    state = make_state()
    state.enemy_aliases = {"gob": "Goblin", "哥布林": "Goblin"}
    assert glossary(state).endswith("Goblin = 哥布林 (one creature: it / 它, never 它们).")
    assert "gob " not in glossary(state) and "= gob" not in glossary(state)
