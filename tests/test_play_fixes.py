"""Fixes from playing a wizard after a clean install."""
import json

import pytest

from tests.fakes import FakeLLM, SequenceDice, text, tool_call

from dnd_ai.agent.loop import NAMES_CORRECTION, run_turn, untranslated_names
from dnd_ai.agent.round import run_round, start_player_turn
from dnd_ai.agent.rules_qa import is_rule_question, strip_rule_prefix
from dnd_ai.agent.scene import monster_aliases, system_prompt
from dnd_ai.agent.table import Narration, TableEvent
from dnd_ai.agent.tools import TOOLS, execute_tool
from tests.test_round import make_state, start
from tests.test_spells import BURNING_HANDS
from tests.test_table_talk import kinds, said, wizard_game


def in_combat(player=5, goblin=15, goblin_hp=10):
    state = make_state(in_combat=True, goblin_hp=goblin_hp)
    state.initiative = {"Rogue": player, "Goblin": goblin}
    return state


# --- 1. faster enemies act before the player is asked -------------------------

# The case from the game: the goblin won initiative, so it acts before "your turn"
def test_faster_enemy_acts_before_the_player_is_asked():
    state = in_combat(player=5, goblin=15)
    llm = FakeLLM(text("The goblin swings and misses."))
    result = start_player_turn(state, start("(waiting)"), llm, rng=SequenceDice(2))
    assert kinds(result.events) == ["round_start", "turn_start", "roll attack",
                                    "story enemy", "turn_start"]
    assert [e.data["who"] for e in said(result.events, "turn_start")] == ["Goblin", "Rogue"]
    assert result.enemy_first_reply == "The goblin swings and misses."


# Then the player's action: the goblin doesn't act again, the round isn't announced again
def test_run_round_carries_on_after_start_player_turn():
    state = in_combat(player=5, goblin=15)
    llm = FakeLLM(text("The goblin misses."), text("You wait."))
    start_player_turn(state, start("(waiting)"), llm, rng=SequenceDice(2))
    first = len(state.events)
    result = run_round(state, start("I wait."), llm, rng=SequenceDice())
    assert kinds(state.events[first:]) == ["story player"]
    assert result.enemy_first_reply is None
    assert state.acted_this_round == []  # the round is over


# A slower goblin: just the round and "your turn"
def test_slower_enemy_waits():
    state = in_combat(player=15, goblin=5)
    result = start_player_turn(state, start("(waiting)"), FakeLLM(), rng=SequenceDice())
    assert kinds(result.events) == ["round_start", "turn_start"]


# Outside combat, or when it is already the player's turn: nothing happens
def test_start_player_turn_does_nothing_when_not_needed():
    assert start_player_turn(make_state(), start("x"), FakeLLM()).events == []
    state = in_combat(player=15, goblin=5)
    start_player_turn(state, start("x"), FakeLLM())
    assert start_player_turn(state, start("x"), FakeLLM()).events == []  # asked twice: once


# Asked twice before the player answers (a page reload, say): the faster goblin
# still acts once. The FakeLLM has one story; a second goblin turn would run out
def test_faster_enemy_acts_once_even_if_asked_twice():
    state = in_combat(player=5, goblin=15)
    llm = FakeLLM(text("The goblin misses."))
    start_player_turn(state, start("x"), llm, rng=SequenceDice(2))
    assert start_player_turn(state, start("x"), llm, rng=SequenceDice()).events == []
    assert state.acted_this_round == ["Goblin"]

# Knocked out by the faster goblin: no turn, game over
def test_player_down_before_their_turn():
    state = in_combat(player=5, goblin=15)
    state.player.hp = 1
    result = start_player_turn(state, start("x"), FakeLLM(text("It hits.")), rng=SequenceDice(20, 6, 6))
    assert result.game_over is True
    assert [e.data["who"] for e in said(result.events, "turn_start")] == ["Goblin"]


# The faster goblin flees: combat ends, and nobody is told it's their turn.
# Only a hurt enemy may flee (can_flee), so this one is at 3 of 10
def test_faster_enemy_flees():
    state = in_combat(player=5, goblin=15)
    state.enemies["Goblin"].hp = 3
    result = start_player_turn(state, start("x"), FakeLLM(text("It runs.")),
                               enemy_chat=FakeLLM(tool_call("flee")))
    assert state.in_combat is False
    assert kinds(result.events)[-1] == "combat_end"
    assert len(said(result.events, "turn_start")) == 1  # only the goblin's


# --- 2. spells at no creature; no made-up rules -----------------------------

# Burning Hands at the wall: it goes off, the slot is spent, nobody is hurt
def wizard_with_burning_hands():
    state = wizard_game()
    state.spellbook["Burning Hands"] = BURNING_HANDS
    return state


def test_cast_spell_at_no_creature():
    state = wizard_with_burning_hands()
    state.player_words = "对墙释放燃烧之手"
    result = json.loads(execute_tool(state, "cast_spell", {"spell": "Burning Hands", "target": "none"},
                                     rng=SequenceDice()))
    # Said plainly: "at no creature" was once told as the spell called back
    assert result["damage"] == 0 and "The spell IS cast and the slot is spent" in result["summary"]
    assert state.player.spell_slots == {1: 1}
    assert state.enemies["Goblin"].hp == 20 and state.in_combat is False
    assert state.action_used == "cast_spell"  # it is still the turn's action


# The usual checks still come first: no slots, no cast - not even at a wall
def test_cast_at_no_creature_still_needs_a_slot():
    state = wizard_with_burning_hands()
    state.player.spell_slots = {1: 0}
    result = json.loads(execute_tool(state, "cast_spell", {"spell": "Burning Hands", "target": "none"},
                                     rng=SequenceDice()))
    assert "error" in result and state.refusal.data["reason"] == "no_slots"


# A wrong enemy name is still the DM's to fix, not a cast at nothing
def test_unknown_target_is_not_no_target():
    state = wizard_game()
    result = json.loads(execute_tool(state, "cast_spell", {"spell": "Fire Bolt", "target": "Orc"},
                                     rng=SequenceDice()))
    assert "Unknown target" in result["error"]


# The DM is told not to invent rules, and that objects are fair targets
def test_not_possible_says_not_to_make_up_rules():
    [tool] = [t for t in TOOLS if t["function"]["name"] == "not_possible"]
    description = tool["function"]["description"]
    assert "Never make up a rule" in description and "lookup_rule" in description
    assert "target 'none'" in description


# --- 3. rule questions: quotes, and in-character questions in combat ---------

@pytest.mark.parametrize("message, question", [
    ('"? 法术位怎么恢复"', "法术位怎么恢复"),   # the one from the game
    ("“？擒抱怎么算”", "擒抱怎么算"),
    ("'/rule grapple'", "grapple"),
    ("? how does cover work", "how does cover work"),
])
def test_quoted_rule_questions(message, question):
    assert is_rule_question(message) is True
    assert strip_rule_prefix(message) == question


def test_quotes_alone_are_not_a_rule_question():
    assert is_rule_question('"I attack the goblin"') is False


# Asked as an action in combat: answered, and the goblin doesn't get a free turn
def test_rules_only_turn_keeps_the_turn():
    state = in_combat(player=15, goblin=5)
    llm = FakeLLM(tool_call("lookup_rule", question="法术位怎么恢复"), text("长休后恢复。"))
    result = run_round(state, start("法术位怎么恢复"), llm, rng=SequenceDice())
    assert result.enemy_reply is None
    assert kinds(result.events)[-1] == "story rules"
    assert state.acted_this_round == [] and state.round_started is True  # still the same turn


# --- 4. Chinese names ---------------------------------------------------------

def test_monster_aliases_put_its_own_name_first():
    assert list(monster_aliases("Goblin Warrior")) == ["哥布林战士", "哥布林", "地精"]
    assert list(monster_aliases("Wolf")) == ["哥布林", "地精"]  # no name of its own yet


def test_prompt_gives_the_enemy_chinese_name():
    state = make_state()
    state.enemy_aliases = monster_aliases("Goblin")
    assert "an enemy called Goblin (哥布林 in Chinese)" in system_prompt(state)


@pytest.mark.parametrize("reply, left", [
    ("楼梯口站着一个 Goblin，它警惕地注视着你。", ["Goblin"]),   # the case from the game
    ("楼梯口站着一个哥布林。", []),
    ("A Goblin stands there.", []),            # an English reply: not this check's job
])
def test_untranslated_names(reply, left):
    assert untranslated_names(reply, "Chinese", make_state()) == left


# An English name in a Chinese reply is fixed by the rewrite, with the glossary
def test_english_name_is_rewritten():
    state = make_state()
    state.enemy_aliases = monster_aliases("Goblin")
    llm = FakeLLM(text("楼梯口站着一个 Goblin。"), text("楼梯口站着一个哥布林。"))
    assert run_turn(state, start("我环顾四周"), llm) == "楼梯口站着一个哥布林。"
    system = llm.calls[1][0]["content"]
    assert NAMES_CORRECTION.format(names="Goblin") in system and "Goblin = 哥布林" in system


# --- 5. the place goes with the enemy's turn too ------------------------------

def test_enemy_turn_event_has_the_place():
    state = in_combat(player=15, goblin=5)
    state.enemies["Goblin"].hp = 3  # hurt enough to flee
    state.place = "inside a ruined stone watchtower"
    llm = FakeLLM(text("You wait."), text("It runs for the stairs."))
    messages = start("I wait.")
    run_round(state, messages, llm, rng=SequenceDice(), enemy_chat=FakeLLM(tool_call("flee")))
    event = llm.calls[-1][1]["content"]
    assert "FLEES" in event and "Place: inside a ruined stone watchtower." in event


# --- 6. game over in the player's language -------------------------------------

@pytest.mark.parametrize("language, words", [
    ("English", "You fall. Game over."),
    ("Chinese", "你倒下了。游戏结束。"),
])
def test_game_over_text(language, words):
    assert TableEvent("game_over").text(language) == words


# --- 7. after playing again: two casts out of combat, "again", no made-up thoughts --

# "连续释放两次": outside combat there are no turns, so both casts happen
def test_two_casts_outside_combat():
    state = wizard_with_burning_hands()
    state.player_words = "对墙连续释放两次燃烧之手"
    for _ in range(2):
        result = json.loads(execute_tool(state, "cast_spell",
                                         {"spell": "Burning Hands", "target": "none"}, rng=SequenceDice()))
        assert "error" not in result
    assert state.player.spell_slots == {1: 0}


# In combat it is still one Action a turn
def test_two_casts_in_combat_are_refused():
    state = wizard_with_burning_hands()
    state.in_combat = True
    args = {"spell": "Burning Hands", "target": "none"}
    execute_tool(state, "cast_spell", args, rng=SequenceDice())
    second = json.loads(execute_tool(state, "cast_spell", args, rng=SequenceDice()))
    assert "already used their action" in second["error"]
    assert state.player.spell_slots == {1: 1}


@pytest.mark.parametrize("words, last, spell, allowed", [
    ("再来一次", "Burning Hands", "Burning Hands", True),     # the case from the game
    ("again", "Burning Hands", "Burning Hands", True),
    ("再放一个", "Fire Bolt", "Fire Bolt", True),
    ("再来一次", "", "Burning Hands", False),                  # nothing cast yet
    ("再来一次", "Fire Bolt", "Burning Hands", False),         # "again" is the LAST spell only
    ("攻击它", "Burning Hands", "Burning Hands", False),       # vague: still has to be named
])
def test_asking_again(words, last, spell, allowed):
    state = wizard_with_burning_hands()
    state.player_words, state.last_spell = words, last
    result = json.loads(execute_tool(state, "cast_spell", {"spell": spell, "target": "none"},
                                     rng=SequenceDice()))
    assert ("error" not in result) is allowed


# Every cast that goes off is remembered, at a creature or at a wall
def test_last_spell_is_remembered():
    state = wizard_with_burning_hands()
    execute_tool(state, "cast_spell", {"spell": "Burning Hands", "target": "none"}, rng=SequenceDice())
    assert state.last_spell == "Burning Hands"
    state.action_used = ""
    execute_tool(state, "cast_spell", {"spell": "Fire Bolt", "target": "Goblin"},
                 rng=SequenceDice(10, 5, 15, 7))
    assert state.last_spell == "Fire Bolt"


# A refused cast is not the last spell
def test_refused_cast_is_not_remembered():
    state = wizard_with_burning_hands()
    state.player.spell_slots = {1: 0}
    execute_tool(state, "cast_spell", {"spell": "Burning Hands", "target": "none"}, rng=SequenceDice())
    assert state.last_spell == ""


# "你意识到这并非有效的攻击方式": the DM is told not to write the player's thoughts
def test_prompt_forbids_writing_the_players_thoughts():
    assert "Never write the player's thoughts" in system_prompt(wizard_game())
