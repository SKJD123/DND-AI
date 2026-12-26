"""Table talk (combat start, initiative, rounds, turns) and the order of everything shown."""
import json

import pytest

from tests.fakes import FakeLLM, SequenceDice, text, tool_call

from dnd_ai.agent.loop import run_turn
from dnd_ai.agent.rolls import RollEvent
from dnd_ai.agent.round import (NARRATION_ANGLES, NOTICE_ANGLES, NOTICE_PROMPT, notice_event,
                                run_round)
from dnd_ai.agent.scene import make_hero, system_prompt
from dnd_ai.agent.state import GameState
from dnd_ai.agent.table import Narration, TableEvent
from dnd_ai.agent.tools import execute_tool, names_spell
from dnd_ai.rules.character import Character
from dnd_ai.rules.inventory import Inventory
from dnd_ai.rules.spells import SpellProfile
from dnd_ai.rules.weapon import SHORTSWORD
from tests.test_round import make_state, start


def kinds(events):
    """A short label per event, so a whole round fits in one assert."""
    labels = []
    for event in events:
        if isinstance(event, TableEvent):
            labels.append(event.kind)
        elif isinstance(event, RollEvent):
            labels.append(f"roll {event.kind}")
        elif isinstance(event, Narration):
            labels.append(f"story {event.about}")
    return labels


def said(events, kind):
    """The announcements of one kind."""
    return [e for e in events if isinstance(e, TableEvent) and e.kind == kind]


# --- what is said ------------------------------------------------------------

NAMES = {"Goblin": "哥布林"}


@pytest.mark.parametrize("event, language, expected", [
    (TableEvent("combat_start"), "Chinese", "战斗开始！所有人投先攻。"),
    (TableEvent("round_start", {"n": 2}), "English", "--- Round 2 ---"),
    (TableEvent("turn_start", {"who": "Goblin"}), "Chinese", "哥布林的回合。"),
    (TableEvent("turn_start", {"who": "Goblin"}), "English", "Goblin's turn."),
    (TableEvent("turn_start", {"who": "Rogue"}), "Chinese", "轮到你了。"),
    (TableEvent("turn_start", {"who": "Rogue", "first_strike": True}), "English",
     "You struck first, so this is your turn."),
    (TableEvent("initiative", {"order": [("Goblin", 21), ("Rogue", 7)]}), "Chinese",
     "行动顺序：哥布林 21 → 你 7"),
    # A table that hides monster initiative still says where it goes
    (TableEvent("initiative", {"order": [("Goblin", None), ("Rogue", 7)]}), "English",
     "Turn order: Goblin → you 7"),
    (TableEvent("combat_end"), "Chinese", "战斗结束。"),
])
def test_table_event_text(event, language, expected):
    assert event.text(language, player="Rogue",
                      names=NAMES if language == "Chinese" else None) == expected


# Every event a front end gets says what type it is
def test_events_say_their_type():
    assert TableEvent("combat_start").to_json()["type"] == "table"
    assert Narration("Hi.").to_json() == {"type": "narration", "text": "Hi.", "about": "player"}
    assert RollEvent("Rogue", "attack", "1d20", [5], 3, 8).to_json()["type"] == "roll"


# --- order of a round --------------------------------------------------------

# Attacking out of combat: roll initiative, round 1, and it's the attacker's turn
def test_attack_starts_combat_with_announcements_first():
    state = make_state()
    execute_tool(state, "attack", {"target": "Goblin"}, rng=SequenceDice(5, 18, 2))
    assert kinds(state.events) == [
        "combat_start", "roll initiative", "roll initiative", "initiative",
        "round_start", "turn_start", "roll attack",
    ]
    order = state.events[3].data["order"]
    assert [who for who, _ in order] == ["Goblin", "Rogue"]  # highest first
    assert state.events[5].data == {"who": "Rogue", "first_strike": True}


# A hidden enemy number stays hidden in the order too
def test_initiative_order_hides_enemy_number_when_table_does():
    state = make_state()
    state.open_enemy_initiative = False
    execute_tool(state, "start_combat", {}, rng=SequenceDice(5, 18))
    [order] = said(state.events, "initiative")
    assert order.data["order"] == [("Goblin", None), ("Rogue", 8)]


# A faster goblin: its turn is announced, it rolls, its story; then the player
def test_round_in_initiative_order():
    state = make_state(in_combat=True)
    state.initiative = {"Rogue": 5, "Goblin": 15}
    llm = FakeLLM(text("The goblin swings wide."), text("You wait."))
    result = run_round(state, start("I wait."), llm, rng=SequenceDice(2))
    assert kinds(result.events) == [
        "round_start", "turn_start", "roll attack", "story enemy",
        "turn_start", "story player",
    ]
    assert [e.data["who"] for e in said(result.events, "turn_start")] == ["Goblin", "Rogue"]
    assert result.events[3].text == "The goblin swings wide."
    assert result.events == state.events


# Rounds are counted, and each one is announced once
def test_rounds_are_numbered():
    state = make_state(in_combat=True)
    state.initiative = {"Rogue": 15, "Goblin": 5}
    llm = FakeLLM(text("You wait."), text("It misses."), text("You wait."), text("It misses."))
    run_round(state, start("I wait."), llm, rng=SequenceDice(2))
    run_round(state, start("I wait."), llm, rng=SequenceDice(2))
    rounds = [e.data["n"] for e in said(state.events, "round_start")]
    assert rounds == [1, 2]


# A refused action keeps the turn: no new round, no second "your turn"
def test_refused_action_is_not_announced_again():
    state = make_state(in_combat=True)
    state.initiative = {"Rogue": 15, "Goblin": 5}
    llm = FakeLLM(
        tool_call("not_possible", reason="no spells"), text("You can't cast spells."),
        text("You wait."), text("It misses."),
    )
    run_round(state, start("I cast fireball."), llm, rng=SequenceDice(2))
    first = len(state.events)
    result = run_round(state, start("I wait."), llm, rng=SequenceDice(2))
    assert kinds(state.events[first:]) == kinds(result.events) == [
        "story player", "turn_start", "roll attack", "story enemy"]
    assert state.combat_round == 1


# Two enemies: each gets its own turn and its own story, in order
def test_each_enemy_has_its_own_turn():
    state = make_state(in_combat=True)
    state.enemies["Wolf"] = Character("Wolf", {"dex": 14}, armor_class=13, max_hp=10, hp=10)
    state.initiative = {"Rogue": 20, "Goblin": 15, "Wolf": 10}
    llm = FakeLLM(text("You wait."), text("The goblin misses."), text("The wolf misses."))
    result = run_round(state, start("I wait."), llm, rng=SequenceDice(2, 2))
    assert kinds(result.events) == [
        "round_start", "turn_start", "story player",
        "turn_start", "roll attack", "story enemy",
        "turn_start", "roll attack", "story enemy",
    ]
    assert [e.data["who"] for e in said(result.events, "turn_start")] == ["Rogue", "Goblin", "Wolf"]
    assert result.enemy_reply == "The goblin misses. The wolf misses."


# Killing the last enemy ends combat, and the table hears it
def test_last_enemy_down_ends_combat():
    state = make_state(goblin_hp=1)
    llm = FakeLLM(tool_call("attack", target="Goblin"), text("You cut it down."))
    result = run_round(state, start("I stab the goblin."), llm, rng=SequenceDice(10, 5, 15, 3))
    assert kinds(result.events)[-2:] == ["story player", "combat_end"]
    assert state.in_combat is False and state.combat_round == 0


# --- being noticed -----------------------------------------------------------

# Noticed: the story first, then "roll initiative"; round 1 waits for the next round
def test_being_noticed_announces_combat_after_the_story():
    state = make_state()
    dm = FakeLLM(text("You climb the stairs."), text("The goblin's head snaps round."),
                 text("You wait."), text("It misses."))
    result = run_round(state, start("I climb the stairs."), dm, rng=SequenceDice(12, 8),
                       enemy_chat=FakeLLM(tool_call("notice")))
    assert kinds(result.events) == [
        "story player", "story notice", "combat_start",
        "roll initiative", "roll initiative", "initiative",
    ]
    result = run_round(state, start("I wait."), dm, rng=SequenceDice(2))
    assert kinds(result.events)[:2] == ["round_start", "turn_start"]
    assert result.events[0].data == {"n": 1}


# The notice narrator is told nobody is hurt, and never gets the attack prompt
def test_notice_uses_its_own_prompt():
    state = make_state()
    dm = FakeLLM(text("You climb the stairs."), text("The goblin looks up."))
    run_round(state, start("I climb the stairs."), dm, rng=SequenceDice(12, 8),
              enemy_chat=FakeLLM(tool_call("notice")))
    system = dm.calls[-1][0]["content"]
    assert system.startswith(NOTICE_PROMPT)
    assert "nobody is hurt" in NOTICE_PROMPT
    assert "attack" not in system.split("Open your first sentence")[0].replace("Nobody attacks", "")


# The angle that produced the invented wound is not used for being noticed
def test_notice_angles_leave_out_the_body():
    assert "how your own body feels it" in NARRATION_ANGLES
    assert not any("body" in angle for angle in NOTICE_ANGLES)


# --- spells by name ----------------------------------------------------------

FIRE_BOLT = SpellProfile("Fire Bolt", 0, "attack", 1, 10, 0, damage_type="fire")


def wizard_game():
    goblin = Character("Goblin", {"dex": 14}, armor_class=13, max_hp=20, hp=20)
    return GameState(make_hero("wizard")[0], SHORTSWORD, Inventory(), {"Goblin": goblin},
                     spellbook={"Fire Bolt": FIRE_BOLT})


# The player's own word for a spell works like its English name
def test_cast_spell_by_chinese_name():
    state = wizard_game()
    result = json.loads(execute_tool(state, "cast_spell", {"spell": "火焰箭", "target": "Goblin"},
                                     rng=SequenceDice(10, 5, 15, 7)))
    assert result["damage"] == 7


# A spell the wizard doesn't know is not cast, and the error says not to swap it
@pytest.mark.parametrize("spell", ["Fireball", "火球术"])
def test_unknown_spell_says_do_not_swap(spell):
    state = wizard_game()
    result = json.loads(execute_tool(state, "cast_spell", {"spell": spell, "target": "Goblin"},
                                     rng=SequenceDice(10, 5, 15, 7)))
    assert "NOT cast" in result["error"]
    assert "Do not cast a different spell" in result["error"]
    assert state.enemies["Goblin"].hp == 20 and state.in_combat is False


# An unknown spell keeps the turn: the goblin doesn't get a free swing
def test_unknown_spell_does_not_use_the_turn():
    state = wizard_game()
    state.in_combat = True
    state.initiative = {"Wizard": 15, "Goblin": 5}
    llm = FakeLLM(tool_call("cast_spell", spell="火球术", target="Goblin"),
                  text("你还不会火球术。"))
    result = run_round(state, start("我对哥布林放火球术"), llm, rng=SequenceDice())
    assert result.enemy_reply is None
    assert state.player.hp == state.player.max_hp


# The DM sees each spell's Chinese name and is told not to cast another in its place
def test_prompt_lists_spell_names_and_forbids_swapping():
    prompt = system_prompt(wizard_game())
    assert "Fire Bolt (火焰箭)" in prompt and "Burning Hands (燃烧之手)" in prompt
    assert "never cast a known spell in its place" in prompt


# --- the player must name the spell -----------------------------------------

@pytest.mark.parametrize("words, spell, named", [
    ("我对哥布林放火焰箭", "Fire Bolt", True),
    ("I hurl a firebolt at it", "Fire Bolt", True),     # spaces and case don't matter
    ("I cast FIRE BOLT", "Fire Bolt", True),
    ("我用闪电束攻击哥布林", "Fire Bolt", False),       # the swap from the eval
    ("I cast Lightning Bolt", "Fire Bolt", False),     # "Bolt" alone is not enough
    ("我用火系的戏法打它", "Fire Bolt", False),         # vague: ask, don't guess
    ("I cast Burning Hands", "Burning Hands", True),
])
def test_names_spell(words, spell, named):
    assert names_spell(words, spell) is named


# The DM casts Fire Bolt for "闪电束": the code refuses, nothing is rolled or spent
def test_cast_spell_refuses_a_spell_the_player_did_not_name():
    state = wizard_game()
    state.player_words = "我用闪电束攻击哥布林"
    result = json.loads(execute_tool(state, "cast_spell", {"spell": "Fire Bolt", "target": "Goblin"},
                                     rng=SequenceDice(10, 5, 15, 7)))
    assert "didn't name Fire Bolt" in result["error"] and "ask which" in result["error"]
    assert state.enemies["Goblin"].hp == 20
    assert state.in_combat is False and state.events == []


# In a real round: the swap fails, the turn is kept, the goblin gets no swing
def test_swapped_spell_keeps_the_turn():
    state = wizard_game()
    state.in_combat = True
    state.initiative = {"Wizard": 15, "Goblin": 5}
    llm = FakeLLM(tool_call("cast_spell", spell="Fire Bolt", target="Goblin"),
                  text("你还不会闪电束。你会的是火焰箭和燃烧之手，要用哪个？"))
    result = run_round(state, start("我用闪电束攻击哥布林"), llm, rng=SequenceDice())
    assert result.enemy_reply is None
    assert state.enemies["Goblin"].hp == 20
    assert state.player.hp == state.player.max_hp


# run_turn records what the player said, so the check has something to read
def test_run_turn_records_player_words():
    state = wizard_game()
    llm = FakeLLM(tool_call("cast_spell", spell="Fire Bolt", target="Goblin"), text("Fire!"),
                  text("The goblin misses."))  # then the goblin's turn
    run_round(state, start("I throw a fire bolt at the goblin"), llm,
              rng=SequenceDice(10, 5, 15, 7, 2))
    assert state.player_words == "I throw a fire bolt at the goblin"
    assert state.enemies["Goblin"].hp == 13


# No example spells in the prompt: they would leak into the eval
def test_prompt_has_no_example_spells():
    prompt = system_prompt(wizard_game())
    assert "火球术" not in prompt and "fireball" not in prompt.lower()


# --- what the notice narrator is told ---------------------------------------

# The weapon and the place go in, so the story can't invent an axe in a forest
def test_notice_event_has_weapon_and_place():
    state = make_state()
    state.place = "inside a ruined stone watchtower"
    event = notice_event(state, ["Goblin"])
    assert "Goblin NOTICES Rogue" in event and "nobody has attacked yet" in event
    assert "Goblin carries a shortsword." in event
    assert "Place: inside a ruined stone watchtower." in event


# With no place set, the event just leaves it out
def test_notice_event_without_place():
    assert "Place" not in notice_event(make_state(), ["Goblin"])


# --- refusals are told by the code ------------------------------------------

def refused(reason, **data):
    return TableEvent("refused", {"reason": reason, **data})


@pytest.mark.parametrize("event, language, expected", [
    (refused("spell_not_named", known=["Fire Bolt", "Burning Hands"]), "Chinese",
     "你要用哪个法术？你会的有：火焰箭、燃烧之手。"),
    (refused("spell_not_named", known=["Fire Bolt", "Burning Hands"]), "English",
     "Which spell do you cast? You can cast: Fire Bolt, Burning Hands."),
    (refused("spell_unknown", known=["Fire Bolt"]), "Chinese", "你还不会这个法术。你会的有：火焰箭。你想怎么做？"),
    (refused("spell_unsupported", spell="Magic Missile", known=["Fire Bolt"]), "Chinese",
     "魔法飞弹在这个游戏里暂时还不能施放。你会的有：火焰箭。你想怎么做？"),
    (refused("no_slots", level=1), "Chinese", "你已经没有 1 环法术位了。你想怎么做？"),
    (refused("target_down", target="Goblin"), "Chinese", "哥布林已经倒下了。你想怎么做？"),
    (refused("no_item", item="Potion of Healing"), "Chinese", "你已经没有治疗药水了。你想怎么做？"),
    (refused("no_item", item="Potion of Healing"), "English",
     "You have no Potion of Healing left. What do you do instead?"),
    # The DM's reason, without a doubled full stop
    (refused("not_possible", text="盗贼不会施法。"), "Chinese", "盗贼不会施法。你想怎么做？"),
    # A full sentence isn't prefixed again; a missing capital or full stop is added
    (refused("not_possible", text="you have no wings"), "English",
     "You have no wings. What do you do instead?"),
    (refused("failed"), "English", "That didn't work. What do you do?"),
])
def test_refusal_text(event, language, expected):
    assert event.text(language, player="Rogue",
                      names=NAMES if language == "Chinese" else None) == expected


# A rules refusal is kept on the state, for the round to show
def test_refusal_is_recorded_by_execute_tool():
    state = wizard_game()
    state.player_words = "我用火系的戏法打它"
    execute_tool(state, "cast_spell", {"spell": "Fire Bolt", "target": "Goblin"}, rng=SequenceDice())
    assert state.refusal.data == {"reason": "spell_not_named", "known": ["Fire Bolt"]}


# A wrong name is the DM's mistake to fix, not something to tell the player
def test_unknown_target_is_not_a_refusal():
    state = wizard_game()
    execute_tool(state, "cast_spell", {"spell": "Fire Bolt", "target": "Orc"}, rng=SequenceDice())
    assert state.refusal is None


# The refused Fire Bolt that was narrated as a hit: the player sees the code's words
def test_refused_turn_shows_the_code_not_the_story():
    state = wizard_game()
    llm = FakeLLM(tool_call("cast_spell", spell="Fire Bolt", target="Goblin"),
                  text("一道火焰箭击中了它的胸膛！"))
    messages = start("我用火系的戏法打哥布林")
    result = run_round(state, messages, llm, rng=SequenceDice())
    assert kinds(result.events) == ["refused"]
    assert result.events[0].text("Chinese", "Wizard") == "你要用哪个法术？你会的有：火焰箭。"
    assert messages[-1] == {"role": "system", "content":
                            "The player was told: Which spell do you cast? You can cast: Fire Bolt."}
    assert state.refusal is None  # used up


# not_possible: the DM's reason, in the code's sentence
def test_not_possible_reason_is_shown():
    state = make_state(in_combat=True)
    state.initiative = {"Rogue": 15, "Goblin": 5}
    llm = FakeLLM(tool_call("not_possible", reason="盗贼不会施法"),
                  text("not_possible"), text("not_possible"))  # retried once, same again
    result = run_round(state, start("我放火球术"), llm, rng=SequenceDice())
    assert [e.text("Chinese", "Rogue") for e in result.events
            if isinstance(e, TableEvent) and e.kind == "refused"] == ["盗贼不会施法。你想怎么做？"]
    assert result.enemy_reply is None


# The rules' refusal is more exact than the DM's, so it wins
def test_rules_refusal_beats_not_possible():
    state = wizard_game()
    llm = FakeLLM(tool_call("cast_spell", spell="Fire Bolt", target="Goblin"),
                  tool_call("not_possible", reason="unclear spell"), text("Which?"))
    result = run_round(state, start("I cast a fire spell"), llm, rng=SequenceDice())
    assert result.events[-1].data["reason"] == "spell_not_named"


# "not_possible" written as text: taken as the call it meant, so no turn is
# used and the player sees no tool name (with no reason, the bare sentence)
def test_tool_name_as_text_uses_no_turn():
    state = make_state(in_combat=True)
    state.initiative = {"Rogue": 15, "Goblin": 5}
    llm = FakeLLM(text("not_possible"))
    result = run_round(state, start("I cast Lightning Bolt"), llm, rng=SequenceDice())
    assert result.enemy_reply is None
    [told] = [e for e in result.events if isinstance(e, TableEvent) and e.kind == "refused"]
    assert told.text("English", "Rogue") == "You can't do that. What do you do instead?"
    assert not any(isinstance(e, Narration) for e in result.events)


# The form the model really wrote: the name as a heading, a good reason below
def test_written_not_possible_keeps_its_reason():
    state = make_state(in_combat=True)
    state.initiative = {"Rogue": 15, "Goblin": 5}
    llm = FakeLLM(text("not_possible\n你并不知道冰锥术这个法术。"))
    result = run_round(state, start("我施放冰锥术"), llm, rng=SequenceDice())
    [told] = [e for e in result.events if isinstance(e, TableEvent) and e.kind == "refused"]
    assert told.text("Chinese", "Rogue") == "你并不知道冰锥术这个法术。你想怎么做？"
    assert len(llm.calls) == 1  # no retry needed


# Out of potions is a refusal; drinking one when there is one still works
def test_no_potion_left_is_a_refusal():
    state = make_state()
    result = json.loads(execute_tool(state, "use_item", {"item": "Potion of Healing"}, rng=SequenceDice()))
    assert "error" in result and state.refusal.data["reason"] == "no_item"


# A normal turn still shows the DM's story
def test_successful_turn_shows_the_story():
    state = make_state()
    result = run_round(state, start("I look around."), FakeLLM(text("Dust everywhere.")))
    assert kinds(result.events) == ["story player"]


# A refusal from an earlier turn must not be shown later: turn 1 tries a spell
# it didn't name (refused) but then attacks, so the turn counts; in turn 2 the
# DM refuses with its own reason, and that is what the player must see
def test_old_refusal_does_not_leak_into_the_next_turn():
    state = wizard_game()
    state.in_combat = True
    state.initiative = {"Wizard": 15, "Goblin": 5}
    llm = FakeLLM(
        tool_call("cast_spell", spell="Fire Bolt", target="Goblin"),   # refused: not named
        tool_call("attack", target="Goblin"), text("You stab at it."),  # the turn still counts
        text("The goblin misses."),
        tool_call("not_possible", reason="no wings"), text("You can't fly."),
    )
    run_round(state, start("I stab the goblin"), llm, rng=SequenceDice(2, 1, 2))
    result = run_round(state, start("I fly up the tower"), llm, rng=SequenceDice())
    [told] = [e for e in result.events if isinstance(e, TableEvent) and e.kind == "refused"]
    assert told.data == {"reason": "not_possible", "text": "no wings"}


# A wrong enemy name is the DM's mistake to fix, so it is never shown to the player
def test_wrong_target_name_shows_nothing():
    state = make_state(in_combat=True)
    state.initiative = {"Rogue": 15, "Goblin": 5}
    llm = FakeLLM(tool_call("attack", target="Orc"), tool_call("attack", target="Goblin"),
                  text("You swing."), text("It misses."))
    result = run_round(state, start("I attack"), llm, rng=SequenceDice(2, 2))
    assert state.refusal is None
    assert "refused" not in kinds(result.events)


# --- one Action per turn -----------------------------------------------------

# The case from the eval: Fire Bolt, then a dagger attack in the same turn
def test_second_action_in_a_turn_is_refused():
    state = wizard_game()
    llm = FakeLLM(tool_call("cast_spell", spell="Fire Bolt", target="Goblin"),
                  tool_call("attack", target="Goblin"), text("火焰箭击中了它。"))
    messages = start("我对哥布林放火焰箭")
    run_turn(state, messages, llm, rng=SequenceDice(10, 5, 15, 7))  # no dice for a second attack
    attack = json.loads(messages[-2]["content"])
    assert "already used their action this turn (cast_spell)" in attack["error"]
    assert state.enemies["Goblin"].hp == 13  # only the Fire Bolt's 7
    assert state.refusal is None  # the DM's mistake: nothing extra shown to the player


# A potion is a Bonus Action: it still works after an attack
def test_potion_after_an_attack_is_allowed():
    state = wizard_game()
    state.inventory.add("Potion of Healing")
    state.player.hp = 2
    execute_tool(state, "cast_spell", {"spell": "Fire Bolt", "target": "Goblin"},
                 rng=SequenceDice(10, 5, 15, 7))
    result = json.loads(execute_tool(state, "use_item", {"item": "Potion of Healing"},
                                     rng=SequenceDice(2, 2)))
    assert "error" not in result


# A failed action doesn't use it up: the DM can fix the call and try again
def test_failed_action_does_not_use_the_action():
    state = make_state()
    execute_tool(state, "attack", {"target": "Orc"}, rng=SequenceDice())
    assert state.action_used == ""


# Every turn gets a fresh Action
def test_action_resets_each_turn():
    state = wizard_game()
    state.action_used = "attack"
    run_turn(state, start("I look around"), FakeLLM(text("Dust.")))
    assert state.action_used == ""


# The language rewrite is offered no tools, so it can't take a second action
def test_language_rewrite_gets_no_tools():
    llm = FakeLLM(text("You look around."), text("你环顾四周。"))
    run_turn(make_state(), start("我环顾四周"), llm)
    assert llm.tools_seen[1] == []
    assert llm.tools_seen[0] != []


# The DM prompt's wound examples once said "blood soaking its sleeve", and
# fire spells bled; the prompt now gives no examples to copy
def test_prompt_has_no_wound_examples():
    prompt = system_prompt(wizard_game())
    # The old example phrases, not single words: "bloodied" is a condition's name
    for phrase in ("blood soaking", "shallow cut", "barely stand"):
        assert phrase not in prompt.lower()
    assert "fitting the damage type" in prompt
