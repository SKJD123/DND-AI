import json

import pytest

from tests.fakes import FakeLLM, SequenceDice, text, tool_call

from dnd_ai.agent.dice_log import describe_attack
from dnd_ai.agent.round import run_round
from dnd_ai.agent.tools import execute_tool
from tests.test_round import make_state, start


# --- open dice ---------------------------------------------------------------

# The player's attack shows its damage dice too: 3 (d6) + 3 (Dex) = 6
def test_attack_result_lists_damage_dice():
    state = make_state(in_combat=True)
    result = json.loads(execute_tool(state, "attack", {"target": "Goblin"},
                                     rng=SequenceDice(15, 3)))
    assert result["damage_rolls"] == [3]
    assert "(dice 3)" in describe_attack({"target": "Goblin"}, result)


# By default every initiative roll is shown, in turn order
def test_initiative_is_open_by_default():
    state = make_state()
    execute_tool(state, "start_combat", {}, rng=SequenceDice(5, 18))
    initiative = [e for e in state.rolls if e.kind == "initiative"]
    assert [(e.who, e.total, e.visible) for e in initiative] == [("Goblin", 20, True), ("Rogue", 8, True)]
    assert initiative[1].rolls == [5]  # the d20 itself, without the +3


# A table that hides monster initiative: the goblin's roll goes behind the screen
def test_initiative_can_hide_enemy_numbers():
    state = make_state()
    state.open_enemy_initiative = False
    execute_tool(state, "start_combat", {}, rng=SequenceDice(5, 18))
    assert {e.who: e.visible for e in state.rolls} == {"Goblin": False, "Rogue": True}


# An enemy's attack roll stays behind the DM's screen
def test_enemy_attack_roll_is_hidden():
    state = make_state(in_combat=True)
    state.initiative = {"Rogue": 15, "Goblin": 5}
    llm = FakeLLM(text("You wait."), text("The goblin slashes at you."))
    run_round(state, start("I wait."), llm, rng=SequenceDice(10, 3))
    [event] = state.rolls
    assert (event.who, event.kind, event.visible) == ("Goblin", "attack", False)
    assert event.text() == "Goblin attack 1d20 [10] +4 = 14 vs AC 12: HIT"


# The player's attack records the d20 and the damage dice, both visible
def test_player_attack_records_attack_and_damage():
    state = make_state(in_combat=True)
    execute_tool(state, "attack", {"target": "Goblin"}, rng=SequenceDice(15, 3))
    attack, damage = state.rolls
    assert attack.text() == "Rogue attack 1d20 [15] +5 = 20 vs Goblin: HIT"
    assert (damage.dice, damage.rolls, damage.modifier, damage.total) == ("1d6", [3], 3, 6)
    assert attack.visible and damage.visible


# A skill check is recorded too, as plain data a front end can use
def test_check_is_recorded_as_json_ready_data():
    state = make_state()
    execute_tool(state, "roll_check", {"skill": "stealth", "dc": 10}, rng=SequenceDice(12))
    [event] = state.rolls
    data = event.to_json()
    assert data["kind"] == "check" and data["rolls"] == [12]
    assert json.dumps(data)  # nothing in it that JSON can't carry


# --- impossible actions don't use the turn ------------------------------------

# Casting a spell as a rogue: the DM says no, and the goblin does NOT get to act
def test_refused_action_does_not_use_the_turn():
    state = make_state(in_combat=True)
    state.initiative = {"Rogue": 15, "Goblin": 5}
    llm = FakeLLM(tool_call("not_possible", reason="rogues can't cast spells"),
                  text("你不会施法。你想做什么？"))

    result = run_round(state, start("我放火球术"), llm, rng=SequenceDice())

    assert result.enemy_reply is None
    assert state.player.hp == 12
    assert state.action_refused is False  # reset for the next turn
    assert len(llm.calls) == 2  # no enemy narration


# Every action failing (no potion to drink) also means nothing happened
def test_only_failed_actions_do_not_use_the_turn():
    state = make_state(in_combat=True)
    state.initiative = {"Rogue": 15, "Goblin": 5}
    llm = FakeLLM(tool_call("use_item", item="Potion of Healing"),
                  text("You have no potion left."))
    result = run_round(state, start("I drink a potion."), llm, rng=SequenceDice())
    assert result.enemy_reply is None
    assert state.player.hp == 12


# A turn with no tools at all (talking, dodging) still counts: the goblin acts
def test_plain_narration_still_uses_the_turn():
    state = make_state(in_combat=True)
    state.initiative = {"Rogue": 15, "Goblin": 5}
    llm = FakeLLM(text("You shout a challenge."), text("The goblin attacks."))
    result = run_round(state, start("I shout at the goblin."), llm, rng=SequenceDice(2))
    assert result.enemy_reply == "The goblin attacks."


# A faster goblin acts once per round, even if the player's first try was refused
def test_faster_enemy_does_not_act_twice_after_a_refusal():
    state = make_state(in_combat=True)
    state.initiative = {"Rogue": 5, "Goblin": 15}  # the goblin goes first
    llm = FakeLLM(
        text("The goblin swings."),                            # goblin's turn (miss: d20 2)
        tool_call("not_possible", reason="no spells"), text("You can't cast spells."),
        tool_call("attack", target="Goblin"), text("You stab it."),  # same round, no goblin turn
    )

    run_round(state, start("I cast fireball."), llm, rng=SequenceDice(2))
    assert state.acted_this_round == ["Goblin"]

    messages = start("I stab the goblin.")
    result = run_round(state, messages, llm, rng=SequenceDice(2))  # player misses
    assert result.enemy_first_reply is None  # the goblin already went this round
    assert result.enemy_reply is None
    assert state.acted_this_round == []  # the round is over


# The DM is told to refuse impossible actions unless the player insists
def test_prompt_mentions_not_possible():
    from dnd_ai.agent.scene import SYSTEM_PROMPT
    assert "not_possible" in SYSTEM_PROMPT and "insist" in SYSTEM_PROMPT


# --- wounds instead of HP --------------------------------------------------------

@pytest.mark.parametrize("hp, condition", [
    (10, "unhurt"), (6, "wounded"), (5, "bloodied"), (3, "bloodied"), (2, "near death"), (0, "down"),
])
def test_condition_of(hp, condition):
    from dnd_ai.rules.character import Character
    from dnd_ai.rules.health import condition_of
    assert condition_of(Character("Goblin", {}, max_hp=10, hp=hp)) == condition


# --- the DM's voice ------------------------------------------------------------

@pytest.mark.parametrize("narration, breaks_story", [
    ("但要小心，一旦被发现，战斗就会开始。", True),
    ("哥布林还剩 3 点生命值。", True),
    ("Roll a stealth check, DC 15.", True),
    ("It's your turn.", True),
    ("楼梯吱呀一声，哥布林的耳朵动了动。", False),
    ("The goblin's ear twitches as a board creaks under your boot.", False),
])
def test_mentions_mechanics(narration, breaks_story):
    from evals.scoring import mentions_mechanics
    assert mentions_mechanics(narration) is breaks_story


# The DM's wound words: describing is fine, reading out the label is not
@pytest.mark.parametrize("narration, copies", [
    ("The goblin is bloodied.", True),
    ("哥布林看起来 near death。", True),
    ("Blood soaks the goblin's sleeve; it can barely lift its blade.", False),
    ("哥布林伤得不轻，脚步开始踉跄。", False),
])
def test_copies_condition_label(narration, copies):
    from evals.scoring import copies_condition_label
    assert copies_condition_label(narration) is copies


# The status line uses plain words in the player's language
@pytest.mark.parametrize("condition, language, label", [
    ("bloodied", "Chinese", "中等伤势"),
    ("bloodied", "English", "moderately hurt"),
    ("near death", "Chinese", "重伤"),
    ("wounded", "Klingon", "lightly hurt"),  # unknown language: English
])
def test_condition_label(condition, language, label):
    from dnd_ai.agent.language import condition_label
    assert condition_label(condition, language) == label


# The DM is told to vary its wound descriptions
def test_prompt_asks_for_varied_wounds():
    from dnd_ai.agent.scene import SYSTEM_PROMPT
    assert "target_condition" in SYSTEM_PROMPT and "vary" in SYSTEM_PROMPT


# Chinese narration is judged with Chinese words
@pytest.mark.parametrize("event_hit, narration, verdict", [
    (True, "你被哥布林用短剑刺中，鲜血从伤口涌出。", "correct"),
    (False, "剑刃只是擦过你的肩膀，未能伤你分毫。", "correct"),
    (False, "哥布林刺偏了，你毫发无损。", "correct"),
    (True, "哥布林扑了个空，你毫发无损。", "wrong"),
    (True, "哥布林咆哮着冲向你。", "unclear"),
    (True, "你试图侧身躲开，剑锋还是在你腰侧留下一道伤口。", "correct"),  # tried to dodge, still hit
    (False, "剑锋划破空气，擦过你的肩膀，未伤分毫。", "correct"),  # "cuts the air" is not a hit
    (False, "你试图挡开，剑锋却割裂护甲，鲜血从肩头涌出。", "wrong"),  # a miss told as a hit
])
def test_judge_chinese_narration(event_hit, narration, verdict):
    from evals.scoring import judge_enemy_narration
    assert judge_enemy_narration(event_hit, narration) == verdict


# Openings show when narrations follow one template
def test_opening_spots_a_template():
    from evals.scoring import opening
    assert opening("你被哥布林用短剑刺中，鲜血涌出。") == opening("你被哥布林用短剑刺中，一阵剧痛。")
    assert opening("The goblin lunges at you!") == "the goblin lunges at"


# Each narration gets the next angle in turn, and never sees earlier text to copy
def test_narrator_angles_rotate_without_quoting():
    from dnd_ai.agent.round import NARRATION_ANGLES, narrate_event
    messages = [{"role": "user", "content": "我攻击"},
                {"role": "system", "content": "Enemy turn. Goblin HITS."},
                {"role": "assistant", "content": "你被刺中了。"}]
    llm = FakeLLM(text("刀锋破空而来。"))
    narrate_event(messages, llm, "Enemy turn. Goblin MISSES.")
    system = llm.calls[0][0]["content"]
    assert NARRATION_ANGLES[1] in system  # one earlier narration -> second angle
    assert "你被刺中了。" not in system


# The English judge accepts "you parry, but the blade bites" as a hit
def test_judge_hit_beside_a_parry():
    from evals.scoring import judge_enemy_narration
    story = "You barely parry in time, but the blade still bites into your arm."
    assert judge_enemy_narration(True, story) == "correct"


# A Chinese player's narrator is told what to call the enemy
def test_narrator_gets_chinese_enemy_names():
    from dnd_ai.agent.round import local_names, narrate_event
    state = make_state()
    state.enemy_aliases = {"哥布林": "Goblin", "地精": "Goblin"}
    assert local_names(state) == {"Goblin": "哥布林"}

    llm = FakeLLM(text("哥布林扑了个空。"))
    narrate_event([{"role": "user", "content": "我攻击"}], llm, "Enemy turn. Goblin MISSES.",
                  names=local_names(state))
    assert "Goblin = 哥布林" in llm.calls[0][0]["content"]


# The narrator is told the player is "you", in Simplified Chinese
def test_narrator_calls_the_player_you():
    from dnd_ai.agent.round import narrate_event
    llm = FakeLLM(text("哥布林扑了个空。"))
    narrate_event([{"role": "user", "content": "我攻击"}], llm, "Enemy turn. Goblin MISSES.",
                  player="Rogue")
    system = llm.calls[0][0]["content"]
    assert "Rogue is the player: always call them 你" in system
    assert "Simplified Chinese" in system


# A separate narrator model, when given, tells the enemy turn
def test_run_round_uses_the_narrator_chat():
    state = make_state(in_combat=True)
    state.initiative = {"Rogue": 15, "Goblin": 5}
    dm, narrator = FakeLLM(text("You wait.")), FakeLLM(text("A blade whistles past."))
    result = run_round(state, start("I wait."), dm, rng=SequenceDice(2), narrator_chat=narrator)
    assert result.enemy_reply == "A blade whistles past."
    assert len(dm.calls) == 1 and len(narrator.calls) == 1
