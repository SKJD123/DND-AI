import json

from dnd_ai.agent.loop import FAKE_CALL_CORRECTION, GIVE_UP_REPLY, run_turn
from dnd_ai.agent.state import GameState
from dnd_ai.rules.character import Character
from dnd_ai.rules.inventory import Inventory
from dnd_ai.rules.weapon import SHORTSWORD


class FakeLLM:
    """Plays back scripted replies and records what it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []  # a copy of the messages it saw on each call

    def __call__(self, messages, tools):
        self.calls.append(list(messages))
        return self.replies.pop(0)


class SequenceDice:
    """Fake dice that roll the given values in order."""

    def __init__(self, *values):
        self.values = list(values)

    def randint(self, a, b):
        return self.values.pop(0)


def text(content):
    return {"role": "assistant", "content": content, "tool_calls": []}


def tool_call(name, **arguments):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def make_state():
    player = Character("Rogue", {"dex": 16}, max_hp=12, hp=12)
    goblin = Character("Goblin", {"dex": 14}, armor_class=13, max_hp=10, hp=10)
    return GameState(player, SHORTSWORD, Inventory(), {"Goblin": goblin})


def start(action):
    return [{"role": "system", "content": "You are the DM."},
            {"role": "user", "content": action}]


# A reply with no tool calls ends the turn straight away
def test_text_reply_ends_turn():
    llm = FakeLLM(text("You enter the tavern."))
    messages = start("I walk in.")
    assert run_turn(make_state(), messages, llm) == "You enter the tavern."
    assert len(llm.calls) == 1
    assert messages[-1]["content"] == "You enter the tavern."


# One tool call, then a story: the attack really happens and the model sees it
def test_tool_call_then_text():
    state = make_state()
    llm = FakeLLM(tool_call("attack", target="Goblin"), text("Hit!"))
    reply = run_turn(state, start("I attack."), llm, rng=SequenceDice(15, 5, 10, 4))
    assert reply == "Hit!"
    assert state.enemies["Goblin"].hp == 3
    assert len(llm.calls) == 2
    assert llm.calls[1][-1]["role"] == "tool"


# A bad tool call is sent back as an error, and the turn still finishes
def test_tool_error_is_sent_back_to_model():
    llm = FakeLLM(tool_call("attack", target="Dragon"), text("No dragon here."))
    messages = start("I attack the dragon.")
    reply = run_turn(make_state(), messages, llm)
    tool_messages = [m for m in messages if m["role"] == "tool"]
    assert reply == "No dragon here."
    assert len(tool_messages) == 1
    assert "error" in json.loads(tool_messages[0]["content"])


# A model that never stops calling tools is cut off after max_steps
def test_loop_stops_after_max_steps():
    llm = FakeLLM(*[tool_call("roll_check", skill="stealth", dc=10)] * 3)
    reply = run_turn(make_state(), start("I sneak."), llm, max_steps=3)
    assert reply == GIVE_UP_REPLY
    assert len(llm.calls) == 3


# A tool call written as text gets one retry with a correction
def test_fake_tool_call_gets_one_retry():
    state = make_state()
    llm = FakeLLM(text('roll_check skill="stealth" dc=10'),
                  tool_call("attack", target="Goblin"), text("Hit!"))
    messages = start("I attack.")
    reply = run_turn(state, messages, llm, rng=SequenceDice(15, 5, 10, 4))
    assert reply == "Hit!"
    assert len(llm.calls) == 3
    assert {"role": "system", "content": FAKE_CALL_CORRECTION} in messages
    assert state.enemies["Goblin"].hp == 3


# Only one retry: a second fake call is returned rather than looping
def test_fake_tool_call_retries_only_once():
    llm = FakeLLM(text("Start combat."), text("Start combat."))
    reply = run_turn(make_state(), start("I sneak."), llm)
    assert reply == "Start combat."
    assert len(llm.calls) == 2


# With retries switched off, the fake call is returned straight away
def test_fake_tool_call_retry_can_be_switched_off():
    llm = FakeLLM(text("Start combat."))
    reply = run_turn(make_state(), start("I sneak."), llm, retry_fake_calls=False)
    assert reply == "Start combat."
    assert len(llm.calls) == 1
