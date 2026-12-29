"""The web service, played over HTTP with fakes: no Ollama, no data/, fixed dice."""
import json
import uuid

import pytest
from fastapi.testclient import TestClient

from tests.fakes import FakeLLM, SequenceDice, text, tool_call

from dnd_ai.agent.rolls import RollEvent
from dnd_ai.agent.scene import new_game
from dnd_ai.agent.table import Narration, TableEvent
from dnd_ai.api.app import create_app, public_events, status
from tests.test_round import make_state


def client(chat=None, dice=(), new_state=None, **kwargs):
    """A test client for an app with these fake replies and dice."""
    app = create_app(chat or FakeLLM(), new_state or (lambda hero: make_state()),
                     rng=SequenceDice(*dice), **kwargs)
    return TestClient(app)


def start(api, hero="rogue"):
    response = api.post("/games", json={"hero": hero})
    assert response.status_code == 200
    return response.json()["game_id"]


def kinds(events):
    return [e.get("kind") or f'{e["type"]} {e.get("about") or e.get("kind")}'.strip() for e in events]


# --- the pieces -----------------------------------------------------------------

# The example from the lesson: the goblin's hidden roll never leaves the server
def test_public_events_drops_hidden_rolls():
    events = [TableEvent("round_start", {"n": 1}),
              RollEvent("Goblin", "attack", "1d20", [12], 4, 16, visible=False),
              Narration("弯刀擦过你的肩膀。", about="enemy")]
    assert public_events(events, "Chinese", "Wizard", {}) == [
        {"type": "table", "kind": "round_start", "data": {"n": 1}, "text": "—— 第 1 轮 ——"},
        {"type": "narration", "text": "弯刀擦过你的肩膀。", "about": "enemy"}]


# The player's own dice are sent, as the terminal shows them
def test_public_events_keeps_visible_rolls():
    roll = RollEvent("Rogue", "attack", "1d20", [15], 5, 20)
    [sent] = public_events([roll], "English", "Rogue", {})
    assert sent["type"] == "roll" and sent["total"] == 20


@pytest.mark.parametrize("hp, language, condition", [
    (7, "Chinese", "毫发无伤"),
    (3, "English", "moderately hurt"),
])
def test_status(hp, language, condition):
    state = new_game()
    state.enemies["Goblin"].hp = hp
    assert status(state, language) == {
        "hp": 12, "max_hp": 12, "spell_slots": {}, "in_combat": False,
        "enemy": {"name": "Goblin", "condition": condition}}


# --- the endpoints -----------------------------------------------------------------

def test_health():
    assert client().get("/health").json() == {"status": "ok"}


def test_start_a_game():
    api = client()
    response = api.post("/games", json={"hero": "rogue"}).json()
    assert response["events"] == [] and response["game_over"] is False
    assert response["status"]["hp"] == 12
    assert api.get(f"/games/{response['game_id']}").status_code == 200


# Each game gets its own id, and a hero the game doesn't have is refused by Pydantic
def test_game_ids_are_unique_and_heroes_checked():
    api = client()
    assert start(api) != start(api)
    assert api.post("/games", json={"hero": "bard"}).status_code == 422


# Random, not 0, 1, 2...: a counted id lets anyone play someone else's game
def test_game_ids_cannot_be_guessed():
    game_id = start(client())
    assert uuid.UUID(game_id).version == 4


# The hero asked for is the one built
def test_the_hero_reaches_the_game_builder():
    built = []
    api = client(new_state=lambda hero: built.append(hero) or make_state())
    start(api, "wizard")
    assert built == ["wizard"]


# A GET has no body; a POST carries the action
def test_unknown_game_is_404():
    api = client()
    assert api.get("/games/nope").status_code == 404
    assert api.post("/games/nope/actions", json={"text": "hi"}).status_code == 404


# The DM gets its prompt first, then the player's words
def test_an_action_plays_a_round():
    llm = FakeLLM(text("You look around the tower."))
    api = client(llm)
    game = start(api)
    response = api.post(f"/games/{game}/actions", json={"text": "I look around."}).json()
    assert [e["text"] for e in response["events"]] == ["You look around the tower."]
    sent = llm.calls[0]
    assert sent[0]["role"] == "system" and "Dungeon Master" in sent[0]["content"]
    assert sent[-1] == {"role": "user", "content": "I look around."}


# In combat: the player's dice are sent, the goblin's attack roll is not, and the
# goblin's HP appears nowhere in the response
def test_hidden_rolls_and_enemy_hp_stay_on_the_server():
    def in_combat(hero):
        state = make_state(in_combat=True)
        state.initiative = {"Rogue": 15, "Goblin": 5}
        return state
    llm = FakeLLM(tool_call("attack", target="Goblin"), text("You cut it."), text("It misses."))
    api = client(llm, dice=(15, 3, 2), new_state=in_combat)
    game = start(api)
    response = api.post(f"/games/{game}/actions", json={"text": "I stab the goblin."}).json()
    rolls = [e for e in response["events"] if e["type"] == "roll"]
    assert [r["who"] for r in rolls] == ["Rogue", "Rogue"]  # attack and damage; no Goblin roll
    # The app's dice are the test's: 15 to hit, 3 damage. With real random dice
    # this test passed or failed by luck
    assert rolls[0]["rolls"] == [15] and rolls[1]["rolls"] == [3]
    assert set(response["status"]["enemy"]) == {"name", "condition"}
    assert '"hp": 4' not in json.dumps(response["status"]["enemy"])


# Faster enemies act before the player is asked again: the same response shows them
def test_faster_enemy_acts_in_the_same_response():
    def goblin_first(hero):
        state = make_state(in_combat=True)
        state.initiative = {"Rogue": 5, "Goblin": 15}
        return state
    llm = FakeLLM(text("It misses."), text("You wait."), text("It misses again."))
    api = client(llm, dice=(2, 2), new_state=goblin_first)
    game = start(api)
    events = api.post(f"/games/{game}/actions", json={"text": "I wait."}).json()["events"]
    table = [e for e in events if e["type"] == "table"]
    assert [e["text"] for e in table][-3:] == ["--- Round 2 ---", "Goblin's turn.", "Your turn."]
    assert events[-2]["text"] == "It misses again."


# A table event comes with its words in the player's language
def test_table_text_in_the_players_language():
    def goblin_first(hero):
        state = make_state(in_combat=True)
        state.initiative = {"Rogue": 15, "Goblin": 5}
        return state
    llm = FakeLLM(text("你等待着。"), text("它没有打中。"))
    api = client(llm, dice=(2,), new_state=goblin_first)
    game = start(api)
    events = api.post(f"/games/{game}/actions", json={"text": "我等待"}).json()["events"]
    assert "—— 第 1 轮 ——" in [e.get("text") for e in events if e["type"] == "table"]


# A rules question: answered, nobody acts, the story's history isn't touched
def test_rules_question_passes_no_round():
    llm = FakeLLM(tool_call("lookup_rule", question="grapple"), text("Grappling uses..."))
    api = client(llm)
    game = start(api)
    response = api.post(f"/games/{game}/actions", json={"text": "? how does grapple work"}).json()
    assert response["events"] == [{"type": "narration", "text": "Grappling uses...", "about": "rules"}]
    assert llm.calls[0][-1]["content"] == "how does grapple work"


# Two games don't share anything
def test_games_are_separate():
    llm = FakeLLM(text("You look around."))
    api = client(llm)
    first, second = start(api), start(api)
    api.post(f"/games/{first}/actions", json={"text": "I look around."})
    assert api.get(f"/games/{second}").json()["events"] == []
    assert len(llm.calls) == 1


# A game that is over takes no more actions
def test_no_actions_after_game_over():
    def down(hero):
        state = make_state()
        state.player.hp = 0
        return state
    api = client(new_state=down)
    game = start(api)
    assert api.get(f"/games/{game}").json()["game_over"] is True
    assert api.post(f"/games/{game}/actions", json={"text": "I stand up."}).status_code == 409


# Events are sent once: asking again returns only what is new
def test_events_are_sent_once():
    api = client(FakeLLM(text("You look around.")))
    game = start(api)
    api.post(f"/games/{game}/actions", json={"text": "I look around."})
    assert api.get(f"/games/{game}").json()["events"] == []


# --- Ollama not running ---------------------------------------------------------

class DownLLM:
    """An LLM that can't be reached, as the ollama package reports it."""

    def __init__(self):
        self.calls = 0

    def __call__(self, messages, tools):
        self.calls += 1
        raise ConnectionError("Failed to connect to Ollama")


# The case from playing: a 503 that says what to do, not a bare 500
def test_ollama_down_is_503():
    api = client(DownLLM())
    game = start(api)
    response = api.post(f"/games/{game}/actions", json={"text": "环顾四周"})
    assert response.status_code == 503
    assert "Start Ollama" in response.json()["detail"]


# The game is put back exactly: sending the action again works, and the
# player's message is in the history once, not twice
def test_retry_after_ollama_comes_back():
    replies = FakeLLM(text("Dust and silence."))
    ollama = {"running": False}
    def chat(messages, tools):
        if not ollama["running"]:
            raise ConnectionError("Failed to connect to Ollama")
        return replies(messages, tools)

    api = client(chat)
    game = start(api)
    assert api.post(f"/games/{game}/actions", json={"text": "I look around."}).status_code == 503

    ollama["running"] = True  # the player starts Ollama and sends it again
    assert api.post(f"/games/{game}/actions", json={"text": "I look around."}).status_code == 200
    users = [m["content"] for m in replies.calls[0] if m["role"] == "user"]
    assert users == ["I look around."]


# A rules question with Ollama down: the same 503
def test_rules_question_with_ollama_down():
    api = client(DownLLM())
    game = start(api)
    assert api.post(f"/games/{game}/actions", json={"text": "? grapple"}).status_code == 503


# Ollama down halfway through a round (the player acted, then the narrator
# can't be reached): HP, rolls and the history all go back
def test_failure_halfway_puts_everything_back():
    replies = [tool_call("attack", target="Goblin"), text("You cut it.")]
    def flaky(messages, tools):
        if replies:
            return replies.pop(0)
        raise ConnectionError("Ollama went away")
    def in_combat(hero):
        state = make_state(in_combat=True)
        state.initiative = {"Rogue": 15, "Goblin": 5}
        return state
    api = client(flaky, dice=(15, 3, 2), new_state=in_combat)
    game = start(api)
    assert api.post(f"/games/{game}/actions", json={"text": "I stab it."}).status_code == 503
    after = api.get(f"/games/{game}").json()
    assert after["status"]["enemy"]["condition"] == "unhurt"  # the hit didn't stick
    assert after["events"] == []                              # nor its rolls


# The snapshot copies the game but shares the (large, unchanging) rulebook
def test_snapshot_shares_the_rulebook():
    from dnd_ai.api.app import Game, snapshot
    state = make_state()
    state.rulebook = object()
    game = Game(state, [{"role": "system", "content": "DM"}])
    copy = snapshot(game)
    assert copy.state is not state and copy.messages is not game.messages
    assert copy.state.rulebook is state.rulebook


# Each action runs once: one action, one round (an early version ran it twice)
def test_each_action_runs_once():
    llm = FakeLLM(text("You wait."))
    api = client(llm)
    game = start(api)
    api.post(f"/games/{game}/actions", json={"text": "I wait."})
    assert len(llm.calls) == 1
