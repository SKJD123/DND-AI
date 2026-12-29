"""The game as a web service: other programs (a web page, an MCP server,
Docker's health check) play it over HTTP instead of in the terminal.

    POST /games                    start a game          -> its id, the first events
    POST /games/{game_id}/actions  the player's message  -> what happened, in order
    GET  /games/{game_id}          where things stand    (no events)
    GET  /health                   is the service up?

Everything a response carries is the data the terminal already prints:
state.events, as event.to_json(). What the player may not see (the DM's
hidden rolls, an enemy's HP) never leaves the server.

The app is built by create_app() with its LLMs and its game builder passed in,
so tests run it with fakes - no Ollama, no data/ (see dnd_ai/api/main.py for
the real ones).
"""
import copy
import random
import uuid
from dataclasses import dataclass, field
from typing import Callable, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from dnd_ai.agent.language import condition_label, player_language
from dnd_ai.agent.loop import ChatFn
from dnd_ai.agent.rolls import RollEvent
from dnd_ai.agent.round import local_names, run_round, start_player_turn
from dnd_ai.agent.rules_qa import answer_rule_question, is_rule_question, strip_rule_prefix
from dnd_ai.agent.scene import system_prompt
from dnd_ai.agent.state import GameState
from dnd_ai.agent.table import Narration, TableEvent
from dnd_ai.rules.health import condition_of


class NewGame(BaseModel):
    """The body of POST /games. FastAPI checks it: any other hero is a 422 error."""

    hero: Literal["rogue", "wizard"] = "rogue"


class Action(BaseModel):
    """The body of POST /games/{game_id}/actions: what the player types."""

    text: str


@dataclass
class Game:
    """One game in progress: its state and the DM's conversation so far."""

    state: GameState
    messages: list[dict] = field(default_factory=list)


# What the player reads when the LLM can't be reached (Ollama not running)
LLM_UNAVAILABLE = "The AI service (Ollama) isn't reachable. Start Ollama and send the action again."


def snapshot(game: Game) -> Game:
    """A copy of the game to go back to if an action fails halfway.

    The rulebook is shared, not copied: it is large (2,000 chunks and their
    vectors), and an action never changes it.
    """
    rulebook = game.state.rulebook
    return copy.deepcopy(game, memo={id(rulebook): rulebook})


def public_events(events: list, language: str, player: str, names: dict[str, str]) -> list[dict]:
    """The events the player may see, as JSON for the front end.

    A table event also gets its text in the player's language ("轮到你了"),
    because the templates live here, not in the browser.
    """
    results = []
    for event in events:
        # Behind the DM's screen: filtered here, on the server. Sent and hidden
        # by the page instead, anyone could read it in the browser's dev tools
        if isinstance(event, RollEvent) and not event.visible:
            continue
        if isinstance(event, TableEvent):
            data = event.to_json()
            data["text"] = event.text(language, player, names)
        else:
            data = event.to_json()
        results.append(data)
    return results


def status(state: GameState, language: str) -> dict:
    """Where things stand, as the terminal's status line shows it."""
    # Data, not a line of text: the page lays it out. The enemy shows only how
    # hurt it looks, never its HP
    enemy = next(iter(state.enemies.values()))
    return {"hp": state.player.hp, "max_hp": state.player.max_hp,
            "spell_slots": state.player.spell_slots, "in_combat": state.in_combat,
            "enemy": {"name": enemy.name,
                      "condition": condition_label(condition_of(enemy), language)}}


def create_app(chat: ChatFn, new_state: Callable[[str], GameState],
               enemy_chat: ChatFn | None = None,
               judge_chat: ChatFn | None = None,
               rng=random) -> FastAPI:
    """The web service, playing with these LLMs and dice. new_state("wizard") builds a fresh game.

    Everything that varies is passed in - the LLMs, the game, the dice - so a
    test can make every response exactly the same, every time.
    """
    app = FastAPI(title="DND-AI")
    games: dict[str, Game] = {}  # in memory: a restart forgets every game

    def find_game(game_id: str) -> Game:
        """The game, or a 404 for an id nobody started."""
        if game_id not in games:
            raise HTTPException(status_code=404, detail=f"No game {game_id}")
        return games[game_id]

    def view(game: Game) -> dict:
        """The game's new events (then forgotten, as the terminal clears them) and status."""
        state = game.state
        language = player_language(game.messages)
        names = local_names(state) if language == "Chinese" else {}
        events = public_events(state.events, language, state.player.name, names)
        state.events.clear()
        return {"events": events, "status": status(state, language),
                "game_over": state.player.hp == 0}

    @app.get("/health")
    def health() -> dict:
        # For Docker's health check and uptime monitors: answers without an LLM
        return {"status": "ok"}

    @app.post("/games")
    def start_game(body: NewGame) -> dict:
        # As play.py starts: the game, then the DM's prompt as the first message
        state = new_state(body.hero)
        prompt = system_prompt(state)
        messages = [{"role": "system", "content": prompt}]
        game = Game(state, messages)
        # HTTP remembers nothing between requests: the id is how the next one
        # finds this game. Random, so nobody can guess another player's game
        game_id = str(uuid.uuid4())
        games[game_id] = game
        return {"game_id": game_id, **view(game)}

    @app.get("/games/{game_id}")
    def get_game(game_id: str) -> dict:
        return view(find_game(game_id))

    @app.post("/games/{game_id}/actions")
    def act(game_id: str, body: Action) -> dict:
        game = find_game(game_id)
        # Ollama not running: a 503 ("try again later"), not a 500, and the game
        # put back as it was, so sending the action again is safe. Without the
        # snapshot, the player's message was already in the history, and a
        # retry would have added it twice
        before = snapshot(game)
        try:
            return play(game, body.text)
        except ConnectionError:  # what the ollama package raises
            games[game_id] = before
            raise HTTPException(status_code=503, detail=LLM_UNAVAILABLE)

    def play(game: Game, text: str) -> dict:
        """One action in a game: a rules question, or one round of play."""
        state = game.state
        # A finished game takes no more actions
        if state.player.hp == 0:
            raise HTTPException(status_code=409, detail="This game is over")

        # Out of character: answered on the side. No round passes, nobody acts,
        # and the story's history isn't touched
        if is_rule_question(text):
            reply, _ = answer_rule_question(state, strip_rule_prefix(text), chat, rng=rng)
            state.events.append(Narration(reply, about="rules"))
            return view(game)

        # In character: one round, exactly as in the terminal
        game.messages.append({"role": "user", "content": text})
        run_round(state, game.messages, chat, rng=rng, enemy_chat=enemy_chat,
                  judge_chat=judge_chat)

        # Then open the player's next turn now: enemies faster than the player
        # act before the player is asked again, so this response already shows
        # them, and the next message answers a situation the player has seen
        if state.in_combat and state.player.hp > 0:
            start_player_turn(state, game.messages, chat, rng=rng, enemy_chat=enemy_chat)
        return view(game)

    return app
