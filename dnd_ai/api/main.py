"""The real service: Ollama for the LLMs, the content database for the game.

Run from the project folder:  uvicorn dnd_ai.api.main:app
Then open http://127.0.0.1:8000/docs to try it in the browser.
"""
from dnd_ai.agent.llm import make_ollama_chat, ollama_chat
from dnd_ai.agent.scene import new_game_from_content
from dnd_ai.agent.state import GameState
from dnd_ai.api.app import create_app
from dnd_ai.content.db import CONTENT_DB, connect
from dnd_ai.rag.rulebook import load_rulebook


def new_state(hero: str) -> GameState:
    """A new watchtower game from the content database, with rules lookups if indexed.

    The connection is opened here, in the request's own thread: SQLite won't
    share one connection between threads.
    """
    state = new_game_from_content(connect(CONTENT_DB), hero=hero)
    try:
        state.rulebook = load_rulebook()
    except FileNotFoundError:
        pass  # no index built: rules questions say so
    return state


app = create_app(ollama_chat, new_state, enemy_chat=ollama_chat,
                 judge_chat=make_ollama_chat(temperature=0))
