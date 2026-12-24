import json
import sqlite3
from dataclasses import asdict

from dnd_ai.rules.character import Character


def connect(path: str = "dnd.db") -> sqlite3.Connection:
    """Open the database and create the characters table if needed.

    Use ":memory:" for a temporary database in tests.
    """
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS characters ("
        "name TEXT PRIMARY KEY, "
        "data TEXT NOT NULL)"
    )
    return conn


def character_to_json(character: Character) -> str:
    """Turn a character into a JSON string."""
    data = asdict(character)

    # JSON has no sets; sorting keeps the saved text stable
    data["skills"] = sorted(data["skills"])
    return json.dumps(data)


def character_from_json(text: str) -> Character:
    """Turn a JSON string back into a character."""
    data = json.loads(text)

    # Undo the set-to-list conversion from character_to_json
    data["skills"] = set(data["skills"])
    # JSON keys are always strings: {"1": 2} must become {1: 2} again
    data["spell_slots"] = {int(level): left for level, left in data.get("spell_slots", {}).items()}
    return Character(**data)


def save_character(conn: sqlite3.Connection, character: Character) -> None:
    """Save a character, replacing any saved character with the same name."""
    # Values go in through ? placeholders, never into the SQL string
    data = character_to_json(character)
    conn.execute(
        "INSERT OR REPLACE INTO characters (name, data) VALUES (?, ?)",
        (character.name, data),
    )
    conn.commit()


def load_character(conn: sqlite3.Connection, name: str) -> Character:
    """Load a saved character by name."""
    row = conn.execute(
        "SELECT data FROM characters WHERE name = ?", (name,)
    ).fetchone()

    # fetchone() returns None when nothing matches
    if row is None:
        raise ValueError(f"No saved character named {name}")

    return character_from_json(row[0])
