import pytest
from dnd_ai.db.store import (
    character_from_json,
    character_to_json,
    connect,
    load_character,
    save_character,
)
from dnd_ai.rules.character import Character
from dnd_ai.rules.health import take_damage


def make_rogue():
    return Character(
        "Rogue", {"dex": 16, "str": 9}, skills={"stealth", "perception"},
        armor_class=14, max_hp=10, hp=7,
    )


# Turning a character into JSON and back gives the same character
def test_json_round_trip():
    rogue = make_rogue()
    assert character_from_json(character_to_json(rogue)) == rogue


# Saving and then loading gives the same character
def test_save_then_load_returns_same_character():
    rogue = make_rogue()
    conn = connect(":memory:")
    save_character(conn, rogue)
    assert rogue == load_character(conn, "Rogue")


# Saving again replaces the old HP
def test_saving_again_overwrites_hp():
    rogue = make_rogue()
    conn = connect(":memory:")
    save_character(conn, rogue)
    take_damage(rogue, 5)
    save_character(conn, rogue)
    character = load_character(conn, "Rogue")
    assert character.hp == 2


# Loading a name that was never saved is rejected
def test_load_unknown_name_raises_error():
    conn = connect(":memory:")
    with pytest.raises(ValueError):
        load_character(conn, "Rogue")


# ? placeholders handle quotes that would break a hand-built SQL string
def test_name_with_quote_saves_and_loads():
    character = make_rogue()
    character.name = "O'Brien"
    conn = connect(":memory:")
    save_character(conn, character)
    assert character == load_character(conn, "O'Brien")
