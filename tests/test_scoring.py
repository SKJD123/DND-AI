import pytest

from evals.scoring import (
    copies_game_text,
    judge_enemy_narration,
    looks_like_fake_tool_call,
    mentions_numbers,
)


# Each line is (the code said it hit, the story, the expected verdict)
@pytest.mark.parametrize(
    "event_hit, narration, expected",
    [
        (True, "The goblin's blade slashes your shoulder.", "correct"),
        (True, "The goblin swings wide and misses you.", "wrong"),
        (True, "The goblin growls and readies itself.", "unclear"),
        (False, "You sidestep the goblin's clumsy thrust.", "correct"),
        (False, "The goblin fails to hit you.", "correct"),
        (False, "The goblin's blade cuts into your arm.", "wrong"),
        (False, "The goblin snarls at you.", "unclear"),
    ],
)
def test_judge_enemy_narration(event_hit, narration, expected):
    assert judge_enemy_narration(event_hit, narration) == expected


# These are the real fake calls from your play session, plus normal stories
@pytest.mark.parametrize(
    "text, expected",
    [
        ('-roll_check skill="stealth" dc="10" - Goblin notices you.', True),
        ("Goblin notices you as you sneak by. Start combat.", True),
        ("attack(target=Goblin)", True),
        ("You attack the goblin and your blade finds its mark.", False),
        ("You creep past the sleeping guard.", False),
    ],
)
def test_looks_like_fake_tool_call(text, expected):
    assert looks_like_fake_tool_call(text) is expected


def test_mentions_numbers():
    assert mentions_numbers("It hits you for 6 damage.") is True
    assert mentions_numbers("It hits you hard.") is False


# Repeating the code's capitalised wording is copying, not storytelling
def test_copies_game_text():
    assert copies_game_text("Rogue HITS Goblin for 6 damage.") is True
    assert copies_game_text("Your blade bites deep.") is False
