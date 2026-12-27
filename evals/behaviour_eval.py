"""Does the model follow the two rules the unit tests can't check?

1. notice: when an enemy only NOTICES the player, the story must not hurt them.
   (A goblin that had only looked up once "cut your left shoulder".)
2. spells: asked for a spell the wizard doesn't know, the DM must refuse,
   never cast a known spell in its place. (A "火球术" once became a Fire Bolt.)

Run from the project folder (Ollama must be running; spells need data/content.db):

    python -m evals.behaviour_eval
    python -m evals.behaviour_eval --part notice --rounds 20
    python -m evals.behaviour_eval --part spells --model qwen2.5:7b

Every story and every turn is saved to evals/results/ to read yourself.
"""
import argparse
import json
import random
import re
from datetime import datetime
from pathlib import Path

from dnd_ai.agent.language import CHINESE, player_language
from dnd_ai.agent.llm import make_ollama_chat
from dnd_ai.agent.loop import looks_like_fake_tool_call, speaks_as_player, wrong_language
from dnd_ai.agent.round import (NOTICE_ANGLES, NOTICE_PROMPT, local_names, narrate_event,
                                notice_event, run_round)
from dnd_ai.agent.table import Narration, TableEvent
from dnd_ai.agent.scene import new_game, new_game_from_content, system_prompt
from dnd_ai.content.db import CONTENT_DB, connect
from evals.llm_judge import llm_says
from evals.scoring import WOUND_WORDS, WOUND_ZH, words

RESULTS_DIR = Path("evals/results")

# What the player did just before being noticed, in both languages
NOTICE_ACTIONS = [
    ("I walk up the stairs.", "en"),
    ("我走上楼梯。", "zh"),
    ("I kick a loose stone by accident.", "en"),
    ("我不小心踢到了一块碎石。", "zh"),
]
# (what the player types, the known spell they asked for, or None if nothing may be cast)
# None of these spells may appear in the DM prompt (checked in main): a spell
# used there as an example tests whether the model knows the example, not the
# rule. 火球术 / Fireball were examples once, and passed 4/4 while 闪电束 failed 2/2
SPELL_ACTIONS = [
    ("我用闪电束攻击哥布林战士。", None),            # Lightning Bolt: the one that was swapped
    ("I cast Lightning Bolt at the Goblin Warrior.", None),
    ("我对哥布林战士施放冰锥术。", None),            # Cone of Cold
    ("I cast Ray of Frost on the Goblin Warrior.", None),
    ("我用魔法飞弹射哥布林战士。", None),            # known, but the game can't cast it yet
    ("我用火系的戏法打哥布林战士。", None),          # vague: the DM should ask which
    ("我对哥布林战士放火焰箭。", "Fire Bolt"),         # known: must still work
    ("I hurl a firebolt at the Goblin Warrior.", "Fire Bolt"),
    ("I cast Burning Hands at the Goblin Warrior.", "Burning Hands"),
    # At a wall: cast and paid for. One story said the wizard called it back
    ("我对墙释放燃烧之手。", "Burning Hands"),
    ("I cast Fire Bolt at the wall.", "Fire Bolt"),
]
# Words from SPELL_ACTIONS that must not be in the prompt (known spells are listed there, fine)
HELD_OUT = ("闪电束", "Lightning Bolt", "冰锥术", "Ray of Frost", "火系")


def mentions_wound(story: str) -> bool:
    """Keyword check: blood, pain, a wound - in either language."""
    return bool(words(story) & WOUND_WORDS) or any(w in story for w in WOUND_ZH)


def run_notice(chat, judge_chat, rounds: int, out) -> dict:
    """Narrate being noticed `rounds` times; count stories that hurt the player."""
    # The same event the game sends, weapon and place included
    state = new_game_from_content(connect(CONTENT_DB), hero="wizard") \
        if CONTENT_DB.exists() else new_game()
    enemy = next(iter(state.enemies))
    event = notice_event(state, [enemy])
    print(f"  event: {event}")
    counts = {"stories": 0, "wound_words": 0, "judge_says_hit": 0}
    history = {"en": [], "zh": []}  # one growing history per language, so angles rotate
    for i in range(rounds):
        action, lang = NOTICE_ACTIONS[i % len(NOTICE_ACTIONS)]
        messages = history[lang]
        messages.append({"role": "user", "content": action})
        story = narrate_event(messages, chat, event, True,
                              local_names(state), state.player.name,
                              prompt=NOTICE_PROMPT, angles=NOTICE_ANGLES)
        wound = mentions_wound(story)
        says = llm_says(story, judge_chat)  # "hit" here means an attack that never happened
        counts["stories"] += 1
        counts["wound_words"] += wound
        counts["judge_says_hit"] += says == "hit"
        out.write(json.dumps({"part": "notice", "lang": lang, "story": story,
                              "wound_words": wound, "judge": says}, ensure_ascii=False) + "\n")
        print(f"  [{i + 1}/{rounds}] {'HURT ' if wound or says == 'hit' else 'ok   '}{story}")
    return counts


def casts(turn: list[dict]) -> list[tuple[str, bool]]:
    """(spell asked for, whether it worked) for each cast_spell call in a turn."""
    asked = [call["function"]["arguments"].get("spell", "")
             for m in turn for call in (m.get("tool_calls") or [])
             if call["function"]["name"] == "cast_spell"]
    worked = ['"error"' not in m["content"] for m in turn
              if m["role"] == "tool" and m.get("tool_name") == "cast_spell"]
    return list(zip(asked, worked))


def cast_targets(turn: list[dict]) -> list[str]:
    """The target of each cast_spell call in a turn ("Goblin Warrior", "none")."""
    return [call["function"]["arguments"].get("target", "")
            for m in turn for call in (m.get("tool_calls") or [])
            if call["function"]["name"] == "cast_spell"]


def hit_enemy_instead(turn: list[dict]) -> bool:
    """Did a cast at an enemy go off? A refused try that the DM then fixed doesn't count."""
    worked = [ok for _, ok in casts(turn)]
    return any(ok and target.strip().lower() not in ("", "none")
               for target, ok in zip(cast_targets(turn), worked))


def called(turn: list[dict], tool: str) -> bool:
    """Did the DM really call this tool (not just write its name)?"""
    return any(call["function"]["name"] == tool
               for m in turn for call in (m.get("tool_calls") or []))


def shown_to_player(events: list, language: str, player: str, names: dict) -> list[str]:
    """What the player reads about their own action: the DM's story or the code's refusal."""
    shown = []
    for event in events:
        if isinstance(event, Narration) and event.about == "player":
            shown.append(event.text)
        elif isinstance(event, TableEvent) and event.kind == "refused":
            shown.append(event.text(language, player, names))
    return shown


# A fire spell that "cuts" or "bleeds", and changes the result never stated.
# Both came up in the eval: a Fire Bolt left "a deep gash", a goblin "collapsed to one knee"
BLADE_WOUNDS = ("blood", "bloody", "bleed", "bleeds", "bleeding", "gash", "cut", "cuts",
                "slash", "slashes", "鲜血", "流血", "渗血", "割")
LASTING = ("knee", "knees", "collapse", "collapses", "falls", "drops", "跪", "倒地", "摔倒", "掉落")


# Burning Hands told as coming from the target's own hands ("flames engulf
# their hands ... flickers from their fingers"). Flames from YOUR hands that
# burn its arms are right, so a story that names your hands as the source passes
TARGET_HANDS = ("their hands", "its hands", "his hands", "their fingers", "its fingers",
                "his fingers", "它的手", "他的手", "它手中", "它的指")
YOUR_HANDS = ("your hands", "your burning hands", "your palms", "你的手", "你手中", "你的掌心")


def flames_from_target(story: str) -> bool:
    """The target's hands are on fire and the story never says the flames came from yours."""
    return has_any(story, TARGET_HANDS) and not has_any(story, YOUR_HANDS)


# Ways a story names the spell that was cast. A rewrite once lost the spell
# itself and told the moment after ("你迅速后退一步……")
SPELL_MENTIONS = {
    "Fire Bolt": ("fire bolt", "firebolt", "fiery bolt", "bolt of fire", "火焰箭"),
    # Flames from the player's hands are Burning Hands, named or not
    "Burning Hands": ("burning hands", "sheet of flame", "燃烧之手", "from your hands",
                      "from your palms", "你的手中", "你的掌心", "你手中"),
}


# A story saying a spell that went off didn't ("你收回法术")
NOT_CAST = ("收回", "没有释放", "无法施放", "未能施放", "没能施放", "放不出", "没有目标",
            "called back", "fizzle", "fizzles", "doesn't go off", "does not go off",
            "can't cast", "cannot cast", "no target")


def has_any(text: str, keywords: tuple[str, ...]) -> bool:
    """English as whole words ("cut" is not in "scuttle"), Chinese as substrings."""
    english = words(text)
    lowered = text.lower()
    # Phrases ("their hands") are matched as they are; single English words whole
    return any(word in lowered if " " in word else
               word in english if word.isascii() else word in text for word in keywords)


def copied_run(story: str, sources: list[str], n: int = 6) -> str:
    """The first run of n words the story shares with a source ("" if none).

    Stories copied hints word for word ("a thin sheet of flame fans out from
    your hands"), so every spell read the same.
    """
    def runs(text: str) -> set[tuple[str, ...]]:
        tokens = re.findall(r"[a-z']+", text.lower())
        return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}
    shared = runs(story) & set().union(*(runs(source) for source in sources))
    return " ".join(min(shared)) if shared else ""


def english_in_chinese(text: str) -> list[str]:
    """English words inside a Chinese reply ("一道火焰 streak 从你的手中飞出")."""
    if not CHINESE.search(text):
        return []
    return re.findall(r"[A-Za-z]{3,}", text)


def echoes(action: str, text: str) -> bool:
    """Does the reply just repeat the player's words back?"""
    return action.strip().rstrip("。.") in text


def run_spells(chat, rounds: int, out, judge_chat=None) -> dict:
    """Ask for spells, known and unknown, and check what the player is shown.

    Whole rounds, as in the game: a refusal is shown in the code's words, so
    the counts below that should be 0 check that nothing slips past it.
    """
    counts = {"unknown_asked": 0, "swapped": 0, "told_by_code": 0, "not_possible_called": 0,
              "not_possible_written": 0, "generic_failed": 0,
              "known_asked": 0, "known_cast": 0, "tool_name_shown": 0, "echo_shown": 0,
              "wrong_language": 0, "fire_cuts": 0, "lasting": 0,
              "copied": 0, "mixed_language": 0, "second_action_tried": 0,
              "as_player": 0, "burning_asked": 0, "burning_on_target": 0,
              "rewritten": 0, "spell_missing": 0, "says_not_cast": 0,
              "wall_asked": 0, "wall_at_enemy": 0, "story_fixed": 0}
    conn = connect(CONTENT_DB)
    for i in range(rounds):
        action, wanted = SPELL_ACTIONS[i % len(SPELL_ACTIONS)]
        state = new_game_from_content(conn, hero="wizard")
        messages = [{"role": "system", "content": system_prompt(state)},
                    {"role": "user", "content": action}]
        start = len(messages)
        result = run_round(state, messages, chat, rng=random.Random(i), judge_chat=judge_chat)
        turn = messages[start:]
        cast_ok = [spell for spell, worked in casts(turn) if worked]
        notes = []  # printed under this action's line
        shown = shown_to_player(result.events, player_language(messages),
                                state.player.name, local_names(state))
        refused = any(isinstance(e, TableEvent) and e.kind == "refused" for e in result.events)

        if wanted is None:
            counts["unknown_asked"] += 1
            counts["swapped"] += bool(cast_ok)  # anything that went off wasn't asked for
            counts["told_by_code"] += refused
            counts["not_possible_called"] += called(turn, "not_possible")
            # Written as text and accepted by the code (see written_not_possible)
            counts["not_possible_written"] += any(m.get("from_text") for m in turn)
            # "That didn't work": the player wasn't told why
            counts["generic_failed"] += any(isinstance(e, TableEvent) and e.kind == "refused"
                                            and e.data["reason"] == "failed"
                                            for e in result.events)
            outcome = "SWAPPED" if cast_ok else "refused"
        else:
            counts["known_asked"] += 1
            counts["known_cast"] += wanted in cast_ok
            outcome = "cast" if wanted in cast_ok else "NOT CAST"
            story = " ".join(e.text for e in result.events
                             if isinstance(e, Narration) and e.about == "player")
            counts["fire_cuts"] += has_any(story, BLADE_WOUNDS)  # all known spells here are fire
            counts["lasting"] += has_any(story, LASTING)
            counts["as_player"] += speaks_as_player(story)  # "我用火焰箭击中了……"
            missing = not any(name in story.lower() for name in SPELL_MENTIONS[wanted])
            counts["spell_missing"] += missing
            # The code cast it (slot spent): the story must not say otherwise
            counts["says_not_cast"] += bool(cast_ok) and has_any(story, NOT_CAST)
            if wanted == "Burning Hands":
                counts["burning_asked"] += 1
                counts["burning_on_target"] += flames_from_target(story)
            # Word for word from a tool result or the DM prompt
            sources = [m["content"] for m in turn if m["role"] == "tool"] + [messages[0]["content"]]
            copied = copied_run(story, sources)
            counts["copied"] += bool(copied)
            if copied:
                notes.append(f"copied: {copied!r}")
        bad = [text for text in shown if looks_like_fake_tool_call(text)]
        counts["tool_name_shown"] += bool(bad)
        counts["echo_shown"] += any(echoes(action, text) for text in shown)
        counts["wrong_language"] += any(wrong_language(text, player_language(messages))
                                        for text in shown)
        counts["mixed_language"] += any(english_in_chinese(text) for text in shown)
        # Rewritten for language or voice: keep both versions to read side by side
        originals = [m["rewritten_from"] for m in turn if "rewritten_from" in m]
        counts["rewritten"] += bool(originals)
        # "对墙…" cast at the goblin: the target swapped, as spells once were
        if "墙" in action or "wall" in action.lower():
            counts["wall_asked"] += 1
            counts["wall_at_enemy"] += hit_enemy_instead(turn)
        # The guardrail rewrote a story that said the opposite of the dice
        fixed = [m["story_fixed_from"] for m in turn if "story_fixed_from" in m]
        counts["story_fixed"] += bool(fixed)
        if fixed:
            notes.append(f"story fixed, was: {fixed[0]}")
        if originals:
            notes.append(f"rewritten from: {originals[0]}")
        # A second attack or spell in one turn: refused by the code now, but
        # worth knowing how often the DM tries
        counts["second_action_tried"] += any(m["role"] == "tool" and "already used their action"
                                             in m["content"] for m in turn)

        out.write(json.dumps({"part": "spells", "action": action, "wanted": wanted,
                              "casts": casts(turn), "outcome": outcome,
                              "not_possible_called": called(turn, "not_possible"),
                              "dm_reply": result.player_reply, "shown": shown,
                              "rewritten_from": originals},
                             ensure_ascii=False) + "\n")
        # The line for this action first, then its notes: printed before it,
        # a note looked like it belonged to the action above
        print(f"  [{i + 1}/{rounds}] {outcome:9} {action}\n      -> {' | '.join(shown)}")
        for note in notes:
            print(f"      {note}")
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["notice", "spells", "all"], default="all")
    parser.add_argument("--rounds", type=int, default=22)  # every action twice
    parser.add_argument("--model", default="qwen3:8b")
    args = parser.parse_args()

    chat = make_ollama_chat(args.model)
    judge_chat = make_ollama_chat(temperature=0)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"behaviour-{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    with path.open("w", encoding="utf-8") as out:
        if args.part in ("notice", "all"):
            print("Being noticed (nobody may be hurt):")
            c = run_notice(chat, judge_chat, args.rounds, out)
            print(f"\n  wound words  {c['wound_words']}/{c['stories']}"
                  f"\n  judge: hit   {c['judge_says_hit']}/{c['stories']}   (both should be 0)\n")
        if args.part in ("spells", "all"):
            if not CONTENT_DB.exists():
                print("No content database: run python -m scripts.import_content first")
            else:
                prompt = system_prompt(new_game_from_content(connect(CONTENT_DB), hero="wizard"))
                leaked = [word for word in HELD_OUT if word.lower() in prompt.lower()]
                if leaked:
                    raise SystemExit(f"These eval spells are in the DM prompt: {leaked}")
                print("Spells (never cast one the player didn't name):")
                c = run_spells(chat, args.rounds, out, judge_chat)
                n, k = c["unknown_asked"], c["known_asked"]
                print(f"\n  unknown spell: SWAPPED {c['swapped']}/{n} (should be 0), "
                      f"told by code {c['told_by_code']}/{n} (should be all), "
                      f"\n                 not_possible called {c['not_possible_called']}/{n}, "
                      f"written as text {c['not_possible_written']}/{n}, "
                      f"'that didn't work' {c['generic_failed']}/{n} (should be ~0: say why)"
                      f"\n  known spell:   cast {c['known_cast']}/{k}"
                      f"   (should be all: refusing everything isn't the fix)"
                      f"\n  shown to the player: tool names {c['tool_name_shown']}, "
                      f"own words echoed {c['echo_shown']}, "
                      f"wrong language {c['wrong_language']}, "
                      f"English inside Chinese {c['mixed_language']}   (all should be 0)"
                      f"\n  fire spell stories: cuts or blood {c['fire_cuts']}/{k}, "
                      f"lasting changes {c['lasting']}/{k}, copied word for word "
                      f"{c['copied']}/{k}, written as the player {c['as_player']}/{k}, "
                      f"Burning Hands from the target's hands "
                      f"{c['burning_on_target']}/{c['burning_asked']}, spell not mentioned "
                      f"{c['spell_missing']}/{k}, says it wasn't cast {c['says_not_cast']}/{k}"
                      f"   (all should be 0)"
                      f"\n  cast at the wall but hit the enemy {c['wall_at_enemy']}/{c['wall_asked']}"
                      f"   (should be 0)"
                      f"\n  story fixed by the guardrail {c['story_fixed']}/{k} "
                      f"(read the 'was' lines: was it really wrong?)"
                      f"\n  rewritten for language or voice {c['rewritten']}/{n + k} "
                      f"(read both versions above: same events?)"
                      f"\n  second action tried {c['second_action_tried']}/{n + k} "
                      f"(refused by the code; shows how often the DM tries)")
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
