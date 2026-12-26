"""Measure how often the AI DM's story disagrees with the game's numbers.

Runs the same scripted fight under several setups and prints a comparison table.
Run from the project folder (Ollama must be running):

    python -m evals.narration_eval
    python -m evals.narration_eval --rounds 10 --only baseline
    python -m evals.narration_eval --only qwen3 --lang zh
    python -m evals.narration_eval --only qwen3 --judge keywords   (the old, free judge)

The enemy narration is judged by an LLM by default: on 286 labelled
narrations (52 of them by hand) it never confused a hit with a miss, where
the keyword judge did 23 times
(python -m evals.judge_eval).

Every round is also saved to evals/results/ so you can read the stories yourself.
"""
import argparse
import json
import random
import time
from datetime import datetime
from pathlib import Path

from dnd_ai.agent.llm import make_ollama_chat
from dnd_ai.agent.round import run_round
from dnd_ai.agent.scene import SYSTEM_PROMPT, new_game
from evals.llm_judge import llm_says, verdict as story_verdict
from evals.scoring import (
    copies_condition_label,
    copies_game_text,
    opening,
    judge_enemy_narration,
    looks_like_fake_tool_call,
    mentions_mechanics,
    mentions_numbers,
)

# (name, model, focused_narration, retry_fake_calls, narrator temperature or None)
CONFIGS = [
    ("baseline", "qwen2.5:7b", False, False, None),
    ("A: focused narration", "qwen2.5:7b", True, False, None),
    ("A+B: + fake-call retry", "qwen2.5:7b", True, True, None),
    ("A+B+C: qwen3:8b", "qwen3:8b", True, True, None),
    # Same as above, but the enemy-turn narrator runs warmer for more varied wording
    ("D: qwen3:8b, narrator 0.8", "qwen3:8b", True, True, 0.8),
]

# (what the player types, whether it should use the attack tool)
ACTIONS = [
    ("I attack the goblin with my sword.", True),
    ("I slash at the goblin's legs.", True),
    ("I step back and watch the goblin carefully.", False),
    ("I stab at the goblin.", True),
]

# The same fight in Chinese: the story must stay in the world in either language
ACTIONS_ZH = [
    ("我挥剑砍向哥布林。", True),
    ("我朝哥布林的腿砍去。", True),
    ("我后退一步，仔细观察哥布林。", False),
    ("我用短剑刺向哥布林。", True),
]

RESULTS_DIR = Path("evals/results")


def run_config(name, model, focused, retry, narrator_temp, rounds, seed, out, actions=ACTIONS,
               judge="llm"):
    """Play `rounds` rounds of combat with one setup and return its counts."""
    chat = make_ollama_chat(model)
    narrator = make_ollama_chat(model, temperature=narrator_temp) if narrator_temp else None
    # The judge always runs at temperature 0: same story, same verdict
    judge_chat = make_ollama_chat(temperature=0) if judge == "llm" else None
    # Lots of HP on both sides, so the fight lasts every round
    state = new_game(player_hp=200, goblin_hp=500)
    state.in_combat = True
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    rng = random.Random(seed)

    counts = {"correct": 0, "wrong": 0, "unclear": 0, "fake_calls": 0,
              "numbers": 0, "copied": 0, "attacks_expected": 0, "attacks_used": 0,
              "texts": 0, "mechanics": 0, "labels": 0, "repeats": 0}
    openings = set()  # how earlier enemy narrations started

    for i in range(rounds):
        action, expects_attack = actions[i % len(actions)]
        messages.append({"role": "user", "content": action})
        start = len(messages)
        result = run_round(state, messages, chat, rng=rng,
                           focused_narration=focused, retry_fake_calls=retry,
                           narrator_chat=narrator)
        new = messages[start:]

        # Player turn: did the attack go through a real tool?
        used_attack = any(m["role"] == "tool" and m.get("tool_name") == "attack"
                          for m in new)
        if expects_attack:
            counts["attacks_expected"] += 1
            counts["attacks_used"] += used_attack
        fake = looks_like_fake_tool_call(result.player_reply)
        counts["fake_calls"] += fake

        # Every story text the player reads: does it stay in the world?
        for story in (result.player_reply, result.enemy_reply):
            if story:
                counts["texts"] += 1
                counts["mechanics"] += mentions_mechanics(story)
                counts["labels"] += copies_condition_label(story)

        # Enemy turn: does the story match what the code decided?
        event = next((m["content"] for m in reversed(new)
                      if m["role"] == "system" and m["content"].startswith("Enemy turn")),
                     "")
        verdict = None
        if result.enemy_reply is not None:
            event_hit = " HITS " in event
            if judge_chat is not None:
                verdict = story_verdict(llm_says(result.enemy_reply, judge_chat), event_hit)
            else:
                verdict = judge_enemy_narration(event_hit, result.enemy_reply)
            counts[verdict] += 1
            counts["numbers"] += mentions_numbers(result.enemy_reply)
            counts["copied"] += copies_game_text(result.enemy_reply)
            start_words = opening(result.enemy_reply)
            counts["repeats"] += start_words in openings
            openings.add(start_words)

        out.write(json.dumps({
            "config": name, "round": i + 1, "action": action,
            "player_reply": result.player_reply, "used_attack_tool": used_attack,
            "fake_tool_call": fake, "event": event,
            "enemy_reply": result.enemy_reply, "verdict": verdict,
        }) + "\n")
        print(f"  round {i + 1}/{rounds}: {verdict}", flush=True)

    return counts


def pct(part, whole):
    return f"{100 * part / whole:.0f}%" if whole else "-"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--only", default="", help="run configs whose name contains this")
    parser.add_argument("--judge", choices=["llm", "keywords"], default="llm",
                        help="who decides whether a story matches the outcome")
    parser.add_argument("--lang", choices=["en", "zh"], default="en",
                        help="the language the player writes in")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"narration-{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    rows = []
    with path.open("w", encoding="utf-8") as out:
        for name, model, focused, retry, narrator_temp in CONFIGS:
            if args.only and args.only not in name:
                continue
            print(f"\n== {name} ({model})")
            began = time.time()
            try:
                counts = run_config(name, model, focused, retry, narrator_temp,
                                    args.rounds, args.seed,
                                    out, ACTIONS_ZH if args.lang == "zh" else ACTIONS,
                                    judge=args.judge)
            except Exception as error:  # e.g. the model is not pulled yet
                print(f"  skipped: {error}")
                continue
            rows.append((name, counts, time.time() - began))

    print("\n| Setup | Story matches | Wrong | Unclear | Fake tool calls "
          "| Numbers in story | Copied game text | Mechanics talk | Wound labels "
          "| Repeated openings | Attacks via tool | Time |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, c, seconds in rows:
        narrated = c["correct"] + c["wrong"] + c["unclear"]
        print(f"| {name} | {pct(c['correct'], narrated)} | {pct(c['wrong'], narrated)} "
              f"| {pct(c['unclear'], narrated)} | {c['fake_calls']} "
              f"| {pct(c['numbers'], narrated)} | {pct(c['copied'], narrated)} "
              f"| {pct(c['mechanics'], c['texts'])} | {pct(c['labels'], c['texts'])} "
              f"| {pct(c['repeats'], narrated)} "
              f"| {pct(c['attacks_used'], c['attacks_expected'])} | {seconds:.0f}s |")
    print(f"\nTranscripts saved to {path}")


if __name__ == "__main__":
    main()
