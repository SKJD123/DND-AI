"""Measure how often the AI DM's story disagrees with the game's numbers.

Runs the same scripted fight under several setups and prints a comparison table.
Run from the project folder (Ollama must be running):

    python -m evals.narration_eval
    python -m evals.narration_eval --rounds 10 --only baseline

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
from evals.scoring import (
    copies_game_text,
    judge_enemy_narration,
    looks_like_fake_tool_call,
    mentions_numbers,
)

# (name, model, focused_narration, retry_fake_calls)
CONFIGS = [
    ("baseline", "qwen2.5:7b", False, False),
    ("A: focused narration", "qwen2.5:7b", True, False),
    ("A+B: + fake-call retry", "qwen2.5:7b", True, True),
    ("A+B+C: qwen3:8b", "qwen3:8b", True, True),
]

# (what the player types, whether it should use the attack tool)
ACTIONS = [
    ("I attack the goblin with my sword.", True),
    ("I slash at the goblin's legs.", True),
    ("I step back and watch the goblin carefully.", False),
    ("I stab at the goblin.", True),
]

RESULTS_DIR = Path("evals/results")


def run_config(name, model, focused, retry, rounds, seed, out):
    """Play `rounds` rounds of combat with one setup and return its counts."""
    chat = make_ollama_chat(model)
    # Lots of HP on both sides, so the fight lasts every round
    state = new_game(player_hp=200, goblin_hp=500)
    state.in_combat = True
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    rng = random.Random(seed)

    counts = {"correct": 0, "wrong": 0, "unclear": 0, "fake_calls": 0,
              "numbers": 0, "copied": 0, "attacks_expected": 0, "attacks_used": 0}

    for i in range(rounds):
        action, expects_attack = ACTIONS[i % len(ACTIONS)]
        messages.append({"role": "user", "content": action})
        start = len(messages)
        result = run_round(state, messages, chat, rng=rng,
                           focused_narration=focused, retry_fake_calls=retry)
        new = messages[start:]

        # Player turn: did the attack go through a real tool?
        used_attack = any(m["role"] == "tool" and m.get("tool_name") == "attack"
                          for m in new)
        if expects_attack:
            counts["attacks_expected"] += 1
            counts["attacks_used"] += used_attack
        fake = looks_like_fake_tool_call(result.player_reply)
        counts["fake_calls"] += fake

        # Enemy turn: does the story match what the code decided?
        event = next((m["content"] for m in reversed(new)
                      if m["role"] == "system" and m["content"].startswith("Enemy turn")),
                     "")
        verdict = None
        if result.enemy_reply is not None:
            verdict = judge_enemy_narration(" HITS " in event, result.enemy_reply)
            counts[verdict] += 1
            counts["numbers"] += mentions_numbers(result.enemy_reply)
            counts["copied"] += copies_game_text(result.enemy_reply)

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
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"narration-{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    rows = []
    with path.open("w", encoding="utf-8") as out:
        for name, model, focused, retry in CONFIGS:
            if args.only and args.only not in name:
                continue
            print(f"\n== {name} ({model})")
            began = time.time()
            try:
                counts = run_config(name, model, focused, retry,
                                    args.rounds, args.seed, out)
            except Exception as error:  # e.g. the model is not pulled yet
                print(f"  skipped: {error}")
                continue
            rows.append((name, counts, time.time() - began))

    print("\n| Setup | Story matches | Wrong | Unclear | Fake tool calls "
          "| Numbers in story | Copied game text | Attacks via tool | Time |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, c, seconds in rows:
        narrated = c["correct"] + c["wrong"] + c["unclear"]
        print(f"| {name} | {pct(c['correct'], narrated)} | {pct(c['wrong'], narrated)} "
              f"| {pct(c['unclear'], narrated)} | {c['fake_calls']} "
              f"| {pct(c['numbers'], narrated)} | {pct(c['copied'], narrated)} "
              f"| {pct(c['attacks_used'], c['attacks_expected'])} | {seconds:.0f}s |")
    print(f"\nTranscripts saved to {path}")


if __name__ == "__main__":
    main()
