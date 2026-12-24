"""Collect every enemy narration the eval has produced into a set to label.

Each narration gets the outcome the code decided (hit or miss). Where the
keyword judge agrees with that outcome, the narration is labelled with it
automatically - except a random spot-check sample, so we learn whether those
automatic labels can be trusted. Everything else needs a person to read it.

    python -m evals.build_judge_set      (then: python -m evals.label_narrations)

The labels are human work, so evals/judge_labels.jsonl is committed.
"""
import glob
import json
import random
import re
from pathlib import Path

from evals.scoring import judge_enemy_narration

LABELS_PATH = Path("evals/judge_labels.jsonl")
SPOT_CHECKS = 12  # automatic labels a person checks anyway
SEED = 7


def main():
    old = {}
    if LABELS_PATH.exists():  # never throw away labels a person already gave
        for row in map(json.loads, LABELS_PATH.read_text(encoding="utf-8").splitlines()):
            old[row["narration"]] = row

    rows, seen = [], set()
    for path in sorted(glob.glob("evals/results/narration-*.jsonl")):
        for record in map(json.loads, Path(path).read_text(encoding="utf-8").splitlines()):
            narration = record.get("enemy_reply")
            if not narration or narration in seen:
                continue
            seen.add(narration)
            event = "hit" if " HITS " in record["event"] else "miss"
            agrees = judge_enemy_narration(event == "hit", narration) == "correct"
            rows.append({
                "id": f"n{len(rows) + 1:03d}",
                "lang": "zh" if re.search(r"[\u4e00-\u9fff]", narration) else "en",
                "event": event,
                "narration": narration,
                "label": event if agrees else None,
                "source": "auto" if agrees else "person",
            })

    # Some automatic labels go to a person too: a sample tells us if "auto" is safe
    auto = [row for row in rows if row["source"] == "auto"]
    for row in random.Random(SEED).sample(auto, min(SPOT_CHECKS, len(auto))):
        row["label"], row["source"] = None, "spot-check"

    for row in rows:  # keep earlier human answers
        if row["narration"] in old and old[row["narration"]]["source"] != "auto":
            row["label"], row["source"] = old[row["narration"]]["label"], old[row["narration"]]["source"]

    LABELS_PATH.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                           encoding="utf-8")
    todo = sum(r["label"] is None for r in rows)
    print(f"{len(rows)} narrations -> {LABELS_PATH}; {todo} need a person to label them")


if __name__ == "__main__":
    main()
