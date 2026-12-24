"""Label narrations by hand: what does each one SAY happened to the player?

Read only the story, not the code's outcome, and answer:
    h = the player is hit / hurt
    m = the attack misses / the player is unharmed
    u = can't tell from the story
    s = skip for now        q = save and quit

Only the ENEMY's attack on YOU counts. A story about your own attack on the
goblin ("your stab hits it") says nothing about what happened to you: u.

    python -m evals.label_narrations
    python -m evals.label_narrations --ids n004-n020 n031   (label these again)
"""
import argparse
import json

from evals.build_judge_set import LABELS_PATH

KEYS = {"h": "hit", "m": "miss", "u": "unclear"}

GUIDE = ("Only the enemy's attack on YOU counts. A story about your own attack "
         "on the goblin says nothing about you: u.")


def expand_ids(specs: list[str]) -> set[str]:
    """ ["n004-n006", "n010"] -> {"n004", "n005", "n006", "n010"} """
    ids = set()
    for spec in specs:
        first, _, last = spec.partition("-")
        if not last:
            ids.add(first)
            continue
        for number in range(int(first[1:]), int(last[1:]) + 1):
            ids.add(f"n{number:03d}")
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", nargs="*", default=[], help="label these again, e.g. n004-n020")
    args = parser.parse_args()

    rows = [json.loads(line) for line in LABELS_PATH.read_text(encoding="utf-8").splitlines()]
    again = expand_ids(args.ids)
    for row in rows:
        if row["id"] in again:  # a person looks again; it's their label from now on
            row["label"], row["source"] = None, "person"
    todo = [row for row in rows if row["label"] is None]
    print(GUIDE)
    print(f"{len(todo)} to label. h = hit, m = miss, u = unclear, s = skip, q = quit\n")

    for number, row in enumerate(todo, start=1):
        print(f"[{number}/{len(todo)}] {row['narration']}")
        answer = ""
        while answer not in ("h", "m", "u", "s", "q"):
            answer = input("  h/m/u/s/q > ").strip().lower()
        if answer == "q":
            break
        if answer != "s":
            row["label"] = KEYS[answer]
            # Save after every answer, so quitting or a crash loses nothing
            LABELS_PATH.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                   encoding="utf-8")
        print()

    left = sum(row["label"] is None for row in rows)
    print(f"Saved. {left} still unlabelled.")


if __name__ == "__main__":
    main()
