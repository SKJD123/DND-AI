"""Score both judges against the human labels in evals/judge_labels.jsonl.

    python -m evals.judge_eval

Ollama must be running; the LLM judge reads every labelled narration once.
"""
import json
import time
from datetime import datetime

from dnd_ai.agent.llm import make_ollama_chat
from evals.build_judge_set import LABELS_PATH
from evals.narration_eval import RESULTS_DIR
from evals.llm_judge import LABELS, confusion, dangerous, keyword_says, llm_says


def matrix(pairs: list[tuple[str, str]]) -> str:
    """The confusion matrix as a table: rows = human label, columns = judge."""
    counts = confusion(pairs)
    lines = ["label \\ judge" + "".join(f"{j:>9}" for j in LABELS)]
    for label in LABELS:
        lines.append(f"{label:<13}" + "".join(f"{counts.get((label, j), 0):>9}" for j in LABELS))
    return "\n".join(lines)


def main():
    rows = [json.loads(line) for line in LABELS_PATH.read_text(encoding="utf-8").splitlines()]
    labelled = [row for row in rows if row["label"] is not None]
    by_person = [row for row in labelled if row["source"] != "auto"]
    print(f"{len(labelled)} labelled narrations ({len(by_person)} by a person)\n")

    # How far can the automatic labels be trusted? The spot-check tells us
    spot = [row for row in labelled if row["source"] == "spot-check"]
    if spot:
        agree = sum(row["label"] == row["event"] for row in spot)
        print(f"Spot-check: a person agreed with the automatic label {agree}/{len(spot)} times\n")

    chat = make_ollama_chat(temperature=0)  # a judge should give the same answer every time
    judges = {"keywords": lambda text: keyword_says(text),
              "LLM (qwen3:8b)": lambda text: llm_says(text, chat)}

    results = {}
    for name, judge in judges.items():
        start = time.perf_counter()
        pairs = [(row["label"], judge(row["narration"])) for row in labelled]
        seconds = time.perf_counter() - start
        results[name] = pairs
        right = sum(label == judged for label, judged in pairs)
        hard = [(label, judged) for row, (label, judged) in zip(labelled, pairs)
                if row["source"] != "auto"]
        hard_right = sum(label == judged for label, judged in hard)
        print(f"== {name}: {right}/{len(pairs)} right ({100 * right / len(pairs):.0f}%), "
              f"on the hard ones {hard_right}/{len(hard)}, "
              f"dangerous mistakes {dangerous(pairs)}, {seconds:.1f}s")
        print(matrix(pairs) + "\n")

    # Where the two judges disagree: the most useful narrations to read
    print("Disagreements (id | label | keywords | LLM):")
    keyword_pairs, llm_pairs = results.values()
    for row, (label, by_words), (_, by_llm) in zip(labelled, keyword_pairs, llm_pairs):
        if by_words != by_llm:
            print(f"  {row['id']} | {label:<8}| {by_words:<8}| {by_llm:<8}| {row['narration'][:80]}")

    # Keep every verdict, so changed labels can be re-scored without the LLM
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"judge-{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for row, (_, by_words), (_, by_llm) in zip(labelled, keyword_pairs, llm_pairs):
            f.write(json.dumps({"id": row["id"], "label": row["label"], "keywords": by_words,
                                "llm": by_llm}, ensure_ascii=False) + "\n")
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
