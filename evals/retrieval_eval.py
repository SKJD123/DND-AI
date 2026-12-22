"""Measure how often search finds the right SRD chunk, in Chinese and English.

Every question in evals/retrieval_questions.jsonl names the heading(s) of the
chunk that answers it. Run from the project folder (Ollama must be running):

    python -m evals.retrieval_eval

Every question's results are also saved to evals/results/ to read later.
"""
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from dnd_ai.rag.embed import make_ollama_embed
from dnd_ai.rag.index import Hit, load_index, search
from evals.retrieval_scoring import first_hit_rank, hit_at_k, mean_reciprocal_rank
from scripts.ask import INDEX_DIR

QUESTIONS_PATH = Path("evals/retrieval_questions.jsonl")
RESULTS_DIR = Path("evals/results")
TOP_K = 10  # fetch 10 so a near miss (rank 6-10) shows up in the results

# Takes a question, returns hits best first. Swap this to compare methods.
Retriever = Callable[[str], list[Hit]]


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(row) for row in f if row.strip()]


def evaluate(questions: list[dict], retrieve: Retriever) -> list[dict]:
    """One row per question: its rank and what came back."""
    rows = []
    for q in questions:
        hits = retrieve(q["question"])
        paths = [h.chunk.path for h in hits]
        rows.append({
            **q,
            "rank": first_hit_rank(paths, q["expected"]),
            "results": [{"path": h.chunk.path, "score": round(h.score, 3)} for h in hits],
        })
    return rows


def summary_table(rows: list[dict]) -> str:
    lines = [f"{'set':<6}{'n':>4}{'hit@1':>8}{'hit@5':>8}{'MRR':>7}"]
    for name in ("all", "zh", "en"):
        ranks = [r["rank"] for r in rows if name == "all" or r["lang"] == name]
        lines.append(f"{name:<6}{len(ranks):>4}{hit_at_k(ranks, 1):>8.0%}"
                     f"{hit_at_k(ranks, 5):>8.0%}{mean_reciprocal_rank(ranks):>7.2f}")
    return "\n".join(lines)


def main():
    index = load_index(INDEX_DIR)
    embed = make_ollama_embed()
    questions = load_questions()

    start = time.perf_counter()
    rows = evaluate(questions, lambda q: search(index, q, embed, k=TOP_K))
    seconds = time.perf_counter() - start

    print(summary_table(rows))
    print(f"\n{len(rows)} questions in {seconds:.1f}s\n")

    print("Misses (right chunk not in the top 5):")
    for r in rows:
        if r["rank"] is None or r["rank"] > 5:
            top = " > ".join(r["results"][0]["path"]) if r["results"] else "-"
            print(f"  [{r['lang']}] {r['question']}  (rank {r['rank']}, got: {top})")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"retrieval-{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
