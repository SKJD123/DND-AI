"""Measure how often search finds the right SRD chunk, in Chinese and English.

Every question in evals/retrieval_questions.jsonl names the heading(s) of the
chunk that answers it. Run from the project folder (Ollama must be running):

    python -m evals.retrieval_eval
    python -m evals.retrieval_eval --only rewrite
    python -m evals.retrieval_eval --questions evals/heldout_questions.jsonl

Every question's results are also saved to evals/results/ to read later.
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from dnd_ai.agent.llm import make_ollama_chat
from dnd_ai.rag.bm25 import BM25Index
from dnd_ai.rag.embed import make_ollama_embed
from dnd_ai.rag.fusion import fuse
from dnd_ai.rag.index import Hit, load_index, search
from dnd_ai.rag.rewrite import QueryRewriter, expand_query
from evals.retrieval_scoring import first_hit_rank, hit_at_k, mean_reciprocal_rank
from scripts.ask import INDEX_DIR

QUESTIONS_PATH = Path("evals/retrieval_questions.jsonl")
# Questions Leo wrote that prompts are never tuned on: run only to check the
# tuning didn't just fit the main set
HELDOUT_PATH = Path("evals/heldout_questions.jsonl")
RESULTS_DIR = Path("evals/results")
TOP_K = 10  # fetch 10 so a near miss (rank 6-10) shows up in the results
CANDIDATES = 30  # how deep each list goes before fusing: RRF needs more than the top 10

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


def compare_table(results: dict[str, list[dict]]) -> str:
    """One line per setup, to see at a glance which one helps."""
    lines = [f"{'setup':<10}{'hit@1':>7}{'hit@5':>7}{'hit@10':>8}{'MRR':>6}"
             f"{'zh@5':>7}{'en@5':>7}"]
    for name, rows in results.items():
        ranks = [r["rank"] for r in rows]
        zh = [r["rank"] for r in rows if r["lang"] == "zh"]
        en = [r["rank"] for r in rows if r["lang"] == "en"]
        lines.append(f"{name:<10}{hit_at_k(ranks, 1):>7.0%}{hit_at_k(ranks, 5):>7.0%}"
                     f"{hit_at_k(ranks, 10):>8.0%}{mean_reciprocal_rank(ranks):>6.2f}"
                     f"{hit_at_k(zh, 5):>7.0%}{hit_at_k(en, 5):>7.0%}")
    return "\n".join(lines)


def summary_table(rows: list[dict]) -> str:
    lines = [f"{'set':<6}{'n':>4}{'hit@1':>8}{'hit@5':>8}{'MRR':>7}"]
    for name in ("all", "zh", "en"):
        ranks = [r["rank"] for r in rows if name == "all" or r["lang"] == name]
        lines.append(f"{name:<6}{len(ranks):>4}{hit_at_k(ranks, 1):>8.0%}"
                     f"{hit_at_k(ranks, 5):>8.0%}{mean_reciprocal_rank(ranks):>7.2f}")
    return "\n".join(lines)


def make_setups(index, embed, rewriter: QueryRewriter, bm25: BM25Index) -> dict[str, Retriever]:
    """The search methods to compare. Add a line here to try a new one."""

    def dense(text):
        return search(index, text, embed, k=CANDIDATES)

    return {
        "baseline": lambda q: search(index, q, embed, k=TOP_K),
        "rewrite": lambda q: search(index, rewriter(q), embed, k=TOP_K),
        "expand": lambda q: search(index, expand_query(q, rewriter(q)), embed, k=TOP_K),
        # Search the question and the rewrite separately, then merge the ranks
        "fuse": lambda q: fuse([dense(q), dense(rewriter(q))], top=TOP_K),
        # ...plus keyword search on the English words of both
        "hybrid": lambda q: fuse([dense(q), dense(rewriter(q)),
                                  bm25.search(q + " " + rewriter(q), k=CANDIDATES)], top=TOP_K),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default="", help="run setups whose name contains this")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH,
                        help="question file (e.g. evals/heldout_questions.jsonl)")
    args = parser.parse_args()

    index = load_index(INDEX_DIR)
    embed = make_ollama_embed()
    # temperature 0: the same question gets the same rewrite every run.
    # max_tokens: a query is one short line; the cap stops a runaway reply
    rewriter = QueryRewriter(make_ollama_chat(temperature=0, max_tokens=60))
    questions = load_questions(args.questions)
    print(f"{len(questions)} questions from {args.questions}")

    setups = {name: retrieve for name, retrieve in make_setups(index, embed, rewriter, BM25Index(index.chunks)).items()
              if not args.only or args.only in name}

    # Rewrite every question first, then search. Mixing the two makes Ollama
    # swap qwen3 and bge-m3 in and out of the 8 GB GPU on every question,
    # which is many times slower than the work itself
    if any(name != "baseline" for name in setups):
        start = time.perf_counter()
        for i, q in enumerate(questions, start=1):
            print(f"\rrewriting {i}/{len(questions)}", end="", flush=True)
            rewriter(q["question"])
        print(f"\rrewrote {len(questions)} questions in {time.perf_counter() - start:.1f}s")

    results: dict[str, list[dict]] = {}
    for name, retrieve in setups.items():
        start = time.perf_counter()
        rows = evaluate(questions, retrieve)
        print(f"== {name}: {len(rows)} questions in {time.perf_counter() - start:.1f}s")
        for r in rows:
            r["setup"] = name
            r["rewrite"] = rewriter.seen.get(r["question"])  # None for baseline
        results[name] = rows

    print()
    print(compare_table(results))

    for name, rows in results.items():
        print(f"\nMisses for {name} (right chunk not in the top 5):")
        for r in rows:
            if r["rank"] is None or r["rank"] > 5:
                top = " > ".join(r["results"][0]["path"]) if r["results"] else "-"
                via = f" [query: {r['rewrite']}]" if r["rewrite"] and name != "baseline" else ""
                print(f"  [{r['lang']}] {r['question']}  (rank {r['rank']}, got: {top}){via}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"retrieval-{args.questions.stem}-{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for rows in results.values():
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
