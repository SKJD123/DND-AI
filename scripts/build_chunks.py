"""Turn data/srd/lines.jsonl into data/srd/chunks.jsonl and print a few checks.

Run from the project folder with:  python -m scripts.build_chunks
"""
import json
import statistics
from dataclasses import asdict
from pathlib import Path

from dnd_ai.rag.chunker import chunk_lines
from dnd_ai.rag.pdf_lines import Line
from scripts.extract_srd import LINES_PATH

CHUNKS_PATH = Path("data/srd/chunks.jsonl")

# Rules we know well, to check by eye that they came out whole
SPOT_CHECKS = ["Grappled [Condition]", "Level 1: Sneak Attack", "Fireball",
               "Advantage/Disadvantage", "Goblin Minion"]


def main():
    with LINES_PATH.open(encoding="utf-8") as f:
        lines = [Line(**json.loads(row)) for row in f]
    chunks = chunk_lines(lines)

    with CHUNKS_PATH.open("w", encoding="utf-8") as out:
        for chunk in chunks:
            out.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

    sizes = [len(c.text) for c in chunks]
    print(f"{len(chunks)} chunks written to {CHUNKS_PATH}")
    print(f"size: median {statistics.median(sizes):.0f}, max {max(sizes)}, "
          f"under 60 chars {sum(s < 60 for s in sizes)}\n")

    for title in SPOT_CHECKS:
        found = [c for c in chunks if c.path and c.path[-1] == title]
        if not found:
            print(f"MISSING: {title}")
            continue
        c = found[0]
        print(f"{' > '.join(c.path)} (p{c.page_start}, {len(c.text)} chars)")
        print(f"   {c.text[:150]}...\n")


if __name__ == "__main__":
    main()
