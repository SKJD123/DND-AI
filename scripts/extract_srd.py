"""Extract every line of the SRD PDF to data/srd/lines.jsonl and summarise its fonts.

Run from the project folder with:  python -m scripts.extract_srd
The summary shows which font sizes are headings; read it before writing the chunker.
"""
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from dnd_ai.rag.pdf_lines import extract_lines
from scripts.download_srd import PDF_PATH

LINES_PATH = Path("data/srd/lines.jsonl")


def main():
    counts = Counter()
    examples = defaultdict(list)
    with LINES_PATH.open("w", encoding="utf-8") as out:
        for line in extract_lines(str(PDF_PATH)):
            out.write(json.dumps(asdict(line), ensure_ascii=False) + "\n")
            style = (line.size, line.font)
            counts[style] += 1
            if len(examples[style]) < 3:
                examples[style].append(f"p{line.page}: {line.text[:40]}")

    print(f"Wrote {sum(counts.values())} lines to {LINES_PATH}\n")
    print("Font styles, largest first (size, font, lines, examples):")
    for style in sorted(counts, key=lambda s: (-s[0], -counts[s])):
        if counts[style] >= 20:
            print(f"{style[0]:>5} {style[1]:<28} {counts[style]:>6}  {examples[style]}")


if __name__ == "__main__":
    main()
