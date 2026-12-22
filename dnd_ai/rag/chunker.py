"""Split the SRD lines into chunks: one chunk per rule, following the headings.

The heading styles come from the font table printed by scripts/extract_srd.py.
"""
from dataclasses import dataclass
from typing import Iterable

from dnd_ai.rag.pdf_lines import Line

# (size, font) of each heading style -> its level (1 = chapter)
HEADING_LEVELS = {
    (26.0, "GillSans-SemiBold"): 1,  # chapter: "Playing the Game"
    (18.0, "GillSans-SemiBold"): 2,  # section: "D20 Tests"
    (14.0, "GillSans-SemiBold"): 3,  # subsection: "Ability Checks"
    (12.0, "GillSans-SemiBold"): 4,  # one rule, spell or item: "Grappled [Condition]"
    (15.0, "GillSans-SemiBold"): 4,  # one creature: "Goblin Minion"
}

# Run-in headings inside a rule, e.g. "Calculating AC." - good places to split long rules
SUBHEADING_FONT = "Cambria-BoldItalic"

# Page 1 is the legal notice and pages 2-4 are the table of contents
SKIP_PAGES = {1, 2, 3, 4}

# A section longer than this is split at its next run-in heading
MAX_CHARS = 1500


@dataclass
class Chunk:
    """One searchable piece of the SRD, with where it came from."""

    id: str  # e.g. "srd-0042"
    path: list[str]  # headings above it, e.g. ["Rules Glossary", "Grappled [Condition]"]
    text: str
    page_start: int
    page_end: int

    def embed_text(self) -> str:
        """The text to turn into a vector: headings first, so short chunks keep their meaning."""
        return " > ".join(self.path) + "\n\n" + self.text


def heading_level(line: Line) -> int | None:
    """The heading level of a line, or None for body text."""
    # Body text is not in the table, so .get gives None
    return HEADING_LEVELS.get((line.size, line.font))


def join_lines(texts: list[str]) -> str:
    """Join PDF lines into one string, fixing words split with a hyphen.

    ["melee at-", "tacks use Strength"] -> "melee attacks use Strength"
    """
    # Look back at what is joined so far: a trailing "-" before a lowercase
    # letter was a word split by the line break, so drop it and add no space
    out = ""
    for t in texts:
        if out.endswith("-") and t[:1].islower():
            out = out[:-1] + t
        elif out:
            out += " " + t
        else:
            out += t
    return out

def chunk_lines(lines: Iterable[Line]) -> list[Chunk]:
    """Turn lines into chunks: a new chunk starts at every heading."""
    chunks: list[Chunk] = []
    headings: list[tuple[int, str]] = []  # open headings, e.g. [(1, "Playing the Game")]
    body: list[str] = []  # body lines of the current section
    pages: list[int] = []  # their page numbers
    previous_level: int | None = None  # level of the previous line, if it was a heading

    def flush() -> None:
        """Turn the collected body into a chunk (if there is any) and start afresh."""
        if body:
            chunks.append(Chunk(
                id=f"srd-{len(chunks) + 1:04d}",
                path=[text for _, text in headings],
                text=join_lines(body),
                page_start=min(pages),
                page_end=max(pages),
            ))
        body.clear()
        pages.clear()

    for line in lines:
        # Cover and contents pages would match searches without saying anything
        if line.page in SKIP_PAGES:
            continue

        level = heading_level(line)
        if level is not None:
            # A heading that wrapped onto a second line: same level as the line
            # before and no body in between, so extend the last heading
            # (tuples can't change, so replace it)
            if level == previous_level and not body and headings:
                headings[-1] = (level, headings[-1][1] + " " + line.text)
                continue

            # A new section: save the old one first (while `headings` still
            # describes it), then close headings at this level or deeper
            flush()
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, line.text))
            previous_level = level
            continue

        previous_level = None

        # Split long sections: at a bold-italic subheading once over MAX_CHARS,
        # anywhere once over 2 * MAX_CHARS. Same headings, so same path
        size = sum(len(t) for t in body)
        if (size > MAX_CHARS and line.font == SUBHEADING_FONT) or size > 2 * MAX_CHARS:
            flush()

        body.append(line.text)
        pages.append(line.page)

    flush()
    return chunks
