"""Turn the SRD PDF into a list of text lines that remember their font.

The font size is what tells a heading from body text, so it is kept on every
line. Splitting into chunks happens in the next step, not here.
"""
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterator

# The running header/footer on every page, e.g. "182 System Reference Document 5.2.1"
FOOTER = re.compile(r"^(\d+\s+)?System Reference Document 5\.2\.1(\s+\d+)?$")


@dataclass
class Line:
    """One line of text from the PDF."""

    text: str
    size: float  # font size in points, rounded to 0.5
    font: str  # font name without the subset prefix, e.g. "Cambria-Bold"
    page: int  # 1-based page number, for citations


def clean_font_name(raw: str) -> str:
    """Drop the random subset prefix PDFs add: "ABCDEF+Cambria-Bold" -> "Cambria-Bold"."""
    return raw.split("+")[-1]


def round_size(size: float) -> float:
    """Round to the nearest 0.5, so 9.98 and 10.02 both count as 10.0."""
    # Doubling turns steps of 0.5 into steps of 1, which round() can handle
    return round(size * 2) / 2


def dominant_style(chars: list[dict]) -> tuple[float, str]:
    """The (size, font) used by most characters in a line.

    A line can mix styles, e.g. a bold word in normal text, so take the majority.
    Each char is a dict with "size" and "fontname", as pdfplumber gives them.
    """
    # Tuples can be counted; the raw char dicts can't (dicts aren't hashable)
    c = Counter(
        (round_size(char["size"]), clean_font_name(char["fontname"])) for char in chars
    )
    return c.most_common(1)[0][0]


def is_footer(text: str) -> bool:
    """True for the page header/footer lines that repeat on every page."""
    # strip() first: a trailing space would stop "$" from matching
    return FOOTER.match(text.strip()) is not None


def extract_lines(pdf_path: str, first_page: int = 1, last_page: int | None = None) -> Iterator[Line]:
    """Yield every line of the PDF in reading order, skipping headers and footers."""
    import pdfplumber  # imported here so the tests above need no PDF library

    with pdfplumber.open(pdf_path) as pdf:
        last = last_page or len(pdf.pages)
        for number in range(first_page, last + 1):
            # dedupe_chars removes text printed twice on top of itself;
            # use_text_flow keeps the PDF's own order, so two columns don't interleave
            page = pdf.pages[number - 1].dedupe_chars()
            for raw in page.extract_text_lines(return_chars=True, use_text_flow=True):
                text = raw["text"].strip()
                if not text or is_footer(text):
                    continue
                size, font = dominant_style(raw["chars"])
                yield Line(text, size, font, number)
