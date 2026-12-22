import pytest

from dnd_ai.rag.pdf_lines import (
    clean_font_name,
    dominant_style,
    is_footer,
    round_size,
    split_by_size,
)

def char(size, fontname):
    return {"size": size, "fontname": fontname}


# The real fonts from the SRD come with a random 6-letter prefix
def test_clean_font_name_drops_subset_prefix():
    assert clean_font_name("ABCDEF+Cambria-Bold") == "Cambria-Bold"


# A name with no "+" comes back unchanged
def test_clean_font_name_without_prefix():
    assert clean_font_name("Cambria") == "Cambria"


# Tiny differences from the PDF disappear, but half sizes are kept
@pytest.mark.parametrize(
    "before, after",
    [
        (9.98, 10.0),
        (10.02, 10.0),
        (9.3, 9.5),
    ],
)
def test_round_size(before, after):
    assert round_size(before) == after


# A single bold character doesn't change the style of a whole line
def test_dominant_style_takes_the_majority():
    assert dominant_style([{"size": 10.0, "fontname": "Cambria"},
                           {"size": 10.0, "fontname": "Cambria"},
                           {"size": 10.0, "fontname": "Cambria"},
                           {"size": 10.0, "fontname": "Cambria-Bold"},]) == (10.0, "Cambria")


# Half sizes such as 9.5 and 10.5 are separate styles in the SRD, so keep them
def test_dominant_style_keeps_half_sizes():
    assert dominant_style([char(9.5, "Optima-Regular")] * 2) == (9.5, "Optima-Regular")
    assert dominant_style([char(10.5, "GillSans-SemiBold")]) == (10.5, "GillSans-SemiBold")


# Page headers and footers are recognised; real headings are not
def test_is_footer():
    assert is_footer("182 System Reference Document 5.2.1")
    assert is_footer("System Reference Document 5.2.1 5")
    assert not is_footer("Grappled [Condition]")
    assert is_footer("182 System Reference Document 5.2.1 ")


def chars_for(text, size):
    """One fake pdfplumber char per visible letter (spaces are not chars)."""
    return [{"text": ch, "size": size, "fontname": "Cambria"} for ch in text if ch.strip()]


# The real case from page 131: a spell heading glued to the end of a paragraph
def test_split_by_size_separates_merged_heading():
    body, heading = "follows your verbal orders.", "Fireball"
    parts = split_by_size(f"{body} {heading}", chars_for(body, 10.0) + chars_for(heading, 12.0))
    assert [text for text, _ in parts] == [body, heading]
    assert parts[1][1][0]["size"] == 12.0


# A line in one size is left alone
def test_split_by_size_keeps_plain_lines():
    text = "You have Disadvantage on attack rolls."
    assert split_by_size(text, chars_for(text, 10.0)) == [(text, chars_for(text, 10.0))]
