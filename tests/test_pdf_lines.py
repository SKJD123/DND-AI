import pytest

from dnd_ai.rag.pdf_lines import clean_font_name, dominant_style, is_footer, round_size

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
