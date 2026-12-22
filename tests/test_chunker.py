from dnd_ai.rag.chunker import MAX_CHARS, chunk_lines, join_lines
from dnd_ai.rag.pdf_lines import Line


def body(text, page=5):
    return Line(text, 10.0, "Cambria", page)


def heading(text, level, page=5):
    size = {1: 26.0, 2: 18.0, 3: 14.0, 4: 12.0}[level]
    return Line(text, size, "GillSans-SemiBold", page)


# Each heading opens a chunk, and the chunk remembers every heading above it
def test_chunk_path_follows_nested_headings():
    chunks = chunk_lines([
        heading("Rules Glossary", 1),
        heading("Grappled [Condition]", 4),
        body("While you have the Grappled condition,"),
        body("your Speed is 0."),
    ])
    assert len(chunks) == 1
    assert chunks[0].path == ["Rules Glossary", "Grappled [Condition]"]
    assert chunks[0].text == "While you have the Grappled condition, your Speed is 0."


# join_lines drops a hyphen that split a word, and joins other lines with a space
def test_join_lines_fixes_split_words():
    assert join_lines(["melee at-", "tacks use Strength"]) == "melee attacks use Strength"
    assert join_lines(["Your Speed", "is 0."]) == "Your Speed is 0."


# A hyphen before a capital letter is part of the word, so it stays
def test_join_lines_keeps_hyphen_before_capital():
    assert join_lines(["Half-", "Elf"]) == "Half- Elf"


# A sibling heading replaces the previous one instead of nesting under it
def test_sibling_heading_replaces_previous():
    chunks = chunk_lines([
        heading("Rules Glossary", 1),
        heading("Grappled [Condition]", 4),
        body("Your Speed is 0."),
        heading("Prone [Condition]", 4),
        body("You can only crawl."),
    ])
    assert len(chunks) == 2
    assert chunks[1].path == ["Rules Glossary", "Prone [Condition]"]


# A heading wrapped over two lines becomes one heading
def test_wrapped_heading_is_joined():
    chunks = chunk_lines([
        heading("Classes", 1),
        heading("Bard Subclass:", 2),
        heading("College of Lore", 2),
        body("Bards of Lore know something about most things."),
    ])
    assert len(chunks) == 1
    assert chunks[0].path == ["Classes", "Bard Subclass: College of Lore"]


# The contents pages are skipped
def test_contents_pages_are_skipped():
    chunks = chunk_lines([
        body("Contents ... 2", page=2),
        heading("Rules Glossary", 1),
        body("Your Speed is 0."),
    ])
    assert len(chunks) == 1
    assert "Contents" not in chunks[0].text


# An empty heading still shows up in the path of the chunk below it
def test_empty_heading_stays_in_path():
    chunks = chunk_lines([
        heading("Rules Glossary", 1),
        heading("Conditions", 3),
        heading("Grappled [Condition]", 4),
        body("Your Speed is 0."),
    ])
    assert len(chunks) == 1
    assert chunks[0].path == ["Rules Glossary", "Conditions", "Grappled [Condition]"]


# A long section is split at a bold-italic subheading, keeping the same path
def test_long_section_splits_at_subheading():
    long_lines = [body("x" * 400) for _ in range(4)]  # 1600 characters > MAX_CHARS
    chunks = chunk_lines([
        heading("Spells", 1),
        heading("Fireball", 4),
        *long_lines,
        Line("Using a Higher-Level Spell Slot.", 10.0, "Cambria-BoldItalic", 5),
        body("The damage increases by 1d6."),
    ])
    assert len(chunks) == 2
    assert chunks[0].path == chunks[1].path == ["Spells", "Fireball"]
    assert chunks[1].text.startswith("Using a Higher-Level Spell Slot.")


# A very long section is split even without a subheading
def test_very_long_section_splits_anywhere():
    long_lines = [body("x" * 400) for _ in range(9)]  # 3600 characters > 2 * MAX_CHARS
    chunks = chunk_lines([heading("Spells", 1), *long_lines])
    assert len(chunks) == 2
    assert all(len(c.text) <= 2 * MAX_CHARS + 400 for c in chunks)


# A short section is NOT split at a subheading: it stays one chunk
def test_short_section_keeps_subheadings():
    chunks = chunk_lines([
        heading("Rules Glossary", 1),
        heading("Grappled [Condition]", 4),
        body("While you have the Grappled condition, you experience the following effects."),
        Line("Speed 0.", 10.0, "Cambria-BoldItalic", 5),
        body("Your Speed is 0 and can't increase."),
    ])
    assert len(chunks) == 1
    assert "Speed 0." in chunks[0].text
