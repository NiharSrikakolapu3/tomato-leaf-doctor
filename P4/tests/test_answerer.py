import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from answerer import checked_answer, parse_answer

SHEET = [
    "Diseased plants or plant parts should not be composted.",
    "Healthy-looking fruits from late-blight-affected tomato plants are safe to eat or preserve.",
]


def test_refusal_is_none():
    assert parse_answer("NOT IN SHEET") is None
    assert parse_answer(" not in sheet.") is None


def test_sentences_keep_their_citations():
    parsed = parse_answer("Do not compost diseased plants [1]. Healthy-looking fruits are safe to eat [2].")
    assert parsed == [("Do not compost diseased plants.", [0]), ("Healthy-looking fruits are safe to eat.", [1])]


def test_uncited_text_is_kept_for_the_check():
    assert parse_answer("Use copper.") == [("Use copper.", [])]


def test_dropped_negation_is_quoted_not_shown():
    result = checked_answer("Diseased plants should be composted [1].", SHEET)
    assert result["supported"] == 0
    assert result["parts"][0]["quoted"]
    assert result["parts"][0]["shown"] == "“" + SHEET[0] + "”"
