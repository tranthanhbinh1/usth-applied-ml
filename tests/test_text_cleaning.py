import pytest

from text_cleaning import clean_text


def clean(text: str, **overrides) -> str:
    options = {
        "letters_only": False,
        "min_token_length": 2,
        "stop_words": {"the", "in"},
        "normalize": str,
    }
    return clean_text(text, **(options | overrides))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Profits ROSE", "profits rose"),
        ("the match in   london.", "match london"),
        ("labour s plan", "labour plan"),
        ("cut £35bn by 2005", "cut 35bn by 2005"),
        ("", ""),
    ],
)
def test_default_rule(text, expected):
    assert clean(text) == expected


def test_letters_only_removes_digits_and_then_short_tokens():
    assert clean("cut £35bn by 2005 on 4x4", letters_only=True) == "cut bn by on"


def test_tokens_are_normalized_after_stop_words_are_removed():
    assert clean("the ins", normalize=lambda token: token.rstrip("s")) == "in"
