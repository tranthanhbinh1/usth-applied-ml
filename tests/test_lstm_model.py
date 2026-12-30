import pytest

pytest.importorskip("keras")

from lstm_model import UNKNOWN_ID, build_vocabulary, encode


def test_vocabulary_keeps_the_most_frequent_tokens():
    assert build_vocabulary(["goal goal match", "goal match phone"], size=4) == {
        "goal": 2,
        "match": 3,
    }


def test_encoding_pads_in_front_and_marks_unknown_tokens():
    encoded = encode(["goal phone"], {"goal": 2}, max_tokens=4)
    assert encoded.tolist() == [[0, 0, 2, UNKNOWN_ID]]
