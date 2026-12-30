import pandas as pd
import pytest

from validate import build_schema, find_failures

SCHEMA = build_schema("text", "category", ["sport", "tech"])


def test_valid_articles_pass():
    articles = pd.DataFrame({"text": ["a goal", "a phone"], "category": ["sport", "tech"]})
    assert find_failures(articles, SCHEMA) == []


@pytest.mark.parametrize(
    ("text", "category", "column"),
    [
        ("a goal", "weather", "category"),
        ("   ", "sport", "text"),
        (None, "sport", "text"),
        ("a goal", None, "category"),
    ],
)
def test_broken_row_is_reported(text, category, column):
    articles = pd.DataFrame({"text": ["a phone", text], "category": ["tech", category]})
    failures = find_failures(articles, SCHEMA)
    assert {(failure["column"], failure["index"]) for failure in failures} == {(column, 1)}


def test_missing_column_is_reported():
    assert find_failures(pd.DataFrame({"text": ["a goal"]}), SCHEMA)
