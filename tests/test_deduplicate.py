import pandas as pd

from deduplicate import drop_repeated_articles


def test_first_copy_is_kept_and_spacing_is_ignored():
    articles = pd.DataFrame(
        {
            "text": ["a  late goal", "a late goal ", "a new phone"],
            "category": ["sport"] * 2 + ["tech"],
        }
    )
    assert drop_repeated_articles(articles, "text").index.tolist() == [0, 2]


def test_unique_articles_are_unchanged():
    articles = pd.DataFrame({"text": ["a goal", "a phone"], "category": ["sport", "tech"]})
    assert drop_repeated_articles(articles, "text").equals(articles)
