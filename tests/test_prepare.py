import pandas as pd

from prepare import split_articles

ARTICLES = pd.DataFrame(
    {"text": [f"article {i}" for i in range(200)], "label": ["sport", "tech"] * 100}
)


def split(validation_size: float = 0.2):
    return split_articles(ARTICLES, test_size=0.25, validation_size=validation_size, seed=42)


def test_every_article_lands_in_exactly_one_split():
    indices = [index for part in split().values() for index in part.index]
    assert sorted(indices) == list(ARTICLES.index)


def test_same_seed_gives_the_same_splits():
    first, second = split(), split()
    assert all(first[name].equals(second[name]) for name in first)


def test_test_set_does_not_depend_on_validation_size():
    assert split(0.1)["test"].equals(split(0.3)["test"])
