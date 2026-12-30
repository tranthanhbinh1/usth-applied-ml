"""Create data v2: drop repeated articles from the raw file. Run by hand, then track with DVC."""

import logging

import hydra
import pandas as pd
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


def drop_repeated_articles(articles: pd.DataFrame, text_column: str) -> pd.DataFrame:
    """Keep the first copy of each article, treating texts that differ only in spacing as equal."""
    normalized = articles[text_column].str.split().str.join(" ")
    return articles[~normalized.duplicated()]


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    articles = pd.read_csv(cfg.data.raw_path)
    unique = drop_repeated_articles(articles, cfg.data.text_column)
    unique.to_csv(cfg.data.raw_path, index=False)
    logger.info("Kept %d of %d articles", len(unique), len(articles))


if __name__ == "__main__":
    main()
