"""Clean the articles and write the train, validation and test splits."""

from functools import partial
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig
from sklearn.model_selection import train_test_split

from text_cleaning import clean_text, load_normalizer, load_stop_words


def split_articles(
    articles: pd.DataFrame, *, test_size: float, validation_size: float, seed: int
) -> dict[str, pd.DataFrame]:
    """Hold out the test set first, so its rows do not depend on validation_size."""
    development, test = train_test_split(articles, test_size=test_size, random_state=seed)
    train, validation = train_test_split(
        development, test_size=validation_size, random_state=seed, stratify=development["label"]
    )
    return {"train": train, "validation": validation, "test": test}


def load_clean_articles(cfg: DictConfig) -> pd.DataFrame:
    clean = partial(
        clean_text,
        letters_only=cfg.preprocessing.letters_only,
        min_token_length=cfg.preprocessing.min_token_length,
        stop_words=load_stop_words(cfg.preprocessing.kept_stop_words),
        normalize=load_normalizer(cfg.preprocessing.normalizer),
    )
    raw = pd.read_csv(cfg.data.raw_path)
    return pd.DataFrame(
        {"text": raw[cfg.data.text_column].map(clean), "label": raw[cfg.data.label_column]}
    )


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    splits = split_articles(
        load_clean_articles(cfg),
        test_size=cfg.data.test_size,
        validation_size=cfg.data.validation_size,
        seed=cfg.seed,
    )

    processed_dir = Path(cfg.data.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        split.to_csv(processed_dir / f"{name}.csv", index_label="article_id")


if __name__ == "__main__":
    main()
