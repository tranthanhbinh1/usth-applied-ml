"""Build TF-IDF matrices without letting evaluation articles influence the vocabulary."""

from pathlib import Path

import hydra
import joblib
import pandas as pd
from omegaconf import DictConfig
from sklearn.feature_extraction.text import TfidfVectorizer

from splits import load_split


def build_view(fit_texts: pd.Series, eval_texts: pd.Series, options: DictConfig) -> dict:
    vectorizer = TfidfVectorizer(
        ngram_range=(1, options.ngram_max),
        sublinear_tf=options.sublinear_tf,
        min_df=options.min_df,
    )
    return {
        "fit": vectorizer.fit_transform(fit_texts),
        "eval": vectorizer.transform(eval_texts),
        "vectorizer": vectorizer,
    }


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    train, validation, development, test = (
        load_split(cfg.data.processed_dir, *names)["text"]
        for names in (["train"], ["validation"], ["train", "validation"], ["test"])
    )
    output_dir = Path(cfg.features.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(build_view(train, validation, cfg.features), output_dir / "selection.joblib")
    joblib.dump(build_view(development, test, cfg.features), output_dir / "final.joblib")


if __name__ == "__main__":
    main()
