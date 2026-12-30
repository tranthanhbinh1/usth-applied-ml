"""Scikit-learn classifiers: scored on validation, then refitted on train plus validation."""

from pathlib import Path

import joblib
import mlflow
import numpy as np
from omegaconf import DictConfig
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from splits import load_split

CLASSIFIER_FILE = "classifier.joblib"


def build_classifier(options: DictConfig, seed: int) -> LogisticRegression | MultinomialNB:
    if options.name == "logreg":
        return LogisticRegression(C=options.C, max_iter=options.max_iter, random_state=seed)
    if options.name == "naive_bayes":
        return MultinomialNB(alpha=options.alpha)
    raise ValueError(f"Unknown classical model: {options.name}")


def load_view(cfg: DictConfig, name: str) -> dict:
    return joblib.load(Path(cfg.features.output_dir) / f"{name}.joblib")


def fit(cfg: DictConfig, model_dir: Path) -> np.ndarray:
    selection = load_view(cfg, "selection")
    train_labels = load_split(cfg.data.processed_dir, "train")["label"]
    candidate = build_classifier(cfg.model, cfg.seed).fit(selection["fit"], train_labels)

    development_labels = load_split(cfg.data.processed_dir, "train", "validation")["label"]
    final = build_classifier(cfg.model, cfg.seed).fit(
        load_view(cfg, "final")["fit"], development_labels
    )
    joblib.dump(final, model_dir / CLASSIFIER_FILE)
    return candidate.predict(selection["eval"])


def predict_test(cfg: DictConfig, model_dir: Path) -> np.ndarray:
    return joblib.load(model_dir / CLASSIFIER_FILE).predict(load_view(cfg, "final")["eval"])


def log_model(cfg: DictConfig, model_dir: Path) -> None:
    pipeline = Pipeline(
        [
            ("tfidf", load_view(cfg, "final")["vectorizer"]),
            ("classifier", joblib.load(model_dir / CLASSIFIER_FILE)),
        ]
    )
    mlflow.sklearn.log_model(pipeline, name="model", serialization_format="cloudpickle")
