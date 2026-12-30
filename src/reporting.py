"""Scores and figures shared by the train and evaluate stages."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from wordcloud import WordCloud


def score(actual: Sequence[str], predicted: Sequence[str]) -> dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(actual, predicted)), 6),
        "macro_f1": round(float(f1_score(actual, predicted, average="macro")), 6),
    }


def save_confusion_matrix(
    actual: Sequence[str], predicted: Sequence[str], labels: list[str], path: Path
) -> None:
    figure, axes = plt.subplots(figsize=(7, 6), layout="constrained")
    ConfusionMatrixDisplay.from_predictions(
        actual, predicted, labels=labels, cmap="Blues", xticks_rotation=30, ax=axes
    )
    figure.savefig(path, dpi=130)
    plt.close(figure)


def save_word_clouds(
    texts: pd.Series, predicted: Sequence[str], labels: list[str], seed: int, path: Path
) -> None:
    """Draw one cloud per predicted topic, so the figure shows what the model groups together."""
    figure, axes = plt.subplots(1, len(labels), figsize=(4 * len(labels), 4), layout="constrained")
    texts_by_topic = texts.groupby(pd.Series(predicted, index=texts.index))
    for axis, label in zip(axes, labels, strict=True):
        axis.set_title(label)
        axis.axis("off")
        if label in texts_by_topic.groups:
            words = " ".join(texts_by_topic.get_group(label))
            cloud = WordCloud(
                width=600,
                height=600,
                background_color="white",
                collocations=False,
                random_state=seed,
            )
            axis.imshow(cloud.generate(words))
    figure.savefig(path, dpi=80)
    plt.close(figure)


def save_figures(
    split: pd.DataFrame, predicted: Sequence[str], labels: list[str], seed: int, output_dir: Path
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    save_confusion_matrix(split["label"], predicted, labels, output_dir / "confusion_matrix.png")
    save_word_clouds(split["text"], predicted, labels, seed, output_dir / "word_clouds.png")
