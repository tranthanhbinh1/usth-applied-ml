"""Bidirectional LSTM: trained on train only, because validation decides when to stop."""

import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import keras
import mlflow
import numpy as np
import pandas as pd
import tensorflow as tf
from omegaconf import DictConfig

from splits import load_split

PADDING_ID = 0
UNKNOWN_ID = 1
MODEL_FILE = "model.keras"
VOCABULARY_FILE = "vocabulary.json"


def build_vocabulary(texts: Iterable[str], size: int) -> dict[str, int]:
    counts = Counter(token for text in texts for token in text.split())
    frequent = counts.most_common(size - 2)
    return {token: index for index, (token, _) in enumerate(frequent, start=UNKNOWN_ID + 1)}


def encode(texts: Iterable[str], vocabulary: dict[str, int], max_tokens: int) -> np.ndarray:
    sequences = [[vocabulary.get(token, UNKNOWN_ID) for token in text.split()] for text in texts]
    return keras.utils.pad_sequences(
        sequences, maxlen=max_tokens, padding="pre", truncating="post", value=PADDING_ID
    )


def build_recurrent_layers(units: int, pooling: str) -> list[keras.layers.Layer]:
    """Avoid Keras' default orthogonal initializer: its QR step varies between processes."""
    lstm = keras.layers.LSTM(
        units, recurrent_initializer="glorot_uniform", return_sequences=pooling == "max"
    )
    if pooling == "last":
        return [keras.layers.Bidirectional(lstm)]
    if pooling == "max":
        return [keras.layers.Bidirectional(lstm), keras.layers.GlobalMaxPooling1D()]
    raise ValueError(f"Unknown pooling: {pooling}")


def build_network(options: DictConfig, class_count: int) -> keras.Model:
    network = keras.Sequential(
        [
            keras.layers.Input((options.max_tokens,), dtype="int32"),
            keras.layers.Embedding(options.vocabulary_size, options.embedding_dim),
            keras.layers.SpatialDropout1D(options.embedding_dropout),
            *build_recurrent_layers(options.units, options.pooling),
            keras.layers.Dropout(options.dropout),
            keras.layers.Dense(options.dense_units, activation="relu"),
            keras.layers.Dropout(options.dropout),
            keras.layers.Dense(class_count, activation="softmax"),
        ]
    )
    network.compile(
        optimizer=keras.optimizers.Adam(options.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return network


def predict(network: keras.Model, encoded: np.ndarray, labels: list[str]) -> np.ndarray:
    return np.array(labels)[network.predict(encoded, verbose=0).argmax(axis=1)]


def fit(cfg: DictConfig, model_dir: Path) -> np.ndarray:
    keras.utils.set_random_seed(cfg.seed)
    tf.config.experimental.enable_op_determinism()
    labels = list(cfg.data.labels)
    train = load_split(cfg.data.processed_dir, "train")
    validation = load_split(cfg.data.processed_dir, "validation")
    vocabulary = build_vocabulary(train["text"], cfg.model.vocabulary_size)

    def to_arrays(split: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        encoded = encode(split["text"], vocabulary, cfg.model.max_tokens)
        return encoded, split["label"].map(labels.index).to_numpy()

    network = build_network(cfg.model, len(labels))
    validation_arrays = to_arrays(validation)
    history = network.fit(
        *to_arrays(train),
        validation_data=validation_arrays,
        epochs=cfg.model.epochs,
        batch_size=cfg.model.batch_size,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=cfg.model.patience, restore_best_weights=True
            )
        ],
        verbose=2,
    )
    for metric, values in history.history.items():
        for epoch, value in enumerate(values, start=1):
            mlflow.log_metric(f"epoch_{metric}", value, step=epoch)

    network.save(model_dir / MODEL_FILE)
    (model_dir / VOCABULARY_FILE).write_text(json.dumps(vocabulary))
    return predict(network, validation_arrays[0], labels)


def predict_test(cfg: DictConfig, model_dir: Path) -> np.ndarray:
    vocabulary = json.loads((model_dir / VOCABULARY_FILE).read_text())
    texts = load_split(cfg.data.processed_dir, "test")["text"]
    network = keras.models.load_model(model_dir / MODEL_FILE)
    encoded = encode(texts, vocabulary, cfg.model.max_tokens)
    return predict(network, encoded, list(cfg.data.labels))


def log_model(cfg: DictConfig, model_dir: Path) -> None:
    mlflow.log_artifacts(str(model_dir), "model")
