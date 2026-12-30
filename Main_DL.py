import pickle
import re
import urllib
from collections import Counter

import joblib
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import plotly.express as px
import requests
import seaborn as sns
import tensorflow as tf
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from keras.layers import (
    GRU,
    LSTM,
    Activation,
    Bidirectional,
    Conv1D,
    Dense,
    Dropout,
    Embedding,
    Flatten,
    MaxPooling1D,
    SpatialDropout1D,
)
from keras.models import Sequential, load_model
from keras.utils import pad_sequences
from nltk.corpus import brown, gutenberg, reuters, stopwords
from nltk.stem import SnowballStemmer
from nltk.tokenize import RegexpTokenizer
from PIL import Image
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    KFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier
from tensorflow.keras.preprocessing.text import Tokenizer

# from tensorflow.keras_preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from textblob import Word
from wordcloud import ImageColorGenerator, WordCloud

# import ktrain
# from ktrain import text

nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")
nltk.download("gutenberg")
nltk.download("brown")
nltk.download("reuters")
nltk.download("words")

df = pd.read_csv("./data/bbc-text.csv", engine="python", encoding="UTF-8")
df["category"].value_counts()

df.to_csv("bbc-text.csv", index=False)

df["category"].value_counts()


vocabulary_size = 15000
max_text_len = 768
stemmer = SnowballStemmer("english")
stop_words = [
    word
    for word in stopwords.words("english")
    if word
    not in [
        "my",
        "haven't",
        "aren't",
        "can",
        "no",
        "why",
        "through",
        "herself",
        "she",
        "he",
        "himself",
        "you",
        "you're",
        "myself",
        "not",
        "here",
        "some",
        "do",
        "does",
        "did",
        "will",
        "don't",
        "doesn't",
        "didn't",
        "won't",
        "should",
        "should've",
        "couldn't",
        "mightn't",
        "mustn't",
        "shouldn't",
        "hadn't",
        "wasn't",
        "wouldn't",
    ]
]


def preprocess_text(text):

    text = re.sub("[^a-zA-Z]", " ", text)

    words = text.lower().split()

    words = [stemmer.stem(word) for word in words if not word in stop_words]

    cleaned_text = " ".join(words)
    return cleaned_text


df["cleaned_text"] = df["text"].apply(preprocess_text)

tokenizer = Tokenizer(num_words=vocabulary_size)
tokenizer.fit_on_texts(df["cleaned_text"].values)
le = len(tokenizer.word_index) + 1
print(le)
sequences = tokenizer.texts_to_sequences(df["cleaned_text"].values)
X_DeepLearning = pad_sequences(sequences, maxlen=max_text_len)

df.loc[df["category"] == "Sport", "LABEL"] = 0
df.loc[df["category"] == "Business", "LABEL"] = 1
df.loc[df["category"] == "Politics", "LABEL"] = 2
df.loc[df["category"] == "Tech", "LABEL"] = 3
df.loc[df["category"] == "Entertainment", "LABEL"] = 4

labels = to_categorical(df["LABEL"], num_classes=5)
XX_train, XX_test, y_train, y_test = train_test_split(
    X_DeepLearning, labels, test_size=0.25, random_state=42
)
print((XX_train.shape, y_train.shape, XX_test.shape, y_test.shape))


epochs = 25
emb_dim = 256
batch_size = 50
model_lstm1 = Sequential()
model_lstm1.add(
    Embedding(vocabulary_size, emb_dim, input_length=X_DeepLearning.shape[1])
)
model_lstm1.add(SpatialDropout1D(0.8))
model_lstm1.add(Bidirectional(LSTM(300, dropout=0.5, recurrent_dropout=0.5)))
model_lstm1.add(Dropout(0.5))
model_lstm1.add(Flatten())
model_lstm1.add(Dense(64, activation="relu"))
model_lstm1.add(Dropout(0.5))
model_lstm1.add(Dense(5, activation="softmax"))
model_lstm1.compile(
    optimizer=tf.optimizers.Adam(), loss="categorical_crossentropy", metrics=["acc"]
)

model_lstm1.build(input_shape=(None, X_DeepLearning.shape[1]))

print(model_lstm1.summary())

checkpoint_callback = ModelCheckpoint(
    filepath="lastm-1-layer-best_model.h5",
    save_best_only=True,
    monitor="val_acc",
    mode="max",
    verbose=1,
)

early_stopping_callback = EarlyStopping(
    monitor="val_acc", mode="max", patience=10, verbose=1, restore_best_weights=True
)

reduce_lr_callback = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.1,
    patience=5,
    verbose=1,
    mode="min",
    min_delta=0.0001,
    cooldown=0,
    min_lr=0,
)

callbacks = [checkpoint_callback, early_stopping_callback, reduce_lr_callback]

history_lstm1 = model_lstm1.fit(
    XX_train,
    y_train,
    epochs=epochs,
    batch_size=batch_size,
    validation_data=(XX_test, y_test),
    callbacks=callbacks,
)

results_1 = model_lstm1.evaluate(XX_test, y_test, verbose=False)
print(f"Test results - Loss: {results_1[0]} - Accuracy: {100 * results_1[1]}%")

acc = history_lstm1.history["acc"]
val_acc = history_lstm1.history["val_acc"]
loss = history_lstm1.history["loss"]
val_loss = history_lstm1.history["val_loss"]
plt.plot(acc, "go", label="Train accuracy")
plt.plot(val_acc, "g", label="Validate accuracy")
plt.title("Train and validate accuracy")
plt.legend()

plt.figure()
plt.plot(loss, "go", label="Train loss")
plt.plot(val_loss, "g", label="Validate loss")
plt.title("Train and validate loss")
plt.legend()
plt.show()
