"""Turn a raw article into the space-separated tokens used by every model."""

import re
from collections.abc import Callable, Collection

import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer, WordNetLemmatizer

Normalizer = Callable[[str], str]


def ensure_nltk_corpus(name: str) -> None:
    try:
        nltk.data.find(f"corpora/{name}.zip")
    except LookupError:
        nltk.download(name, quiet=True, raise_on_error=True)


def load_stop_words(kept: Collection[str]) -> frozenset[str]:
    ensure_nltk_corpus("stopwords")
    return frozenset(stopwords.words("english")) - frozenset(kept)


def load_normalizer(name: str) -> Normalizer:
    if name == "lemma":
        ensure_nltk_corpus("wordnet")
        return WordNetLemmatizer().lemmatize
    if name == "stem":
        return SnowballStemmer("english").stem
    if name == "none":
        return str
    raise ValueError(f"Unknown normalizer: {name}")


def clean_text(
    text: str,
    *,
    letters_only: bool,
    min_token_length: int,
    stop_words: Collection[str],
    normalize: Normalizer,
) -> str:
    token_pattern = r"[a-z]+" if letters_only else r"\w+"
    tokens = re.findall(token_pattern, text.lower())
    kept = [token for token in tokens if token not in stop_words and len(token) >= min_token_length]
    return " ".join(normalize(token) for token in kept)
