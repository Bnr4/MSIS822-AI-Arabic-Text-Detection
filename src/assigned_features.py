"""Assigned stylometric features for Phase 3."""

from pathlib import Path
from collections import Counter
import math
import re
import unicodedata

import numpy as np
import pandas as pd
import joblib

from nltk.corpus import stopwords
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "processed" / "splits"
OUTPUT = ROOT / "data" / "processed" / "features"

FEATURES = [
    "letter_ratio",
    "short_word_ratio",
    "word_frequency_entropy",
    "double_quotes_count",
    "function_words_count"
]


def normalize_word(word):
    word = re.sub(r"[\u064B-\u065F\u0670]", "", word)
    word = re.sub(r"[أإآ]", "ا", word)
    word = word.replace("ى", "ي")
    word = word.replace("ـ", "")
    return word


FUNCTION_WORDS = {
    normalize_word(word)
    for word in stopwords.words("arabic")
}


def extract_features(text):

    text = str(text)

    words = [
        normalize_word(word)
        for word in re.findall(
            r"[\u0621-\u063A\u0641-\u064A"
            r"\u064B-\u065F\u0670]+",
            text
        )
    ]

    words = [word for word in words if word]

    C = len(text)
    N = len(words)

    # Feature 2: Letter ratio
    letter_count = sum(
        unicodedata.category(char).startswith("L")
        for char in text
    )

    letter_ratio = letter_count / C if C else 0.0

    # Feature 12: Short word ratio
    short_word_count = sum(
        len(word) <= 3 for word in words
    )

    short_word_ratio = short_word_count / N if N else 0.0

    # Feature 22: Word frequency entropy
    frequencies = Counter(words)

    entropy = -sum(
        (count / N) * math.log2(count / N)
        for count in frequencies.values()
    ) if N else 0.0

    # Feature 32: Double quotation marks
    double_quotes_count = sum(
        text.count(char)
        for char in ['"', '“', '”', '«', '»', '„', '‟']
    )

    # Feature 42: Function words count
    function_words_count = sum(
        word in FUNCTION_WORDS
        for word in words
    )

    return {
        "letter_ratio": letter_ratio,
        "short_word_ratio": short_word_ratio,
        "word_frequency_entropy": entropy,
        "double_quotes_count": double_quotes_count,
        "function_words_count": function_words_count
    }


def extract_assigned_features():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    scaler = StandardScaler()

    for name in ["train", "validation", "test"]:

        data = pd.read_csv(SPLITS / f"{name}.csv")

        features = pd.DataFrame.from_records(
            data["text"].fillna("").map(extract_features)
        )

        features = features[FEATURES]

        if not np.isfinite(features.to_numpy()).all():
            raise ValueError(f"Invalid features in {name}")

        features.to_csv(
            OUTPUT / f"X_{name}_assigned.csv",
            index=False
        )

        if name == "train":
            X = scaler.fit_transform(features)
        else:
            X = scaler.transform(features)

        np.save(
            OUTPUT / f"X_{name}_assigned.npy",
            X
        )

        print(f"{name.upper()}: {X.shape}")

    joblib.dump(
        scaler,
        OUTPUT / "assigned_scaler.joblib"
    )

    print("\nNumber of assigned features:", len(FEATURES))
    print("Assigned feature extraction completed successfully!")


if __name__ == "__main__":
    extract_assigned_features()