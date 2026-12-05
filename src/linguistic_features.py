
"""Linguistic feature extraction for Phase 3."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.eda import text_statistics

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "processed" / "splits"
OUTPUT = ROOT / "data" / "processed" / "features"

FEATURES = [
    "word_count",
    "avg_word_length",
    "avg_sentence_length_words",
    "type_token_ratio",
    "function_word_ratio",
    "punctuation_count",
    "diacritics_count"
]


def extract_linguistic_features():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    scaler = StandardScaler()

    for name in ["train", "validation", "test"]:

        data = pd.read_csv(SPLITS / f"{name}.csv")

        features = pd.DataFrame.from_records(
            data["text"].fillna("").map(text_statistics)
        )

        features = features[FEATURES]

        if not np.isfinite(features.to_numpy()).all():
            raise ValueError(f"Invalid features in {name}")

        features.to_csv(
            OUTPUT / f"X_{name}_linguistic.csv",
            index=False
        )

        if name == "train":
            X = scaler.fit_transform(features)
        else:
            X = scaler.transform(features)

        np.save(
            OUTPUT / f"X_{name}_linguistic.npy",
            X
        )

        print(f"{name.upper()}: {X.shape}")

    joblib.dump(
        scaler,
        OUTPUT / "linguistic_scaler.joblib"
    )

    print("\nNumber of linguistic features:", len(FEATURES))
    print("Linguistic feature extraction completed successfully!")


if __name__ == "__main__":
    extract_linguistic_features()
