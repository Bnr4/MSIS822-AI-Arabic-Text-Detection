
"""Feature extraction for Phase 3."""

from pathlib import Path

import joblib
import pandas as pd
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "processed" / "splits"
OUTPUT = ROOT / "data" / "processed" / "features"

def extract_features():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(SPLITS / "train.csv")
    validation = pd.read_csv(SPLITS / "validation.csv")
    test = pd.read_csv(SPLITS / "test.csv")

    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True
    )

    X_train = vectorizer.fit_transform(
        train["normalized_text"].fillna("")
    )

    X_validation = vectorizer.transform(
        validation["normalized_text"].fillna("")
    )

    X_test = vectorizer.transform(
        test["normalized_text"].fillna("")
    )

    for name, X, data in [
        ("train", X_train, train),
        ("validation", X_validation, validation),
        ("test", X_test, test)
    ]:
        save_npz(OUTPUT / f"X_{name}_tfidf.npz", X)

        data[["label"]].to_csv(
            OUTPUT / f"y_{name}.csv",
            index=False
        )

        print(f"{name.upper()}: {X.shape}")

    joblib.dump(
        vectorizer,
        OUTPUT / "tfidf_vectorizer.joblib"
    )

    print("\nVocabulary size:", len(vectorizer.vocabulary_))
    print("TF-IDF feature extraction completed successfully!")

if __name__ == "__main__":
    extract_features()