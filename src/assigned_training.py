
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz, hstack, csr_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


FEATURES = Path("data/processed/features")
SPLITS = Path("data/processed/splits")
MODELS = Path("models/assigned")
REPORTS = Path("reports/results")

MODELS.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)


def load_features(name):

    assigned = np.load(
        FEATURES / f"X_{name}_assigned.npy"
    )

    linguistic = np.load(
        FEATURES / f"X_{name}_linguistic.npy"
    )

    tfidf = load_npz(
        FEATURES / f"X_{name}_tfidf.npz"
    )

    labels = pd.read_csv(
        FEATURES / f"y_{name}.csv"
    )["label"].to_numpy()

    original_labels = pd.read_csv(
        SPLITS / f"{name}.csv"
    )["label"].to_numpy()

    assert np.array_equal(labels, original_labels)

    assert assigned.shape[1] == 5
    assert linguistic.shape[1] == 7

    assert (
        assigned.shape[0]
        == linguistic.shape[0]
        == tfidf.shape[0]
        == len(labels)
    )

    assert np.isfinite(assigned).all()
    assert np.isfinite(linguistic).all()
    assert np.isfinite(tfidf.data).all()

    extended_linguistic = np.hstack([
        linguistic,
        assigned
    ])

    extended_hybrid = hstack([
        tfidf,
        csr_matrix(extended_linguistic)
    ], format="csr")

    return {
        "assigned": assigned,
        "extended_linguistic": extended_linguistic,
        "extended_hybrid": extended_hybrid
    }, labels


def get_models(feature_type):

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),

        "linear_svm": LinearSVC(
            class_weight="balanced",
            max_iter=10000,
            random_state=42
        )
    }

    if feature_type == "extended_hybrid":

        models["random_forest"] = RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )

    else:

        models["gaussian_nb"] = GaussianNB()

    return models


def train_models():

    X_train, y_train = load_features("train")

    X_validation, y_validation = load_features(
        "validation"
    )

    results = []

    for feature_type in X_train:

        print("\n" + "=" * 60)
        print("Feature approach:", feature_type)
        print("Training shape:", X_train[feature_type].shape)
        print("=" * 60)

        models = get_models(feature_type)

        for model_name, model in models.items():

            print(f"\nTraining {model_name}...")

            model.fit(
                X_train[feature_type],
                y_train
            )

            predictions = model.predict(
                X_validation[feature_type]
            )

            result = {
                "model": model_name,
                "features": feature_type,

                "accuracy": accuracy_score(
                    y_validation, predictions
                ),

                "precision_macro": precision_score(
                    y_validation,
                    predictions,
                    average="macro",
                    zero_division=0
                ),

                "recall_macro": recall_score(
                    y_validation,
                    predictions,
                    average="macro",
                    zero_division=0
                ),

                "f1_macro": f1_score(
                    y_validation,
                    predictions,
                    average="macro",
                    zero_division=0
                )
            }

            results.append(result)

            joblib.dump(
                model,
                MODELS / f"{feature_type}_{model_name}.joblib"
            )

            print(f"Accuracy: {result['accuracy']:.4f}")
            print(f"Macro F1: {result['f1_macro']:.4f}")

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "f1_macro",
        ascending=False
    )

    results_df.to_csv(
        REPORTS / "assigned_validation_results.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("VALIDATION RESULTS")
    print("=" * 60)

    print(results_df.to_string(index=False))

    print("\nTraining completed successfully!")


if __name__ == "__main__":
    train_models()
