"""Train classifiers using hybrid TF-IDF and linguistic features."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz, csr_matrix, hstack

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "features"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"


def load_hybrid_features(name):

    X_tfidf = load_npz(
        FEATURES / f"X_{name}_tfidf.npz"
    )

    X_linguistic = np.load(
        FEATURES / f"X_{name}_linguistic.npy"
    )

    y = pd.read_csv(
        FEATURES / f"y_{name}.csv"
    )["label"].to_numpy()

    assert X_tfidf.shape[0] == X_linguistic.shape[0] == len(y)

    X = hstack(
        [X_tfidf, csr_matrix(X_linguistic)],
        format="csr"
    )

    return X, y


def train_hybrid_models():

    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    X_train, y_train = load_hybrid_features("train")

    X_validation, y_validation = load_hybrid_features(
        "validation"
    )

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_validation.shape)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),

        "Linear SVM": LinearSVC(
            class_weight="balanced",
            max_iter=10000,
            random_state=42
        ),
    }

    results = []

    for name, model in models.items():

        print(f"\nTraining Hybrid {name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_validation)

        print(
            classification_report(
                y_validation,
                predictions,
                labels=[0, 1],
                target_names=["Human", "AI"],
                zero_division=0
            )
        )

        results.append({
            "model": name,
            "accuracy": accuracy_score(
                y_validation, predictions
            ),
            "precision_macro": precision_score(
                y_validation, predictions,
                average="macro"
            ),
            "recall_macro": recall_score(
                y_validation, predictions,
                average="macro"
            ),
            "f1_macro": f1_score(
                y_validation, predictions,
                average="macro"
            ),
        })

        filename = name.lower().replace(" ", "_")

        joblib.dump(
            model,
            MODELS / f"hybrid_{filename}.joblib"
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "f1_macro",
        ascending=False
    )

    results_df.to_csv(
        REPORTS / "hybrid_validation_results.csv",
        index=False
    )

    print("\nHybrid Validation Results:")

    print(results_df.to_string(index=False))

    print("\nHybrid model training completed successfully!")


if __name__ == "__main__":
    train_hybrid_models()