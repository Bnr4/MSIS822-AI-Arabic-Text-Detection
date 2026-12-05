"""Train models using linguistic features."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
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
REPORTS = ROOT / "reports" / "results"

def train_linguistic_models():

    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    X_train = np.load(
        FEATURES / "X_train_linguistic.npy"
    )

    X_val = np.load(
        FEATURES / "X_validation_linguistic.npy"
    )

    y_train = pd.read_csv(
        FEATURES / "y_train.csv"
    )["label"].to_numpy()

    y_val = pd.read_csv(
        FEATURES / "y_validation.csv"
    )["label"].to_numpy()

    assert X_train.shape[0] == len(y_train)
    assert X_val.shape[0] == len(y_val)
    assert X_train.shape[1] == X_val.shape[1] == 7

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        ),

        "Gaussian Naive Bayes": GaussianNB(),

        "Linear SVM": LinearSVC(
            class_weight="balanced",
            max_iter=5000,
            random_state=42,
        ),
    }

    results = []

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        results.append({
            "model": name,
            "accuracy": accuracy_score(
                y_val, predictions
            ),
            "precision_macro": precision_score(
                y_val, predictions,
                average="macro",
                zero_division=0
            ),
            "recall_macro": recall_score(
                y_val, predictions,
                average="macro",
                zero_division=0
            ),
            "f1_macro": f1_score(
                y_val, predictions,
                average="macro",
                zero_division=0
            ),
        })

        print(classification_report(
            y_val,
            predictions,
            labels=[0, 1],
            target_names=["Human", "AI"],
            zero_division=0,
        ))

        filename = name.lower().replace(" ", "_")

        joblib.dump(
            model,
            MODELS / f"{filename}_linguistic.joblib"
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "f1_macro",
        ascending=False
    )

    results_df.to_csv(
        REPORTS / "validation_results_linguistic.csv",
        index=False
    )

    print("\nLinguistic Validation Results:")
    print(results_df.to_string(index=False))

    print("\nLinguistic model training completed successfully!")

if __name__ == "__main__":
    train_linguistic_models()