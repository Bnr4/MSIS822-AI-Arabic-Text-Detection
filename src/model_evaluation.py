"""Final test evaluation for Phase 3."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from src.hybrid_training import load_hybrid_features

ROOT = Path(__file__).resolve().parents[1]

FEATURES = ROOT / "data" / "processed" / "features"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "confusion_matrices"

SELECTED_MODEL = "linear_svm_tfidf"

def evaluate_models():

    REPORTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    X_tfidf = load_npz(
        FEATURES / "X_test_tfidf.npz"
    )

    X_linguistic = np.load(
        FEATURES / "X_test_linguistic.npy"
    )

    y_test = pd.read_csv(
        FEATURES / "y_test.csv"
    )["label"].to_numpy()

    X_hybrid, y_hybrid = load_hybrid_features("test")

    assert np.array_equal(y_test, y_hybrid)

    assert (
        X_tfidf.shape[0]
        == X_linguistic.shape[0]
        == X_hybrid.shape[0]
        == len(y_test)
        == 6375
    )

    assert set(np.unique(y_test)) == {0, 1}

    models = [
        (
            "Logistic Regression",
            "TF-IDF",
            "logistic_regression_tfidf",
            X_tfidf
        ),
        (
            "Multinomial Naive Bayes",
            "TF-IDF",
            "multinomial_naive_bayes_tfidf",
            X_tfidf
        ),
        (
            "Linear SVM",
            "TF-IDF",
            "linear_svm_tfidf",
            X_tfidf
        ),
        (
            "Logistic Regression",
            "Linguistic",
            "logistic_regression_linguistic",
            X_linguistic
        ),
        (
            "Gaussian Naive Bayes",
            "Linguistic",
            "gaussian_naive_bayes_linguistic",
            X_linguistic
        ),
        (
            "Linear SVM",
            "Linguistic",
            "linear_svm_linguistic",
            X_linguistic
        ),
        (
            "Logistic Regression",
            "Hybrid",
            "hybrid_logistic_regression",
            X_hybrid
        ),
        (
            "Linear SVM",
            "Hybrid",
            "hybrid_linear_svm",
            X_hybrid
        ),
    ]

    results = []

    print("Final Test Evaluation")
    print("Test samples:", len(y_test))
    print("TF-IDF shape:", X_tfidf.shape)
    print("Linguistic shape:", X_linguistic.shape)
    print("Hybrid shape:", X_hybrid.shape)

    for name, method, filename, X in models:

        print(f"\nEvaluating {name} - {method}...")

        model = joblib.load(
            MODELS / f"{filename}.joblib"
        )

        assert model.n_features_in_ == X.shape[1]

        predictions = model.predict(X)

        print(
            classification_report(
                y_test,
                predictions,
                labels=[0, 1],
                target_names=["Human", "AI"],
                zero_division=0
            )
        )

        results.append({
            "model": name,
            "features": method,
            "selected_on_validation": (
                filename == SELECTED_MODEL
            ),
            "accuracy": accuracy_score(
                y_test, predictions
            ),
            "precision_macro": precision_score(
                y_test, predictions,
                average="macro",
                zero_division=0
            ),
            "recall_macro": recall_score(
                y_test, predictions,
                average="macro",
                zero_division=0
            ),
            "f1_macro": f1_score(
                y_test, predictions,
                average="macro",
                zero_division=0
            ),
        })

        cm = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        )

        pd.DataFrame(
            cm,
            index=["Actual Human", "Actual AI"],
            columns=["Predicted Human", "Predicted AI"]
        ).to_csv(
            FIGURES / f"{filename}.csv"
        )

        fig, ax = plt.subplots(figsize=(6, 5))

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Human", "AI"]
        )

        display.plot(
            cmap="Blues",
            values_format="d",
            ax=ax,
            colorbar=False
        )

        ax.set_title(f"{name} - {method}")

        plt.tight_layout()

        plt.savefig(
            FIGURES / f"{filename}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "f1_macro",
        ascending=False
    )

    results_df.to_csv(
        REPORTS / "final_test_results.csv",
        index=False
    )

    print("\nFinal Test Results:")
    print(results_df.to_string(index=False))

    print("\nModel selected using validation results:")
    print(
        results_df[
            results_df["selected_on_validation"]
        ].to_string(index=False)
    )

    print("\nFinal test evaluation completed successfully!")

if __name__ == "__main__":
    evaluate_models()