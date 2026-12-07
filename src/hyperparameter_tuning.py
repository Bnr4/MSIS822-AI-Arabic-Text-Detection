
from pathlib import Path

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.assigned_training import load_features


MODELS = Path("models/tuned")
REPORTS = Path("reports/results")

MODELS.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

C_VALUES = [0.01, 0.1, 0.5, 1, 5, 10]


def tune_models():

    X_train, y_train = load_features("train")

    X_validation, y_validation = load_features(
        "validation"
    )

    X_train = X_train["extended_hybrid"]
    X_validation = X_validation["extended_hybrid"]

    results = []

    best_models = {}
    best_scores = {}

    for model_name in [
        "logistic_regression",
        "linear_svm"
    ]:

        for c in C_VALUES:

            print("\n" + "=" * 50)
            print(f"Model: {model_name}")
            print(f"C: {c}")

            if model_name == "logistic_regression":

                model = LogisticRegression(
                    C=c,
                    max_iter=5000,
                    class_weight="balanced",
                    random_state=42
                )

            else:

                model = LinearSVC(
                    C=c,
                    max_iter=20000,
                    class_weight="balanced",
                    random_state=42
                )

            model.fit(X_train, y_train)

            predictions = model.predict(
                X_validation
            )

            result = {
                "model": model_name,
                "features": "extended_hybrid",
                "C": c,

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

            score = result["f1_macro"]

            print(
                f"Accuracy: {result['accuracy']:.4f}"
            )

            print(f"Macro F1: {score:.4f}")

            if score > best_scores.get(model_name, -1):

                best_scores[model_name] = score
                best_models[model_name] = model

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "f1_macro",
        ascending=False
    )

    results_df.to_csv(
        REPORTS / "hyperparameter_tuning_results.csv",
        index=False
    )

    for model_name, model in best_models.items():

        joblib.dump(
            model,
            MODELS / f"tuned_{model_name}.joblib"
        )

    best_result = results_df.iloc[0]

    best_model_name = best_result["model"]

    joblib.dump(
        best_models[best_model_name],
        MODELS / "best_tuned_model.joblib"
    )

    best_result.to_frame().T.to_csv(
        REPORTS / "best_tuned_model.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("HYPERPARAMETER TUNING RESULTS")
    print("=" * 60)

    print(results_df.to_string(index=False))

    print("\nBEST CONFIGURATION:")
    print(best_result.to_string())

    print("\nHyperparameter tuning completed successfully!")


if __name__ == "__main__":
    tune_models()
