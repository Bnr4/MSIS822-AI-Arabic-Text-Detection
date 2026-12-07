
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz, hstack, csr_matrix

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

from src.assigned_training import load_features
from src.deep_learning import load_data


FEATURES = Path("data/processed/features")
MODELS = Path("models")
OUTPUT = Path("reports/comprehensive")
FIGURES = OUTPUT / "figures"
MATRICES = OUTPUT / "confusion_matrices"
CLASSIFICATION = OUTPUT / "classification_reports"

for folder in [
    OUTPUT, FIGURES, MATRICES, CLASSIFICATION
]:
    folder.mkdir(parents=True, exist_ok=True)


SELECTED_MODEL = "bert_mlp"


def prepare_test_features():

    extended, y = load_features("test")

    tfidf = load_npz(
        FEATURES / "X_test_tfidf.npz"
    )

    linguistic = np.load(
        FEATURES / "X_test_linguistic.npy"
    )

    hybrid = hstack([
        tfidf,
        csr_matrix(linguistic)
    ], format="csr")

    bert, bert_y = load_data("test")

    assert np.array_equal(y, bert_y)
    assert len(y) == 6375

    bert_scaler = joblib.load(
        MODELS / "bert/bert_scaler.joblib"
    )

    mlp_scaler = joblib.load(
        MODELS / "deep_learning/mlp_scaler.joblib"
    )

    features = {
        "tfidf": tfidf,
        "linguistic": linguistic,
        "hybrid": hybrid,
        "bert": bert_scaler.transform(bert),
        "bert_mlp": mlp_scaler.transform(bert),
        **extended
    }

    return features, y


def get_model_configurations():

    configurations = []

    traditional = [
        ("gaussian_naive_bayes_linguistic", "linguistic"),
        ("hybrid_linear_svm", "hybrid"),
        ("hybrid_logistic_regression", "hybrid"),
        ("linear_svm_linguistic", "linguistic"),
        ("linear_svm_tfidf", "tfidf"),
        ("logistic_regression_linguistic", "linguistic"),
        ("logistic_regression_tfidf", "tfidf"),
        ("multinomial_naive_bayes_tfidf", "tfidf")
    ]

    for name, feature in traditional:

        configurations.append((
            name,
            MODELS / f"{name}.joblib",
            feature
        ))

    assigned = [
        ("assigned_gaussian_nb", "assigned"),
        ("assigned_linear_svm", "assigned"),
        ("assigned_logistic_regression", "assigned"),

        ("extended_hybrid_linear_svm", "extended_hybrid"),
        ("extended_hybrid_logistic_regression", "extended_hybrid"),
        ("extended_hybrid_random_forest", "extended_hybrid"),

        ("extended_linguistic_gaussian_nb", "extended_linguistic"),
        ("extended_linguistic_linear_svm", "extended_linguistic"),
        ("extended_linguistic_logistic_regression", "extended_linguistic")
    ]

    for name, feature in assigned:

        configurations.append((
            name,
            MODELS / "assigned" / f"{name}.joblib",
            feature
        ))

    for name in [
        "bert_gaussian_nb",
        "bert_linear_svm",
        "bert_logistic_regression"
    ]:

        configurations.append((
            name,
            MODELS / "bert" / f"{name}.joblib",
            "bert"
        ))

    for name in [
        "tuned_linear_svm",
        "tuned_logistic_regression"
    ]:

        configurations.append((
            name,
            MODELS / "tuned" / f"{name}.joblib",
            "extended_hybrid"
        ))

    configurations.append((
        "bert_mlp",
        MODELS / "deep_learning/bert_mlp.joblib",
        "bert_mlp"
    ))

    assert len(configurations) == 23

    return configurations


def get_scores(model, X):

    if hasattr(model, "predict_proba"):

        positive_index = list(
            model.classes_
        ).index(1)

        return model.predict_proba(X)[:, positive_index]

    if hasattr(model, "decision_function"):

        return model.decision_function(X)

    raise ValueError("Model does not support ROC scores")


def evaluate_models():

    configurations = get_model_configurations()

    for name, path, feature in configurations:

        if not path.exists():
            raise FileNotFoundError(path)

    X_test, y_test = prepare_test_features()

    results = []
    curves = {}

    predictions_table = pd.DataFrame({
        "sample_index": np.arange(len(y_test)),
        "true_label": y_test
    })

    print("Test samples:", len(y_test))
    print("Total models:", len(configurations))
    print("Selected model:", SELECTED_MODEL)

    for name, path, feature in configurations:

        print("\nEvaluating:", name, flush=True)

        model = joblib.load(path)

        X = X_test[feature]

        assert model.n_features_in_ == X.shape[1]
        assert np.array_equal(model.classes_, [0, 1])

        predictions = model.predict(X)

        scores = get_scores(model, X)

        auc = roc_auc_score(y_test, scores)

        result = {
            "model": name,
            "features": feature,
            "selected_on_validation": name == SELECTED_MODEL,

            "accuracy": accuracy_score(
                y_test, predictions
            ),

            "precision_macro": precision_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            ),

            "recall_macro": recall_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            ),

            "f1_macro": f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            ),

            "roc_auc": auc
        }

        results.append(result)

        predictions_table[name] = predictions

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        )

        pd.DataFrame(
            matrix,
            index=["Actual Human", "Actual AI"],
            columns=["Predicted Human", "Predicted AI"]
        ).to_csv(MATRICES / f"{name}.csv")

        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=["Human", "AI"]
        )

        fig, ax = plt.subplots(figsize=(6, 5))

        display.plot(
            ax=ax,
            cmap="Blues",
            colorbar=False
        )

        ax.set_title(name.replace("_", " "))

        fig.tight_layout()

        fig.savefig(
            MATRICES / f"{name}.png",
            dpi=300
        )

        plt.close(fig)

        report = classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Human", "AI"],
            output_dict=True,
            zero_division=0
        )

        pd.DataFrame(report).T.to_csv(
            CLASSIFICATION / f"{name}.csv"
        )

        fpr, tpr, thresholds = roc_curve(
            y_test, scores
        )

        curves[name] = (fpr, tpr, auc)

        pd.DataFrame({
            "fpr": fpr,
            "tpr": tpr,
            "threshold": thresholds
        }).to_csv(
            OUTPUT / f"roc_{name}.csv",
            index=False
        )

        plt.figure(figsize=(7, 6))

        plt.plot(
            fpr,
            tpr,
            label=f"AUC = {auc:.4f}"
        )

        plt.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="gray"
        )

        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(name.replace("_", " "))
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            FIGURES / f"roc_{name}.png",
            dpi=300
        )

        plt.close()

        print(f"Accuracy: {result['accuracy']:.4f}")
        print(f"Macro F1: {result['f1_macro']:.4f}")
        print(f"ROC-AUC: {auc:.4f}")

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "f1_macro",
        ascending=False
    )

    results_df.to_csv(
        OUTPUT / "comprehensive_test_results.csv",
        index=False
    )

    predictions_table.to_csv(
        OUTPUT / "all_test_predictions.csv",
        index=False
    )

    for metric in [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "roc_auc"
    ]:

        ordered = results_df.sort_values(metric)

        plt.figure(figsize=(12, 11))

        plt.barh(
            ordered["model"],
            ordered[metric] * 100
        )

        plt.xlabel("Score (%)")
        plt.xlim(0, 105)
        plt.title(f"Model Comparison: {metric}")
        plt.grid(axis="x", alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            FIGURES / f"comparison_{metric}.png",
            dpi=300
        )

        plt.close()

    # Fixed comparison models chosen before test evaluation.

    comparison_models = [
        "bert_mlp",
        "tuned_linear_svm",
        "tuned_logistic_regression",
        "bert_logistic_regression",
        "hybrid_linear_svm",
        "linear_svm_tfidf"
    ]

    plt.figure(figsize=(10, 8))

    for name in comparison_models:

        fpr, tpr, auc = curves[name]

        plt.plot(
            fpr,
            tpr,
            label=f"{name} ({auc:.4f})"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend(loc="lower right", fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURES / "roc_comparison.png",
        dpi=300
    )

    plt.close()

    selected = results_df[
        results_df["selected_on_validation"]
    ]

    selected.to_csv(
        OUTPUT / "selected_model_test_results.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("COMPREHENSIVE TEST RESULTS")
    print("=" * 70)

    print(results_df.to_string(index=False))

    print("\nSELECTED MODEL TEST RESULTS:")

    print(selected.to_string(index=False))

    print("\nTotal evaluated models:", len(results_df))

    print("\nComprehensive evaluation completed successfully!")


if __name__ == "__main__":
    evaluate_models()

