
from pathlib import Path
from copy import deepcopy

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


FEATURES = Path("data/processed/bert_features")
SPLITS = Path("data/processed/splits")
MODELS = Path("models/deep_learning")
REPORTS = Path("reports/results")
FIGURES = Path("reports/figures")

MODELS.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

MAX_EPOCHS = 50
PATIENCE = 7


def load_data(name):

    X = np.load(
        FEATURES / f"X_{name}_bert.npy"
    )

    y = np.load(
        FEATURES / f"y_{name}.npy"
    ).ravel()

    original_labels = pd.read_csv(
        SPLITS / f"{name}.csv"
    )["label"].to_numpy()

    assert X.shape[1] == 768
    assert X.shape[0] == len(y)
    assert np.isfinite(X).all()
    assert np.array_equal(y, original_labels)
    assert set(np.unique(y)) == {0, 1}

    return X, y


def train_deep_learning():

    X_train, y_train = load_data("train")

    X_validation, y_validation = load_data(
        "validation"
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)

    X_validation = scaler.transform(
        X_validation
    )

    sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train
    )

    model = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        solver="adam",
        alpha=0.0001,
        batch_size=128,
        learning_rate_init=0.001,
        random_state=42,
        early_stopping=False
    )

    history = []

    best_model = None
    best_result = None
    best_f1 = -1
    patience_counter = 0

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_validation.shape)

    print("\nStarting neural network training...\n")

    for epoch in range(1, MAX_EPOCHS + 1):

        model.partial_fit(
            X_train,
            y_train,
            classes=np.array([0, 1]),
            sample_weight=sample_weights
        )

        predictions = model.predict(
            X_validation
        )

        probabilities = model.predict_proba(
            X_validation
        )[:, 1]

        result = {
            "epoch": epoch,
            "training_loss": model.loss_,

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
            ),

            "roc_auc": roc_auc_score(
                y_validation,
                probabilities
            )
        }

        history.append(result)

        score = result["f1_macro"]

        print(
            f"Epoch {epoch:02d} | "
            f"Loss: {model.loss_:.4f} | "
            f"Accuracy: {result['accuracy']:.4f} | "
            f"Macro F1: {score:.4f} | "
            f"ROC-AUC: {result['roc_auc']:.4f}",
            flush=True
        )

        if score > best_f1:

            best_f1 = score
            best_model = deepcopy(model)
            best_result = result.copy()

            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print("\nEarly stopping activated.")
            break

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        REPORTS / "mlp_training_history.csv",
        index=False
    )

    best_result["model"] = "mlp"
    best_result["features"] = "bert"

    results_df = pd.DataFrame([best_result])

    results_df.to_csv(
        REPORTS / "mlp_validation_results.csv",
        index=False
    )

    joblib.dump(
        best_model,
        MODELS / "bert_mlp.joblib"
    )

    joblib.dump(
        scaler,
        MODELS / "mlp_scaler.joblib"
    )

    plt.figure(figsize=(9, 5))

    plt.plot(
        history_df["epoch"],
        history_df["training_loss"],
        marker="o",
        label="Training Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("MLP Training Loss")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES / "mlp_training_loss.png",
        dpi=300
    )

    plt.close()

    plt.figure(figsize=(9, 5))

    plt.plot(
        history_df["epoch"],
        history_df["f1_macro"],
        marker="o",
        label="Validation Macro F1"
    )

    plt.axvline(
        best_result["epoch"],
        linestyle="--",
        label="Best Epoch"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Macro F1-score")
    plt.title("MLP Validation Performance")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES / "mlp_validation_f1.png",
        dpi=300
    )

    plt.close()

    print("\n" + "=" * 60)
    print("BEST MLP VALIDATION RESULTS")
    print("=" * 60)

    print(results_df.to_string(index=False))

    print("\nDeep learning training completed successfully!")


if __name__ == "__main__":
    train_deep_learning()
