"""Visualize final model evaluation results for Phase 3."""

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

COLORS = {
    "TF-IDF": "#2563EB",
    "Linguistic": "#F59E0B",
    "Hybrid": "#16A34A"
}


def visualize_results():

    FIGURES.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        REPORTS / "final_test_results.csv"
    )

    metrics = {
        "accuracy": "Accuracy",
        "precision_macro": "Macro Precision",
        "recall_macro": "Macro Recall",
        "f1_macro": "Macro F1-score"
    }

    for metric, title in metrics.items():

        ordered = df.sort_values(
            metric, ascending=True
        )

        labels = (
            ordered["model"]
            + " - "
            + ordered["features"]
        )

        values = ordered[metric] * 100

        colors = ordered["features"].map(COLORS)

        fig, ax = plt.subplots(figsize=(12, 6))

        bars = ax.barh(
            labels,
            values,
            color=colors
        )

        ax.bar_label(
            bars,
            fmt="%.2f%%",
            padding=4,
            fontsize=10
        )

        ax.set_xlim(0, 108)
        ax.set_xlabel("Score (%)")
        ax.set_title(
            f"Final Test Results - {title}",
            fontsize=15,
            fontweight="bold"
        )

        ax.grid(
            axis="x",
            linestyle="--",
            alpha=0.3
        )

        ax.set_axisbelow(True)

        legend = [
            Patch(color=color, label=name)
            for name, color in COLORS.items()
        ]

        ax.legend(
            handles=legend,
            loc="lower right"
        )

        plt.tight_layout()

        plt.savefig(
            FIGURES / f"comparison_{metric}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

    # Compare feature extraction approaches
    # using the same two classifiers.

    comparison = df[
        df["model"].isin([
            "Linear SVM",
            "Logistic Regression"
        ])
    ].pivot(
        index="features",
        columns="model",
        values="f1_macro"
    )

    comparison = comparison.reindex([
        "Linguistic",
        "TF-IDF",
        "Hybrid"
    ]) * 100

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(comparison))
    width = 0.35

    bars1 = ax.bar(
        x - width / 2,
        comparison["Linear SVM"],
        width,
        label="Linear SVM",
        color="#2563EB"
    )

    bars2 = ax.bar(
        x + width / 2,
        comparison["Logistic Regression"],
        width,
        label="Logistic Regression",
        color="#16A34A"
    )

    ax.bar_label(bars1, fmt="%.2f%%", padding=3)
    ax.bar_label(bars2, fmt="%.2f%%", padding=3)

    ax.set_xticks(x)
    ax.set_xticklabels(comparison.index)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Macro F1-score (%)")

    ax.set_title(
        "Comparison of Feature Extraction Approaches",
        fontsize=14,
        fontweight="bold"
    )

    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()

    plt.savefig(
        FIGURES / "feature_approaches_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nFinal visualization completed successfully!")
    print("Figures saved in:", FIGURES)


if __name__ == "__main__":
    visualize_results()
    