
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


SPLITS = Path("data/processed/splits")
REPORTS = Path("reports/comprehensive")
OUTPUT = REPORTS / "error_analysis"

OUTPUT.mkdir(parents=True, exist_ok=True)

SELECTED_MODEL = "bert_mlp"


def summarize_groups(data, column):

    summary = data.groupby(
        column,
        dropna=False
    ).agg(
        total_samples=("is_error", "size"),
        incorrect=("is_error", "sum")
    ).reset_index()

    summary["correct"] = (
        summary["total_samples"]
        - summary["incorrect"]
    )

    summary["error_rate"] = (
        summary["incorrect"]
        / summary["total_samples"]
    )

    summary["accuracy"] = (
        1 - summary["error_rate"]
    )

    return summary.sort_values(
        "error_rate",
        ascending=False
    )


def plot_error_rates(summary, column, title, filename):

    plt.figure(figsize=(10, 6))

    plt.bar(
        summary[column].astype(str),
        summary["error_rate"] * 100
    )

    plt.ylabel("Error Rate (%)")
    plt.title(title)
    plt.xticks(rotation=25, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / filename,
        dpi=300
    )

    plt.close()


def analyze_errors():

    data = pd.read_csv(
        SPLITS / "test.csv"
    )

    predictions = pd.read_csv(
        REPORTS / "all_test_predictions.csv"
    )

    assert len(data) == len(predictions)

    assert np.array_equal(
        predictions["sample_index"].to_numpy(),
        np.arange(len(data))
    )

    assert np.array_equal(
        data["label"].to_numpy(),
        predictions["true_label"].to_numpy()
    )

    data["predicted_label"] = predictions[
        SELECTED_MODEL
    ].to_numpy()

    data["is_error"] = (
        data["label"] != data["predicted_label"]
    )

    data["actual_class"] = data["label"].map({
        0: "Human",
        1: "AI"
    })

    data["predicted_class"] = data[
        "predicted_label"
    ].map({
        0: "Human",
        1: "AI"
    })

    data["error_type"] = np.select(
        [
            (data["label"] == 0)
            & (data["predicted_label"] == 1),

            (data["label"] == 1)
            & (data["predicted_label"] == 0)
        ],
        [
            "False Positive",
            "False Negative"
        ],
        default="Correct"
    )

    data["word_count"] = (
        data["text"]
        .fillna("")
        .str.split()
        .str.len()
    )

    data["character_count"] = (
        data["text"]
        .fillna("")
        .str.len()
    )

    errors = data[data["is_error"]].copy()

    assert len(errors) == 103

    errors.to_csv(
        OUTPUT / "misclassified_samples.csv",
        index=False,
        encoding="utf-8-sig"
    )

    errors[
        errors["error_type"] == "False Positive"
    ].to_csv(
        OUTPUT / "false_positives.csv",
        index=False,
        encoding="utf-8-sig"
    )

    errors[
        errors["error_type"] == "False Negative"
    ].to_csv(
        OUTPUT / "false_negatives.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Error analysis by actual class

    class_summary = summarize_groups(
        data,
        "actual_class"
    )

    class_summary.to_csv(
        OUTPUT / "errors_by_class.csv",
        index=False
    )

    # Error analysis by AI generation source

    ai_data = data[
        data["label"] == 1
    ].copy()

    source_summary = summarize_groups(
        ai_data,
        "source_model"
    )

    source_summary.to_csv(
        OUTPUT / "errors_by_source_model.csv",
        index=False
    )

    # Error analysis by dataset subset

    subset_summary = summarize_groups(
        data,
        "subset"
    )

    subset_summary.to_csv(
        OUTPUT / "errors_by_subset.csv",
        index=False
    )

    # Error analysis by subset and actual class

    subset_class_summary = summarize_groups(
        data,
        ["subset", "actual_class"]
    )

    subset_class_summary.to_csv(
        OUTPUT / "errors_by_subset_and_class.csv",
        index=False
    )

    # Text length analysis

    length_summary = data.groupby(
        ["actual_class", "is_error"]
    ).agg(
        samples=("word_count", "size"),
        mean_words=("word_count", "mean"),
        median_words=("word_count", "median"),
        std_words=("word_count", "std"),
        mean_characters=("character_count", "mean")
    ).reset_index()

    length_summary.to_csv(
        OUTPUT / "text_length_analysis.csv",
        index=False
    )

    # Error rate by text length group

    data["length_group"] = pd.cut(
        data["word_count"],
        bins=[-1, 50, 100, 150, 200, np.inf],
        labels=[
            "0-50",
            "51-100",
            "101-150",
            "151-200",
            "201+"
        ]
    )

    length_group_summary = summarize_groups(
        data,
        ["actual_class", "length_group"]
    )

    length_group_summary.to_csv(
        OUTPUT / "errors_by_length_group.csv",
        index=False
    )

    # Visualizations

    plot_error_rates(
        class_summary,
        "actual_class",
        "Error Rate by Actual Class",
        "errors_by_class.png"
    )

    plot_error_rates(
        source_summary,
        "source_model",
        "AI Detection Error Rate by Source Model",
        "errors_by_source_model.png"
    )

    plot_error_rates(
        subset_summary,
        "subset",
        "Error Rate by Dataset Subset",
        "errors_by_subset.png"
    )

    plt.figure(figsize=(9, 6))

    plt.boxplot(
        [
            data.loc[
                ~data["is_error"],
                "word_count"
            ],

            data.loc[
                data["is_error"],
                "word_count"
            ]
        ],
        tick_labels=[
            "Correctly Classified",
            "Misclassified"
        ],
        showfliers=False
    )

    plt.ylabel("Word Count")
    plt.title("Text Length and Classification Errors")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "text_length_comparison.png",
        dpi=300
    )

    plt.close()

    # Print results

    print("\n" + "=" * 60)
    print("ERROR ANALYSIS SUMMARY")
    print("=" * 60)

    print("Total samples:", len(data))
    print("Correct predictions:", (~data["is_error"]).sum())
    print("Incorrect predictions:", len(errors))
    print("Error rate:", round(data["is_error"].mean(), 6))

    print("\nERROR TYPES:")
    print(errors["error_type"].value_counts())

    print("\nERRORS BY CLASS:")
    print(class_summary.to_string(index=False))

    print("\nERRORS BY AI SOURCE MODEL:")
    print(source_summary.to_string(index=False))

    print("\nERRORS BY DATASET SUBSET:")
    print(subset_summary.to_string(index=False))

    print("\nTEXT LENGTH ANALYSIS:")
    print(length_summary.to_string(index=False))

    print("\nERRORS BY TEXT LENGTH GROUP:")
    print(length_group_summary.to_string(index=False))

    print("\nError analysis completed successfully!")


if __name__ == "__main__":
    analyze_errors()
