
from pathlib import Path

import numpy as np
import pandas as pd


REPORTS = Path("reports")
RESULTS = REPORTS / "results"
OUTPUT = REPORTS / "comprehensive"

METRICS = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro"
]


def normalize_name(name):

    return str(name).strip().lower().replace(" ", "_")


def merge_results():

    validation_rows = []

    def add_result(row, model_id, **extra):

        result = {
            "model": model_id
        }

        for metric in METRICS:

            result[f"validation_{metric}"] = row[metric]

        result.update(extra)

        validation_rows.append(result)

    # Traditional machine learning models

    traditional_files = [
        (
            RESULTS / "validation_results_tfidf.csv",
            "tfidf"
        ),
        (
            RESULTS / "validation_results_linguistic.csv",
            "linguistic"
        ),
        (
            REPORTS / "hybrid_validation_results.csv",
            "hybrid"
        )
    ]

    for path, features in traditional_files:

        data = pd.read_csv(path)

        for _, row in data.iterrows():

            name = normalize_name(row["model"])

            if features == "hybrid":

                model_id = f"hybrid_{name}"

            else:

                model_id = f"{name}_{features}"

            add_result(row, model_id)

    # Assigned and extended features

    assigned = pd.read_csv(
        RESULTS / "assigned_validation_results.csv"
    )

    for _, row in assigned.iterrows():

        model_id = (
            f"{row['features']}_{row['model']}"
        )

        add_result(row, model_id)

    # AraBERT models

    bert = pd.read_csv(
        RESULTS / "bert_validation_results.csv"
    )

    bert_mapping = {
        "BERT + Logistic Regression":
            "bert_logistic_regression",

        "BERT + Linear SVM":
            "bert_linear_svm",

        "BERT + Gaussian NB":
            "bert_gaussian_nb"
    }

    for _, row in bert.iterrows():

        model_id = bert_mapping[row["model"]]

        add_result(row, model_id)

    # Tuned models

    tuning = pd.read_csv(
        RESULTS / "hyperparameter_tuning_results.csv"
    )

    best_tuned = (
        tuning.sort_values(
            "f1_macro",
            ascending=False
        )
        .drop_duplicates("model")
    )

    for _, row in best_tuned.iterrows():

        model_id = f"tuned_{row['model']}"

        add_result(
            row,
            model_id,
            tuned_C=row["C"]
        )

    # Deep learning model

    mlp = pd.read_csv(
        RESULTS / "mlp_validation_results.csv"
    )

    assert len(mlp) == 1

    row = mlp.iloc[0]

    add_result(
        row,
        "bert_mlp",
        best_epoch=row["epoch"],
        validation_roc_auc=row["roc_auc"]
    )

    validation = pd.DataFrame(
        validation_rows
    )

    # Normalize alternative model names

    validation["model"] = validation["model"].replace({
        "gaussian_nb_linguistic":
            "gaussian_naive_bayes_linguistic",

        "multinomial_nb_tfidf":
            "multinomial_naive_bayes_tfidf"
    })

    # Load comprehensive test results

    test = pd.read_csv(
        OUTPUT / "comprehensive_test_results.csv"
    )

    test = test.rename(
        columns={
            metric: f"test_{metric}"
            for metric in METRICS + ["roc_auc"]
        }
    )

    # Verify completeness

    assert len(validation) == 23
    assert len(test) == 23

    assert validation["model"].is_unique
    assert test["model"].is_unique

    validation_models = set(
        validation["model"]
    )

    test_models = set(
        test["model"]
    )

    missing_validation = (
        test_models - validation_models
    )

    missing_test = (
        validation_models - test_models
    )

    if missing_validation or missing_test:

        print(
            "Missing validation models:",
            missing_validation
        )

        print(
            "Missing test models:",
            missing_test
        )

        raise ValueError(
            "Model names do not match."
        )

    merged = validation.merge(
        test,
        on="model",
        how="inner",
        validate="one_to_one"
    )

    assert len(merged) == 23

    required_metrics = [
        f"{split}_{metric}"
        for split in ["validation", "test"]
        for metric in METRICS
    ] + ["test_roc_auc"]

    assert np.isfinite(
        merged[required_metrics].to_numpy()
    ).all()

    assert (
        merged[required_metrics]
        .ge(0)
        .all()
        .all()
    )

    assert (
        merged[required_metrics]
        .le(1)
        .all()
        .all()
    )

    # Performance difference

    merged["f1_gap"] = (
        merged["validation_f1_macro"]
        - merged["test_f1_macro"]
    )

    # Rank models independently

    merged["validation_rank"] = (
        merged["validation_f1_macro"]
        .rank(
            ascending=False,
            method="min"
        )
        .astype(int)
    )

    merged["test_rank"] = (
        merged["test_f1_macro"]
        .rank(
            ascending=False,
            method="min"
        )
        .astype(int)
    )

    merged = merged.sort_values(
        "validation_rank"
    )

    # Confirm selected model

    selected = merged[
        merged["selected_on_validation"] == True
    ]

    assert len(selected) == 1
    assert selected.iloc[0]["model"] == "bert_mlp"
    assert selected.iloc[0]["validation_rank"] == 1

    # Organize final table

    columns = [
        "model",
        "features",
        "selected_on_validation",
        "validation_rank",
        "test_rank",
        "validation_accuracy",
        "validation_precision_macro",
        "validation_recall_macro",
        "validation_f1_macro",
        "validation_roc_auc",
        "test_accuracy",
        "test_precision_macro",
        "test_recall_macro",
        "test_f1_macro",
        "test_roc_auc",
        "f1_gap",
        "tuned_C",
        "best_epoch"
    ]

    merged = merged[columns]

    merged.to_csv(
        OUTPUT / "final_combined_results.csv",
        index=False
    )

    # Percentage-based summary for reporting

    summary = merged[[
        "model",
        "validation_rank",
        "test_rank",
        "validation_accuracy",
        "validation_f1_macro",
        "test_accuracy",
        "test_f1_macro",
        "test_roc_auc",
        "f1_gap"
    ]].copy()

    percentage_columns = [
        "validation_accuracy",
        "validation_f1_macro",
        "test_accuracy",
        "test_f1_macro",
        "test_roc_auc",
        "f1_gap"
    ]

    summary[percentage_columns] = (
        summary[percentage_columns] * 100
    ).round(4)

    summary.to_csv(
        OUTPUT / "final_results_summary_percent.csv",
        index=False
    )

    print("\n" + "=" * 80)
    print("FINAL COMBINED RESULTS (%)")
    print("=" * 80)

    print(summary.to_string(index=False))

    print("\nTotal models:", len(merged))

    print(
        "Selected model:",
        selected.iloc[0]["model"]
    )

    print(
        "\nResults merged successfully!"
    )


if __name__ == "__main__":
    merge_results()
