from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import arabic_reshaper

from bidi.algorithm import get_display
from matplotlib.font_manager import FontProperties

FEATURES = Path("data/processed/features")
REPORTS = Path("reports/results")
FIGURES = Path("reports/figures")

REPORTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

# Arabic font configuration
FONT_PATH = Path("C:/Windows/Fonts/arial.ttf")

if FONT_PATH.exists():
    ARABIC_FONT = FontProperties(
        fname=str(FONT_PATH)
    )
else:
    ARABIC_FONT = FontProperties(
        family="DejaVu Sans"
    )


def format_label(value):

    text = str(value)

    if any("\u0600" <= char <= "\u06FF" for char in text):
        return get_display(
            arabic_reshaper.reshape(text),
            base_dir="R"
        )

    return text


def plot_features(df, title, filename):

    df = df.sort_values("coefficient")

    labels = [
        format_label(x)
        for x in df["feature"]
    ]

    colors = [
        "#2563eb" if x > 0 else "#dc2626"
        for x in df["coefficient"]
    ]

    fig, ax = plt.subplots(figsize=(11, 8))

    positions = np.arange(len(labels))

    ax.barh(
        positions,
        df["coefficient"],
        color=colors
    )

    ax.set_yticks(positions)

    ax.set_yticklabels(
        labels,
        fontproperties=ARABIC_FONT,
        fontsize=11
    )

    ax.axvline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_title(title, fontsize=14)
    ax.set_xlabel("SVM coefficient")

    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def analyze_features():

    model = joblib.load(
        "models/tuned/tuned_linear_svm.joblib"
    )

    vectorizer = joblib.load(
        FEATURES / "tfidf_vectorizer.joblib"
    )

    linguistic_scaler = joblib.load(
        FEATURES / "linguistic_scaler.joblib"
    )

    assigned_scaler = joblib.load(
        FEATURES / "assigned_scaler.joblib"
    )

    tfidf_names = list(
        vectorizer.get_feature_names_out()
    )

    linguistic_names = [
        "word_count",
        "avg_word_length",
        "avg_sentence_length_words",
        "type_token_ratio",
        "function_word_ratio",
        "punctuation_count",
        "diacritics_count"
    ]

    assigned_names = [
        "letter_ratio",
        "short_word_ratio",
        "word_frequency_entropy",
        "double_quotes_count",
        "function_words_count"
    ]

    linguistic_names = list(
        getattr(
            linguistic_scaler,
            "feature_names_in_",
            linguistic_names
        )
    )

    assigned_names = list(
        getattr(
            assigned_scaler,
            "feature_names_in_",
            assigned_names
        )
    )

    names = (
        tfidf_names
        + linguistic_names
        + assigned_names
    )

    coefficients = model.coef_.ravel()

    assert list(model.classes_) == [0, 1]
    assert len(linguistic_names) == 7
    assert len(assigned_names) == 5
    assert len(names) == len(coefficients)
    assert np.isfinite(coefficients).all()

    df = pd.DataFrame({
        "feature": names,
        "coefficient": coefficients,
        "feature_type": (
            ["TF-IDF"] * len(tfidf_names)
            + ["Linguistic"] * 7
            + ["Assigned"] * 5
        )
    })

    df["absolute_importance"] = (
        df["coefficient"].abs()
    )

    df["direction"] = np.where(
        df["coefficient"] > 0,
        "AI",
        np.where(
            df["coefficient"] < 0,
            "Human",
            "Neutral"
        )
    )

    df = df.sort_values(
        "absolute_importance",
        ascending=False
    )

    df.to_csv(
        REPORTS / "feature_importance_all.csv",
        index=False,
        encoding="utf-8-sig"
    )

    top_ai = df[df["coefficient"] > 0].nlargest(
        20, "coefficient"
    )

    top_human = df[df["coefficient"] < 0].nsmallest(
        20, "coefficient"
    )

    handcrafted = df[
        df["feature_type"] != "TF-IDF"
    ]

    assigned = df[
        df["feature_type"] == "Assigned"
    ]

    outputs = [
        (top_ai, "top_ai_features"),
        (top_human, "top_human_features"),
        (handcrafted, "handcrafted_feature_importance"),
        (assigned, "assigned_feature_importance")
    ]

    for table, filename in outputs:

        table.to_csv(
            REPORTS / f"{filename}.csv",
            index=False,
            encoding="utf-8-sig"
        )

        plot_features(
            table,
            filename.replace("_", " ").title(),
            f"{filename}.png"
        )

    print("\nMODEL:", type(model).__name__)
    print("C:", model.C)
    print("TOTAL FEATURES:", len(names))

    print("\nTOP AI FEATURES:")
    print(top_ai.to_string(index=False))

    print("\nTOP HUMAN FEATURES:")
    print(top_human.to_string(index=False))

    print("\nHANDCRAFTED FEATURES:")
    print(handcrafted.to_string(index=False))

    print("\nASSIGNED FEATURES:")
    print(assigned.to_string(index=False))

    print("\nFeature importance completed successfully!")


if __name__ == "__main__":
    analyze_features()