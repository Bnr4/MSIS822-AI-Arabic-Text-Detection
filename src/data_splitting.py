"""Phase 3: Data splitting with duplicate leakage prevention."""

from pathlib import Path
from itertools import combinations
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def split_data():

    df = pd.read_csv("data/processed/texts_processed.csv")

    # Connect groups containing identical normalized texts
    parent = {g: g for g in df["group_id"].unique()}

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    def union(a, b):
        parent[find(a)] = find(b)

    seen = {}

    for group, text in zip(
        df["group_id"], df["normalized_text"]
    ):
        if pd.isna(text) or not str(text).strip():
            continue

        if text in seen:
            union(group, seen[text])
        else:
            seen[text] = group

    df["split_group"] = df["group_id"].map(find)

    # Split into training and temporary sets
    splitter = GroupShuffleSplit(
        n_splits=1,
        train_size=0.70,
        random_state=42
    )

    train_idx, temp_idx = next(
        splitter.split(df, groups=df["split_group"])
    )

    train = df.iloc[train_idx].copy()
    temp = df.iloc[temp_idx].copy()

    # Split temporary set into validation and test
    splitter = GroupShuffleSplit(
        n_splits=1,
        train_size=0.50,
        random_state=42
    )

    val_idx, test_idx = next(
        splitter.split(temp, groups=temp["split_group"])
    )

    validation = temp.iloc[val_idx].copy()
    test = temp.iloc[test_idx].copy()

    splits = {
        "train": train,
        "validation": validation,
        "test": test
    }

    # Verify that all records are preserved
    assert sum(len(d) for d in splits.values()) == len(df)

    # Verify group and text overlap
    print("Leakage verification:")

    for a, b in combinations(splits, 2):

        groups_a = set(splits[a]["group_id"])
        groups_b = set(splits[b]["group_id"])

        texts_a = set(
            splits[a]["normalized_text"].dropna()
        ) - {""}

        texts_b = set(
            splits[b]["normalized_text"].dropna()
        ) - {""}

        group_overlap = len(groups_a & groups_b)
        text_overlap = len(texts_a & texts_b)

        print(f"\n{a} vs {b}")
        print(f"Group overlap: {group_overlap}")
        print(f"Text overlap: {text_overlap}")

        assert group_overlap == 0
        assert text_overlap == 0

    # Save verified datasets
    output = Path("data/processed/splits")
    output.mkdir(parents=True, exist_ok=True)

    for name, data in splits.items():

        data = data.drop(columns=["split_group"])

        data.to_csv(output / f"{name}.csv", index=False)

        print(f"\n{name.upper()}")
        print(f"Texts: {len(data)}")
        print(f"Percentage: {len(data) / len(df):.2%}")
        print(data["label"].value_counts())

    print("\nTotal texts:", len(df))
    print("Data splitting completed successfully!")


if __name__ == "__main__":
    split_data()