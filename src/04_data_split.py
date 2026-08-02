import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split


feature_file = Path(
    "data/processed/credit_features.csv"
)

output_folder = Path(
    "data/processed"
)


credit_features = pd.read_csv(
    feature_file
)


train_data, temporary_data = train_test_split(
    credit_features,
    test_size=0.30,
    stratify=credit_features["target_bad"],
    random_state=42
)


validation_data, test_data = train_test_split(
    temporary_data,
    test_size=0.50,
    stratify=temporary_data["target_bad"],
    random_state=42
)


train_file = output_folder / "train_data.csv"

validation_file = (
    output_folder / "validation_data.csv"
)

test_file = output_folder / "test_data.csv"


train_data.to_csv(
    train_file,
    index=False
)

validation_data.to_csv(
    validation_file,
    index=False
)

test_data.to_csv(
    test_file,
    index=False
)


split_summary = pd.DataFrame(
    {
        "Split": [
            "Training",
            "Validation",
            "Test"
        ],
        "Rows": [
            len(train_data),
            len(validation_data),
            len(test_data)
        ],
        "Bad outcomes": [
            int(train_data["target_bad"].sum()),
            int(validation_data["target_bad"].sum()),
            int(test_data["target_bad"].sum())
        ],
        "Bad rate (%)": [
            train_data["target_bad"].mean() * 100,
            validation_data["target_bad"].mean() * 100,
            test_data["target_bad"].mean() * 100
        ]
    }
)


print("\n--- DATA SPLIT SUMMARY ---")

print(
    split_summary.to_string(
        index=False
    )
)


print("\n--- SPLIT VALIDATION ---")

total_split_rows = (
    len(train_data)
    + len(validation_data)
    + len(test_data)
)

print(
    "Original feature-table rows:",
    len(credit_features)
)

print(
    "Rows across all three splits:",
    total_split_rows
)

print(
    "All rows accounted for:",
    total_split_rows
    == len(credit_features)
)

print(
    "Training file:",
    train_file
)

print(
    "Validation file:",
    validation_file
)

print(
    "Test file:",
    test_file
)
