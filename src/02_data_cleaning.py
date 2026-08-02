import pandas as pd
import numpy as np
from pathlib import Path


raw_file = Path("data/raw/cs-training.csv")
processed_folder = Path("data/processed")
processed_file = processed_folder / "credit_data_cleaned.csv"


credit_data = pd.read_csv(raw_file)

credit_data = credit_data.drop(columns=["Unnamed: 0"])


rows_before_cleaning = len(credit_data)

duplicate_rows = credit_data.duplicated().sum()

credit_data = credit_data.drop_duplicates().copy()

rows_after_duplicate_removal = len(credit_data)


invalid_age_count = (credit_data["age"] <= 0).sum()

credit_data.loc[
    credit_data["age"] <= 0,
    "age"
] = np.nan


delinquency_columns = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate"
]


print("\n--- DELINQUENCY SENTINEL REPLACEMENTS ---")

for column in delinquency_columns:

    sentinel_count = credit_data[column].isin([96, 98]).sum()

    print(column, "values replaced:", sentinel_count)

    credit_data.loc[
        credit_data[column].isin([96, 98]),
        column
    ] = np.nan


processed_folder.mkdir(parents=True, exist_ok=True)

credit_data.to_csv(processed_file, index=False)


print("\n--- CLEANING SUMMARY ---")

print("Rows before cleaning:", rows_before_cleaning)

print("Exact duplicate rows removed:", duplicate_rows)

print(
    "Rows after duplicate removal:",
    rows_after_duplicate_removal
)

print(
    "Invalid age values replaced with missing:",
    invalid_age_count
)

print(
    "Remaining duplicate rows:",
    credit_data.duplicated().sum()
)

print(
    "Remaining age values equal to or below zero:",
    (credit_data["age"] <= 0).sum()
)

print(
    "Cleaned file saved to:",
    processed_file
)

print("\n--- CLEANED DATASET MISSING VALUES ---")

print(credit_data.isnull().sum())
