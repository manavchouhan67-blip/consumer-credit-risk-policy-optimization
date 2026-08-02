import pandas as pd

file_path = "data/raw/cs-training.csv"
credit_data = pd.read_csv(file_path)
credit_data = credit_data.drop(columns=["Unnamed: 0"])

print(credit_data.head())

print("\n--- DATASET SIZE ---")
print("Number of rows:", credit_data.shape[0])
print("Number of columns:", credit_data.shape[1])

print("\n--- COLUMN NAMES ---")
for column in credit_data.columns:
    print(column)

print("\n--- MISSING VALUES ---")
print(credit_data.isnull().sum())

print("\n--- TARGET COUNTS ---")
print(credit_data["SeriousDlqin2yrs"].value_counts())

print("\n--- TARGET PERCENTAGES ---")
print(credit_data["SeriousDlqin2yrs"].value_counts(normalize=True) * 100)
print("\n--- DUPLICATE ROWS ---")
print(credit_data.duplicated().sum())

print("\n--- DATA TYPES ---")
print(credit_data.dtypes)
print("\n--- SUMMARY STATISTICS ---")

summary_statistics = credit_data.describe(
    percentiles=[0.01, 0.05, 0.50, 0.95, 0.99]
).transpose()

selected_statistics = summary_statistics[
    ["min", "mean", "50%", "95%", "99%", "max"]
]

print(selected_statistics.to_string())


print("\n--- SUSPICIOUS VALUE COUNTS ---")

print(
    "Age equal to or below zero:",
    (credit_data["age"] <= 0).sum()
)

print(
    "Utilization above 100%:",
    (
        credit_data["RevolvingUtilizationOfUnsecuredLines"] > 1
    ).sum()
)

print(
    "Debt ratio above 100%:",
    (credit_data["DebtRatio"] > 1).sum()
)


delinquency_columns = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate"
]

for column in delinquency_columns:
    sentinel_count = credit_data[column].isin([96, 98]).sum()
    print(column, "- values equal to 96 or 98:", sentinel_count)
    print("\n--- DEBT RATIO AND MISSING INCOME ---")

income_is_missing = credit_data["MonthlyIncome"].isnull()
debt_ratio_above_one = credit_data["DebtRatio"] > 1

print(
    "Total rows with missing income:",
    income_is_missing.sum()
)

print(
    "Missing-income rows with DebtRatio above 1:",
    (income_is_missing & debt_ratio_above_one).sum()
)

print(
    "Reported-income rows with DebtRatio above 1:",
    (~income_is_missing & debt_ratio_above_one).sum()
)

print(
    "Median DebtRatio when income is missing:",
    credit_data.loc[income_is_missing, "DebtRatio"].median()
)

print(
    "Median DebtRatio when income is reported:",
    credit_data.loc[~income_is_missing, "DebtRatio"].median()
)


print("\n--- DELINQUENCY SENTINEL CHECK ---")

sentinel_flags = credit_data[delinquency_columns].isin([96, 98])

print(
    "Rows containing 96 or 98 in any delinquency column:",
    sentinel_flags.any(axis=1).sum()
)

print(
    "Rows containing 96 or 98 in all three delinquency columns:",
    sentinel_flags.all(axis=1).sum()
)
