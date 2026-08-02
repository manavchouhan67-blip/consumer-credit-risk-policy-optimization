import pandas as pd
import numpy as np
from pathlib import Path


cleaned_file = Path(
    "data/processed/credit_data_cleaned.csv"
)

credit_data = pd.read_csv(cleaned_file)


credit_features = pd.DataFrame(
    index=credit_data.index
)


credit_features["target_bad"] = (
    credit_data["SeriousDlqin2yrs"]
)


raw_utilization = (
    credit_data[
        "RevolvingUtilizationOfUnsecuredLines"
    ]
)


credit_features["utilization_capped"] = (
    raw_utilization.clip(
        lower=0,
        upper=5
    )
)


credit_features["utilization_over_100pct"] = (
    raw_utilization > 1
).astype(int)


income_is_missing = (
    credit_data["MonthlyIncome"].isnull()
)


credit_features["income_missing"] = (
    income_is_missing.astype(int)
)


credit_features["monthly_income_log"] = np.log1p(
    credit_data["MonthlyIncome"].clip(
        lower=0,
        upper=250000
    )
)


reported_income_debt_ratio = (
    credit_data["DebtRatio"].where(
        ~income_is_missing
    )
)


credit_features[
    "debt_ratio_reported_capped"
] = reported_income_debt_ratio.clip(
    lower=0,
    upper=5
)


debt_burden_when_income_missing = (
    credit_data["DebtRatio"].where(
        income_is_missing,
        0
    )
)


credit_features[
    "debt_burden_no_income_log"
] = np.log1p(
    debt_burden_when_income_missing.clip(
        lower=0,
        upper=100000
    )
)


print("\n--- FIRST ENGINEERED FEATURES ---")

columns_to_display = [
    "target_bad",
    "utilization_capped",
    "utilization_over_100pct",
    "income_missing",
    "monthly_income_log",
    "debt_ratio_reported_capped",
    "debt_burden_no_income_log"
]

print(
    credit_features[
        columns_to_display
    ].head(10).to_string(index=False)
)


print("\n--- FEATURE CHECKS ---")

print(
    "Maximum capped utilization:",
    credit_features[
        "utilization_capped"
    ].max()
)

print(
    "Borrowers flagged above 100% utilization:",
    credit_features[
        "utilization_over_100pct"
    ].sum()
)

print(
    "Borrowers flagged with missing income:",
    credit_features[
        "income_missing"
    ].sum()
)

print(
    "Reported-income DTI missing values:",
    credit_features[
        "debt_ratio_reported_capped"
    ].isnull().sum()
)
credit_features["past_due_30_59"] = (
    credit_data[
        "NumberOfTime30-59DaysPastDueNotWorse"
    ].clip(
        lower=0,
        upper=10
    )
)


credit_features["past_due_60_89"] = (
    credit_data[
        "NumberOfTime60-89DaysPastDueNotWorse"
    ].clip(
        lower=0,
        upper=10
    )
)


credit_features["past_due_90_plus"] = (
    credit_data[
        "NumberOfTimes90DaysLate"
    ].clip(
        lower=0,
        upper=10
    )
)


past_due_columns = [
    "past_due_30_59",
    "past_due_60_89",
    "past_due_90_plus"
]


credit_features["total_past_due"] = (
    credit_features[
        past_due_columns
    ]
    .sum(
        axis=1,
        min_count=1
    )
    .clip(upper=20)
)


credit_features["any_past_due"] = (
    credit_features[
        past_due_columns
    ]
    .fillna(0)
    .sum(axis=1) > 0
).astype(int)


severe_past_due_columns = [
    "past_due_60_89",
    "past_due_90_plus"
]


credit_features["severe_past_due"] = (
    credit_features[
        severe_past_due_columns
    ]
    .fillna(0)
    .sum(axis=1) > 0
).astype(int)


credit_features["open_credit_lines"] = (
    credit_data[
        "NumberOfOpenCreditLinesAndLoans"
    ].clip(
        lower=0,
        upper=60
    )
)


credit_features["real_estate_lines"] = (
    credit_data[
        "NumberRealEstateLoansOrLines"
    ].clip(
        lower=0,
        upper=20
    )
)


credit_features["real_estate_share"] = (
    credit_features["real_estate_lines"]
    /
    (
        credit_features["open_credit_lines"]
        + 1
    )
)


credit_features["age_diagnostic"] = (
    credit_data["age"]
)


credit_features["dependents_diagnostic"] = (
    credit_data[
        "NumberOfDependents"
    ].clip(
        lower=0,
        upper=10
    )
)


credit_features[
    "dependents_missing_diagnostic"
] = (
    credit_data[
        "NumberOfDependents"
    ]
    .isnull()
    .astype(int)
)


feature_file = (
    Path("data/processed")
    / "credit_features.csv"
)


credit_features.to_csv(
    feature_file,
    index=False
)


print("\n--- COMPLETED FEATURE TABLE ---")

print(
    "Number of borrowers:",
    credit_features.shape[0]
)

print(
    "Number of engineered columns:",
    credit_features.shape[1]
)

print(
    "Borrowers with any prior delinquency:",
    credit_features[
        "any_past_due"
    ].sum()
)

print(
    "Borrowers with severe prior delinquency:",
    credit_features[
        "severe_past_due"
    ].sum()
)

print(
    "Maximum engineered total delinquency:",
    credit_features[
        "total_past_due"
    ].max()
)

print(
    "Feature file saved to:",
    feature_file
)


print("\n--- ENGINEERED FEATURE MISSING VALUES ---")

print(
    credit_features
    .isnull()
    .sum()
)
