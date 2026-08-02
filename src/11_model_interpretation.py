import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance


training_file = Path(
    "data/processed/train_data.csv"
)

validation_file = Path(
    "data/processed/validation_data.csv"
)

test_file = Path(
    "data/processed/test_data.csv"
)

scored_file = Path(
    "outputs/tables/holdout_scored_portfolio.csv"
)

importance_table_file = Path(
    "outputs/tables/feature_importance.csv"
)

decile_table_file = Path(
    "outputs/tables/risk_decile_table.csv"
)

importance_figure_file = Path(
    "outputs/figures/feature_importance.png"
)

decile_figure_file = Path(
    "outputs/figures/bad_rate_by_risk_decile.png"
)


training_data = pd.read_csv(
    training_file
)

validation_data = pd.read_csv(
    validation_file
)

test_data = pd.read_csv(
    test_file
)

scored_portfolio = pd.read_csv(
    scored_file
)


development_data = pd.concat(
    [
        training_data,
        validation_data
    ],
    ignore_index=True
)


model_features = [
    "utilization_capped",
    "utilization_over_100pct",
    "debt_ratio_reported_capped",
    "debt_burden_no_income_log",
    "monthly_income_log",
    "income_missing",
    "past_due_30_59",
    "past_due_60_89",
    "past_due_90_plus",
    "total_past_due",
    "any_past_due",
    "severe_past_due",
    "open_credit_lines",
    "real_estate_lines",
    "real_estate_share"
]


x_development = development_data[
    model_features
]

y_development = development_data[
    "target_bad"
]


x_test = test_data[
    model_features
]

y_test = test_data[
    "target_bad"
]


interpretation_model = Pipeline(
    steps=[
        (
            "missing_value_imputer",
            SimpleImputer(
                strategy="median"
            )
        ),
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=220,
                max_depth=11,
                min_samples_leaf=40,
                max_features="sqrt",
                n_jobs=-1,
                random_state=42
            )
        )
    ]
)


print(
    "\nTraining model for feature interpretation..."
)


interpretation_model.fit(
    x_development,
    y_development
)


importance_sample = x_test.sample(
    n=5000,
    random_state=42
)


importance_target = y_test.loc[
    importance_sample.index
]


permutation_results = permutation_importance(
    interpretation_model,
    importance_sample,
    importance_target,
    scoring="roc_auc",
    n_repeats=3,
    n_jobs=-1,
    random_state=42
)


importance_table = pd.DataFrame(
    {
        "Feature":
            model_features,

        "Importance mean":
            permutation_results.importances_mean,

        "Importance standard deviation":
            permutation_results.importances_std
    }
)


importance_table = importance_table.sort_values(
    "Importance mean",
    ascending=False
)


importance_table.to_csv(
    importance_table_file,
    index=False
)


scored_portfolio["Risk decile"] = pd.qcut(
    scored_portfolio["predicted_pd"],
    q=10,
    labels=range(1, 11),
    duplicates="drop"
)


decile_table = (
    scored_portfolio
    .groupby(
        "Risk decile",
        observed=True
    )
    .agg(
        Accounts=(
            "actual_bad",
            "size"
        ),
        Bad_outcomes=(
            "actual_bad",
            "sum"
        ),
        Average_PD=(
            "predicted_pd",
            "mean"
        )
    )
    .reset_index()
)


decile_table["Bad rate (%)"] = (
    decile_table["Bad_outcomes"]
    / decile_table["Accounts"]
    * 100
)


total_bad_outcomes = (
    decile_table[
        "Bad_outcomes"
    ].sum()
)


portfolio_bad_rate = (
    scored_portfolio[
        "actual_bad"
    ].mean()
)


decile_table[
    "Portfolio bad share (%)"
] = (
    decile_table["Bad_outcomes"]
    / total_bad_outcomes
    * 100
)


decile_table["Lift"] = (
    (
        decile_table[
            "Bad rate (%)"
        ] / 100
    )
    / portfolio_bad_rate
)


decile_table.to_csv(
    decile_table_file,
    index=False
)


top_features = (
    importance_table
    .head(12)
    .sort_values(
        "Importance mean",
        ascending=True
    )
)


plt.figure(
    figsize=(10, 7)
)


sns.barplot(
    data=top_features,
    x="Importance mean",
    y="Feature"
)


plt.title(
    "Random Forest Permutation Importance"
)

plt.xlabel(
    "Mean decrease in ROC-AUC"
)

plt.ylabel(
    ""
)

plt.tight_layout()


plt.savefig(
    importance_figure_file,
    dpi=180
)


plt.close()


plt.figure(
    figsize=(10, 6)
)


sns.barplot(
    data=decile_table,
    x="Risk decile",
    y="Bad rate (%)"
)


plt.title(
    "Observed Bad Rate by Model Risk Decile"
)

plt.xlabel(
    "Risk decile: 1 = lowest, 10 = highest"
)

plt.ylabel(
    "Observed bad rate (%)"
)

plt.tight_layout()


plt.savefig(
    decile_figure_file,
    dpi=180
)


plt.close()


print(
    "\n--- TOP FEATURE IMPORTANCE ---"
)

print(
    importance_table
    .head(10)
    .to_string(
        index=False
    )
)


print(
    "\n--- HOLDOUT RISK DECILES ---"
)

print(
    decile_table.to_string(
        index=False
    )
)


print(
    "\nFeature importance saved to:",
    importance_table_file
)

print(
    "Risk deciles saved to:",
    decile_table_file
)

print(
    "Charts saved to:",
    importance_figure_file,
    "and",
    decile_figure_file
)
