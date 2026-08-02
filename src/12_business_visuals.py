import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path


sns.set_theme(
    style="whitegrid",
    context="talk"
)


feature_file = Path(
    "data/processed/credit_features.csv"
)

training_file = Path(
    "data/processed/train_data.csv"
)

logistic_metrics_file = Path(
    "outputs/tables/logistic_validation_metrics.csv"
)

tree_metrics_file = Path(
    "outputs/tables/tree_model_validation_metrics.csv"
)

policy_grid_file = Path(
    "outputs/tables/validation_policy_grid.csv"
)

model_comparison_file = Path(
    "outputs/tables/model_comparison.csv"
)

utilization_summary_file = Path(
    "outputs/tables/utilization_band_summary.csv"
)


feature_data = pd.read_csv(
    feature_file
)

training_data = pd.read_csv(
    training_file
)

logistic_metrics = pd.read_csv(
    logistic_metrics_file
)

tree_metrics = pd.read_csv(
    tree_metrics_file
)

policy_grid = pd.read_csv(
    policy_grid_file
)


logistic_metric_lookup = (
    logistic_metrics
    .set_index("Metric")["Value"]
)


logistic_row = {
    "Model":
        "Logistic Regression",

    "ROC-AUC":
        logistic_metric_lookup["ROC-AUC"],

    "Average precision":
        logistic_metric_lookup[
            "Average precision"
        ],

    "Brier score":
        logistic_metric_lookup[
            "Brier score"
        ],

    "KS statistic":
        logistic_metric_lookup[
            "KS statistic"
        ]
}


model_comparison = pd.concat(
    [
        pd.DataFrame(
            [logistic_row]
        ),

        tree_metrics[
            [
                "Model",
                "ROC-AUC",
                "Average precision",
                "Brier score",
                "KS statistic"
            ]
        ]
    ],
    ignore_index=True
)


model_comparison = (
    model_comparison
    .sort_values(
        "ROC-AUC",
        ascending=False
    )
)


model_comparison.to_csv(
    model_comparison_file,
    index=False
)


utilization_band = pd.cut(
    training_data[
        "utilization_capped"
    ],
    bins=[
        -np.inf,
        0.30,
        0.50,
        0.75,
        1.00,
        np.inf
    ],
    labels=[
        "Up to 30%",
        "30% to 50%",
        "50% to 75%",
        "75% to 100%",
        "Above 100%"
    ]
)


utilization_summary = (
    training_data
    .assign(
        Utilization_band=
            utilization_band
    )
    .groupby(
        "Utilization_band",
        observed=True
    )
    .agg(
        Accounts=(
            "target_bad",
            "size"
        ),
        Bad_outcomes=(
            "target_bad",
            "sum"
        ),
        Bad_rate=(
            "target_bad",
            "mean"
        )
    )
    .reset_index()
)


utilization_summary[
    "Bad rate (%)"
] = (
    utilization_summary[
        "Bad_rate"
    ] * 100
)


utilization_summary.to_csv(
    utilization_summary_file,
    index=False
)


target_counts = (
    feature_data[
        "target_bad"
    ]
    .value_counts()
    .sort_index()
)


plt.figure(
    figsize=(8, 5)
)


target_chart = sns.barplot(
    x=[
        "Good borrowers",
        "90+ DPD bad"
    ],
    y=target_counts.values
)


plt.title(
    "Portfolio Outcome Distribution"
)

plt.xlabel("")

plt.ylabel(
    "Borrowers"
)


for position, count in enumerate(
    target_counts.values
):

    percentage = (
        count
        / target_counts.sum()
        * 100
    )

    target_chart.text(
        position,
        count,
        (
            f"{count:,}\n"
            f"({percentage:.2f}%)"
        ),
        ha="center",
        va="bottom",
        fontsize=11
    )


plt.tight_layout()


plt.savefig(
    "outputs/figures/target_distribution.png",
    dpi=180
)


plt.close()


plt.figure(
    figsize=(10, 6)
)


sns.barplot(
    data=utilization_summary,
    x="Utilization_band",
    y="Bad rate (%)"
)


plt.title(
    "Bad Rate Rises with Revolving Utilization"
)

plt.xlabel(
    "Utilization band"
)

plt.ylabel(
    "Observed bad rate (%)"
)

plt.xticks(
    rotation=15
)

plt.tight_layout()


plt.savefig(
    "outputs/figures/bad_rate_by_utilization.png",
    dpi=180
)


plt.close()


comparison_for_chart = (
    model_comparison
    .melt(
        id_vars="Model",
        value_vars=[
            "ROC-AUC",
            "Average precision",
            "KS statistic"
        ],
        var_name="Metric",
        value_name="Value"
    )
)


plt.figure(
    figsize=(11, 6)
)


sns.barplot(
    data=comparison_for_chart,
    x="Metric",
    y="Value",
    hue="Model"
)


plt.title(
    "Validation Model Comparison"
)

plt.xlabel("")

plt.ylabel(
    "Metric value"
)

plt.ylim(
    0,
    1
)

plt.legend(
    title="Model"
)

plt.tight_layout()


plt.savefig(
    "outputs/figures/model_comparison.png",
    dpi=180
)


plt.close()


policy_grid = policy_grid.sort_values(
    "Approval rate (%)"
)


plt.figure(
    figsize=(10, 6)
)


plt.plot(
    policy_grid[
        "Approval rate (%)"
    ],
    policy_grid[
        "Expected-loss reduction (%)"
    ],
    linewidth=2
)


plt.axvline(
    90,
    linestyle="--",
    color="gray",
    label="90% approval"
)


plt.axhline(
    14,
    linestyle=":",
    color="gray",
    label="14% loss reduction"
)


plt.title(
    "Approval Volume versus Expected-Loss Reduction"
)

plt.xlabel(
    "Approval rate (%)"
)

plt.ylabel(
    "Expected-loss reduction (%)"
)

plt.legend()

plt.tight_layout()


plt.savefig(
    "outputs/figures/policy_tradeoff.png",
    dpi=180
)


plt.close()


print(
    "\n--- MODEL COMPARISON ---"
)

print(
    model_comparison.to_string(
        index=False
    )
)


print(
    "\n--- UTILIZATION BAND SUMMARY ---"
)

display_utilization_columns = [
    "Utilization_band",
    "Accounts",
    "Bad_outcomes",
    "Bad rate (%)"
]


print(
    utilization_summary[
        display_utilization_columns
    ].to_string(
        index=False
    )
)


print(
    "\nCharts created successfully:"
)

print(
    "outputs/figures/target_distribution.png"
)

print(
    "outputs/figures/bad_rate_by_utilization.png"
)

print(
    "outputs/figures/model_comparison.png"
)

print(
    "outputs/figures/policy_tradeoff.png"
)
