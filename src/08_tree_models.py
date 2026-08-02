import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score,
    roc_curve
)


training_file = Path(
    "data/processed/train_data.csv"
)

validation_file = Path(
    "data/processed/validation_data.csv"
)

metrics_file = Path(
    "outputs/tables/tree_model_validation_metrics.csv"
)

roc_figure_file = Path(
    "outputs/figures/tree_model_validation_roc.png"
)


training_data = pd.read_csv(
    training_file
)

validation_data = pd.read_csv(
    validation_file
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


x_train = training_data[
    model_features
]

y_train = training_data[
    "target_bad"
]


x_validation = validation_data[
    model_features
]

y_validation = validation_data[
    "target_bad"
]


decision_tree = Pipeline(
    steps=[
        (
            "missing_value_imputer",
            SimpleImputer(
                strategy="median"
            )
        ),
        (
            "decision_tree",
            DecisionTreeClassifier(
                max_depth=6,
                min_samples_leaf=300,
                random_state=42
            )
        )
    ]
)


random_forest = Pipeline(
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


models = {
    "Decision Tree": decision_tree,
    "Random Forest": random_forest
}


model_results = []

model_probabilities = {}


for model_name, model in models.items():

    print(
        f"Training {model_name}..."
    )

    model.fit(
        x_train,
        y_train
    )

    probability = model.predict_proba(
        x_validation
    )[:, 1]

    model_probabilities[
        model_name
    ] = probability

    false_positive_rate, true_positive_rate, thresholds = (
        roc_curve(
            y_validation,
            probability
        )
    )

    ks_values = (
        true_positive_rate
        - false_positive_rate
    )

    ks_position = np.argmax(
        ks_values
    )

    ks_statistic = ks_values[
        ks_position
    ]

    ks_threshold = thresholds[
        ks_position
    ]

    prediction_at_ks = (
        probability >= ks_threshold
    ).astype(int)

    model_results.append(
        {
            "Model":
                model_name,

            "ROC-AUC":
                roc_auc_score(
                    y_validation,
                    probability
                ),

            "Average precision":
                average_precision_score(
                    y_validation,
                    probability
                ),

            "Brier score":
                brier_score_loss(
                    y_validation,
                    probability
                ),

            "KS statistic":
                ks_statistic,

            "KS threshold":
                ks_threshold,

            "Precision at KS":
                precision_score(
                    y_validation,
                    prediction_at_ks,
                    zero_division=0
                ),

            "Recall at KS":
                recall_score(
                    y_validation,
                    prediction_at_ks,
                    zero_division=0
                ),

            "F1 at KS":
                f1_score(
                    y_validation,
                    prediction_at_ks,
                    zero_division=0
                )
        }
    )


results_table = pd.DataFrame(
    model_results
)


results_table = results_table.sort_values(
    "ROC-AUC",
    ascending=False
)


results_table.to_csv(
    metrics_file,
    index=False
)


plt.figure(
    figsize=(8, 7)
)


for model_name, probability in (
    model_probabilities.items()
):

    false_positive_rate, true_positive_rate, _ = (
        roc_curve(
            y_validation,
            probability
        )
    )

    model_auc = roc_auc_score(
        y_validation,
        probability
    )

    plt.plot(
        false_positive_rate,
        true_positive_rate,
        linewidth=2,
        label=(
            f"{model_name} "
            f"(AUC = {model_auc:.3f})"
        )
    )


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Random classifier"
)


plt.title(
    "Tree Model Validation ROC Curves"
)

plt.xlabel(
    "False-positive rate"
)

plt.ylabel(
    "True-positive rate"
)

plt.legend(
    loc="lower right"
)

plt.tight_layout()


plt.savefig(
    roc_figure_file,
    dpi=180
)


plt.close()


print(
    "\n--- TREE MODEL VALIDATION RESULTS ---"
)

print(
    results_table.to_string(
        index=False
    )
)


print(
    "\nMetrics saved to:",
    metrics_file
)

print(
    "ROC chart saved to:",
    roc_figure_file
)
