import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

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
    "outputs/tables/logistic_validation_metrics.csv"
)

roc_figure_file = Path(
    "outputs/figures/logistic_validation_roc.png"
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


logistic_model = Pipeline(
    steps=[
        (
            "missing_value_imputer",
            SimpleImputer(
                strategy="median"
            )
        ),
        (
            "feature_scaler",
            StandardScaler()
        ),
        (
            "logistic_regression",
            LogisticRegression(
                C=0.5,
                max_iter=3000,
                random_state=42
            )
        )
    ]
)


print(
    "\nTraining logistic regression..."
)


logistic_model.fit(
    x_train,
    y_train
)


validation_probability = (
    logistic_model.predict_proba(
        x_validation
    )[:, 1]
)


prediction_at_50pct = (
    validation_probability >= 0.50
).astype(int)


roc_auc = roc_auc_score(
    y_validation,
    validation_probability
)


average_precision = (
    average_precision_score(
        y_validation,
        validation_probability
    )
)


brier_score = brier_score_loss(
    y_validation,
    validation_probability
)


false_positive_rate, true_positive_rate, thresholds = (
    roc_curve(
        y_validation,
        validation_probability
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
    validation_probability
    >= ks_threshold
).astype(int)


metrics_table = pd.DataFrame(
    {
        "Metric": [
            "ROC-AUC",
            "Average precision",
            "Brier score",
            "KS statistic",
            "KS probability threshold",
            "Precision at 50% threshold",
            "Recall at 50% threshold",
            "F1 at 50% threshold",
            "Precision at KS threshold",
            "Recall at KS threshold",
            "F1 at KS threshold"
        ],
        "Value": [
            roc_auc,
            average_precision,
            brier_score,
            ks_statistic,
            ks_threshold,
            precision_score(
                y_validation,
                prediction_at_50pct,
                zero_division=0
            ),
            recall_score(
                y_validation,
                prediction_at_50pct,
                zero_division=0
            ),
            f1_score(
                y_validation,
                prediction_at_50pct,
                zero_division=0
            ),
            precision_score(
                y_validation,
                prediction_at_ks,
                zero_division=0
            ),
            recall_score(
                y_validation,
                prediction_at_ks,
                zero_division=0
            ),
            f1_score(
                y_validation,
                prediction_at_ks,
                zero_division=0
            )
        ]
    }
)


metrics_table.to_csv(
    metrics_file,
    index=False
)


plt.figure(
    figsize=(8, 7)
)


plt.plot(
    false_positive_rate,
    true_positive_rate,
    linewidth=2,
    label=(
        f"Logistic Regression "
        f"(AUC = {roc_auc:.3f})"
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
    "Logistic Regression Validation ROC Curve"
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
    "\n--- LOGISTIC REGRESSION VALIDATION RESULTS ---"
)

print(
    metrics_table.to_string(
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
