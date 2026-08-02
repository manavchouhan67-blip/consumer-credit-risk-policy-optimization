import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import (
    CalibratedClassifierCV,
    calibration_curve
)

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    confusion_matrix
)


training_file = Path(
    "data/processed/train_data.csv"
)

validation_file = Path(
    "data/processed/validation_data.csv"
)

test_file = Path(
    "data/processed/test_data.csv"
)

metrics_file = Path(
    "outputs/tables/final_holdout_metrics.csv"
)

scored_file = Path(
    "outputs/tables/holdout_scored_portfolio.csv"
)

calibration_figure_file = Path(
    "outputs/figures/holdout_calibration.png"
)

model_file = Path(
    "models/calibrated_random_forest.joblib"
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


base_random_forest = Pipeline(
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


calibrated_model = CalibratedClassifierCV(
    estimator=base_random_forest,
    method="sigmoid",
    cv=3,
    n_jobs=1
)


print(
    "\nTraining and calibrating final model..."
)


calibrated_model.fit(
    x_development,
    y_development
)


test_probability = (
    calibrated_model.predict_proba(
        x_test
    )[:, 1]
)


prediction_at_50pct = (
    test_probability >= 0.50
).astype(int)


false_positive_rate, true_positive_rate, thresholds = (
    roc_curve(
        y_test,
        test_probability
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
    test_probability >= ks_threshold
).astype(int)


true_negative, false_positive, false_negative, true_positive = (
    confusion_matrix(
        y_test,
        prediction_at_ks
    ).ravel()
)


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
            "F1 at KS threshold",
            "True negatives at KS",
            "False positives at KS",
            "False negatives at KS",
            "True positives at KS"
        ],
        "Value": [
            roc_auc_score(
                y_test,
                test_probability
            ),
            average_precision_score(
                y_test,
                test_probability
            ),
            brier_score_loss(
                y_test,
                test_probability
            ),
            ks_statistic,
            ks_threshold,
            precision_score(
                y_test,
                prediction_at_50pct,
                zero_division=0
            ),
            recall_score(
                y_test,
                prediction_at_50pct,
                zero_division=0
            ),
            f1_score(
                y_test,
                prediction_at_50pct,
                zero_division=0
            ),
            precision_score(
                y_test,
                prediction_at_ks,
                zero_division=0
            ),
            recall_score(
                y_test,
                prediction_at_ks,
                zero_division=0
            ),
            f1_score(
                y_test,
                prediction_at_ks,
                zero_division=0
            ),
            true_negative,
            false_positive,
            false_negative,
            true_positive
        ]
    }
)


metrics_table.to_csv(
    metrics_file,
    index=False
)


scored_portfolio = pd.DataFrame(
    {
        "actual_bad":
            y_test.to_numpy(),

        "predicted_pd":
            test_probability
    }
)


scored_portfolio.to_csv(
    scored_file,
    index=False
)


joblib.dump(
    calibrated_model,
    model_file
)


observed_bad_rate, average_predicted_pd = (
    calibration_curve(
        y_test,
        test_probability,
        n_bins=10,
        strategy="quantile"
    )
)


plt.figure(
    figsize=(7, 7)
)


plt.plot(
    average_predicted_pd,
    observed_bad_rate,
    marker="o",
    linewidth=2,
    label="Calibrated Random Forest"
)


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Perfect calibration"
)


plt.title(
    "Holdout Probability Calibration"
)

plt.xlabel(
    "Average predicted probability"
)

plt.ylabel(
    "Observed bad rate"
)

plt.legend()

plt.tight_layout()


plt.savefig(
    calibration_figure_file,
    dpi=180
)


plt.close()


print(
    "\n--- FINAL HOLDOUT RESULTS ---"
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
    "Scored holdout saved to:",
    scored_file
)

print(
    "Calibration chart saved to:",
    calibration_figure_file
)

print(
    "Final model saved to:",
    model_file
)
