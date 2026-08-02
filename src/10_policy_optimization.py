import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV


training_file = Path(
    "data/processed/train_data.csv"
)

validation_file = Path(
    "data/processed/validation_data.csv"
)

scored_holdout_file = Path(
    "outputs/tables/holdout_scored_portfolio.csv"
)

validation_grid_file = Path(
    "outputs/tables/validation_policy_grid.csv"
)

validation_selected_file = Path(
    "outputs/tables/validation_selected_policies.csv"
)

holdout_selected_file = Path(
    "outputs/tables/holdout_policy_results.csv"
)


exposure_at_default = 10000

loss_given_default = 0.60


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


training_data = pd.read_csv(
    training_file
)

validation_data = pd.read_csv(
    validation_file
)

scored_holdout = pd.read_csv(
    scored_holdout_file
)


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


policy_model = CalibratedClassifierCV(
    estimator=base_random_forest,
    method="sigmoid",
    cv=3,
    n_jobs=1
)


print(
    "\nTraining validation policy model..."
)


policy_model.fit(
    x_train,
    y_train
)


validation_probability = (
    policy_model.predict_proba(
        x_validation
    )[:, 1]
)


def calculate_policy_outcome(
    actual_bad,
    probability,
    cutoff,
    policy_name
):

    actual_bad = np.asarray(
        actual_bad
    )

    probability = np.asarray(
        probability
    )

    approved = (
        probability <= cutoff
    )

    total_applications = len(
        actual_bad
    )

    approved_count = int(
        approved.sum()
    )

    rejected_count = (
        total_applications
        - approved_count
    )

    total_bad = int(
        actual_bad.sum()
    )

    approved_bad = int(
        actual_bad[
            approved
        ].sum()
    )

    rejected_bad = (
        total_bad
        - approved_bad
    )

    approve_all_expected_loss = (
        probability
        * exposure_at_default
        * loss_given_default
    ).sum()

    approved_expected_loss = (
        probability[
            approved
        ]
        * exposure_at_default
        * loss_given_default
    ).sum()

    approve_all_realized_loss = (
        total_bad
        * exposure_at_default
        * loss_given_default
    )

    approved_realized_loss = (
        approved_bad
        * exposure_at_default
        * loss_given_default
    )

    return {
        "Policy":
            policy_name,

        "PD cutoff":
            cutoff,

        "Applications":
            total_applications,

        "Approved":
            approved_count,

        "Rejected":
            rejected_count,

        "Approval rate (%)":
            approved_count
            / total_applications
            * 100,

        "Approved bad rate (%)":
            approved_bad
            / approved_count
            * 100,

        "Bad outcomes rejected":
            rejected_bad,

        "Bad capture rate (%)":
            rejected_bad
            / total_bad
            * 100,

        "Approved expected loss ($)":
            approved_expected_loss,

        "Expected-loss reduction (%)":
            (
                1
                -
                approved_expected_loss
                / approve_all_expected_loss
            )
            * 100,

        "Approved realized loss ($)":
            approved_realized_loss,

        "Realized-loss reduction (%)":
            (
                1
                -
                approved_realized_loss
                / approve_all_realized_loss
            )
            * 100
    }


validation_policy_rows = []


approval_targets = np.arange(
    0.80,
    1.001,
    0.001
)


for approval_target in (
    approval_targets
):

    if approval_target < 1:

        cutoff = np.quantile(
            validation_probability,
            approval_target
        )

    else:

        cutoff = np.nextafter(
            validation_probability.max(),
            np.inf
        )

    policy_result = (
        calculate_policy_outcome(
            y_validation,
            validation_probability,
            cutoff,
            (
                f"Validation target "
                f"{approval_target:.1%}"
            )
        )
    )

    validation_policy_rows.append(
        policy_result
    )


validation_grid = pd.DataFrame(
    validation_policy_rows
)


eligible_for_14pct = (
    validation_grid[
        validation_grid[
            "Approval rate (%)"
        ] >= 90
    ].copy()
)


distance_from_14pct = (
    eligible_for_14pct[
        "Expected-loss reduction (%)"
    ]
    - 14
).abs()


selected_14pct = (
    eligible_for_14pct.loc[
        distance_from_14pct.idxmin()
    ]
)


distance_from_90pct = (
    validation_grid[
        "Approval rate (%)"
    ]
    - 90
).abs()


selected_90pct = (
    validation_grid.loc[
        distance_from_90pct.idxmin()
    ]
)


selected_validation_policies = pd.DataFrame(
    [
        selected_14pct,
        selected_90pct
    ]
)


validation_grid.to_csv(
    validation_grid_file,
    index=False
)


selected_validation_policies.to_csv(
    validation_selected_file,
    index=False
)


holdout_actual_bad = (
    scored_holdout["actual_bad"]
)

holdout_probability = (
    scored_holdout["predicted_pd"]
)


approve_all_cutoff = np.nextafter(
    holdout_probability.max(),
    np.inf
)


holdout_policy_results = pd.DataFrame(
    [
        calculate_policy_outcome(
            holdout_actual_bad,
            holdout_probability,
            approve_all_cutoff,
            "Approve all benchmark"
        ),

        calculate_policy_outcome(
            holdout_actual_bad,
            holdout_probability,
            selected_14pct[
                "PD cutoff"
            ],
            (
                "Validation-selected "
                "approximately 14% loss reduction"
            )
        ),

        calculate_policy_outcome(
            holdout_actual_bad,
            holdout_probability,
            selected_90pct[
                "PD cutoff"
            ],
            (
                "Validation-selected "
                "approximately 90% approval"
            )
        )
    ]
)


holdout_policy_results.to_csv(
    holdout_selected_file,
    index=False
)


display_columns = [
    "Policy",
    "PD cutoff",
    "Approved",
    "Rejected",
    "Approval rate (%)",
    "Approved bad rate (%)",
    "Bad outcomes rejected",
    "Bad capture rate (%)",
    "Approved expected loss ($)",
    "Expected-loss reduction (%)",
    "Approved realized loss ($)",
    "Realized-loss reduction (%)"
]


print(
    "\n--- SELECTED VALIDATION POLICIES ---"
)

print(
    selected_validation_policies[
        display_columns
    ].to_string(
        index=False
    )
)


print(
    "\n--- HOLDOUT POLICY RESULTS ---"
)

print(
    holdout_policy_results[
        display_columns
    ].to_string(
        index=False
    )
)


print(
    "\nValidation grid saved to:",
    validation_grid_file
)

print(
    "Holdout policy results saved to:",
    holdout_selected_file
)
