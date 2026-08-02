import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
from statsmodels.stats.multitest import multipletests


training_file = Path(
    "data/processed/train_data.csv"
)

output_file = Path(
    "outputs/tables/chi_square_results.csv"
)


training_data = pd.read_csv(
    training_file
)


categorical_features = pd.DataFrame(
    index=training_data.index
)


categorical_features[
    "Utilization band"
] = pd.cut(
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


dti_band = pd.cut(
    training_data[
        "debt_ratio_reported_capped"
    ],
    bins=[
        -np.inf,
        0.20,
        0.36,
        0.50,
        1.00,
        np.inf
    ],
    labels=[
        "Up to 20%",
        "20% to 36%",
        "36% to 50%",
        "50% to 100%",
        "Above 100%"
    ]
)


categorical_features[
    "DTI band"
] = (
    dti_band
    .astype(object)
    .fillna("Income missing")
)


categorical_features[
    "Any prior delinquency"
] = training_data[
    "any_past_due"
].map(
    {
        0: "No",
        1: "Yes"
    }
)


categorical_features[
    "Severe prior delinquency"
] = training_data[
    "severe_past_due"
].map(
    {
        0: "No",
        1: "Yes"
    }
)


categorical_features[
    "Income reporting"
] = training_data[
    "income_missing"
].map(
    {
        0: "Reported",
        1: "Missing"
    }
)


categorical_features[
    "Age band - diagnostic only"
] = pd.cut(
    training_data[
        "age_diagnostic"
    ],
    bins=[
        0,
        29,
        39,
        49,
        59,
        69,
        np.inf
    ],
    labels=[
        "Below 30",
        "30 to 39",
        "40 to 49",
        "50 to 59",
        "60 to 69",
        "70 or older"
    ]
)


def calculate_cramers_v(
    contingency_table,
    chi_square
):

    total_observations = (
        contingency_table
        .to_numpy()
        .sum()
    )

    number_of_rows = (
        contingency_table.shape[0]
    )

    number_of_columns = (
        contingency_table.shape[1]
    )

    phi_squared = (
        chi_square
        / total_observations
    )

    corrected_phi_squared = max(
        0,
        phi_squared
        -
        (
            (
                number_of_columns - 1
            )
            *
            (
                number_of_rows - 1
            )
        )
        /
        (
            total_observations - 1
        )
    )

    corrected_rows = (
        number_of_rows
        -
        (
            (
                number_of_rows - 1
            ) ** 2
        )
        /
        (
            total_observations - 1
        )
    )

    corrected_columns = (
        number_of_columns
        -
        (
            (
                number_of_columns - 1
            ) ** 2
        )
        /
        (
            total_observations - 1
        )
    )

    denominator = min(
        corrected_rows - 1,
        corrected_columns - 1
    )

    return np.sqrt(
        corrected_phi_squared
        / denominator
    )


chi_square_results = []


for feature_name in (
    categorical_features.columns
):

    contingency_table = pd.crosstab(
        categorical_features[
            feature_name
        ],
        training_data[
            "target_bad"
        ]
    )

    chi_square_test = (
        stats.chi2_contingency(
            contingency_table
        )
    )

    chi_square_value = (
        chi_square_test.statistic
    )

    p_value = (
        chi_square_test.pvalue
    )

    degrees_of_freedom = (
        chi_square_test.dof
    )

    cramers_v = calculate_cramers_v(
        contingency_table,
        chi_square_value
    )

    chi_square_results.append(
        {
            "Risk driver":
                feature_name,

            "Number of categories":
                contingency_table.shape[0],

            "Chi-square":
                chi_square_value,

            "Degrees of freedom":
                degrees_of_freedom,

            "P value":
                p_value,

            "Cramers V":
                cramers_v
        }
    )


results_table = pd.DataFrame(
    chi_square_results
)


results_table[
    "Adjusted P value"
] = multipletests(
    results_table["P value"],
    method="fdr_bh"
)[1]


results_table[
    "Significant at 95%"
] = (
    results_table[
        "Adjusted P value"
    ] < 0.05
)


results_table = results_table.sort_values(
    "Cramers V",
    ascending=False
)


results_table.to_csv(
    output_file,
    index=False
)


display_columns = [
    "Risk driver",
    "Chi-square",
    "Degrees of freedom",
    "Cramers V",
    "Adjusted P value",
    "Significant at 95%"
]


print(
    "\n--- CHI-SQUARE TEST RESULTS ---"
)

print(
    results_table[
        display_columns
    ].to_string(
        index=False
    )
)


print(
    "\nResults saved to:",
    output_file
)
