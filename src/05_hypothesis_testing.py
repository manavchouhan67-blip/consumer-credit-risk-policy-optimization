import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
from statsmodels.stats.multitest import multipletests


training_file = Path(
    "data/processed/train_data.csv"
)

output_file = Path(
    "outputs/tables/t_test_results.csv"
)


training_data = pd.read_csv(
    training_file
)


features_to_test = {
    "Credit utilization": "utilization_capped",

    "Reported-income DTI":
        "debt_ratio_reported_capped",

    "Log monthly income":
        "monthly_income_log",

    "30-59 DPD count":
        "past_due_30_59",

    "60-89 DPD count":
        "past_due_60_89",

    "90+ DPD count":
        "past_due_90_plus",

    "Total prior delinquency":
        "total_past_due",

    "Open credit lines":
        "open_credit_lines",

    "Real-estate lines":
        "real_estate_lines",

    "Age - diagnostic only":
        "age_diagnostic",

    "Dependents - diagnostic only":
        "dependents_diagnostic"
}


def calculate_cohens_d(
    good_values,
    bad_values
):

    good_variance = good_values.var(
        ddof=1
    )

    bad_variance = bad_values.var(
        ddof=1
    )

    good_count = len(good_values)

    bad_count = len(bad_values)

    pooled_variance = (
        (
            (good_count - 1)
            * good_variance
        )
        +
        (
            (bad_count - 1)
            * bad_variance
        )
    ) / (
        good_count
        + bad_count
        - 2
    )

    pooled_standard_deviation = np.sqrt(
        pooled_variance
    )

    cohens_d = (
        bad_values.mean()
        - good_values.mean()
    ) / pooled_standard_deviation

    return cohens_d


test_results = []


for business_name, column_name in (
    features_to_test.items()
):

    good_values = training_data.loc[
        training_data["target_bad"] == 0,
        column_name
    ].dropna()

    bad_values = training_data.loc[
        training_data["target_bad"] == 1,
        column_name
    ].dropna()

    t_test = stats.ttest_ind(
        good_values,
        bad_values,
        equal_var=False
    )

    effect_size = calculate_cohens_d(
        good_values,
        bad_values
    )

    test_results.append(
        {
            "Risk driver": business_name,

            "Good mean":
                good_values.mean(),

            "Bad mean":
                bad_values.mean(),

            "Difference":
                bad_values.mean()
                - good_values.mean(),

            "T statistic":
                t_test.statistic,

            "P value":
                t_test.pvalue,

            "Cohens d":
                effect_size
        }
    )


results_table = pd.DataFrame(
    test_results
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


def describe_effect_size(
    effect_size
):

    absolute_effect = abs(effect_size)

    if absolute_effect >= 0.80:
        return "Large"

    if absolute_effect >= 0.50:
        return "Medium"

    if absolute_effect >= 0.20:
        return "Small"

    return "Negligible"


results_table[
    "Practical effect"
] = results_table[
    "Cohens d"
].apply(
    describe_effect_size
)


results_table[
    "Absolute effect"
] = results_table[
    "Cohens d"
].abs()


results_table = results_table.sort_values(
    "Absolute effect",
    ascending=False
)


results_table.to_csv(
    output_file,
    index=False
)


display_columns = [
    "Risk driver",
    "Good mean",
    "Bad mean",
    "Cohens d",
    "Adjusted P value",
    "Significant at 95%",
    "Practical effect"
]


print(
    "\n--- TWO-SAMPLE T-TEST RESULTS ---"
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
