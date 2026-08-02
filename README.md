# Consumer Credit Risk & Strategic Policy Optimization

An end-to-end consumer credit-risk analytics project that predicts two-year severe delinquency, statistically tests major risk drivers, and converts model probabilities into approval-volume and expected-loss policy scenarios.

## Business Objective

The project answers three central questions:

1. Which borrower attributes are materially associated with future severe delinquency?
2. Which modeling approach provides the strongest and most reliable risk ranking?
3. How should probability-of-default cutoffs be adjusted to balance approval volume against portfolio loss?

The analytical target is `SeriousDlqin2yrs`, representing whether a borrower experiences a 90+ days-past-due event within two years.

The target is treated as a severe-delinquency or credit-risk “bad” proxy. It is not necessarily a legal default or charge-off.

## Dataset

Source: [Kaggle — Give Me Some Credit](https://www.kaggle.com/competitions/GiveMeSomeCredit/data)

- Raw borrower records: 150,000
- Modeling records after removing exact duplicates: 149,391
- Bad outcomes: approximately 6.70%
- Original predictor variables: 10
- Target variable: `SeriousDlqin2yrs`

## Data-Quality Findings

The raw-data audit identified:

- 29,731 missing monthly-income values
- 3,924 missing dependent counts
- 609 exact duplicate rows
- One invalid zero-age record
- 3,321 borrowers with utilization above 100%
- Extreme utilization values reaching 50,708
- 269 records containing synchronized 96/98 delinquency sentinels
- Debt-ratio values operating on a different scale when income was missing

The cleaning and feature-engineering process:

- Removed exact duplicates
- Converted invalid age and delinquency codes to missing values
- Preserved missing values until after train-validation-test splitting
- Created separate debt-burden treatments for reported and missing income
- Capped extreme utilization while retaining an over-100% indicator
- Log-transformed income and missing-income debt burden
- Created total, any, and severe prior-delinquency features
- Excluded age and dependent count from credit-decision models

## Methodology

The modeling population was divided using a stratified split:

| Split | Records | Bad rate |
|---|---:|---:|
| Training | 104,573 | 6.70% |
| Validation | 22,409 | 6.70% |
| Holdout test | 22,409 | 6.70% |

The holdout test sample remained untouched until final model evaluation.

### Statistical Testing

Welch two-sample t-tests and chi-square tests were conducted at a 95% confidence level. Benjamini-Hochberg correction controlled the false-discovery rate across multiple tests.

Strongest numerical risk drivers:

| Risk driver | Cohen’s d |
|---|---:|
| Total prior delinquency | 1.709 |
| Prior 90+ DPD count | 1.362 |
| Prior 30–59 DPD count | 1.127 |
| Prior 60–89 DPD count | 1.110 |
| Revolving utilization | 1.030 |

Strongest categorical associations:

| Risk driver | Cramér’s V |
|---|---:|
| Severe prior delinquency | 0.355 |
| Any prior delinquency | 0.306 |
| Utilization band | 0.297 |

Although income and DTI were statistically significant, their standalone effect sizes were negligible. This demonstrates the distinction between statistical significance and practical business significance.

## Model Development

Three models were compared:

- Logistic Regression
- Decision Tree
- Random Forest

Validation results:

| Model | ROC-AUC | Average precision | KS | Brier score |
|---|---:|---:|---:|---:|
| Random Forest | **0.8641** | **0.3973** | **0.5768** | **0.0494** |
| Decision Tree | 0.8554 | 0.3678 | 0.5545 | 0.0502 |
| Logistic Regression | 0.8503 | 0.3618 | 0.5550 | 0.0512 |

The random forest was selected and probability-calibrated using sigmoid calibration.

### Final Holdout Performance

| Metric | Result |
|---|---:|
| ROC-AUC | **0.8628** |
| Average precision | **0.3994** |
| KS statistic | **0.5846** |
| Brier score | **0.0506** |
| Precision at KS threshold | 24.09% |
| Recall at KS threshold | 75.55% |

The small difference between validation and holdout AUC indicates stable out-of-sample performance.

## Risk Concentration

The highest-risk holdout decile contained:

- 2,241 borrowers
- 806 bad outcomes
- 35.97% observed bad rate
- 53.70% of all holdout bad outcomes
- 5.37x lift relative to the portfolio

The highest-risk two deciles contained approximately 74.09% of all holdout bad outcomes.

## Policy Optimization

Expected loss was modeled as:

```text
Expected Loss = Probability of Default × Exposure at Default × Loss Given Default
```

The analysis assumed a constant exposure of $10,000 and a loss-given-default of 60%.

### Holdout Policy Results

The probability cutoffs were selected using validation data and then applied unchanged to the holdout sample.

| Policy | PD cutoff | Approval rate | Approved bad rate | Expected-loss reduction | Bad-outcome capture |
|---|---:|---:|---:|---:|---:|
| Approve-all benchmark | 1.0000 | 100.00% | 6.70% | 0.00% | 0.00% |
| Approximately 14% loss reduction | 0.6851 | 98.75% | 5.96% | 14.78% | 12.13% |
| Approximately 90% approval | 0.1136 | 90.45% | 3.50% | 51.96% | 52.70% |

The first optimized policy retained 98.75% of accounts while reducing modeled expected loss by 14.78%. The more selective policy retained 90.45% of accounts while reducing modeled expected loss by 51.96%.

These results represent a retrospective holdout simulation and not an implemented lending policy.

## Policy Trade-Off

![Approval volume versus expected-loss reduction](./outputs/figures/policy_tradeoff.png)

## Key Visualizations

### Model Comparison

![Model-performance comparison](./outputs/figures/model_comparison.png)

### Bad Rate by Utilization Band

![Bad rate by utilization band](./outputs/figures/bad_rate_by_utilization.png)

Borrowers with utilization above 100% experienced a 36.26% bad rate, compared with 2.22% among borrowers with utilization up to 30%.

### Target Distribution

![Target distribution](./outputs/figures/target_distribution.png)

## SQL Portfolio Monitoring

An executable SQLite monitoring layer was developed using the model-scored holdout portfolio.

The SQL analysis produces:

- Overall portfolio bad-rate and expected-loss summaries
- Predicted-risk-band performance monitoring
- Risk-decile concentration reporting
- Approval-rate and expected-loss policy comparisons
- Bad-outcome capture rates at alternative PD cutoffs

The Python SQL runner creates a local SQLite database, loads the scored portfolio, executes the monitoring queries, and exports the results as CSV reporting tables.

Run the SQL workflow with:

```powershell
python .\src\14_sql_portfolio_monitoring.py
```

## Project Structure

```text
Consumer_Credit_Risk_Project/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── outputs/
│   ├── figures/
│   └── tables/
├── sql/
│   └── portfolio_monitoring.sql
├── src/
│   ├── 01_data_inspection.py
│   ├── 02_data_cleaning.py
│   ├── 03_feature_engineering.py
│   ├── 04_data_split.py
│   ├── 05_hypothesis_testing.py
│   ├── 06_chi_square_tests.py
│   ├── 07_logistic_regression.py
│   ├── 08_tree_models.py
│   ├── 09_final_model_evaluation.py
│   ├── 10_policy_optimization.py
│   ├── 11_model_interpretation.py
│   ├── 12_business_visuals.py
│   ├── 13_project_validation.py
│   └── 14_sql_portfolio_monitoring.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Reproducing the Analysis

1. Download `cs-training.csv` from the Kaggle competition page.
2. Place it inside `data/raw/`.
3. Create and activate a Python virtual environment.
4. Install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

5. Run the scripts in numerical order from `01` through `14`.

The raw and processed borrower-level datasets are excluded from GitHub through `.gitignore`.

## Technologies

- Python
- Pandas and NumPy
- SciPy and Statsmodels
- Scikit-learn
- Matplotlib and Seaborn
- SQL and SQLite
- Git and GitHub

## Assumptions and Limitations

- `SeriousDlqin2yrs` is used as a severe-delinquency proxy and is not necessarily a legal default or charge-off.
- The Kaggle dataset is anonymized and does not contain loan amount, pricing, term, revenue, or actual recovery information.
- Expected-loss calculations assume a constant $10,000 exposure and 60% loss given default for illustrative policy comparison.
- Policy results are retrospective simulations and do not establish causal effects.
- The split is random rather than time-based, so temporal stability and economic-cycle effects are not measured.
- Age and dependent count were retained for diagnostic testing but excluded from the credit-decision models.
- A production implementation would require independent model validation, fairness testing, regulatory review, stability monitoring, and challenger-model governance.

## Project Outcome

The project demonstrates how statistical testing, machine learning, calibrated probability estimates, SQL monitoring, and business-policy simulation can be combined into an end-to-end consumer credit-risk decision framework.
