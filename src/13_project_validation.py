from pathlib import Path

import pandas as pd


# Files that must exist for the project to be complete
required_files = [
    "data/processed/credit_features.csv",
    "data/processed/train_data.csv",
    "data/processed/validation_data.csv",
    "data/processed/test_data.csv",
    "outputs/tables/final_holdout_metrics.csv",
    "outputs/tables/holdout_policy_results.csv",
    "outputs/tables/t_test_results.csv",
    "outputs/tables/chi_square_results.csv",
    "outputs/figures/policy_tradeoff.png",
    "outputs/figures/model_comparison.png",
    "README.md",
    "requirements.txt",
    ".gitignore",
    "sql/portfolio_monitoring.sql",
    "src/14_sql_portfolio_monitoring.py",
    "outputs/tables/sql_portfolio_summary.csv",
    "outputs/tables/sql_risk_band_summary.csv",
    "outputs/tables/sql_risk_decile_summary.csv",
    "outputs/tables/sql_policy_matrix.csv",
]

print("--- FILE VALIDATION ---")

for file_name in required_files:
    file_path = Path(file_name)
    assert file_path.exists(), f"Missing required file: {file_name}"
    print(f"PASS: {file_name}")


# Validate the final model results
metrics = pd.read_csv("outputs/tables/final_holdout_metrics.csv")
metric_values = dict(zip(metrics["Metric"], metrics["Value"]))

roc_auc = float(metric_values["ROC-AUC"])
ks_statistic = float(metric_values["KS statistic"])
brier_score = float(metric_values["Brier score"])

assert roc_auc >= 0.80, "ROC-AUC is below the project acceptance threshold."
assert ks_statistic >= 0.40, "KS statistic is below the acceptance threshold."
assert 0 <= brier_score <= 1, "Brier score is outside its valid range."


# Validate the policy results
policies = pd.read_csv("outputs/tables/holdout_policy_results.csv")

ninety_policy = policies[
    policies["Policy"].str.contains("90% approval", case=False, na=False)
].iloc[0]

approval_rate = float(ninety_policy["Approval rate (%)"])
loss_reduction = float(ninety_policy["Expected-loss reduction (%)"])

assert 88 <= approval_rate <= 92, "The approval rate is not close to 90%."
assert loss_reduction > 0, "The policy did not reduce expected loss."


print("\n--- MODEL VALIDATION ---")
print(f"PASS: Holdout ROC-AUC = {roc_auc:.4f}")
print(f"PASS: Holdout KS statistic = {ks_statistic:.4f}")
print(f"PASS: Holdout Brier score = {brier_score:.4f}")

print("\n--- POLICY VALIDATION ---")
print(f"PASS: Approval rate = {approval_rate:.2f}%")
print(f"PASS: Expected-loss reduction = {loss_reduction:.2f}%")

print("\nPROJECT VALIDATION COMPLETED SUCCESSFULLY")
