from pathlib import Path
import sqlite3

import pandas as pd


input_file = Path("outputs/tables/holdout_scored_portfolio.csv")
database_file = Path("data/processed/credit_risk.db")
sql_file = Path("sql/portfolio_monitoring.sql")
output_directory = Path("outputs/tables")

output_directory.mkdir(parents=True, exist_ok=True)

# Load the scored holdout portfolio
portfolio = pd.read_csv(input_file)

# Create a local SQLite database and populate its scored portfolio table
with sqlite3.connect(database_file) as connection:
    portfolio.to_sql(
        "scored_portfolio",
        connection,
        if_exists="replace",
        index=False,
    )

    sql_script = sql_file.read_text(encoding="utf-8")
    queries = [
        query.strip()
        for query in sql_script.split(";")
        if query.strip()
    ]

    report_names = [
        "sql_portfolio_summary",
        "sql_risk_band_summary",
        "sql_risk_decile_summary",
        "sql_policy_matrix",
    ]

    for report_name, query in zip(report_names, queries):
        result = pd.read_sql_query(query, connection)

        print(f"\n--- {report_name.upper()} ---")
        print(result.to_string(index=False))

        result.to_csv(
            output_directory / f"{report_name}.csv",
            index=False,
        )

print("\nSQL PORTFOLIO MONITORING COMPLETED SUCCESSFULLY")
print(f"SQLite database saved to: {database_file}")
