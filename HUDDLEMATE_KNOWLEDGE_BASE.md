# HUDDLEMATE KNOWLEDGE BASE
## CONSUMER CREDIT RISK & STRATEGIC POLICY OPTIMIZATION

### 1. Business Problem & Objective
I built this project to explore how a lender can use borrower information to identify future severe-delinquency risk and make more disciplined approval decisions. The business problem is a trade-off: approving more applicants can grow the portfolio, but may also increase expected credit losses. I wanted to move beyond predicting who might become delinquent and show how risk estimates can inform approval policy.

I used the Kaggle *Give Me Some Credit* dataset. Its target, `SeriousDlqin2yrs`, indicates a 90+ days-past-due event within two years. I treat this as a severe-delinquency proxy, not as proof of legal default or charge-off.

### 2. My Approach & Solution Design
I structured the work as an end-to-end decision workflow: understand data quality, engineer risk-relevant variables, test hypotheses, compare predictive models, calibrate probabilities, and translate those probabilities into policy scenarios. I used stratified train, validation, and holdout-test samples (70%/15%/15%) so the class imbalance remained similar across splits. I reserved the holdout set for final evaluation rather than model selection.

### 3. Technical Implementation & AI/ML
Using Python, pandas, NumPy, SciPy, statsmodels and scikit-learn, I removed 609 exact duplicates, treated zero/negative ages as invalid, and converted delinquency sentinel values 96 and 98 to missing. I investigated missing income and unusual debt-ratio values rather than assuming every extreme value represented ordinary borrower behavior.

I engineered capped utilization, an indicator for utilization above 100%, missing-income indicators, log-transformed income/debt-burden features, delinquency counts and severity flags, and credit-line measures. I kept missing values through the split and used median imputation inside model pipelines, fitted as part of training. Age and dependent-count variables were retained for diagnostics but excluded from the credit-decision feature set.

I compared Logistic Regression, a Decision Tree and a Random Forest. The forest performed best on validation ROC-AUC and average precision, while also providing strong separation by KS. I selected it for its ability to capture nonlinear relationships and interactions. I then used sigmoid (Platt-style) calibration with cross-validation to make predicted probabilities more suitable for expected-loss calculations. I did not document generative-AI use as part of the model pipeline; the predictive system is conventional supervised machine learning.

### 4. Financial Logic & Metric Derivation
I translated predicted probability of severe delinquency into illustrative expected loss:

**Expected Loss = PD × Exposure at Default × Loss Given Default**

For comparison, I assumed $10,000 exposure and 60% loss given default per account. I evaluated approval cutoffs by comparing approved-account volume and modeled expected loss with an approve-all benchmark. The thresholds were selected using validation data and then applied to the holdout portfolio. This is a retrospective simulation, not a deployed lending rule; the assumed exposure and loss severity are not observed loan-level economics.

### 5. Challenges & Decision-Making
A key judgment was separating statistical significance from practical importance. I used Welch’s t-tests and chi-square tests, adjusted p-values with Benjamini–Hochberg false-discovery control, and interpreted effect sizes (Cohen’s d and Cramér’s V). Prior delinquency and utilization showed much stronger practical relationships with the target than income or debt ratio alone. I also avoided treating missing income and extreme utilization as simple, interchangeable values.

### 6. Final Results & Business Conclusion
On the untouched holdout set, the calibrated Random Forest achieved ROC-AUC **0.8628**, average precision **0.3994**, KS **0.5846**, and Brier score **0.0506**. The highest-risk decile had a 35.97% observed bad rate and contained 53.70% of holdout bad outcomes. In policy simulation, one threshold retained 98.75% approval while reducing modeled expected loss by 14.78%; a more selective threshold retained 90.45% approval and reduced modeled expected loss by 51.96%. These figures describe this dataset and these assumptions, not guaranteed lender savings.

### 7. Governance & Enterprise Scalability
I added SQLite/SQL reporting for portfolio summaries, risk bands, deciles and policy comparisons, plus scripted checks for required outputs and key metrics. Before enterprise use, I would require independent validation, fairness and adverse-impact assessment, explainability, data lineage, access controls, drift and calibration monitoring, time-based testing, and documented human oversight. The random split, proxy target, synthetic loss assumptions and absence of real loan economics limit direct production use. The policy thresholds should also be revalidated against the exact final scoring model and production population before adoption.
