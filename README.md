# Statistical Business Analysis (Week 7)

## Project overview
Applies descriptive statistics, distribution analysis, correlation, hypothesis tests, confidence intervals and regression to 100 sales orders and 500 customer records.

**Important:** the source data has no marketing spend. `Marketing_Spend_SIMULATED` in `business_data.csv` is random (seed 42, uniform 2,000-20,000, independent of sales) and is used only to demonstrate the method.

## Setup
Requires Python 3.12 or newer. Full instructions are in documentation.pdf.
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    jupyter notebook statistical_analysis.ipynb   # Run All
    pytest -q

Run from the project folder. The notebook rewrites `hypothesis_tests_results.txt` and the charts in `images/`.

## Structure
    statistical_analysis.ipynb     full analysis
    stats_utils.py                 reusable statistical functions
    business_data.csv              sales data + simulated spend column
    customer_churn.csv             churn data
    statistical_report.pdf         methodology, results, recommendations
    documentation.pdf              how to run + technical documentation
    hypothesis_tests_results.txt   8 tests with decisions
    requirements.txt
    tests/test_analysis.py         automated checks
    images/                        charts

## Technical details
| Task | Method |
|---|---|
| Normality | Shapiro-Wilk, Q-Q plots |
| Two groups | Welch t-test, Mann-Whitney check, Cohen's d |
| 3+ groups | one-way ANOVA, Kruskal-Wallis check, eta squared |
| Categorical | chi-square, Cramer's V |
| Multiple testing | Holm-Bonferroni |
| Intervals | t, Wilson, BCa bootstrap |
| Regression | least squares (numpy); logistic by Newton-Raphson; 5-fold AUC |

Data flow: CSV -> pandas DataFrames -> functions in `stats_utils.py` -> printed tables, charts and results file.

## Key results
- Mean order value 123,650 (95% CI 103,776 to 143,525)
- Churn rate 10.6% (95% CI 8.2% to 13.6%)
- Churn relates to tenure and contract type; region and product differences in sales were not significant

## Visual documentation
![Distributions](images/01_distributions.png)
![Heatmaps](images/03_heatmaps.png)
![Group comparisons](images/05_group_comparisons.png)
![Regression diagnostics](images/07_regression_diagnostics.png)

## Testing evidence
    8 passed in 0.91s

Tests cover data integrity and compare the custom functions with hand-calculated values, SciPy and scikit-learn.

## Limitations
Small sales sample (100 orders, about 3 months); observational data, so no causal claims; the churn file shows rule-like patterns suggesting it is synthetic.
