# DriftGuard AI

**Statistical Detection of Data Drift in Machine Learning Models Using Probability Distributions and Hypothesis Testing**

DriftGuard AI is a local Streamlit capstone application that compares a training/reference CSV with an incoming/production CSV. It computes descriptive statistics, two-sample hypothesis tests, distribution distances, feature risk scores, visualizations, and downloadable reports from the actual data provided.

The bundled `data/training_dataset.csv` and `data/incoming_dataset.csv` are seeded **synthetic demonstration data**. They contain intentional changes in income, transaction amount, gender, city, and product category; age and purchase frequency are included as examples intended to remain stable. Sample datasets are not used when the user selects uploaded data.

## Run locally

Use Python 3.10 or later (Python 3.14 is supported by current dependency releases).

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

If PowerShell script activation is restricted, use the interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit prints the local URL, normally `http://localhost:8501`.

To regenerate the deterministic sample files:

```powershell
python data\generate_sample_data.py
```

## Pages

1. **Home Dashboard** — row counts, feature counts, statistical drift summary, and top risks.
2. **Dataset Upload** — select the built-in synthetic pair or upload both CSV files.
3. **Statistical Analysis** — dataset previews, descriptive statistics, feature comparisons, missing-value summary, distribution diagnostics, covariance, and correlation.
4. **Drift Detection** — KS, PSI, Wasserstein, Chi-Square, and Jensen–Shannon results with hypotheses and plain-language interpretation.
5. **Data Visualization** — interactive numerical histograms/box plots and categorical share comparisons.
6. **Feature Risk Ranking** — ranked feature table and risk chart.
7. **Reports and Recommendations** — download the current analysis as CSV or PDF and review feature-specific actions.
8. **About Project** — methods, limitations, and presentation guidance.

## Methods and interpretation

- **Preprocessing:** only shared columns with compatible types are compared. Numeric features are imputed with the *training median*; categorical features use the *training mode* (or `Unknown` if the training column is entirely missing). Features found in only one dataset, or numeric/text type mismatches, are reported and excluded. Imputation counts are displayed.
- **KS test:** two-sided, two-sample Kolmogorov–Smirnov test for numerical distributions. H0 is equal distributions. A p-value below 0.05 rejects H0.
- **PSI:** numerical distribution magnitude indicator using training-derived quantile bins. Conventional reference bands (<0.10 small, 0.10–0.20 moderate, >=0.20 large) describe magnitude, not statistical significance.
- **Wasserstein distance:** numerical earth-mover distance in the feature's original units; it is not a p-value.
- **Chi-Square:** independence test over training/incoming categorical frequency counts. A small p-value rejects H0. Its approximation is less reliable when expected cell counts are small.
- **Jensen–Shannon divergence:** categorical distribution magnitude on a 0–1 scale; it is symmetric and is not a hypothesis test.
- **Risk scoring:** `50 × I(primary-test p < 0.05) + 50 × normalized magnitude`. Numerical normalized magnitude is `1 − exp(−PSI)`; categorical normalized magnitude is Jensen–Shannon divergence. Low is <30, Medium is 30–69.9, and High is >=70. This intentionally keeps significance and practical effect size visible as separate fields.
- **Normality diagnostic:** D'Agostino's K-squared test is shown for non-constant numeric features with at least 8 values. Normal fit parameters and observed uniform range are descriptive summaries, not evidence that either model fits.
- **Poisson:** lambda is estimated and shown only for non-negative integer-valued features.
- **Bayes demonstration:** an educational widget updates a configurable prior using assumed likelihoods; it is not part of drift detection and does not infer a production probability from uploaded data.

The tests are distribution comparisons, not proofs of model degradation or causality. Large sample sizes can produce statistically significant but practically small differences; risk scoring reports both signals separately. Data is processed in memory by the local app and is not sent to an external service.

## Project structure

```text
app.py
requirements.txt
README.md
data/
  training_dataset.csv
  incoming_dataset.csv
  generate_sample_data.py
modules/
  __init__.py
  data_loader.py
  preprocessing.py
  statistical_analysis.py
  drift_detection.py
  risk_ranking.py
  visualization.py
  report_generator.py
tests/
  test_drift_detection.py
reports/
assets/
```
