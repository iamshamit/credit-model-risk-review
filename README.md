# Credit Model Risk & Controls Review

A risk-consulting style review of a retail **credit scorecard** (Probability of Default model) built on
150,000 real anonymised borrowers. It does what a Risk & Compliance team does for a bank client:
audit the data, validate the model, test it for bias and drift, log every finding in a risk register,
and use GenAI safely to explain the results.

**Live demo:** https://credit-model-risk-review.streamlit.app

**Group project** by [iamshamit](https://github.com/iamshamit) and [kumkum1012kaslikar](https://github.com/kumkum1012kaslikar).

**Stack:** Python, SQL (SQLite), scikit-learn, SHAP, Fairlearn, Microsoft Presidio, Google Gemini, Streamlit.

## What it does

| Layer | What | Key result |
|---|---|---|
| 1. Data audit (SQL) | 8 data-quality checks tagged by governance dimension (completeness, validity, consistency, uniqueness) + portfolio views | 19.8% of loans have no income; 93% of broken debt ratios share that root cause |
| 2. Model | Cleans data per the audit, retrains a logistic-regression PD scorecard, converts PD to points score and approve/refer/decline | AUC 0.849, Gini 0.697, KS 0.539 on hold-out |
| 3. Model-risk controls | SHAP reason codes, fairness by age band (four-fifths rule), PSI drift under a downturn scenario, calibration by decile | Fairness ratio 0.51 - FAIL; removing age only lifts it to 0.64 (proxy effect) |
| 4. GenAI with controls | Gemini copilot answers policy questions from a sample policy (local retrieval) and writes an executive summary | PII (PAN, Aadhaar, mobile, names) masked locally before any API call; every call logged |
| Risk register | Every finding -> risk, likelihood x impact rating, owner, control, policy reference | 11 open risks, 3 High |

## Run it

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
# Data: download "Give Me Some Credit" from Kaggle, put cs-training.csv in data/
.venv\Scripts\python run_all.py          # SQL audit -> model -> controls -> risk register
copy .env.example .env                   # then paste your free Gemini key (aistudio.google.com)
.venv\Scripts\streamlit run app.py
.venv\Scripts\python -m pytest -q tests  # 11 tests
```

Everything except the copilot tab works without an API key.

## Project layout

```
sql/audit_checks.sql          8 data-quality checks
sql/portfolio_analysis.sql    portfolio risk views
src/data_audit.py             CSV -> SQLite, runs the SQL
src/model.py                  cleaning, PD model, score, cut-offs
src/model_controls.py         SHAP, fairness, PSI drift, calibration
src/risk_register.py          findings -> rated risk register
src/pii_guard.py              Presidio + Indian PAN/Aadhaar/mobile recognisers
src/copilot.py                retrieval + Gemini + audit log
docs/credit_model_policy.md   sample internal policy the copilot answers from
app.py                        Streamlit dashboard
reports/                      generated outputs (CSV/JSON)
```

## Credits and limits

- Reference: an earlier exploratory notebook on the same dataset,
  [ParasJain03/Credit-Risk-Scorecard](https://github.com/ParasJain03/Credit-Risk-Scorecard).
  The code in this repository was written for this project.
- Data: Kaggle "Give Me Some Credit" (2011, US). There is no gender field, so fairness is tested on age only.
- The policy document is illustrative, not a real regulation. The downturn scenario is simulated.
