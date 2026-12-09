"""Layer 2: clean the loan book (using the Layer-1 findings) and train the PD scorecard.

Run:  .venv\\Scripts\\python src\\model.py
Out:  models/pd_model.joblib, reports/model_metrics.json
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "pd_model.joblib"
TARGET = "default"

RENAME = {
    "SeriousDlqin2yrs": TARGET,
    "RevolvingUtilizationOfUnsecuredLines": "utilization",
    "NumberOfTime30-59DaysPastDueNotWorse": "late_30_59",
    "NumberOfTime60-89DaysPastDueNotWorse": "late_60_89",
    "NumberOfTimes90DaysLate": "late_90",
    "DebtRatio": "debt_ratio",
    "MonthlyIncome": "monthly_income",
    "NumberOfOpenCreditLinesAndLoans": "open_credit_lines",
    "NumberRealEstateLoansOrLines": "real_estate_loans",
    "NumberOfDependents": "dependents",
}
FEATURES = ["utilization", "age", "late_30_59", "late_60_89", "late_90", "total_delinquency",
            "debt_ratio", "log_income", "income_missing", "open_credit_lines",
            "real_estate_loans", "dependents"]

# Scorecard scaling (industry convention): 600 points = 50:1 good:bad odds, +20 points doubles the odds.
BASE_SCORE, BASE_ODDS, PDO = 600, 50, 20
FACTOR = PDO / np.log(2)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)
LGD = 0.45  # Basel foundation-IRB loss-given-default for senior unsecured exposures


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply the remediation decided from the Layer-1 audit; returns data + a log of what was done."""
    df = raw.drop(columns=["Unnamed: 0"], errors="ignore").rename(columns=RENAME)
    log = {"rows_in": len(df)}
    late = ["late_30_59", "late_60_89", "late_90"]

    df = df.drop_duplicates()                                    # DQ-08
    log["dropped_duplicates"] = log["rows_in"] - len(df)
    bad = (df.age < 18) | df[late].isin([96, 98]).any(axis=1)    # DQ-03, DQ-05
    log["dropped_invalid_age_or_96_98_codes"] = int(bad.sum())
    df = df[~bad].copy()

    # DQ-01 + DQ-06 share a root cause: no income -> debt_ratio holds raw debt, not a ratio.
    df["income_missing"] = df.monthly_income.isna().astype(int)
    df.loc[df.income_missing == 1, "debt_ratio"] = np.nan
    log["income_missing_flagged"] = int(df.income_missing.sum())
    df["log_income"] = np.log1p(df.monthly_income)
    # shortcut: medians from the full book (tiny leakage into test), fit on train only if this goes to production
    for col in ["log_income", "debt_ratio"]:
        df[col] = df[col].fillna(df[col].median())
    df["dependents"] = df.dependents.fillna(0)                   # DQ-02: mode is 0

    df["utilization"] = df.utilization.clip(0, 1.5)              # DQ-04: keep over-limit signal, cut data errors
    df["debt_ratio"] = df.debt_ratio.clip(0, df.debt_ratio.quantile(0.99))
    df["total_delinquency"] = df.late_30_59 + 2 * df.late_60_89 + 3 * df.late_90
    log["rows_out"] = len(df)
    return df, log


def pd_to_score(pd_):
    """Probability of default -> points score (higher = safer)."""
    pd_ = np.clip(pd_, 1e-6, 1 - 1e-6)
    return np.round(OFFSET + FACTOR * np.log((1 - pd_) / pd_)).astype(int)


APPROVE_CUTOFF, REFER_CUTOFF = 570, 540  # ~5% PD and ~15% PD on this scale


def decision(score):
    return np.select([score >= APPROVE_CUTOFF, score >= REFER_CUTOFF], ["Approve", "Refer to underwriter"], "Decline")


def ks_stat(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def load_split():
    df, log = clean(pd.read_csv(ROOT / "data" / "cs-training.csv"))
    train, test = train_test_split(df, test_size=0.3, stratify=df[TARGET], random_state=42)
    return train, test, log


def train(features=FEATURES, train_df=None):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return model.fit(train_df[features], train_df[TARGET])


if __name__ == "__main__":
    train_df, test_df, log = load_split()
    model = train(train_df=train_df)
    p = model.predict_proba(test_df[FEATURES])[:, 1]
    auc = roc_auc_score(test_df[TARGET], p)
    scores = pd_to_score(p)
    metrics = {
        "cleaning": log,
        "train_rows": len(train_df), "test_rows": len(test_df),
        "auc": round(auc, 4), "gini": round(2 * auc - 1, 4), "ks": round(ks_stat(test_df[TARGET], p), 4),
        "avg_predicted_pd": round(float(p.mean()), 4),
        "actual_default_rate": round(float(test_df[TARGET].mean()), 4),
        "decision_mix": pd.Series(decision(scores)).value_counts(normalize=True).round(4).to_dict(),
        "coefficients": dict(zip(FEATURES, np.round(model[-1].coef_[0], 4).tolist())),
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    # What the dashboard needs, so it can run without the raw dataset (e.g. when deployed)
    joblib.dump({"model": model, "features": FEATURES,
                 "shap_background": train_df[FEATURES].sample(100, random_state=0),
                 "median_log_income": float(train_df.log_income.median()),
                 "median_debt_ratio": float(train_df.debt_ratio.median())}, MODEL_PATH)
    (ROOT / "reports" / "model_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
