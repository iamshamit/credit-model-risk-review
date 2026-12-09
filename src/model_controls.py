"""Layer 3: model-risk controls on the PD scorecard.

  1. Explainability  - SHAP: global drivers + per-applicant reason codes
  2. Fairness        - approval rates by age band (four-fifths rule), with a no-age remediation test
  3. Drift           - Population Stability Index (PSI): today's book vs a stressed scenario
  4. Calibration     - predicted vs actual default rate by risk decile

Run:  .venv\\Scripts\\python src\\model_controls.py      (after src\\model.py)
Out:  reports/model_controls.json
"""
import json

import joblib
import numpy as np
import pandas as pd
import shap
from fairlearn.metrics import MetricFrame, selection_rate
from sklearn.metrics import roc_auc_score

from model import FEATURES, MODEL_PATH, ROOT, TARGET, decision, load_split, pd_to_score, train

AGE_BANDS = [17, 29, 44, 59, 200]
AGE_LABELS = ["<30", "30-44", "45-59", "60+"]


def age_band(age):
    return pd.cut(age, AGE_BANDS, labels=AGE_LABELS)


# ---------- 1. Explainability ----------
def explainer_for(model, background):
    scaler, lr = model[0], model[-1]
    return shap.LinearExplainer(lr, scaler.transform(background[FEATURES].sample(100, random_state=0)))


def shap_values(model, explainer, X):
    return explainer.shap_values(model[0].transform(X[FEATURES]))


def reason_codes(model, explainer, row: pd.DataFrame, top=3):
    """Top factors pushing ONE applicant's risk up - what a lender must tell a declined customer."""
    sv = shap_values(model, explainer, row)[0]
    order = np.argsort(sv)[::-1][:top]
    return [{"feature": FEATURES[i], "value": float(row[FEATURES[i]].iloc[0]), "impact": round(float(sv[i]), 3)}
            for i in order if sv[i] > 0]


# ---------- 2. Fairness ----------
def fairness_by_age(test, approved):
    good = test[TARGET] == 0
    mf = MetricFrame(
        metrics={"approval_rate": selection_rate},
        y_true=test[TARGET], y_pred=approved, sensitive_features=age_band(test.age))
    # Wrongly declined = a borrower who did NOT default but was not approved.
    wrongly_declined = (~approved.astype(bool) & good).groupby(age_band(test.age), observed=True).sum() \
        / good.groupby(age_band(test.age), observed=True).sum()
    table = mf.by_group.reindex(AGE_LABELS).assign(good_borrowers_not_approved=wrongly_declined).round(4)
    ratio = float(table.approval_rate.min() / table.approval_rate.max())
    return table, round(ratio, 4)


# ---------- 3. Drift ----------
def psi(expected, actual, bins=10):
    """Population Stability Index. <0.10 stable, 0.10-0.25 monitor, >0.25 act."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_status(v):
    return "Stable" if v < 0.10 else "Monitor" if v < 0.25 else "Action required"


def stressed_scenario(df, seed=0):
    """Simulated downturn: younger applicant mix, higher card usage, lower incomes."""
    rng = np.random.default_rng(seed)
    young = df[df.age < 35]
    cur = pd.concat([df.sample(frac=0.7, random_state=seed), young.sample(frac=1.0, random_state=seed)]).copy()
    cur["utilization"] = (cur.utilization * 1.6).clip(0, 1.5)
    reported = cur.income_missing == 0  # filled-in medians are not real incomes, so they do not fall
    cur.loc[reported, "log_income"] += np.log(0.75)
    hit = rng.random(len(cur)) < 0.15
    cur.loc[hit, "late_30_59"] += 1
    cur["total_delinquency"] = cur.late_30_59 + 2 * cur.late_60_89 + 3 * cur.late_90
    return cur


def drift_report(model, baseline, current):
    rows = []
    for col in FEATURES:
        if baseline[col].nunique() > 2:
            v = psi(baseline[col], current[col])
            rows.append({"feature": col, "psi": round(v, 4), "status": psi_status(v)})
    sb = pd_to_score(model.predict_proba(baseline[FEATURES])[:, 1])
    sc = pd_to_score(model.predict_proba(current[FEATURES])[:, 1])
    v = psi(sb, sc)
    rows.append({"feature": "SCORE", "psi": round(v, 4), "status": psi_status(v)})
    return pd.DataFrame(rows)


# ---------- 4. Calibration ----------
def calibration(test, p):
    t = pd.DataFrame({"pd": p, "y": test[TARGET].values})
    t["decile"] = pd.qcut(t.pd, 10, labels=range(1, 11))
    return t.groupby("decile", observed=True).agg(
        borrowers=("y", "size"), predicted_pd=("pd", "mean"), actual_rate=("y", "mean")).round(4).reset_index()


def run():
    train_df, test_df, _ = load_split()
    model = joblib.load(MODEL_PATH)["model"]
    p = model.predict_proba(test_df[FEATURES])[:, 1]
    approved = pd.Series(decision(pd_to_score(p)) == "Approve", index=test_df.index).astype(int)

    exp = explainer_for(model, train_df)
    sv = shap_values(model, exp, test_df.sample(5000, random_state=0))
    global_imp = pd.Series(np.abs(sv).mean(0), index=FEATURES).sort_values(ascending=False).round(4)
    worst = test_df.iloc[[int(np.argmax(p))]]

    fair, ratio = fairness_by_age(test_df, approved)
    # Remediation test: retrain WITHOUT age - how much accuracy do we give up for fairness?
    no_age = [f for f in FEATURES if f != "age"]
    m2 = train(no_age, train_df)
    p2 = m2.predict_proba(test_df[no_age])[:, 1]
    approved2 = pd.Series(decision(pd_to_score(p2)) == "Approve", index=test_df.index).astype(int)
    fair2, ratio2 = fairness_by_age(test_df, approved2)

    return {
        "explainability": {
            "global_importance_mean_abs_shap": global_imp.to_dict(),
            "example_highest_risk_applicant": {
                "pd": round(float(p.max()), 4), "reasons": reason_codes(model, exp, worst)},
        },
        "fairness": {
            "by_age_band": fair.reset_index().to_dict("records"),
            "disparate_impact_ratio": ratio,
            "four_fifths_rule": "PASS" if ratio >= 0.8 else "FAIL",
            "without_age_feature": {
                "auc": round(roc_auc_score(test_df[TARGET], p2), 4),
                "auc_with_age": round(roc_auc_score(test_df[TARGET], p), 4),
                "by_age_band": fair2.reset_index().to_dict("records"),
                "disparate_impact_ratio": ratio2,
                "four_fifths_rule": "PASS" if ratio2 >= 0.8 else "FAIL",
            },
        },
        "drift": {
            "train_vs_test": drift_report(model, train_df, test_df).to_dict("records"),
            "train_vs_stressed_scenario": drift_report(model, train_df, stressed_scenario(test_df)).to_dict("records"),
        },
        "calibration_by_decile": calibration(test_df, p).to_dict("records"),
    }


if __name__ == "__main__":
    out = run()
    (ROOT / "reports" / "model_controls.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))
