"""Credit Model Risk & Controls Review - Streamlit dashboard.

Run:  .venv\\Scripts\\streamlit run app.py      (after: python run_all.py)
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from copilot import AllModelsBusyError, NoKeyError, ask, executive_summary  # noqa: E402
from model import FEATURES, LGD, MODEL_PATH, decision, load_split, pd_to_score  # noqa: E402
from model_controls import explainer_for, reason_codes  # noqa: E402

R = ROOT / "reports"
st.set_page_config(page_title="Credit Model Risk Review", layout="wide")


@st.cache_data
def reports():
    return (pd.read_csv(R / "data_quality_findings.csv"), json.loads((R / "model_metrics.json").read_text()),
            json.loads((R / "model_controls.json").read_text()), pd.read_csv(R / "risk_register.csv"))


@st.cache_resource
def model_and_explainer():
    train_df, _, _ = load_split()
    model = joblib.load(MODEL_PATH)["model"]
    return model, explainer_for(model, train_df), train_df.log_income.median(), train_df.debt_ratio.median()


dq, metrics, controls, register = reports()

st.title("Credit Model Risk & Controls Review")
st.caption("Retail PD scorecard on 150,000 borrowers (Give Me Some Credit) - data audit, model validation, "
           "fairness, monitoring and a GenAI compliance copilot with PII controls.")

open_reg = register[register.status == "Open"]
c = st.columns(5)
c[0].metric("Open risks", len(open_reg))
c[1].metric("High-rated open risks", int((open_reg.rating == "High").sum()))
c[2].metric("Model AUC / Gini", f"{metrics['auc']} / {metrics['gini']}")
c[3].metric("Fairness ratio (min 0.80)", controls["fairness"]["disparate_impact_ratio"])
c[4].metric("Data checks failed", f"{(dq.status == 'FAIL').sum()} / {len(dq)}")

tabs = st.tabs(["Risk register", "1. Data quality (SQL)", "2. Model", "3. Controls",
                "Score an applicant", "4. Compliance copilot"])

with tabs[0]:
    st.subheader("Risk register")
    st.write("Every technical finding translated into business risk, rating, owner and recommended control. "
             "Ratings are rule-based (likelihood x impact) so they are reproducible - the LLM never sets them.")
    colour = {k: f"background-color:{v};color:#111" for k, v in {"High": "#f8d7da", "Medium": "#fff3cd", "Low": "#d1e7dd"}.items()}
    st.dataframe(register.style.map(lambda v: colour.get(v, ""), subset=["rating"]), width="stretch", hide_index=True)
    st.download_button("Download risk register (CSV)", register.to_csv(index=False), "risk_register.csv")

with tabs[1]:
    st.subheader("SQL data-quality audit")
    st.write("Loan book loaded into SQLite; each check in `sql/audit_checks.sql` counts failing rows, "
             "grouped by data-governance dimension.")
    st.dataframe(dq, width="stretch", hide_index=True)
    st.info("Root cause: 93% of 'debt ratio > 100' rows (DQ-06) also have missing income (DQ-01) - "
            "the source system stores raw debt when income is unknown. One fix at source, not two patches.")
    a, b = st.columns(2)
    age = pd.read_csv(R / "portfolio_default_rate_by_age_band.csv")
    a.plotly_chart(px.bar(age, x="age_band", y="default_rate_pct", title="Default rate by age band (%)"), width="stretch")
    late = pd.read_csv(R / "portfolio_default_rate_by_past_delinquency.csv")
    b.plotly_chart(px.bar(late, x="times_90_days_late", y="default_rate_pct", title="Default rate by past 90-day lates (%)"), width="stretch")

with tabs[2]:
    st.subheader("PD scorecard - retrained from scratch")
    a, b = st.columns(2)
    a.write("**Cleaning applied (from the audit)**")
    a.json(metrics["cleaning"])
    b.write("**Hold-out performance**")
    b.write(f"AUC **{metrics['auc']}** | Gini **{metrics['gini']}** | KS **{metrics['ks']}** "
            f"(policy minimum Gini 0.40, KS 0.30)")
    b.write(f"Predicted default rate {metrics['avg_predicted_pd']:.2%} vs actual {metrics['actual_default_rate']:.2%}")
    b.write("**Decision mix**: " + ", ".join(f"{k} {v:.0%}" for k, v in metrics["decision_mix"].items()))
    cal = pd.DataFrame(controls["calibration_by_decile"])
    st.plotly_chart(px.line(cal, x="decile", y=["predicted_pd", "actual_rate"], markers=True,
                            title="Calibration: predicted vs actual default rate by risk decile"), width="stretch")

with tabs[3]:
    st.subheader("Model-risk controls")
    f = controls["fairness"]
    st.write("**Fairness - approval rate by age band** (four-fifths rule: lowest group must be >= 80% of highest)")
    a, b = st.columns(2)
    fa = pd.DataFrame(f["by_age_band"])
    a.plotly_chart(px.bar(fa, x="age", y="approval_rate", title=f"With age: ratio {f['disparate_impact_ratio']} - {f['four_fifths_rule']}"), width="stretch")
    w = f["without_age_feature"]
    b.plotly_chart(px.bar(pd.DataFrame(w["by_age_band"]), x="age", y="approval_rate",
                          title=f"Age removed: ratio {w['disparate_impact_ratio']} - {w['four_fifths_rule']}"), width="stretch")
    st.warning(f"Removing age costs little accuracy (AUC {w['auc_with_age']} -> {w['auc']}) but the gap mostly remains: "
               "other features such as utilisation and number of credit lines differ by age and act as proxies for it. Needs documented "
               "justification and Model Risk Committee sign-off (policy s.6).")
    imp = pd.Series(controls["explainability"]["global_importance_mean_abs_shap"]).sort_values()
    st.plotly_chart(px.bar(imp, orientation="h", title="Explainability: global risk drivers (mean |SHAP|)"), width="stretch")
    st.write("**Drift monitoring - Population Stability Index** (<0.10 stable, 0.10-0.25 monitor, >0.25 act)")
    d = pd.DataFrame(controls["drift"]["train_vs_test"]).rename(columns={"psi": "psi_today", "status": "status_today"}).merge(
        pd.DataFrame(controls["drift"]["train_vs_stressed_scenario"]).rename(columns={"psi": "psi_downturn", "status": "status_downturn"}))
    st.dataframe(d, width="stretch", hide_index=True)

with tabs[4]:
    st.subheader("Score an applicant")
    model, exp, med_log_income, med_debt = model_and_explainer()
    a, b, c3 = st.columns(3)
    age_v = a.slider("Age", 18, 90, 28)
    util = a.slider("Credit card utilisation", 0.0, 1.5, 0.6)
    income = b.number_input("Monthly income (blank if unknown = 0)", 0, 100000, 4000, step=500)
    debt = b.slider("Debt ratio", 0.0, 5.0, 0.4)
    dependents = b.number_input("Dependents", 0, 10, 1)
    l30 = c3.number_input("Times 30-59 days late", 0, 20, 1)
    l60 = c3.number_input("Times 60-89 days late", 0, 20, 0)
    l90 = c3.number_input("Times 90+ days late", 0, 20, 0)
    lines = c3.number_input("Open credit lines", 0, 50, 6)
    re_loans = a.number_input("Real-estate loans", 0, 20, 0)
    missing = int(income == 0)
    row = pd.DataFrame([{
        "utilization": util, "age": age_v, "late_30_59": l30, "late_60_89": l60, "late_90": l90,
        "total_delinquency": l30 + 2 * l60 + 3 * l90, "debt_ratio": med_debt if missing else debt,
        "log_income": med_log_income if missing else np.log1p(income), "income_missing": missing,
        "open_credit_lines": lines, "real_estate_loans": re_loans, "dependents": dependents}])[FEATURES]
    p = float(model.predict_proba(row)[:, 1][0])
    score = int(pd_to_score(np.array([p]))[0])
    k = st.columns(4)
    k[0].metric("Probability of default", f"{p:.2%}")
    k[1].metric("Score", score)
    k[2].metric("Decision", str(decision(np.array([score]))[0]))
    ead = k[3].number_input("Loan amount", 1000, 1000000, 50000, step=5000)
    st.write(f"Expected credit loss (IFRS-9 style, PD x LGD {LGD:.0%} x EAD): **{p * LGD * ead:,.0f}**")
    reasons = reason_codes(model, exp, row)
    st.write("**Top reasons increasing risk (adverse-action reason codes, policy s.5):**")
    for r in reasons:
        st.write(f"- `{r['feature']}` = {r['value']:g} (SHAP +{r['impact']})")
    if not reasons:
        st.write("- None: every factor lowers this applicant's risk vs the average borrower.")

with tabs[5]:
    st.subheader("Compliance copilot (Gemini)")
    st.write("Controls: PII masked locally before sending | answers only from the policy, with citations | "
             "every call logged to `reports/genai_audit_log.jsonl` | never makes credit decisions.")
    q = st.text_input("Ask about the credit model policy",
                      "Applicant Ravi Kumar (PAN ABCDE1234F) under 30 was declined while older applicants are approved. What must we do?")
    a, b = st.columns(2)
    if a.button("Ask"):
        try:
            res = ask(q)
            st.write("**Sent to Gemini (masked):**", res["masked_question"])
            st.write("**PII removed:**", ", ".join(res["pii_found"]) or "none")
            st.write("**Policy sections used:**", " | ".join(res["sources"]))
            st.markdown(res["answer"])
        except (NoKeyError, AllModelsBusyError) as e:
            st.error(str(e))
    if b.button("Write executive summary of the risk register"):
        try:
            st.markdown(executive_summary())
        except (NoKeyError, AllModelsBusyError) as e:
            st.error(str(e))
