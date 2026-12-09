"""Layer 4b: turn every technical finding into a consulting-style risk register entry.

Rule-based on purpose: the register must be reproducible and auditable, so no LLM decides ratings.
Run:  .venv\\Scripts\\python src\\risk_register.py   (after data_audit, model, model_controls)
Out:  reports/risk_register.csv
"""
import json

import pandas as pd

from model import ROOT

R = ROOT / "reports"
RATING = {(3, 3): "High", (3, 2): "High", (2, 3): "High", (2, 2): "Medium",
          (3, 1): "Medium", (1, 3): "Medium", (2, 1): "Low", (1, 2): "Low", (1, 1): "Low"}
LEVEL = {"High": 3, "Medium": 2, "Low": 1}

DQ_CONTROLS = {
    "DQ-01": "Make income mandatory at loan origination; fix at source system (policy s.3)",
    "DQ-02": "Default missing dependents to 0 with a flag; add field validation at capture",
    "DQ-03": "Block applications with age < 18 at the front end; investigate the record",
    "DQ-04": "Cap utilisation for modelling; reconcile balances >100% of limit with card system",
    "DQ-05": "Map 96/98 system codes to 'unknown' in the data pipeline; never treat as counts",
    "DQ-06": "Same root cause as DQ-01: recompute debt ratio only when income is present",
    "DQ-07": "Verify zero-income applicants manually; treat as missing if unverified",
    "DQ-08": "De-duplicate on customer ID before training; add unique-key constraint",
}


def entry(area, finding, risk, likelihood, impact, control, owner, policy, status="Open"):
    return {"area": area, "finding": finding, "risk": risk, "likelihood": likelihood, "impact": impact,
            "rating": RATING[(LEVEL[likelihood], LEVEL[impact])], "recommended_control": control,
            "owner": owner, "policy_ref": policy, "status": status}


def build():
    rows = []
    dq = pd.read_csv(R / "data_quality_findings.csv")
    for _, r in dq[dq.status == "FAIL"].iterrows():
        likely = "High" if r.pct_of_book > 5 else "Medium" if r.pct_of_book > 0.5 else "Low"
        rows.append(entry("Data quality", f"{r.check_id}: {r.check} - {r.rows_failed:,} rows ({r.pct_of_book}%)",
                          f"Model learns from wrong or missing data ({r.dimension})", likely, r.severity,
                          DQ_CONTROLS[r.check_id], "Data owner - Retail Lending", "s.3"))

    m = json.loads((R / "model_metrics.json").read_text())
    c = json.loads((R / "model_controls.json").read_text())

    ok = m["gini"] >= 0.40 and m["ks"] >= 0.30
    rows.append(entry("Model performance", f"Gini {m['gini']}, KS {m['ks']} on hold-out ({'meets' if ok else 'below'} policy minimum 0.40 / 0.30)",
                      "Model cannot separate good and bad borrowers", "Low" if ok else "High", "High",
                      "Annual independent validation; track Gini/KS monthly", "Model owner", "s.4",
                      "Mitigated" if ok else "Open"))

    bad = [d for d in c["calibration_by_decile"] if abs(d["predicted_pd"] - d["actual_rate"]) / max(d["actual_rate"], 1e-4) > 0.2]
    if bad:
        rows.append(entry("Model calibration", f"Predicted PD off by >20% in {len(bad)} of 10 risk deciles (mostly low-risk deciles over-predicted)",
                          "Wrong pricing and provisioning (IFRS-9 ECL) for affected bands", "Medium", "Medium",
                          "Recalibrate intercept/bands; re-test after recalibration", "Model owner", "s.4"))

    f = c["fairness"]
    if f["four_fifths_rule"] == "FAIL":
        band = {d["age"]: d["approval_rate"] for d in f["by_age_band"]}
        w = f["without_age_feature"]
        rows.append(entry("Fairness", f"Approval rate ratio by age band = {f['disparate_impact_ratio']} (<0.80). Under-30s approved {band['<30']:.0%} vs 60+ {band['60+']:.0%}. "
                                      f"Removing age only lifts ratio to {w['disparate_impact_ratio']} (AUC {w['auc_with_age']} -> {w['auc']}): proxies remain",
                          "Discrimination complaints, regulatory and reputational damage", "High", "High",
                          "Document business justification; test proxy features; Model Risk Committee sign-off", "Model Risk Committee", "s.6"))

    drift = [d for d in c["drift"]["train_vs_stressed_scenario"] if d["status"] != "Stable"]
    if drift:
        names = ", ".join(f"{d['feature']} ({d['psi']})" for d in drift)
        worst = max(d["psi"] for d in drift)
        rows.append(entry("Monitoring", f"Stressed scenario: PSI above 0.10 for {names}",
                          "Model accuracy degrades silently in a downturn", "Medium", "High" if worst > 0.25 else "Medium",
                          "Monthly PSI dashboard with escalation at 0.25; trigger recalibration review", "Model owner", "s.7"))

    rows.append(entry("Explainability", "SHAP reason codes produced for every applicant (top 3 risk drivers)",
                      "Customers cannot be told why they were declined", "Low", "High",
                      "Keep reason codes in decision log; validate SHAP output annually", "Model owner", "s.5", "Mitigated"))
    rows.append(entry("GenAI use", "Compliance copilot sends text to external Gemini API",
                      "Personal data leaks to a third party; unreviewed AI output reaches clients", "Medium", "High",
                      "PII masked by Presidio before every call; all prompts logged; human review of output", "Compliance", "s.9",
                      "Mitigated"))

    df = pd.DataFrame(rows)
    df.insert(0, "risk_id", [f"R-{i:02d}" for i in range(1, len(df) + 1)])
    return df.sort_values(["status", "rating"], key=lambda s: s.map(LEVEL) if s.name == "rating" else s,
                          ascending=[False, False], kind="stable")


if __name__ == "__main__":
    reg = build()
    reg.to_csv(R / "risk_register.csv", index=False)
    print(reg[["risk_id", "area", "rating", "status", "finding"]].to_string(index=False, max_colwidth=90))
