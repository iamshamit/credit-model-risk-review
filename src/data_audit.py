"""Layer 1: load the loan book into SQLite and run the SQL data-quality audit.

Run:  .venv\\Scripts\\python src\\data_audit.py
Out:  data/credit.db, reports/data_quality_findings.csv, reports/portfolio_*.csv
"""
import re
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "cs-training.csv"
DB = ROOT / "data" / "credit.db"
REPORTS = ROOT / "reports"


def load_db(csv=CSV, db=DB):
    df = pd.read_csv(csv).rename(columns={"Unnamed: 0": "borrower_id"})
    con = sqlite3.connect(db)
    df.to_sql("borrowers", con, if_exists="replace", index=False)
    return con


def parse_sql(path, tag):
    """Split a .sql file into (header, query) pairs on '-- <tag>:' comment lines."""
    parts = re.split(rf"^-- {tag}:\s*(.+)$", Path(path).read_text(), flags=re.M)
    return [(parts[i].strip(), parts[i + 1].strip()) for i in range(1, len(parts), 2)]


def run_checks(con):
    total = con.execute("SELECT COUNT(*) FROM borrowers").fetchone()[0]
    rows = []
    for header, query in parse_sql(ROOT / "sql" / "audit_checks.sql", "check"):
        check_id, title, dimension, severity = [h.strip() for h in header.split("|")]
        failed = con.execute(query).fetchone()[0]
        rows.append({
            "check_id": check_id, "check": title, "dimension": dimension,
            "severity": severity, "rows_failed": failed,
            "pct_of_book": round(100 * failed / total, 2),
            "status": "FAIL" if failed else "PASS",
        })
    return pd.DataFrame(rows)


def run_views(con):
    return {name: pd.read_sql(query, con)
            for name, query in parse_sql(ROOT / "sql" / "portfolio_analysis.sql", "view")}


if __name__ == "__main__":
    REPORTS.mkdir(exist_ok=True)
    con = load_db()
    findings = run_checks(con)
    findings.to_csv(REPORTS / "data_quality_findings.csv", index=False)
    print(findings.to_string(index=False), "\n")
    for name, df in run_views(con).items():
        df.to_csv(REPORTS / f"portfolio_{name}.csv", index=False)
        print(f"== {name}\n{df.to_string(index=False)}\n")
