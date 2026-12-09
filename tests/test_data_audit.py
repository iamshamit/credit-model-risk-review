"""Self-check: every audit check must flag a planted bad row and pass a clean one."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import data_audit  # noqa: E402

COLS = ["Unnamed: 0", "SeriousDlqin2yrs", "RevolvingUtilizationOfUnsecuredLines", "age",
        "NumberOfTime30-59DaysPastDueNotWorse", "DebtRatio", "MonthlyIncome",
        "NumberOfOpenCreditLinesAndLoans", "NumberOfTimes90DaysLate",
        "NumberRealEstateLoansOrLines", "NumberOfTime60-89DaysPastDueNotWorse", "NumberOfDependents"]
CLEAN = [1, 0, 0.3, 40, 0, 0.4, 5000, 5, 0, 1, 0, 1]
BAD = [2, 1, 2.5, 0, 98, 500, None, 5, 98, 1, 98, None]   # breaks DQ-01..06


def test_checks(tmp_path):
    csv = tmp_path / "t.csv"
    pd.DataFrame([CLEAN, BAD, BAD], columns=COLS).to_csv(csv, index=False)
    res = data_audit.run_checks(data_audit.load_db(csv, tmp_path / "t.db")).set_index("check_id")
    assert list(res.loc[["DQ-01", "DQ-02", "DQ-03", "DQ-04", "DQ-05", "DQ-06"], "rows_failed"]) == [2] * 6
    assert res.loc["DQ-07", "rows_failed"] == 0
    assert res.loc["DQ-08", "rows_failed"] == 1  # the two BAD rows differ only by id
