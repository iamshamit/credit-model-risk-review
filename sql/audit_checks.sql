-- Data-quality audit checks on the loan book (table: borrowers).
-- Format per check:  -- check: ID | title | governance dimension | severity
-- Each query returns one number: how many rows FAIL the check.

-- check: DQ-01 | Monthly income is missing | Completeness | High
SELECT COUNT(*) FROM borrowers WHERE MonthlyIncome IS NULL;

-- check: DQ-02 | Number of dependents is missing | Completeness | Medium
SELECT COUNT(*) FROM borrowers WHERE NumberOfDependents IS NULL;

-- check: DQ-03 | Borrower age below 18 (cannot legally borrow) | Validity | High
SELECT COUNT(*) FROM borrowers WHERE age < 18;

-- check: DQ-04 | Credit utilisation above 100% of limit | Validity | Medium
SELECT COUNT(*) FROM borrowers WHERE RevolvingUtilizationOfUnsecuredLines > 1;

-- check: DQ-05 | Late-payment counts of 96/98 (system codes, not real counts) | Validity | High
SELECT COUNT(*) FROM borrowers
WHERE "NumberOfTime30-59DaysPastDueNotWorse" IN (96, 98)
   OR NumberOfTimes90DaysLate IN (96, 98)
   OR "NumberOfTime60-89DaysPastDueNotWorse" IN (96, 98);

-- check: DQ-06 | Debt ratio above 100x (likely raw debt stored instead of a ratio) | Consistency | Medium
SELECT COUNT(*) FROM borrowers WHERE DebtRatio > 100;

-- check: DQ-07 | Monthly income recorded as 0 | Validity | Medium
SELECT COUNT(*) FROM borrowers WHERE MonthlyIncome = 0;

-- check: DQ-08 | Duplicate borrower records (all attributes identical) | Uniqueness | Low
SELECT COALESCE(SUM(n - 1), 0) FROM (
  SELECT COUNT(*) AS n FROM borrowers
  GROUP BY SeriousDlqin2yrs, RevolvingUtilizationOfUnsecuredLines, age,
           "NumberOfTime30-59DaysPastDueNotWorse", DebtRatio, MonthlyIncome,
           NumberOfOpenCreditLinesAndLoans, NumberOfTimes90DaysLate,
           NumberRealEstateLoansOrLines, "NumberOfTime60-89DaysPastDueNotWorse",
           NumberOfDependents
  HAVING COUNT(*) > 1
);
