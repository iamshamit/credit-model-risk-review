-- Portfolio risk views a credit-risk manager would ask for.
-- Format per query:  -- view: name

-- view: default_rate_by_age_band
SELECT CASE WHEN age < 30 THEN '1. <30'
            WHEN age < 45 THEN '2. 30-44'
            WHEN age < 60 THEN '3. 45-59'
            ELSE '4. 60+' END            AS age_band,
       COUNT(*)                          AS borrowers,
       ROUND(100.0 * AVG(SeriousDlqin2yrs), 2) AS default_rate_pct
FROM borrowers WHERE age >= 18
GROUP BY age_band ORDER BY age_band;

-- view: default_rate_by_past_delinquency
SELECT CASE WHEN NumberOfTimes90DaysLate = 0 THEN '0 times'
            WHEN NumberOfTimes90DaysLate = 1 THEN '1 time'
            ELSE '2+ times' END          AS times_90_days_late,
       COUNT(*)                          AS borrowers,
       ROUND(100.0 * AVG(SeriousDlqin2yrs), 2) AS default_rate_pct
FROM borrowers WHERE NumberOfTimes90DaysLate < 96
GROUP BY times_90_days_late ORDER BY times_90_days_late;

-- view: default_rate_when_income_missing
SELECT CASE WHEN MonthlyIncome IS NULL THEN 'income missing' ELSE 'income present' END AS income_status,
       COUNT(*)                          AS borrowers,
       ROUND(100.0 * AVG(SeriousDlqin2yrs), 2) AS default_rate_pct
FROM borrowers GROUP BY income_status;
