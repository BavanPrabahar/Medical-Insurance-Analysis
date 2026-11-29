-- Title: Age and BMI slopes within each smoking group
-- Question: What is one extra year of age, or one extra BMI point, worth in charges for smokers
--   compared with non-smokers?
-- Technique: PostgreSQL statistical aggregates (corr, regr_slope) with GROUPING SETS for an
--   overall row
SELECT
    CASE
        WHEN GROUPING(smoker) = 1 THEN 'all'
        WHEN smoker THEN 'smoker'
        ELSE 'non-smoker'
    END                                           AS smoker_status,
    count(*)                                      AS policyholders,
    round(corr(charges, age)::numeric, 3)         AS age_correlation,
    round(regr_slope(charges, age)::numeric, 2)   AS usd_per_year_of_age,
    round(corr(charges, bmi)::numeric, 3)         AS bmi_correlation,
    round(regr_slope(charges, bmi)::numeric, 2)   AS usd_per_bmi_point
FROM insurance.policyholders
GROUP BY GROUPING SETS ((smoker), ())
ORDER BY GROUPING(smoker), smoker DESC;
