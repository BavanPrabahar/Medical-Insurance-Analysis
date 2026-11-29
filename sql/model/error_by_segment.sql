-- Title: Model error by segment
-- Question: Where does the selected model make its largest errors on the held-out test split?
-- Technique: a view joining stored predictions to ground truth, aggregated with GROUPING SETS
--   (grouping by an expression) for per-segment and overall rows
SELECT
    CASE
        WHEN GROUPING(smoker) = 1 THEN 'all'
        WHEN smoker THEN 'smoker'
        ELSE 'non-smoker'
    END                                    AS smoker_status,
    CASE
        WHEN GROUPING(bmi >= 30) = 1 THEN 'all'
        WHEN bmi >= 30 THEN 'BMI 30+'
        ELSE 'BMI under 30'
    END                                    AS bmi_group,
    count(*)                               AS test_rows,
    round(avg(charges), 2)                 AS mean_actual,
    round(avg(abs(residual)), 2)           AS mae,
    round(avg(residual), 2)                AS mean_residual,
    round(max(abs(residual)), 2)           AS worst_error
FROM insurance.latest_test_predictions
GROUP BY GROUPING SETS ((smoker, bmi >= 30), ())
ORDER BY GROUPING(smoker), smoker, bmi >= 30;
