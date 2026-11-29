-- Title: Charges by age band
-- Question: How steeply do charges rise with age when smoking status is held fixed?
-- Technique: CTE plus the LAG() window function for band-over-band change
WITH bands AS (
    SELECT
        age_band,
        min(age)                                 AS youngest,
        count(*)                                 AS policyholders,
        avg(charges) FILTER (WHERE NOT smoker)   AS non_smoker_mean,
        avg(charges) FILTER (WHERE smoker)       AS smoker_mean
    FROM insurance.policyholders
    GROUP BY age_band
)
SELECT
    age_band,
    policyholders,
    round(non_smoker_mean, 2)                                                  AS non_smoker_mean,
    round(non_smoker_mean - lag(non_smoker_mean) OVER (ORDER BY youngest), 2)  AS non_smoker_change,
    round(smoker_mean, 2)                                                      AS smoker_mean,
    round(smoker_mean - lag(smoker_mean) OVER (ORDER BY youngest), 2)          AS smoker_change
FROM bands
ORDER BY youngest;
