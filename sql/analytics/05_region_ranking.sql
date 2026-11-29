-- Title: Regional cost ranking
-- Question: Which regions cost the most, and do smoking and obesity rates explain the gap?
-- Technique: chained CTEs, the RANK() window function and a CROSS JOIN to an overall benchmark
WITH overall AS (
    SELECT avg(charges) AS mean_charges
    FROM insurance.policyholders
),
by_region AS (
    SELECT
        region,
        count(*)                 AS policyholders,
        avg(charges)             AS mean_charges,
        avg(smoker::int)         AS smoker_share,
        avg((bmi >= 30)::int)    AS obese_share
    FROM insurance.policyholders
    GROUP BY region
)
SELECT
    rank() OVER (ORDER BY r.mean_charges DESC)   AS cost_rank,
    r.region,
    r.policyholders,
    round(r.mean_charges, 2)                     AS mean_charges,
    round(r.mean_charges - o.mean_charges, 2)    AS diff_vs_overall,
    round(100 * r.smoker_share, 1)               AS pct_smokers,
    round(100 * r.obese_share, 1)                AS pct_obese
FROM by_region AS r
CROSS JOIN overall AS o
ORDER BY cost_rank;
