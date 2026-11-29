-- Title: Most expensive policyholders per region
-- Question: Who are the three highest-cost policyholders in each region, and what do they share?
-- Technique: top-N per group with ROW_NUMBER() OVER (PARTITION BY ...)
WITH ranked AS (
    SELECT
        p.*,
        row_number() OVER (PARTITION BY region ORDER BY charges DESC) AS rank_in_region
    FROM insurance.policyholders AS p
)
SELECT
    region,
    rank_in_region,
    policyholder_id,
    age,
    sex,
    bmi,
    bmi_category,
    CASE WHEN smoker THEN 'yes' ELSE 'no' END   AS smoker,
    round(charges, 2)                           AS charges
FROM ranked
WHERE rank_in_region <= 3
ORDER BY region, rank_in_region;
