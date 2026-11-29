-- Title: Concentration of costs
-- Question: What share of total charges comes from the most expensive tenth of policyholders?
-- Technique: NTILE() deciles, then running totals with SUM() OVER (ORDER BY ...)
WITH ranked AS (
    SELECT
        charges,
        smoker,
        ntile(10) OVER (ORDER BY charges DESC) AS cost_decile
    FROM insurance.policyholders
)
SELECT
    cost_decile,
    count(*)                                                     AS policyholders,
    round(min(charges), 2)                                       AS min_charges,
    round(max(charges), 2)                                       AS max_charges,
    round(100.0 * sum(charges) / sum(sum(charges)) OVER (), 1)   AS pct_of_total,
    round(100.0 * sum(sum(charges)) OVER (ORDER BY cost_decile)
          / sum(sum(charges)) OVER (), 1)                        AS cumulative_pct,
    round(100.0 * avg(smoker::int), 1)                           AS pct_smokers
FROM ranked
GROUP BY cost_decile
ORDER BY cost_decile;
