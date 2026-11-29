-- Title: Smokers vs non-smokers
-- Question: How much more do smokers cost, and what share of the total bill do they account for?
-- Technique: ordered-set aggregates (PERCENTILE_CONT) and window functions over aggregates
SELECT
    CASE WHEN smoker THEN 'smoker' ELSE 'non-smoker' END                    AS smoker_status,
    count(*)                                                                AS policyholders,
    round(100.0 * count(*) / sum(count(*)) OVER (), 1)                      AS pct_of_policyholders,
    round(avg(charges), 2)                                                  AS mean_charges,
    round(percentile_cont(0.5) WITHIN GROUP (ORDER BY charges)::numeric, 2) AS median_charges,
    round(percentile_cont(0.9) WITHIN GROUP (ORDER BY charges)::numeric, 2) AS p90_charges,
    round(100.0 * sum(charges) / sum(sum(charges)) OVER (), 1)              AS pct_of_total_charges
FROM insurance.policyholders
GROUP BY smoker
ORDER BY smoker DESC;
