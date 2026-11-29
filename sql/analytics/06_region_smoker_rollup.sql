-- Title: Region and smoker subtotals
-- Question: What are the total and average charges per region and smoking status, with
--   subtotals per region and a grand total?
-- Technique: GROUP BY ROLLUP, with GROUPING() to label the subtotal rows
SELECT
    CASE WHEN GROUPING(region) = 1 THEN 'all regions' ELSE region END   AS region,
    CASE
        WHEN GROUPING(smoker) = 1 THEN 'all'
        WHEN smoker THEN 'smoker'
        ELSE 'non-smoker'
    END                                                                 AS smoker_status,
    count(*)                                                            AS policyholders,
    round(avg(charges), 2)                                              AS mean_charges,
    round(sum(charges), 2)                                              AS total_charges
FROM insurance.policyholders
GROUP BY ROLLUP (region, smoker)
ORDER BY GROUPING(region), 1, GROUPING(smoker), smoker DESC;
