-- Title: BMI and smoking interaction
-- Question: Does a high BMI raise charges for everyone, or mainly for smokers?
-- Technique: conditional aggregation with FILTER to pivot smokers and non-smokers into columns
SELECT
    bmi_category,
    count(*) FILTER (WHERE NOT smoker)                  AS non_smokers,
    round(avg(charges) FILTER (WHERE NOT smoker), 2)    AS non_smoker_mean,
    count(*) FILTER (WHERE smoker)                      AS smokers,
    round(avg(charges) FILTER (WHERE smoker), 2)        AS smoker_mean,
    round(avg(charges) FILTER (WHERE smoker)
          / avg(charges) FILTER (WHERE NOT smoker), 1)  AS smoker_multiple
FROM insurance.policyholders
GROUP BY bmi_category
ORDER BY min(bmi);
