-- Schema for the insurance analytics pipeline.
--
-- The pipeline owns the "insurance" schema and rebuilds it on every load. The
-- rebuild runs in the same transaction as the bulk COPY that follows it, so a
-- failed load leaves the previous schema and data untouched (DDL is
-- transactional in PostgreSQL). Nothing outside this schema is modified.

DROP SCHEMA IF EXISTS insurance CASCADE;
CREATE SCHEMA insurance;

COMMENT ON SCHEMA insurance IS 'Medical insurance analytics; rebuilt by `python -m insurance_analyzer load`';

-- One row per insured person. Domain rules live in the database as CHECK
-- constraints, so bad rows are rejected no matter which client inserts them.
CREATE TABLE insurance.policyholders (
    policyholder_id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    age             SMALLINT NOT NULL CHECK (age BETWEEN 18 AND 100),
    sex             TEXT     NOT NULL CHECK (sex IN ('female', 'male')),
    bmi             NUMERIC  NOT NULL CHECK (bmi BETWEEN 10 AND 80),
    children        SMALLINT NOT NULL CHECK (children BETWEEN 0 AND 20),
    smoker          BOOLEAN  NOT NULL,
    region          TEXT     NOT NULL
                    CHECK (region IN ('northeast', 'northwest', 'southeast', 'southwest')),
    -- Unconstrained NUMERIC stores the source values exactly (up to 6 decimals).
    charges         NUMERIC  NOT NULL CHECK (charges > 0),

    -- Derived by the database (stored generated columns) so every consumer of
    -- the table uses identical bucket definitions.
    bmi_category    TEXT GENERATED ALWAYS AS (
                        CASE
                            WHEN bmi < 18.5 THEN 'underweight'
                            WHEN bmi < 25   THEN 'normal'
                            WHEN bmi < 30   THEN 'overweight'
                            ELSE 'obese'
                        END
                    ) STORED,
    age_band        TEXT GENERATED ALWAYS AS (
                        CASE
                            WHEN age < 25 THEN '18-24'
                            WHEN age < 35 THEN '25-34'
                            WHEN age < 45 THEN '35-44'
                            WHEN age < 55 THEN '45-54'
                            ELSE '55+'
                        END
                    ) STORED
);

COMMENT ON COLUMN insurance.policyholders.bmi_category IS 'WHO adult BMI class';
COMMENT ON COLUMN insurance.policyholders.charges IS 'Individual medical costs billed by health insurance (USD)';

-- Lineage: what was loaded, from which file, and which checks it passed.
CREATE TABLE insurance.load_audit (
    loaded_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    source_file        TEXT        NOT NULL,
    source_sha256      TEXT        NOT NULL,
    source_rows        INTEGER     NOT NULL,
    duplicates_removed INTEGER     NOT NULL,
    loaded_rows        INTEGER     NOT NULL,
    checks             JSONB       NOT NULL
);

-- Every training run, with its hyperparameters and evaluation metrics as JSONB.
CREATE TABLE insurance.model_runs (
    run_id     INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_name TEXT        NOT NULL,
    trained_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    params     JSONB       NOT NULL DEFAULT '{}'::jsonb,
    metrics    JSONB       NOT NULL
);

-- Held-out (test split) predictions of each run, linked to the ground truth.
CREATE TABLE insurance.model_predictions (
    run_id            INTEGER NOT NULL REFERENCES insurance.model_runs (run_id) ON DELETE CASCADE,
    policyholder_id   INTEGER NOT NULL
                      REFERENCES insurance.policyholders (policyholder_id) ON DELETE CASCADE,
    predicted_charges NUMERIC(12, 2) NOT NULL,
    PRIMARY KEY (run_id, policyholder_id)
);

-- Test-split predictions of the most recent run next to the actual charges.
-- residual = actual - predicted, so a positive residual means the model under-predicted.
CREATE VIEW insurance.latest_test_predictions AS
SELECT
    p.policyholder_id,
    p.age,
    p.sex,
    p.bmi,
    p.bmi_category,
    p.children,
    p.smoker,
    p.region,
    p.charges,
    mp.run_id,
    mp.predicted_charges,
    p.charges - mp.predicted_charges AS residual
FROM insurance.model_predictions AS mp
JOIN insurance.policyholders AS p USING (policyholder_id)
WHERE mp.run_id = (SELECT max(run_id) FROM insurance.model_predictions);
