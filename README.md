# Medical Insurance Cost Analysis

[![CI](https://github.com/BavanPrabahar/Medical-Insurance-Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/BavanPrabahar/Medical-Insurance-Analysis/actions/workflows/ci.yml)

**What drives the cost of medical insurance?** This project answers that with a reproducible,
PostgreSQL-first pipeline. Raw data is validated and bulk-loaded into a constrained schema. Eight
SQL analyses do the exploratory work. A model comparison picks a predictor, and its held-out
predictions are written back to the database for SQL error analysis. Every number below comes
from [`reports/REPORT.md`](reports/REPORT.md), which the pipeline regenerates from the database.

![Medical charges by BMI, coloured by smoking status](reports/figures/charges_vs_bmi.png)

## Key findings

1. **Smoking is the dominant cost driver.** Smokers are 20.5% of policyholders but generate 49.5%
   of all charges. Their mean bill is \$32,050, against \$8,441 for non-smokers (3.8×).
2. **Obesity raises costs almost only for smokers.** Each extra BMI point adds about \$1,473 to a
   smoker's charges but only \$83 to a non-smoker's. Obese smokers average \$41,558, more than
   double normal-weight smokers (\$19,942).
3. **Costs are concentrated.** The most expensive 10% of policyholders account for 32% of total
   charges, and 98% of them smoke. All 12 of the three costliest policyholders in each region are
   obese smokers.
4. **Age adds roughly \$270 per year for non-smokers.** Their mean charges rise from \$3,851 at
   18-24 to \$14,065 at 55 and over.
5. **Region matters little.** The southeast is the most expensive region (\$1,456 above the
   overall mean), and it also has the highest smoking (25%) and obesity (67%) rates. Once those
   are known, region adds almost nothing to the model.
6. **A simple, interpretable model wins.** Linear regression with a smoker × obesity term beat a
   random forest and gradient boosting on cross-validation. It reaches test R² 0.918 with a mean
   absolute error of \$2,133. Its coefficients read directly: smoking adds about \$13.1k, and
   smoking while obese adds a further \$20.1k.

![Mean charges by BMI class and smoking status](reports/figures/bmi_smoker_means.png)

## How it works

```mermaid
flowchart LR
    A["insurance.csv<br/>pinned URL, SHA-256 verified"] --> B["Validate and clean<br/>(pandas)"]
    B -->|"COPY, one transaction"| C[("PostgreSQL<br/>insurance schema")]
    C --> D["8 SQL analyses<br/>sql/analytics/"]
    C --> E["Model comparison<br/>scikit-learn, 5-fold CV"]
    E -->|"runs + test predictions"| C
    C --> F["Error analysis<br/>sql/model/"]
    D --> G["reports/REPORT.md<br/>+ figures"]
    F --> G
```

| Stage | What happens |
| --- | --- |
| **Load** | Downloads the dataset from a commit-pinned URL and verifies its SHA-256. Validates columns, nulls, category domains and value ranges, and drops one exact duplicate row. Then rebuilds the schema and bulk-loads with `COPY` in a single transaction. |
| **Analyze** | Runs every `.sql` file in [`sql/analytics/`](sql/analytics). The files are plain SQL, so you can read them or paste them into `psql`. |
| **Train** | Compares five models by 5-fold cross-validation on a stratified training split, refits the best one and scores it once on the held-out test split. Stores the run (JSONB metrics) and its test predictions in PostgreSQL and saves the model with joblib. |
| **Plots / report** | Renders the figures and writes `reports/REPORT.md` from what is stored in the database. The output is deterministic: re-running with the same library versions produces no git diff. |

### Database design

| Object | Purpose |
| --- | --- |
| `insurance.policyholders` | One row per person. Every domain rule is a `CHECK` constraint; `bmi_category` and `age_band` are stored generated columns, so every query uses the same buckets. |
| `insurance.load_audit` | Lineage: source file, SHA-256, row counts and the validation checks passed (JSONB). |
| `insurance.model_runs` | Every training run, with hyperparameters and metrics as JSONB. |
| `insurance.model_predictions` | Held-out predictions, with foreign keys to the run and the policyholder. |
| `insurance.latest_test_predictions` | A view joining the latest run's predictions to the actual charges, with residuals. |

The pipeline owns the `insurance` schema and touches nothing else. The rebuild and the `COPY` run
in one transaction, and PostgreSQL DDL is transactional. A failed load (for example, a row that
violates a `CHECK`) therefore leaves the previous data intact, and a test covers exactly that.

### SQL analyses

| Query | Question | Techniques |
| --- | --- | --- |
| [01](sql/analytics/01_smoker_impact.sql) | How much more do smokers cost, and what share of the bill is theirs? | `PERCENTILE_CONT`, window functions over aggregates |
| [02](sql/analytics/02_bmi_smoker_interaction.sql) | Does a high BMI raise costs for everyone, or mainly for smokers? | conditional aggregation with `FILTER` (pivot) |
| [03](sql/analytics/03_age_bands.sql) | How steeply do charges rise with age? | CTE, `LAG()` |
| [04](sql/analytics/04_cost_driver_slopes.sql) | What is a year of age, or a BMI point, worth? | `corr()`, `regr_slope()`, `GROUPING SETS` |
| [05](sql/analytics/05_region_ranking.sql) | Which regions cost most, and why? | chained CTEs, `RANK()`, `CROSS JOIN` benchmark |
| [06](sql/analytics/06_region_smoker_rollup.sql) | Totals with subtotals per region and smoking status | `ROLLUP`, `GROUPING()` |
| [07](sql/analytics/07_cost_concentration.sql) | How concentrated are the costs? | `NTILE()`, running `SUM() OVER (ORDER BY ...)` |
| [08](sql/analytics/08_top_cost_per_region.sql) | Who are the three costliest policyholders per region? | top-N per group with `ROW_NUMBER()` |
| [model](sql/model/error_by_segment.sql) | Where does the model make its biggest errors? | view, `GROUPING SETS` on an expression |

The results of every query are in [`reports/REPORT.md`](reports/REPORT.md).

## Predictive model

| Model | CV RMSE (USD) | Test R² | Test MAE (USD) | Test RMSE (USD) |
| --- | ---: | ---: | ---: | ---: |
| Mean baseline | 12,098 | -0.001 | 9,081 | 12,013 |
| Linear regression | 6,297 | 0.820 | 3,593 | 5,087 |
| **Linear + age², obesity, smoker × obesity (selected)** | **4,662** | **0.918** | **2,133** | **3,440** |
| Random forest | 4,826 | 0.913 | 2,206 | 3,536 |
| Gradient boosting | 4,946 | 0.915 | 2,146 | 3,503 |

- **Honest evaluation.** The split is 80/20, stratified by smoking status. The model is chosen by
  cross-validated RMSE on the training split only, and the test split is used once, for the
  final scores.
- **Why the linear model wins.** Costs jump when a smoker is also obese. The explicit
  smoker × obesity feature gives a linear model exactly that step, so it matches the tree
  ensembles while staying fully interpretable.
- **Importance.** Permutation importance on the test split ranks smoking far ahead of BMI and age.
  Sex and region contribute almost nothing (details in [`reports/REPORT.md`](reports/REPORT.md)).
- **Where it is wrong.** The largest errors are a handful of non-smokers whose charges are far
  above what their age and BMI explain (up to \$19k under-predicted). Something not recorded in
  the data drives those costs.

![Predicted against actual charges on the test split](reports/figures/predicted_vs_actual.png)

## Quick start

**Option A: everything in Docker** (only Docker required)

```bash
git clone https://github.com/BavanPrabahar/Medical-Insurance-Analysis.git
cd Medical-Insurance-Analysis
make docker-run        # or: mkdir -p data models && docker compose run --rm --build app all
```

This starts PostgreSQL 16, runs the whole pipeline and writes the report, figures and model into
`reports/` and `models/`.

**Option B: local Python, PostgreSQL in Docker**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
docker compose up -d --wait db     # PostgreSQL 16 on localhost:5432
python -m insurance_analyzer all
```

If something already listens on port 5432 (such as a local PostgreSQL), put `DB_PORT=5433` in a
`.env` file first. Both Docker Compose and the app read it.

**Option C: your own PostgreSQL** (12 or newer)

```sql
CREATE ROLE insurance LOGIN PASSWORD 'choose-a-password';
CREATE DATABASE insurance_db OWNER insurance;
```

Then run `cp .env.example .env`, set `DB_PASSWORD` (and the host or port if needed), and run
`python -m insurance_analyzer all`. You can set `DATABASE_URL` instead of the individual `DB_*`
variables.

### Commands

```bash
python -m insurance_analyzer load      # download (pinned, verified), validate, COPY into PostgreSQL
python -m insurance_analyzer analyze   # run the SQL analyses and print the tables
python -m insurance_analyzer train     # compare models, save the best, store its test predictions
python -m insurance_analyzer plots     # render reports/figures/*.png from the database
python -m insurance_analyzer report    # write reports/REPORT.md
python -m insurance_analyzer all       # all of the above, in order
```

Predict charges for one person with the saved model:

```console
$ python -m insurance_analyzer predict --age 45 --sex male --bmi 32 --children 2 --smoker --region southeast
Predicted charges: $42,622
Model: linear_interactions (trained 2026-11-29T07:00:32+00:00); typical error on held-out data: $2,133 (MAE)
```

The same person as a non-smoker (`--no-smoker`) comes out at \$9,352.

## Tests

```bash
make test                    # unit tests; no database needed
make test-db                 # create a disposable insurance_test database in Docker
TEST_DATABASE_URL=postgresql+psycopg2://insurance:insurance@localhost:5432/insurance_test make test
```

The PostgreSQL integration tests load the real dataset and check that:

- the generated columns match an independent computation;
- `CHECK` constraints reject bad rows, and a failed load rolls back completely;
- the SQL results match pandas (means, medians, `regr_slope`, `corr`);
- the training run, its stored predictions, the figures and the report are all produced.

Point `TEST_DATABASE_URL` at a disposable database, because the tests rebuild the `insurance`
schema. CI runs ruff and the full suite on Python 3.10 and 3.12 against PostgreSQL 16, then runs
the whole pipeline end to end.

## Project structure

```
├── insurance_analyzer/       # Python package (python -m insurance_analyzer)
│   ├── cli.py                #   command-line interface
│   ├── pipeline.py           #   stages: load, analyze, train, plots, report
│   ├── data.py               #   pinned download, validation, cleaning
│   ├── db.py                 #   engine, transactional rebuild + COPY, run storage
│   ├── analytics.py          #   discovers and runs the .sql files
│   ├── features.py           #   model inputs shared by training and prediction
│   ├── model.py              #   model comparison, evaluation, persistence
│   ├── plots.py              #   figures
│   └── report.py             #   REPORT.md rendering
├── sql/
│   ├── schema.sql            # tables, constraints, generated columns, view
│   ├── analytics/            # one analysis per file, with a title/question header
│   └── model/                # error analysis on stored predictions
├── reports/                  # generated REPORT.md and figures (committed)
├── tests/                    # unit tests + PostgreSQL integration tests
├── docker-compose.yml        # PostgreSQL 16 (+ optional app container)
├── Dockerfile
├── Makefile
└── .github/workflows/ci.yml
```

## Data and limitations

The dataset is `insurance.csv` from Brett Lantz's *Machine Learning with R*, via the
[stedy/Machine-Learning-with-R-datasets](https://github.com/stedy/Machine-Learning-with-R-datasets)
repository. It has 1,338 rows with age, sex, BMI, number of children, smoking status, US region
and the medical charges billed by health insurance. The book describes it as simulated from
US Census Bureau demographic statistics. Treat the findings as a demonstration of method, not as
real insurer pricing.

- One exact duplicate row is removed, leaving 1,337 policyholders.
- The findings are associations in observational data, not causal effects.
- The test split has 268 rows, so test scores carry noticeable sampling noise. The
  cross-validation scores are the steadier comparison.

**Stack:** Python 3.10+, PostgreSQL (tested on 14 and 16), SQLAlchemy 2, psycopg2, pandas,
scikit-learn, matplotlib, pytest, ruff, Docker, GitHub Actions.
