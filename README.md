# Medical Insurance Cost Predictor and Analyzer (PostgreSQL Edition)

A complete end-to-end data analysis and machine learning pipeline that answers one primary question: **What drives the cost of medical insurance?**

This project demonstrates the ability to ingest raw data, process it into an **Enterprise PostgreSQL Database**, perform exploratory data analysis using SQL syntax via **psycopg2**, visualize key trends, and finally, build a predictive machine learning model.

## Features

- **Enterprise Database Integration:** Connects to a PostgreSQL database using `psycopg2` and `SQLAlchemy`, mimicking real-world production environments.
- **Automated Data Ingestion:** Automatically downloads the insurance dataset and loads it into your PostgreSQL instance for efficient querying.
- **SQL Data Analysis:** Uses SQL queries natively inside Python to segment and analyze patient demographics against medical charges.
- **Exploratory Data Analysis (EDA):** Generates high-quality data visualizations using `seaborn` and `matplotlib` (Heatmaps, Scatter plots, Box plots).
- **Machine Learning Predictor:** Trains a Random Forest Regressor using `scikit-learn` to predict insurance charges based on demographics, achieving over **86% predictive accuracy**.

## Project Structure

```
├── data/                       # Contains the raw CSV
├── output/                     # Generated charts and visualizations (Correlation heatmap, etc.)
├── data_analysis.py            # Main Object-Oriented script
├── requirements.txt            # Python dependencies
├── .env.example                # Template for your database credentials
└── README.md                   # This file
```

## Getting Started

### 1. Install PostgreSQL
You must have a PostgreSQL database server installed and running on your system.
- **Windows / Mac:** Download from the [Official PostgreSQL Website](https://www.postgresql.org/download/).
- **Linux (Ubuntu/Debian):**
  ```bash
  sudo apt update
  sudo apt install postgresql postgresql-contrib
  ```

### 2. Configure the Database
Open your terminal and run the PostgreSQL interactive terminal (`psql`) to create a database and a user.
```bash
sudo -u postgres psql
```
Once inside `psql`, run these commands:
```sql
CREATE DATABASE insurance_db;
CREATE USER myuser WITH PASSWORD 'mypassword';
GRANT ALL PRIVILEGES ON DATABASE insurance_db TO myuser;
\q
```

### 3. Setup the Project
1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Create your `.env` configuration file:
   - Rename the `.env.example` file to `.env`
   - Open it and update `DB_USER` and `DB_PASSWORD` to match what you created in Step 2.

### 4. Run the pipeline
```bash
python data_analysis.py
```

## Key Insights

1. **Smoking is the #1 Driver of Costs:** The predictive model revealed that a patient's smoking status accounts for **~60% of the variance** in medical charges. Smokers are charged $32,050 on average, while non-smokers are charged $8,434.
2. **BMI has a compounding effect:** Higher BMI correlates with higher costs, especially for smokers. The model ranked BMI as the second most important feature (~21%).
3. **Age Impact:** Medical charges trend upwards linearly as patients age, acting as the third strongest predictor (~13%).
