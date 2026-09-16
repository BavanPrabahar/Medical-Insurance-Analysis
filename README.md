# Medical Insurance Cost Predictor and Analyzer

A complete end-to-end data analysis and machine learning pipeline that answers one primary question: **What drives the cost of medical insurance?**

This project demonstrates the ability to ingest raw data, process it into a relational format, perform exploratory data analysis using SQL syntax, visualize key trends, and finally, build a predictive machine learning model.

## Features

- **Automated Data Ingestion:** Automatically downloads the insurance dataset and loads it into a SQLite Database for efficient querying.
- **SQL Data Analysis:** Uses SQL queries natively inside Python to segment and analyze patient demographics against medical charges.
- **Exploratory Data Analysis (EDA):** Generates high-quality data visualizations using `seaborn` and `matplotlib` (Heatmaps, Scatter plots, Box plots).
- **Machine Learning Predictor:** Trains a Random Forest Regressor using `scikit-learn` to predict insurance charges based on demographics, achieving over **86% predictive accuracy**.

## Project Structure

```
├── data/                       # Contains the raw CSV and the generated SQLite database (.db)
├── output/                     # Generated charts and visualizations (Correlation heatmap, etc.)
├── data_analysis.py            # Main Object-Oriented script
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Key Insights

1. **Smoking is the #1 Driver of Costs:** The predictive model revealed that a patient's smoking status accounts for **~60% of the variance** in medical charges. Smokers are charged $32,050 on average, while non-smokers are charged $8,434.
2. **BMI has a compounding effect:** Higher BMI correlates with higher costs, especially for smokers. The model ranked BMI as the second most important feature (~21%).
3. **Age Impact:** Medical charges trend upwards linearly as patients age, acting as the third strongest predictor (~13%).

## Getting Started

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the pipeline:**
   ```bash
   python data_analysis.py
   ```

3. **Check the outputs:** 
   Look at the terminal output for SQL and Machine Learning metrics, and check the `/output/` folder for the generated graphs!
