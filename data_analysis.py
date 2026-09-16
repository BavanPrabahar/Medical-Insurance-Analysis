import pandas as pd
import psycopg2
from sqlalchemy import create_engine
import urllib.request
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
from dotenv import load_dotenv
import warnings
warnings.filterwarnings('ignore') # Ignore seaborn palette warnings

# Load environment variables from .env file
load_dotenv()

class MedicalInsuranceAnalyzer:
    """
    A comprehensive data analysis project that downloads medical insurance data,
    stores it in a PostgreSQL enterprise database, performs Exploratory Data Analysis 
    (EDA) using SQL via psycopg2, creates visualizations, and builds a predictive ML model.
    """
    
    def __init__(self):
        self.csv_url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
        self.data_dir = "data"
        self.output_dir = "output"
        self.csv_filename = os.path.join(self.data_dir, "insurance.csv")
        
        # Database credentials from .env
        self.db_name = os.getenv("DB_NAME", "insurance_db")
        self.db_user = os.getenv("DB_USER", "postgres")
        self.db_password = os.getenv("DB_PASSWORD", "postgres")
        self.db_host = os.getenv("DB_HOST", "localhost")
        self.db_port = os.getenv("DB_PORT", "5432")
        
        # SQLAlchemy Engine String for efficient Pandas writing
        self.db_url = f"postgresql+psycopg2://{self.db_user}:{self.db_password}@{self.db_host}:{self.db_port}/{self.db_name}"
        
        # Setup directories
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)

    def fetch_dataset(self):
        print("\n--- 1. Fetching Dataset ---")
        if not os.path.exists(self.csv_filename):
            print(f"Downloading dataset from {self.csv_url}...")
            urllib.request.urlretrieve(self.csv_url, self.csv_filename)
            print("Download complete.")
        else:
            print("Dataset already exists locally.")

    def load_to_sql(self):
        print("\n--- 2. Loading Data into PostgreSQL Database ---")
        df = pd.read_csv(self.csv_filename)
        
        try:
            # Using SQLAlchemy engine for Pandas to_sql (Standard practice for Postgres)
            engine = create_engine(self.db_url)
            df.to_sql('insurance_records', engine, if_exists='replace', index=False)
            print(f"Data successfully loaded into PostgreSQL Database '{self.db_name}' (Table: insurance_records)")
        except Exception as e:
            print(f"Failed to connect or write to PostgreSQL. Ensure your server is running and .env is configured correctly.\nError: {e}")
            exit(1)

    def run_sql_analytics(self):
        print("\n--- 3. Running SQL Analytics via psycopg2 ---")
        
        try:
            # Connect via raw psycopg2 connection to demonstrate standard SQL usage
            conn = psycopg2.connect(
                dbname=self.db_name,
                user=self.db_user,
                password=self.db_password,
                host=self.db_host,
                port=self.db_port
            )
            
            # Query 1: Average charges by Smoker status
            q1 = """
            SELECT smoker, ROUND(AVG(charges)::numeric, 2) as avg_charges, COUNT(*) as count
            FROM insurance_records
            GROUP BY smoker;
            """
            print("\n[SQL Query] Impact of Smoking on Charges:")
            print(pd.read_sql_query(q1, conn))
    
            # Query 2: Charges by Region
            q2 = """
            SELECT region, ROUND(AVG(charges)::numeric, 2) as avg_charges
            FROM insurance_records
            GROUP BY region
            ORDER BY avg_charges DESC;
            """
            print("\n[SQL Query] Average Charges by Region:")
            print(pd.read_sql_query(q2, conn))
            
            # Query 3: BMI Categories (Using SQL CASE)
            q3 = """
            SELECT 
                CASE 
                    WHEN bmi < 18.5 THEN 'Underweight'
                    WHEN bmi >= 18.5 AND bmi < 25 THEN 'Normal'
                    WHEN bmi >= 25 AND bmi < 30 THEN 'Overweight'
                    ELSE 'Obese'
                END AS bmi_category,
                ROUND(AVG(charges)::numeric, 2) as avg_charges,
                COUNT(*) as patient_count
            FROM insurance_records
            GROUP BY bmi_category
            ORDER BY avg_charges DESC;
            """
            print("\n[SQL Query] Average Charges by BMI Category:")
            print(pd.read_sql_query(q3, conn))
    
            conn.close()
        except Exception as e:
             print(f"Failed to execute psycopg2 queries. \nError: {e}")

    def generate_visualizations(self):
        print("\n--- 4. Generating Visualizations ---")
        df = pd.read_csv(self.csv_filename)
        sns.set_theme(style="whitegrid")

        # 1. Correlation Heatmap (Numeric only)
        plt.figure(figsize=(8, 6))
        numeric_cols = df.select_dtypes(include=['float64', 'int64'])
        sns.heatmap(numeric_cols.corr(), annot=True, cmap='coolwarm', fmt=".2f")
        plt.title('Correlation Heatmap of Insurance Features')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'correlation_heatmap.png'))
        plt.close()
        print("Saved: output/correlation_heatmap.png")

        # 2. Charges by Smoker Status
        plt.figure(figsize=(8, 6))
        sns.boxplot(x='smoker', y='charges', data=df, palette='Set2')
        plt.title('Medical Charges by Smoker Status')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'charges_by_smoker.png'))
        plt.close()
        print("Saved: output/charges_by_smoker.png")

        # 3. Age vs Charges (Scatter with Smoker Hue)
        plt.figure(figsize=(10, 6))
        sns.scatterplot(x='age', y='charges', hue='smoker', data=df, alpha=0.7, palette='Set1')
        plt.title('Age vs Charges (Segmented by Smoker)')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'age_vs_charges.png'))
        plt.close()
        print("Saved: output/age_vs_charges.png")

    def build_predictive_model(self):
        print("\n--- 5. Building Predictive Machine Learning Model ---")
        df = pd.read_csv(self.csv_filename)
        
        # Data Preprocessing: Encode categorical variables
        le = LabelEncoder()
        df['sex'] = le.fit_transform(df['sex'])
        df['smoker'] = le.fit_transform(df['smoker'])
        df['region'] = le.fit_transform(df['region'])
        
        # Split Features (X) and Target (y)
        X = df.drop('charges', axis=1)
        y = df['charges']
        
        # Train/Test Split (80% training, 20% testing)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train Random Forest Model
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Make Predictions
        y_pred = model.predict(X_test)
        
        # Evaluate Model
        r2 = r2_score(y_test, y_pred)
        
        print(f"Model: Random Forest Regressor")
        print(f"Predictive Accuracy (R-squared): {r2 * 100:.2f}%\n")
        
        # Feature Importance
        importances = pd.DataFrame(
            model.feature_importances_, 
            index=X.columns, 
            columns=['Importance']
        ).sort_values('Importance', ascending=False)
        print("Feature Importance (What drives medical charges?):")
        print(importances)

    def run_all(self):
        self.fetch_dataset()
        self.load_to_sql()
        self.run_sql_analytics()
        self.generate_visualizations()
        self.build_predictive_model()
        print("\n[SUCCESS] Project execution completed successfully!")

if __name__ == "__main__":
    analyzer = MedicalInsuranceAnalyzer()
    analyzer.run_all()
