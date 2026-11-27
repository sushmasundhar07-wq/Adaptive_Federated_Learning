
import pandas as pd
from pathlib import Path

# Project folder path
project_dir = Path(__file__).resolve().parents[1]

# Load original dataset
dataset_path = project_dir / "dataset" / "telco_churn.csv"
df = pd.read_csv(dataset_path)

print("========== DATA PREPROCESSING ==========")

# 1. Original dataset information
print("\nOriginal dataset shape:", df.shape)

# 2. Remove duplicate records
duplicate_count = df.duplicated().sum()
print("\nDuplicate records:", duplicate_count)

df = df.drop_duplicates()

# 3. Remove customerID
# It is an identifier, not a useful prediction feature
df = df.drop(columns=["customerID"])

# 4. Convert TotalCharges into numeric format
# Invalid or blank values will become NaN
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# 5. Check and handle missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

df = df.dropna()

print("\nMissing values after cleaning:")
print(df.isnull().sum())

# 6. Convert target column into numeric values
# No = 0, Yes = 1
df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

# 7. Final dataset information
print("\nFinal dataset shape:", df.shape)

print("\nChurn distribution:")
print(df["Churn"].value_counts())

print("\nFinal data types:")
print(df.dtypes)

# 8. Save cleaned dataset
output_path = project_dir / "dataset" / "telco_churn_cleaned.csv"
df.to_csv(output_path, index=False)

print("\nCleaned dataset saved successfully!")
print("File location:", output_path)

print("\n========== PREPROCESSING COMPLETED ==========")
