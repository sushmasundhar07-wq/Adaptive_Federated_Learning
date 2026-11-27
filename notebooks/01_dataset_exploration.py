import pandas as pd
from pathlib import Path

project_dir = Path(__file__).resolve().parents[1]

dataset_path = project_dir / "dataset" / "telco_churn.csv"

df = pd.read_csv(dataset_path)

print("DATASET INFORMATION")

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nChurn Distribution:")
print(df["Churn"].value_counts())

print("\nAnalysis Completed!")