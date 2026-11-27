
import pandas as pd
from pathlib import Path

# Project directory
project_dir = Path(__file__).resolve().parents[1]

# Load cleaned dataset
input_path = project_dir / "dataset" / "telco_churn_cleaned.csv"
df = pd.read_csv(input_path)

print("========== CATEGORICAL ENCODING ==========")

# Identify categorical columns
categorical_columns = df.select_dtypes(
    include=["object"]
).columns.tolist()

print("\nCategorical columns:")
print(categorical_columns)

# Apply One-Hot Encoding
encoded_df = pd.get_dummies(
    df,
    columns=categorical_columns,
    dtype=int
)

print("\nOriginal dataset shape:", df.shape)
print("Encoded dataset shape:", encoded_df.shape)

# Check whether any text columns remain
print("\nRemaining text columns:")
print(
    encoded_df.select_dtypes(
        include=["object"]
    ).columns.tolist()
)

# Save encoded dataset
output_path = project_dir / "dataset" / "telco_churn_encoded.csv"

encoded_df.to_csv(output_path, index=False)

print("\nEncoded dataset saved successfully!")
print("File location:", output_path)

print("\n========== ENCODING COMPLETED ==========")
