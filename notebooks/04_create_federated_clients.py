
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

# Project directory
project_dir = Path(__file__).resolve().parents[1]

# Load encoded dataset
input_path = project_dir / "dataset" / "telco_churn_encoded.csv"
df = pd.read_csv(input_path)

print("========== FEDERATED CLIENT CREATION ==========")

# Separate features and target
X = df.drop(columns=["Churn"])
y = df["Churn"]

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Combine features and target
train_df = X_train.copy()
train_df["Churn"] = y_train

test_df = X_test.copy()
test_df["Churn"] = y_test

# Shuffle training records
train_df = train_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Save complete training dataset for centralized model
train_path = project_dir / "dataset" / "train.csv"
train_df.to_csv(train_path, index=False)

# Save test dataset
test_path = project_dir / "dataset" / "test.csv"
test_df.to_csv(test_path, index=False)

# Create 5 simulated clients
number_of_clients = 5

client_partitions = np.array_split(
    train_df,
    number_of_clients
)

# Create client folders
clients_dir = project_dir / "clients"
clients_dir.mkdir(exist_ok=True)

for i, client_data in enumerate(client_partitions, start=1):

    client_folder = clients_dir / f"client_{i}"
    client_folder.mkdir(exist_ok=True)

    client_path = client_folder / "train.csv"
    client_data.to_csv(client_path, index=False)

    print(f"\nClient {i}")
    print("Records:", len(client_data))
    print(
        "Churn distribution:",
        client_data["Churn"].value_counts().to_dict()
    )
    print("Saved:", client_path)

# Final summary
print("\n========== DATA SPLIT SUMMARY ==========")
print("Total records:", len(df))
print("Training records:", len(train_df))
print("Testing records:", len(test_df))
print("Number of clients:", number_of_clients)

print("\nTraining dataset saved:", train_path)
print("Testing dataset saved:", test_path)

print("\n========== CLIENT CREATION COMPLETED ==========")
