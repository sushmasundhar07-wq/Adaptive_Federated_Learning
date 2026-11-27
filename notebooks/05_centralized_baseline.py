
import pandas as pd
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Project directory
project_dir = Path(__file__).resolve().parents[1]

# Load training and testing datasets
train_path = project_dir / "dataset" / "train.csv"
test_path = project_dir / "dataset" / "test.csv"

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

print("========== CENTRALIZED BASELINE MODEL ==========")

# Separate features and target
X_train = train_df.drop(columns=["Churn"])
y_train = train_df["Churn"]

X_test = test_df.drop(columns=["Churn"])
y_test = test_df["Churn"]

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# Create machine learning pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

# Train model using training data only
print("\nTraining centralized model...")
model.fit(X_train, y_train)

# Predict on unseen test data
y_pred = model.predict(X_test)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

# Display results
print("\n========== MODEL PERFORMANCE ==========")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    target_names=["No Churn", "Churn"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model evaluation results
results_dir = project_dir / "results"
results_dir.mkdir(exist_ok=True)

results = pd.DataFrame([{
    "Model": "Centralized Logistic Regression",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1
}])

results_path = results_dir / "centralized_baseline.csv"
results.to_csv(results_path, index=False)

print("\nResults saved to:", results_path)

print("\n========== BASELINE TRAINING COMPLETED ==========")
