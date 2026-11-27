
import pandas as pd
from pathlib import Path

# Project directory
project_dir = Path(__file__).resolve().parents[1]

# Results folder
results_dir = project_dir / "results"

# Load centralized model results
centralized_path = results_dir / "centralized_baseline.csv"
centralized_df = pd.read_csv(centralized_path)

# Load federated learning results
fedavg_path = results_dir / "fedavg_results.csv"
fedavg_df = pd.read_csv(fedavg_path)

# Get final FedAvg round
final_fedavg = fedavg_df.iloc[-1]

# Create comparison table
comparison = pd.DataFrame([
    {
        "Model": "Centralized Logistic Regression",
        "Accuracy": centralized_df.iloc[0]["Accuracy"],
        "Precision": centralized_df.iloc[0]["Precision"],
        "Recall": centralized_df.iloc[0]["Recall"],
        "F1_Score": centralized_df.iloc[0]["F1_Score"]
    },
    {
        "Model": "Federated Learning (FedAvg)",
        "Accuracy": final_fedavg["Accuracy"],
        "Precision": final_fedavg["Precision"],
        "Recall": final_fedavg["Recall"],
        "F1_Score": final_fedavg["F1_Score"]
    }
])

# Display comparison
print("========== MODEL PERFORMANCE COMPARISON ==========")

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# Save comparison
comparison_path = results_dir / "model_comparison.csv"

comparison.to_csv(
    comparison_path,
    index=False
)

print("\nComparison saved to:", comparison_path)

print("\n========== COMPARISON COMPLETED ==========")
