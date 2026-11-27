
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------
# 1. Project paths
# ---------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

central_path = os.path.join(RESULTS_DIR, "centralized_baseline.csv")
fedavg_path = os.path.join(RESULTS_DIR, "fedavg_results.csv")
dp_path = os.path.join(RESULTS_DIR, "dp_fedavg_results.csv")
privacy_path = os.path.join(RESULTS_DIR, "dp_privacy_results.csv")

# ---------------------------------
# 2. Load experiment results
# ---------------------------------

central_df = pd.read_csv(central_path)
fedavg_df = pd.read_csv(fedavg_path)
dp_df = pd.read_csv(dp_path)
privacy_df = pd.read_csv(privacy_path)

# Use the final communication round for FL models
fedavg_final = fedavg_df.iloc[-1]
dp_final = dp_df.iloc[-1]

# ---------------------------------
# 3. Prepare comparison table
# ---------------------------------

metrics = ["Accuracy", "Precision", "Recall", "F1_Score"]

# Centralized baseline may contain one row
central_final = central_df.iloc[-1]

comparison_data = []

comparison_data.append({
    "Model": "Centralized Learning",
    **{metric: float(central_final[metric]) for metric in metrics}
})

comparison_data.append({
    "Model": "Federated Learning (FedAvg)",
    **{metric: float(fedavg_final[metric]) for metric in metrics}
})

comparison_data.append({
    "Model": "Differentially Private FedAvg",
    **{metric: float(dp_final[metric]) for metric in metrics}
})

comparison_df = pd.DataFrame(comparison_data)

# ---------------------------------
# 4. Add privacy information
# ---------------------------------

average_epsilon = privacy_df["Epsilon"].mean()
maximum_epsilon = privacy_df["Epsilon"].max()

comparison_df["Average_Epsilon"] = [
    np.nan,
    np.nan,
    average_epsilon
]

comparison_df["Maximum_Client_Epsilon"] = [
    np.nan,
    np.nan,
    maximum_epsilon
]

# ---------------------------------
# 5. Save comparison
# ---------------------------------

comparison_path = os.path.join(
    RESULTS_DIR,
    "privacy_utility_comparison.csv"
)

comparison_df.to_csv(comparison_path, index=False)

print("\nMODEL PERFORMANCE COMPARISON")
print(comparison_df.to_string(index=False))

print("\nPRIVACY ACCOUNTING")
print(privacy_df.to_string(index=False))

# ---------------------------------
# 6. Performance comparison graph
# ---------------------------------

plot_metrics = ["Accuracy", "Precision", "Recall", "F1_Score"]

ax = comparison_df.set_index("Model")[plot_metrics].plot(
    kind="bar",
    figsize=(12, 6),
    width=0.75
)

ax.set_title("Centralized vs FedAvg vs DP-FedAvg")
ax.set_ylabel("Score")
ax.set_xlabel("Learning Approach")
ax.set_ylim(0, 1)
ax.legend(title="Evaluation Metrics")
plt.xticks(rotation=15, ha="right")
plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "model_performance_comparison.png"),
    dpi=300
)

plt.show()

# ---------------------------------
# 7. Privacy epsilon graph
# ---------------------------------

plt.figure(figsize=(8, 5))

plt.bar(
    privacy_df["Client"].astype(str),
    privacy_df["Epsilon"]
)

plt.title("Client-wise Differential Privacy Budget")
plt.xlabel("Federated Client")
plt.ylabel("Epsilon (lower generally means stronger privacy)")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "client_privacy_epsilon.png"),
    dpi=300
)

plt.show()

print("\nComparison completed successfully!")
print("Saved:", comparison_path)
