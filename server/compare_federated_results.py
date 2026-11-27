
"""
Compare Centralized/Federated Learning Experiments.

Experiments:
1. Fixed-noise DP-FedAvg
2. Non-private PyTorch FedAvg
3. Adaptive DP-FedAvg

Outputs:
- model_comparison_detailed.csv
- accuracy_round_comparison.png
- f1_round_comparison.png
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

FIXED_DP_FILE = RESULTS / "dp_fedavg_results.csv"
NON_PRIVATE_FILE = RESULTS / "torch_fedavg_results.csv"
ADAPTIVE_FILE = RESULTS / "adaptive_dp_fedavg_results.csv"


# ============================================================
# 2. LOAD CSV FILES
# ============================================================

def load_results(file_path, model_name):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing result file: {file_path}"
        )

    df = pd.read_csv(file_path)

    # Standardize column names
    df.columns = [
        col.strip().lower()
        for col in df.columns
    ]

    # Standardize different naming conventions
    rename_map = {
        "f1_score": "f1",
        "round": "round",
    }

    df = df.rename(columns=rename_map)

    required_columns = [
        "round",
        "accuracy",
        "precision",
        "recall",
        "f1",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{model_name} is missing columns: {missing}"
        )

    df = df[required_columns].copy()

    for col in required_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="raise",
        )

    if df.isna().any().any():
        raise ValueError(
            f"Missing values found in {model_name} results."
        )

    if df["round"].duplicated().any():
        raise ValueError(
            f"Duplicate rounds found in {model_name} results."
        )

    df = df.sort_values("round").reset_index(drop=True)

    df["model"] = model_name

    return df


fixed_dp = load_results(
    FIXED_DP_FILE,
    "Fixed DP-FedAvg",
)

non_private = load_results(
    NON_PRIVATE_FILE,
    "Non-private FedAvg",
)

adaptive = load_results(
    ADAPTIVE_FILE,
    "Adaptive DP-FedAvg",
)


# ============================================================
# 3. CHECK EXPERIMENT CONSISTENCY
# ============================================================

datasets = {
    "Fixed DP-FedAvg": fixed_dp,
    "Non-private FedAvg": non_private,
    "Adaptive DP-FedAvg": adaptive,
}

round_sets = {
    name: tuple(df["round"].tolist())
    for name, df in datasets.items()
}

if len(set(round_sets.values())) != 1:
    raise ValueError(
        "The three experiments do not have matching rounds: "
        f"{round_sets}"
    )

print("=" * 65)
print("FEDERATED LEARNING MODEL COMPARISON")
print("=" * 65)

print("All experiments contain matching rounds.")


# ============================================================
# 4. COMBINE ROUND-WISE RESULTS
# ============================================================

combined = pd.concat(
    [
        fixed_dp,
        non_private,
        adaptive,
    ],
    ignore_index=True,
)

combined_path = (
    RESULTS / "all_models_roundwise_comparison.csv"
)

combined.to_csv(
    combined_path,
    index=False,
)


# ============================================================
# 5. FINAL PERFORMANCE SUMMARY
# ============================================================

metric_columns = [
    "accuracy",
    "precision",
    "recall",
    "f1",
]

summary_rows = []

for model_name, df in datasets.items():

    final_row = df.iloc[-1]

    summary_rows.append({
        "model": model_name,
        "round": int(final_row["round"]),
        "accuracy": final_row["accuracy"],
        "precision": final_row["precision"],
        "recall": final_row["recall"],
        "f1": final_row["f1"],
    })


summary = pd.DataFrame(summary_rows)

summary_path = (
    RESULTS / "model_comparison_detailed.csv"
)

summary.to_csv(
    summary_path,
    index=False,
)


# ============================================================
# 6. PRINT FINAL COMPARISON
# ============================================================

print("\nFINAL MODEL PERFORMANCE")
print("-" * 65)

display_summary = summary.copy()

for col in metric_columns:
    display_summary[col] = (
        display_summary[col] * 100
    ).round(2)

print(
    display_summary.to_string(
        index=False
    )
)

print("\nAll values above are percentages.")


# ============================================================
# 7. CALCULATE ADAPTIVE DP IMPROVEMENT
# ============================================================

fixed_row = summary[
    summary["model"] == "Fixed DP-FedAvg"
].iloc[0]

adaptive_row = summary[
    summary["model"] == "Adaptive DP-FedAvg"
].iloc[0]

nonprivate_row = summary[
    summary["model"] == "Non-private FedAvg"
].iloc[0]


print("\nADAPTIVE DP-FEDAVG COMPARISON")
print("-" * 65)

print(
    "Accuracy improvement over fixed DP: "
    f"{(adaptive_row['accuracy'] - fixed_row['accuracy']) * 100:.2f} "
    "percentage points"
)

print(
    "F1 improvement over fixed DP: "
    f"{(adaptive_row['f1'] - fixed_row['f1']) * 100:.2f} "
    "percentage points"
)

print(
    "Accuracy difference from non-private: "
    f"{(adaptive_row['accuracy'] - nonprivate_row['accuracy']) * 100:.2f} "
    "percentage points"
)

print(
    "F1 difference from non-private: "
    f"{(adaptive_row['f1'] - nonprivate_row['f1']) * 100:.2f} "
    "percentage points"
)


# ============================================================
# 8. ACCURACY GRAPH
# ============================================================

plt.figure(figsize=(10, 6))

for model_name, df in datasets.items():

    plt.plot(
        df["round"],
        df["accuracy"] * 100,
        marker="o",
        linewidth=2,
        label=model_name,
    )

plt.title(
    "Accuracy Comparison Across Federated Rounds"
)

plt.xlabel("Federated Round")
plt.ylabel("Accuracy (%)")

plt.xticks(
    adaptive["round"]
)

plt.grid(True)
plt.legend()
plt.tight_layout()

accuracy_path = (
    RESULTS / "accuracy_round_comparison.png"
)

plt.savefig(
    accuracy_path,
    dpi=300,
)

plt.close()


# ============================================================
# 9. F1-SCORE GRAPH
# ============================================================

plt.figure(figsize=(10, 6))

for model_name, df in datasets.items():

    plt.plot(
        df["round"],
        df["f1"] * 100,
        marker="o",
        linewidth=2,
        label=model_name,
    )

plt.title(
    "F1-Score Comparison Across Federated Rounds"
)

plt.xlabel("Federated Round")
plt.ylabel("F1-Score (%)")

plt.xticks(
    adaptive["round"]
)

plt.grid(True)
plt.legend()
plt.tight_layout()

f1_path = (
    RESULTS / "f1_round_comparison.png"
)

plt.savefig(
    f1_path,
    dpi=300,
)

plt.close()


# ============================================================
# 10. COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("MODEL COMPARISON COMPLETED")
print("=" * 65)

print("\nGenerated files:")

print(combined_path)
print(summary_path)
print(accuracy_path)
print(f1_path)

print("\nAll comparison outputs saved successfully.")
