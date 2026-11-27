
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

project_dir = Path(__file__).resolve().parents[1]

train_path = project_dir / "dataset" / "train.csv"
test_path = project_dir / "dataset" / "test.csv"
clients_dir = project_dir / "clients"

print("========== FEDERATED LEARNING: FedAvg ==========")

# ==========================================
# 2. LOAD TRAINING AND TEST DATA
# ==========================================

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

X_train = train_df.drop(columns=["Churn"])
y_train = train_df["Churn"]

X_test = test_df.drop(columns=["Churn"])
y_test = test_df["Churn"]

# ==========================================
# 3. SCALE FEATURES
# ==========================================

# Prototype assumption:
# The scaler is fitted on the training data.
# Later, we will study privacy-aware preprocessing.

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# 4. LOAD FIVE CLIENT DATASETS
# ==========================================

number_of_clients = 5
client_datasets = []

for client_id in range(1, number_of_clients + 1):

    client_path = (
        clients_dir / f"client_{client_id}" / "train.csv"
    )

    client_df = pd.read_csv(client_path)

    # Ensure feature columns match the global dataset
    client_X = client_df[X_train.columns]
    client_y = client_df["Churn"]

    # Apply the training scaler
    client_X_scaled = scaler.transform(client_X)

    client_datasets.append((
        client_X_scaled,
        client_y.to_numpy(dtype=float)
    ))

    print(
        f"Client {client_id}: "
        f"{len(client_df)} training records loaded"
    )

# ==========================================
# 5. LOGISTIC REGRESSION FUNCTIONS
# ==========================================

def sigmoid(z):
    z = np.clip(z, -30, 30)
    return 1 / (1 + np.exp(-z))


def local_train(X, y, weights, bias, epochs=5, lr=0.05):
    """
    Train a local logistic regression model
    using the client's private training data.
    """

    n_samples = len(X)

    for _ in range(epochs):

        predictions = sigmoid(
            np.dot(X, weights) + bias
        )

        error = predictions - y

        # Calculate local gradients
        dw = np.dot(X.T, error) / n_samples
        db = np.mean(error)

        # Update local model parameters
        weights = weights - lr * dw
        bias = bias - lr * db

    return weights, bias


# ==========================================
# 6. INITIALIZE GLOBAL MODEL
# ==========================================

number_of_features = X_train_scaled.shape[1]

global_weights = np.zeros(number_of_features)
global_bias = 0.0

# FedAvg configuration
communication_rounds = 10
local_epochs = 5
learning_rate = 0.05

round_results = []

# ==========================================
# 7. FEDERATED TRAINING
# ==========================================

print("\nStarting federated training...")

for round_number in range(1, communication_rounds + 1):

    local_weights_list = []
    local_biases_list = []
    client_sizes = []

    # Each client trains locally
    for client_X, client_y in client_datasets:

        local_weights = global_weights.copy()
        local_bias = global_bias

        updated_weights, updated_bias = local_train(
            client_X,
            client_y,
            local_weights,
            local_bias,
            epochs=local_epochs,
            lr=learning_rate
        )

        local_weights_list.append(updated_weights)
        local_biases_list.append(updated_bias)
        client_sizes.append(len(client_y))

    # ======================================
    # 8. SERVER: FEDERATED AVERAGING
    # ======================================

    total_samples = sum(client_sizes)

    global_weights = sum(
        client_weights * client_size
        for client_weights, client_size
        in zip(local_weights_list, client_sizes)
    ) / total_samples

    global_bias = sum(
        client_bias * client_size
        for client_bias, client_size
        in zip(local_biases_list, client_sizes)
    ) / total_samples

    # ======================================
    # 9. EVALUATE GLOBAL MODEL
    # ======================================

    test_probabilities = sigmoid(
        np.dot(X_test_scaled, global_weights) + global_bias
    )

    test_predictions = (
        test_probabilities >= 0.5
    ).astype(int)

    accuracy = accuracy_score(y_test, test_predictions)
    precision = precision_score(
        y_test, test_predictions, zero_division=0
    )
    recall = recall_score(
        y_test, test_predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, test_predictions, zero_division=0
    )

    round_results.append({
        "Round": round_number,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    })

    print(
        f"Round {round_number:02d} | "
        f"Accuracy: {accuracy:.4f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f}"
    )

# ==========================================
# 10. SAVE RESULTS AND GLOBAL MODEL
# ==========================================

results_dir = project_dir / "results"
results_dir.mkdir(exist_ok=True)

results_df = pd.DataFrame(round_results)

results_path = results_dir / "fedavg_results.csv"
results_df.to_csv(results_path, index=False)

model_path = results_dir / "fedavg_global_model.npz"

np.savez(
    model_path,
    weights=global_weights,
    bias=global_bias,
    scaler_mean=scaler.mean_,
    scaler_scale=scaler.scale_
)

print("\n========== FEDAVG TRAINING COMPLETED ==========")

print("\nFinal global model performance:")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\nResults saved:", results_path)
print("Global model saved:", model_path)
