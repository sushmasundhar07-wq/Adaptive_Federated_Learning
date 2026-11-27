
import os
import copy
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

CLIENTS_DIR = os.path.join(PROJECT_ROOT, "clients")
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)

NUM_CLIENTS = 5
ROUNDS = 10
LOCAL_EPOCHS = 3
BATCH_SIZE = 64

LEARNING_RATE = 0.01
RANDOM_SEED = 42
THRESHOLD = 0.50

TARGET = "Churn"

# Reproducibility
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# ==================================================
# 2. LOAD CLIENT TRAINING DATA
# ==================================================

client_frames = []

for client_id in range(1, NUM_CLIENTS + 1):

    client_path = os.path.join(
        CLIENTS_DIR,
        f"client_{client_id}",
        "train.csv"
    )

    if not os.path.exists(client_path):
        raise FileNotFoundError(
            f"Missing client dataset: {client_path}"
        )

    client_df = pd.read_csv(client_path)

    if TARGET not in client_df.columns:
        raise ValueError(
            f"Target column '{TARGET}' missing in client {client_id}"
        )

    client_frames.append(client_df)

    print(
        f"Client {client_id}: "
        f"{len(client_df)} records loaded."
    )


# ==================================================
# 3. LOAD TEST DATA
# ==================================================

test_path = os.path.join(DATASET_DIR, "test.csv")

if not os.path.exists(test_path):
    raise FileNotFoundError(
        f"Test dataset not found: {test_path}"
    )

test_df = pd.read_csv(test_path)

X_test_raw = test_df.drop(
    columns=[TARGET]
).values.astype(np.float32)

y_test = test_df[TARGET].values.astype(np.int32)


# ==================================================
# 4. FIT STANDARD SCALER ON TRAINING DATA
# ==================================================

combined_train = pd.concat(
    client_frames,
    ignore_index=True
)

X_train_all = combined_train.drop(
    columns=[TARGET]
).values.astype(np.float32)

y_train_all = combined_train[TARGET].values.astype(np.int32)

scaler = StandardScaler()

scaler.fit(X_train_all)

X_test_scaled = scaler.transform(X_test_raw)

X_test_tensor = torch.tensor(
    X_test_scaled,
    dtype=torch.float32
)


# ==================================================
# 5. PREPARE CLIENT DATASETS
# ==================================================

client_datasets = []

for client_id, client_df in enumerate(
    client_frames,
    start=1
):

    X_client_raw = client_df.drop(
        columns=[TARGET]
    ).values.astype(np.float32)

    y_client = client_df[TARGET].values.astype(np.float32)

    X_client_scaled = scaler.transform(X_client_raw)

    X_tensor = torch.tensor(
        X_client_scaled,
        dtype=torch.float32
    )

    y_tensor = torch.tensor(
        y_client,
        dtype=torch.float32
    ).reshape(-1, 1)

    dataset = TensorDataset(
        X_tensor,
        y_tensor
    )

    client_datasets.append(dataset)


# ==================================================
# 6. HANDLE CLASS IMBALANCE
# ==================================================

positive_count = np.sum(y_train_all == 1)
negative_count = np.sum(y_train_all == 0)

if positive_count == 0:
    raise ValueError("No positive churn samples found.")

pos_weight_value = negative_count / positive_count

criterion = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor(
        [pos_weight_value],
        dtype=torch.float32
    )
)

print("\nTraining information")
print("--------------------")
print("Positive samples:", positive_count)
print("Negative samples:", negative_count)
print("Positive class weight:", round(pos_weight_value, 4))


# ==================================================
# 7. DEFINE LOGISTIC REGRESSION MODEL
# ==================================================

input_features = X_test_tensor.shape[1]


class LogisticRegressionModel(nn.Module):

    def __init__(self, input_features):

        super().__init__()

        self.linear = nn.Linear(
            input_features,
            1
        )

    def forward(self, x):

        return self.linear(x)


# Initialize global model
global_model = LogisticRegressionModel(
    input_features
)


# ==================================================
# 8. FEDERATED TRAINING
# ==================================================

round_results = []

for round_number in range(1, ROUNDS + 1):

    print(
        f"\nCommunication Round "
        f"{round_number}/{ROUNDS}"
    )

    client_weights = []
    client_sizes = []

    # ----------------------------------------------
    # Local training on each client
    # ----------------------------------------------

    for client_id, dataset in enumerate(
        client_datasets,
        start=1
    ):

        local_model = LogisticRegressionModel(
            input_features
        )

        local_model.load_state_dict(
            copy.deepcopy(
                global_model.state_dict()
            )
        )

        optimizer = torch.optim.SGD(
            local_model.parameters(),
            lr=LEARNING_RATE
        )

        train_loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=True
        )

        local_model.train()

        for epoch in range(LOCAL_EPOCHS):

            for features, labels in train_loader:

                optimizer.zero_grad()

                logits = local_model(features)

                loss = criterion(
                    logits,
                    labels
                )

                loss.backward()

                optimizer.step()

        # Collect local model weights
        client_weights.append(
            copy.deepcopy(
                local_model.state_dict()
            )
        )

        client_sizes.append(
            len(dataset)
        )

    # ----------------------------------------------
    # Federated Averaging
    # ----------------------------------------------

    total_samples = sum(client_sizes)

    global_weights = {}

    for key in global_model.state_dict().keys():

        global_weights[key] = torch.zeros_like(
            global_model.state_dict()[key]
        )

        for weights, sample_count in zip(
            client_weights,
            client_sizes
        ):

            global_weights[key] += (
                weights[key]
                * sample_count
                / total_samples
            )

    global_model.load_state_dict(
        global_weights
    )

    # ----------------------------------------------
    # Evaluate global model
    # ----------------------------------------------

    global_model.eval()

    with torch.no_grad():

        logits = global_model(
            X_test_tensor
        )

        probabilities = torch.sigmoid(
            logits
        ).numpy().flatten()

        predictions = (
            probabilities >= THRESHOLD
        ).astype(int)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    positive_predictions = int(
        np.sum(predictions == 1)
    )

    # Store round metrics
    round_results.append({

        "Round": round_number,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "Positive_Predictions": positive_predictions

    })

    print(
        f"Accuracy: {accuracy:.4f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f} | "
        f"Positive Predictions: {positive_predictions}"
    )


# ==================================================
# 9. FINAL CONFUSION MATRIX
# ==================================================

print("\nFinal Confusion Matrix:")

cm = confusion_matrix(
    y_test,
    predictions
)

print(cm)

print("\nPrediction Distribution:")
print("Actual churn customers:", int(np.sum(y_test == 1)))
print("Predicted churn customers:", int(np.sum(predictions == 1)))


# ==================================================
# 10. SAVE RESULTS
# ==================================================

results_df = pd.DataFrame(
    round_results
)

results_path = os.path.join(
    RESULTS_DIR,
    "torch_fedavg_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)


# ==================================================
# 11. SAVE FINAL GLOBAL MODEL
# ==================================================

model_path = os.path.join(
    RESULTS_DIR,
    "torch_fedavg_model.pth"
)

torch.save(
    global_model.state_dict(),
    model_path
)


# ==================================================
# 12. DISPLAY FINAL RESULTS
# ==================================================

print("\n==========================================")
print("PYTORCH FEDAVG TRAINING COMPLETED")
print("==========================================")

print("\nAll Communication Round Results:")

print(
    results_df.to_string(index=False)
)

print("\nFinal Round Performance:")

print(
    results_df.iloc[-1].to_string()
)

print("\nSaved Files:")
print(results_path)
print(model_path)
