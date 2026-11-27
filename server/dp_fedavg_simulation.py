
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
from opacus import PrivacyEngine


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

NOISE_MULTIPLIER = 1.2
MAX_GRAD_NORM = 1.0
DELTA = 1e-5

RANDOM_SEED = 42
TARGET = "Churn"

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# ==================================================
# 2. LOAD CLIENT DATA
# ==================================================

client_frames = []

for client_id in range(1, NUM_CLIENTS + 1):

    client_path = os.path.join(
        CLIENTS_DIR,
        f"client_{client_id}",
        "train.csv"
    )

    if not os.path.exists(client_path):
        raise FileNotFoundError(client_path)

    df = pd.read_csv(client_path)

    client_frames.append(df)

    print(
        f"Client {client_id}: "
        f"{len(df)} records loaded."
    )


# ==================================================
# 3. LOAD TEST DATA
# ==================================================

test_path = os.path.join(DATASET_DIR, "test.csv")

test_df = pd.read_csv(test_path)

X_test_raw = test_df.drop(
    columns=[TARGET]
).values.astype(np.float32)

y_test = test_df[TARGET].values.astype(np.int32)


# ==================================================
# 4. STANDARDIZATION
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

for client_df in client_frames:

    X_raw = client_df.drop(
        columns=[TARGET]
    ).values.astype(np.float32)

    y = client_df[TARGET].values.astype(np.float32)

    X_scaled = scaler.transform(X_raw)

    X_tensor = torch.tensor(
        X_scaled,
        dtype=torch.float32
    )

    y_tensor = torch.tensor(
        y,
        dtype=torch.float32
    ).reshape(-1, 1)

    client_datasets.append(
        TensorDataset(X_tensor, y_tensor)
    )


# ==================================================
# 6. CLASS IMBALANCE HANDLING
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
# 7. MODEL DEFINITION
# ==================================================

input_features = X_test_tensor.shape[1]


class LogisticRegressionModel(nn.Module):

    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, 1)

    def forward(self, x):
        return self.linear(x)


global_model = LogisticRegressionModel(input_features)


# ==================================================
# 8. INITIALIZE PRIVATE CLIENTS
# ==================================================

private_clients = []

for client_id, dataset in enumerate(
    client_datasets,
    start=1
):

    local_model = LogisticRegressionModel(input_features)

    optimizer = torch.optim.SGD(
        local_model.parameters(),
        lr=LEARNING_RATE
    )

    train_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    privacy_engine = PrivacyEngine(accountant="rdp")

    private_model, private_optimizer, private_loader = (
        privacy_engine.make_private(
            module=local_model,
            optimizer=optimizer,
            data_loader=train_loader,
            noise_multiplier=NOISE_MULTIPLIER,
            max_grad_norm=MAX_GRAD_NORM
        )
    )

    private_clients.append({
        "model": private_model,
        "optimizer": private_optimizer,
        "loader": private_loader,
        "privacy_engine": privacy_engine,
        "dataset_size": len(dataset)
    })

    print(f"Private client {client_id} initialized.")


# ==================================================
# 9. FEDERATED DP TRAINING
# ==================================================

round_results = []

for round_number in range(1, ROUNDS + 1):

    print(
        f"\nCommunication Round "
        f"{round_number}/{ROUNDS}"
    )

    client_weights = []
    client_sizes = []

    for client_id, client in enumerate(
        private_clients,
        start=1
    ):

        private_model = client["model"]
        optimizer = client["optimizer"]
        private_loader = client["loader"]

        # Synchronize local model with global model
        private_model._module.load_state_dict(
            global_model.state_dict()
        )

        private_model.train()

        # Local DP-SGD training
        for epoch in range(LOCAL_EPOCHS):

            for features, labels in private_loader:

                optimizer.zero_grad()

                logits = private_model(features)

                loss = criterion(
                    logits,
                    labels
                )

                loss.backward()

                optimizer.step()

        # Collect trained local model
        local_weights = copy.deepcopy(
            private_model._module.state_dict()
        )

        client_weights.append(local_weights)
        client_sizes.append(client["dataset_size"])

        epsilon = client["privacy_engine"].get_epsilon(
            delta=DELTA
        )

        print(
            f"Client {client_id} completed | "
            f"Epsilon: {epsilon:.4f}"
        )

    # ----------------------------------------------
    # FedAvg aggregation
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
                weights[key] * sample_count / total_samples
            )

    global_model.load_state_dict(global_weights)

    # ----------------------------------------------
    # Evaluation
    # ----------------------------------------------

    global_model.eval()

    with torch.no_grad():

        logits = global_model(X_test_tensor)

        probabilities = torch.sigmoid(
            logits
        ).numpy().flatten()

        predictions = (
            probabilities >= 0.5
        ).astype(int)

    accuracy = accuracy_score(y_test, predictions)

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

    round_results.append({
        "Round": round_number,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "Positive_Predictions": int(np.sum(predictions == 1))
    })

    print(
        f"Accuracy: {accuracy:.4f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f}"
    )


# ==================================================
# 10. FINAL PRIVACY ACCOUNTING
# ==================================================

privacy_results = []

for client_id, client in enumerate(
    private_clients,
    start=1
):

    epsilon = client["privacy_engine"].get_epsilon(
        delta=DELTA
    )

    privacy_results.append({
        "Client": client_id,
        "Epsilon": epsilon,
        "Delta": DELTA,
        "Noise_Multiplier": NOISE_MULTIPLIER,
        "Max_Grad_Norm": MAX_GRAD_NORM,
        "Local_Epochs": LOCAL_EPOCHS,
        "Rounds": ROUNDS
    })


# ==================================================
# 11. SAVE RESULTS
# ==================================================

round_df = pd.DataFrame(round_results)
privacy_df = pd.DataFrame(privacy_results)

round_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "dp_fedavg_results.csv"
    ),
    index=False
)

privacy_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "dp_privacy_results.csv"
    ),
    index=False
)

torch.save(
    global_model.state_dict(),
    os.path.join(
        RESULTS_DIR,
        "dp_fedavg_model.pth"
    )
)


# ==================================================
# 12. DISPLAY FINAL RESULTS
# ==================================================

print("\n====================================")
print("MATCHED DP-FEDAVG TRAINING COMPLETED")
print("====================================")

print("\nAll round results:")
print(round_df.to_string(index=False))

print("\nPrivacy accounting:")
print(privacy_df.to_string(index=False))

print("\nFinal confusion matrix:")
print(
    confusion_matrix(
        y_test,
        predictions
    )
)

print("\nSaved results in:", RESULTS_DIR)
