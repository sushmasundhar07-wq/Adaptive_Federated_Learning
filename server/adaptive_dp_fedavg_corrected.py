
"""
Adaptive Privacy-Preserving Federated Learning
Method: Adaptive DP-FedAvg with Opacus

Dataset: Telco Customer Churn
Clients: 5
Privacy: Record-level DP-SGD per client
Accounting: Per-client RDP accountant
"""

from pathlib import Path
import copy
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from opacus import PrivacyEngine


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

NUM_CLIENTS = 5
NUM_ROUNDS = 10
LOCAL_EPOCHS = 3
BATCH_SIZE = 64

LEARNING_RATE = 0.01

DELTA = 1e-5

# Adaptive noise configuration
BASE_NOISE = 1.2
MIN_NOISE = 1.2
MAX_NOISE = 2.7

# Monitoring threshold, not a guaranteed hard privacy cap
PRIVACY_BUDGET_THRESHOLD = 8.0

# Adaptive clipping configuration
INITIAL_CLIP_NORM = 1.0
TARGET_UNCLIPPED_QUANTILE = 0.5
CLIPBOUND_LEARNING_RATE = 0.2

DEVICE = torch.device("cpu")

ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = ROOT / "dataset"
CLIENTS_DIR = ROOT / "clients"
RESULTS_DIR = ROOT / "results"

TEST_FILE = DATASET_DIR / "test.csv"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("=" * 65)
print("ADAPTIVE PRIVACY-PRESERVING FEDERATED LEARNING")
print("=" * 65)

print("Device:", DEVICE)
print("Number of clients:", NUM_CLIENTS)
print("Federated rounds:", NUM_ROUNDS)


# ============================================================
# 3. LOAD CLIENT DATA
# ============================================================

TARGET_COLUMN = "Churn"

client_data = []
client_sizes = []

for client_id in range(1, NUM_CLIENTS + 1):

    file_path = (
        CLIENTS_DIR
        / f"client_{client_id}"
        / "train.csv"
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"Client dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' missing "
            f"from {file_path}"
        )

    client_data.append(df)
    client_sizes.append(len(df))

    print(
        f"Client {client_id}: "
        f"{len(df)} training records"
    )


# All clients must use identical feature columns.
feature_columns = [
    col for col in client_data[0].columns
    if col != TARGET_COLUMN
]

for client_id, df in enumerate(client_data, start=1):

    if set(df.columns) != set(client_data[0].columns):
        raise ValueError(
            f"Client {client_id} has different columns."
        )

    df = df[feature_columns + [TARGET_COLUMN]]
    client_data[client_id - 1] = df


# ============================================================
# 4. LOAD TEST DATA
# ============================================================

if not TEST_FILE.exists():
    raise FileNotFoundError(
        f"Test dataset not found: {TEST_FILE}"
    )

test_df = pd.read_csv(TEST_FILE)

if TARGET_COLUMN not in test_df.columns:
    raise ValueError(
        f"Target column '{TARGET_COLUMN}' missing in test.csv"
    )

missing_features = set(feature_columns) - set(test_df.columns)

if missing_features:
    raise ValueError(
        f"Test dataset is missing features: {missing_features}"
    )

test_df = test_df[feature_columns + [TARGET_COLUMN]]


def convert_target(series):
    """Convert the target column into binary values."""

    if pd.api.types.is_numeric_dtype(series):
        values = pd.to_numeric(series, errors="raise")

        if not set(values.unique()).issubset({0, 1}):
            raise ValueError(
                "Numeric target must contain only 0 and 1."
            )

        return values.astype(np.float32).to_numpy()

    mapping = {
        "yes": 1,
        "no": 0,
        "true": 1,
        "false": 0,
    }

    converted = series.astype(str).str.strip().str.lower().map(
        mapping
    )

    if converted.isna().any():
        raise ValueError(
            "Could not convert target column into binary values."
        )

    return converted.astype(np.float32).to_numpy()


# ============================================================
# 5. PREPROCESS FEATURES
# ============================================================

# NOTE:
# This reproduces the current experimental setup.
# The scaler is fitted on pooled client training data.
# Therefore preprocessing is not fully decentralized.

all_training_features = pd.concat(
    [df[feature_columns] for df in client_data],
    ignore_index=True,
)

all_training_features = all_training_features.apply(
    pd.to_numeric,
    errors="raise",
)

test_features = test_df[feature_columns].apply(
    pd.to_numeric,
    errors="raise",
)

if all_training_features.isna().any().any():
    raise ValueError(
        "Missing values found in client training features."
    )

if test_features.isna().any().any():
    raise ValueError(
        "Missing values found in test features."
    )

scaler = StandardScaler()

scaler.fit(all_training_features)

X_test = scaler.transform(test_features).astype(
    np.float32
)

y_test = convert_target(test_df[TARGET_COLUMN])

X_clients = []
y_clients = []

for df in client_data:

    X = scaler.transform(
        df[feature_columns].apply(
            pd.to_numeric,
            errors="raise",
        )
    ).astype(np.float32)

    y = convert_target(df[TARGET_COLUMN])

    X_clients.append(
        torch.tensor(X, dtype=torch.float32)
    )

    y_clients.append(
        torch.tensor(y, dtype=torch.float32)
    )

X_test_tensor = torch.tensor(
    X_test,
    dtype=torch.float32,
)

y_test_tensor = torch.tensor(
    y_test,
    dtype=torch.float32,
)

input_dim = X_clients[0].shape[1]

print("\nFeature count:", input_dim)
print("Test records:", len(y_test))


# ============================================================
# 6. HANDLE CLASS IMBALANCE
# ============================================================

total_positive = sum(
    int(y.sum().item()) for y in y_clients
)

total_records = sum(client_sizes)

total_negative = total_records - total_positive

if total_positive == 0:
    raise ValueError("No positive training examples found.")

positive_weight = total_negative / total_positive

POS_WEIGHT = torch.tensor(
    [positive_weight],
    dtype=torch.float32,
    device=DEVICE,
)

print("Positive class weight:", round(positive_weight, 4))


# ============================================================
# 7. MODEL
# ============================================================

class ChurnModel(nn.Module):

    def __init__(self, input_features):

        super().__init__()

        self.linear = nn.Linear(
            input_features,
            1,
        )

    def forward(self, x):

        return self.linear(x).squeeze(1)


global_model = ChurnModel(input_dim).to(DEVICE)

global_state = copy.deepcopy(
    global_model.state_dict()
)


# ============================================================
# 8. INITIALIZE CLIENT PRIVACY ENGINES
# ============================================================

client_models = []
client_optimizers = []
client_loaders = []
privacy_engines = []

for client_id in range(NUM_CLIENTS):

    dataset = TensorDataset(
        X_clients[client_id],
        y_clients[client_id],
    )

    ordinary_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
    )

    local_model = ChurnModel(input_dim).to(DEVICE)

    local_model.load_state_dict(global_state)

    base_optimizer = torch.optim.SGD(
        local_model.parameters(),
        lr=LEARNING_RATE,
    )

    privacy_engine = PrivacyEngine(
        accountant="rdp",
        secure_mode=False,
    )

    private_model, private_optimizer, private_loader = (
        privacy_engine.make_private(
            module=local_model,
            optimizer=base_optimizer,
            data_loader=ordinary_loader,

            noise_multiplier=BASE_NOISE,
            max_grad_norm=INITIAL_CLIP_NORM,

            clipping="adaptive",

            poisson_sampling=True,

            target_unclipped_quantile=(
                TARGET_UNCLIPPED_QUANTILE
            ),

            clipbound_learning_rate=(
                CLIPBOUND_LEARNING_RATE
            ),

            unclipped_num_std=2.0,

            min_clipbound=0.1,
            max_clipbound=10.0,
        )
    )

    client_models.append(private_model)
    client_optimizers.append(private_optimizer)
    client_loaders.append(private_loader)
    privacy_engines.append(privacy_engine)

    print(
        f"Privacy engine initialized for Client "
        f"{client_id + 1}"
    )


# ============================================================
# 9. ADAPTIVE NOISE SCHEDULER
# ============================================================

def calculate_adaptive_noise(current_epsilon):
    """
    Increase noise as a client consumes more of its
    monitoring privacy budget.

    The actual noise value used by the optimizer is
    recorded by its attached Opacus accountant hook.
    """

    budget_ratio = min(
        current_epsilon / PRIVACY_BUDGET_THRESHOLD,
        1.0,
    )

    adaptive_noise = BASE_NOISE * (
        1.0 + 1.25 * (budget_ratio ** 2)
    )

    adaptive_noise = max(
        MIN_NOISE,
        min(adaptive_noise, MAX_NOISE),
    )

    return float(adaptive_noise)


# ============================================================
# 10. LOCAL CLIENT TRAINING
# ============================================================

def train_client(client_id, current_global_state, noise):

    private_model = client_models[client_id]
    private_optimizer = client_optimizers[client_id]
    private_loader = client_loaders[client_id]

    # Update the underlying model without replacing
    # the Opacus wrapper or its privacy accountant.
    private_model._module.load_state_dict(
        current_global_state
    )

    # Opacus DPOptimizer uses this value when adding noise.
    # Its accountant hook records the actual value per step.
    private_optimizer.noise_multiplier = noise

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=POS_WEIGHT
    )

    private_model.train()

    for epoch in range(LOCAL_EPOCHS):

        for batch_x, batch_y in private_loader:

            batch_x = batch_x.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            private_optimizer.zero_grad()

            logits = private_model(batch_x)

            if batch_x.shape[0] == 0:
                # Empty Poisson-sampled batch:
                # perform a zero-gradient DP step so that
                # the sampling event is still accounted for.
                loss = logits.sum() * 0.0
            else:
                loss = criterion(
                    logits,
                    batch_y,
                )

            loss.backward()

            private_optimizer.step()

    # Extract the underlying regular model state.
    updated_state = copy.deepcopy(
        private_model._module.state_dict()
    )

    return updated_state


# ============================================================
# 11. FEDERATED AGGREGATION
# ============================================================

def federated_aggregation(client_states, participating_client_ids):

    if not client_states or not participating_client_ids:
        raise ValueError("No clients participated in this round.")

    # Normalize weights over participating clients only.
    total_samples = sum(
        client_sizes[client_id]
        for client_id in participating_client_ids
    )

    aggregated_state = {}

    for key in client_states[0].keys():
        aggregated_state[key] = torch.zeros_like(client_states[0][key])

        for state, client_id in zip(
            client_states, participating_client_ids
        ):
            weight = client_sizes[client_id] / total_samples
            aggregated_state[key] += state[key] * weight

    return aggregated_state


# ============================================================
# 12. TEST EVALUATION
# ============================================================

def evaluate_model(state):

    evaluation_model = ChurnModel(input_dim).to(DEVICE)

    evaluation_model.load_state_dict(state)

    evaluation_model.eval()

    with torch.no_grad():

        logits = evaluation_model(
            X_test_tensor.to(DEVICE)
        )

        probabilities = torch.sigmoid(logits)

        predictions = (
            probabilities >= 0.5
        ).int().cpu().numpy()

    actual = y_test.astype(int)

    accuracy = accuracy_score(
        actual,
        predictions,
    )

    precision = precision_score(
        actual,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        actual,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        actual,
        predictions,
        zero_division=0,
    )

    matrix = confusion_matrix(
        actual,
        predictions,
        labels=[0, 1],
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": matrix,
    }


# ============================================================
# 13. ADAPTIVE FEDERATED TRAINING
# ============================================================

training_history = []
privacy_history = []

print("\nStarting adaptive federated training...\n")

for round_number in range(1, NUM_ROUNDS + 1):

    print("=" * 65)
    print(f"FEDERATED ROUND {round_number}/{NUM_ROUNDS}")
    print("=" * 65)

    client_states = []
    participating_client_ids = []

    for client_id in range(NUM_CLIENTS):

        privacy_engine = privacy_engines[client_id]

        current_epsilon = privacy_engine.get_epsilon(
            DELTA
        )

        if current_epsilon >= PRIVACY_BUDGET_THRESHOLD:

            print(
                f"Client {client_id + 1} stopped: "
                f"epsilon threshold reached "
                f"({current_epsilon:.4f})"
            )

            privacy_history.append({
                "round": round_number,
                "client": client_id + 1,
                "epsilon": current_epsilon,
                "delta": DELTA,
                "noise_multiplier": np.nan,
                "status": "Stopped",
            })

            continue

        adaptive_noise = calculate_adaptive_noise(
            current_epsilon
        )

        print(
            f"\nClient {client_id + 1}: "
            f"epsilon before training = "
            f"{current_epsilon:.4f}"
        )

        print(
            f"Adaptive noise multiplier = "
            f"{adaptive_noise:.4f}"
        )

        updated_state = train_client(
            client_id,
            global_state,
            adaptive_noise,
        )

        client_states.append(updated_state)
        participating_client_ids.append(client_id)

        updated_epsilon = privacy_engine.get_epsilon(
            DELTA
        )

        print(
            f"Client {client_id + 1}: "
            f"epsilon after training = "
            f"{updated_epsilon:.4f}"
        )

        privacy_history.append({
            "round": round_number,
            "client": client_id + 1,
            "epsilon": updated_epsilon,
            "delta": DELTA,
            "noise_multiplier": adaptive_noise,
            "status": "Active",
        })

    # Aggregate only clients that actually trained this round.
    if participating_client_ids:
        global_state = federated_aggregation(
            client_states,
            participating_client_ids,
        )
    else:
        print("No clients participated; retaining previous global model.")

    global_model.load_state_dict(global_state)

    metrics = evaluate_model(global_state)

    print("\nGlobal model performance:")

    print(
        f"Accuracy  : {metrics['accuracy']:.4f}"
    )

    print(
        f"Precision : {metrics['precision']:.4f}"
    )

    print(
        f"Recall    : {metrics['recall']:.4f}"
    )

    print(
        f"F1-score  : {metrics['f1']:.4f}"
    )

    print(
        "Confusion matrix:\n",
        metrics["confusion_matrix"],
    )

    training_history.append({
        "round": round_number,
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
    })


# ============================================================
# 14. ACTUAL OPACUS RDP ACCOUNTANT HISTORY
# ============================================================

print("\\n" + "=" * 70)
print("ACTUAL OPACUS RDP ACCOUNTANT HISTORY")
print("=" * 70)

accountant_history_rows = []

for client_id, privacy_engine in enumerate(privacy_engines, start=1):
    print(f"\\nCLIENT {client_id}")
    print("-" * 55)

    history = privacy_engine.accountant.history

    if not history:
        print("No accountant history recorded.")
        continue

    total_recorded_steps = 0

    for entry_number, entry in enumerate(history, start=1):
        # Opacus RDP history entries are (noise_multiplier, sample_rate, steps).
        noise_multiplier, sample_rate, steps = entry
        total_recorded_steps += int(steps)

        print(
            f"Entry {entry_number}: "
            f"noise_multiplier={float(noise_multiplier):.6f}, "
            f"sample_rate={float(sample_rate):.6f}, "
            f"steps={int(steps)}"
        )

        accountant_history_rows.append({
            "client": client_id,
            "entry": entry_number,
            "noise_multiplier": float(noise_multiplier),
            "sample_rate": float(sample_rate),
            "steps": int(steps),
        })

    print(f"Total recorded accountant steps: {total_recorded_steps}")
    print(
        f"Accountant epsilon at delta={DELTA}: "
        f"{privacy_engine.get_epsilon(delta=DELTA):.6f}"
    )

accountant_history_path = (
    RESULTS_DIR / "adaptive_dp_accountant_history.csv"
)
pd.DataFrame(accountant_history_rows).to_csv(
    accountant_history_path,
    index=False,
)

print("\\nAccountant history saved to:")
print(accountant_history_path)


# ============================================================
# 15. FINAL PRIVACY REPORT
# ============================================================

final_privacy = []

print("\n" + "=" * 65)
print("FINAL CLIENT PRIVACY REPORT")
print("=" * 65)

for client_id, privacy_engine in enumerate(
    privacy_engines,
    start=1,
):

    epsilon = privacy_engine.get_epsilon(
        DELTA
    )

    print(
        f"Client {client_id}: "
        f"epsilon = {epsilon:.6f}, "
        f"delta = {DELTA}"
    )

    final_privacy.append({
        "client": client_id,
        "epsilon": epsilon,
        "delta": DELTA,
        "privacy_budget_threshold": (
            PRIVACY_BUDGET_THRESHOLD
        ),
    })


# ============================================================
# 16. SAVE RESULTS
# ============================================================

training_df = pd.DataFrame(training_history)

privacy_df = pd.DataFrame(privacy_history)

final_privacy_df = pd.DataFrame(final_privacy)

training_path = (
    RESULTS_DIR / "adaptive_dp_fedavg_results.csv"
)

privacy_path = (
    RESULTS_DIR / "adaptive_dp_privacy_history.csv"
)

final_privacy_path = (
    RESULTS_DIR / "adaptive_dp_final_privacy.csv"
)

model_path = (
    RESULTS_DIR / "adaptive_dp_fedavg_model.pth"
)

training_df.to_csv(
    training_path,
    index=False,
)

privacy_df.to_csv(
    privacy_path,
    index=False,
)

final_privacy_df.to_csv(
    final_privacy_path,
    index=False,
)

torch.save(
    {
        "model_state_dict": global_state,
        "input_dim": input_dim,
        "feature_columns": feature_columns,
        "seed": SEED,
    },
    model_path,
)


# ============================================================
# 17. FINAL SUMMARY
# ============================================================

final_metrics = evaluate_model(global_state)

print("\n" + "=" * 65)
print("ADAPTIVE DP-FEDAVG COMPLETED")
print("=" * 65)

print(
    f"Final Accuracy  : "
    f"{final_metrics['accuracy']:.4f}"
)

print(
    f"Final Precision : "
    f"{final_metrics['precision']:.4f}"
)

print(
    f"Final Recall    : "
    f"{final_metrics['recall']:.4f}"
)

print(
    f"Final F1-score  : "
    f"{final_metrics['f1']:.4f}"
)

print("\nSaved files:")

print(training_path)
print(privacy_path)
print(final_privacy_path)
print(accountant_history_path)
print(model_path)

print("\nAdaptive federated learning experiment finished.")
