# Adaptive Federated Learning with Differential Privacy

## Project Overview
This project simulates federated learning for customer churn prediction using five clients. Each client trains locally on its own partition of the dataset, and the server aggregates model updates using Federated Averaging (FedAvg).

The project also explores differential privacy through adaptive clipping and noise addition. A Streamlit dashboard displays model performance and privacy results.

## Objectives
- Train a churn prediction model across simulated clients.
- Keep client training data local during federated training.
- Compare federated learning approaches.
- Examine the trade-off between model utility and privacy.
- Visualize training and privacy results in a dashboard.

## Technologies
- Python
- PyTorch
- Opacus
- Pandas and NumPy
- Matplotlib
- Streamlit

## Project Workflow
1. Explore and prepare the Telco Customer Churn dataset.
2. Split the prepared data into five client datasets.
3. Train models locally on each client.
4. Aggregate client model updates at the server.
5. Apply differential privacy during adaptive DP-FedAvg training.
6. Evaluate model performance and record privacy results.
7. Display results through the Streamlit dashboard.

## Run the Dashboard
Activate the project virtual environment, then run:

```powershell
python -m streamlit run .\dashboard\app.py