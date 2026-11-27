# Adaptive Federated Learning with Differential Privacy

## Overview

This project simulates federated learning for customer churn prediction using five simulated clients. Each client trains locally on its own partition of the dataset, and the server aggregates model updates using Federated Averaging (FedAvg).

The project applies adaptive differential privacy mechanisms and records model performance and privacy-accountant results.

## Project Workflow

1. Prepare the Telco Customer Churn dataset.
2. Partition the training data across five simulated clients.
3. Train each client locally.
4. Aggregate client updates at the server.
5. Evaluate the global model over ten federated rounds.
6. Record performance metrics and privacy-accountant outputs.
7. Display results in the Streamlit dashboard.

## Current Experiment

- Simulated clients: 5
- Federated rounds: 10
- Test records: 1,407
- Final accuracy: 71.36%
- Final precision: 47.62%
- Final recall: 77.54%
- Final F1-score: 59.00%
- Reported client epsilon: 4.9875 at delta = 0.00001

## Important Note

This is a software simulation. It does not connect to real independent organizations or devices. The experiment log reports Secure RNG as disabled, so these results are for experimentation and should not be presented as a production privacy audit.

## Run the Dashboard

Activate the project's virtual environment and run:

python -m streamlit run .\dashboard\app.py

Open the local URL displayed in the terminal.
