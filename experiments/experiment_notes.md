# Experiment Notes

## Experiment

Adaptive Privacy-Preserving Federated Learning

## Setup

- Dataset: Telco Customer Churn
- Simulated clients: 5
- Federated rounds: 10
- Device reported by run: CPU
- Test records: 1,407

## Final Metrics

| Metric    | Result |
| --------- | -----: |
| Accuracy  | 71.36% |
| Precision | 47.62% |
| Recall    | 77.54% |
| F1-score  | 59.00% |

## Privacy Report

The run reported epsilon = 4.9875 and delta = 0.00001 for each client. See the CSV reports in the privacy folder for the recorded accountant history.

## Warnings / Limitations

- Secure RNG was disabled in this experiment; the log recommends enabling it for a final production-oriented run.
- A PyTorch backward-hook warning appeared during training.
- These are simulation results, not a formal privacy audit or a deployment evaluation.

## Output Files

- results/adaptive_dp_fedavg_results.csv
- results/adaptive_dp_final_privacy.csv
- results/adaptive_dp_privacy_history.csv
- results/adaptive_dp_accountant_history.csv
- models/adaptive_dp_fedavg_model.pth
