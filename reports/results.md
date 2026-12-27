# Results

Summary of the JSON files in this folder. Errors are in flight cycles.

## Within each subset (per-condition scaling)

| Subset | Conditions | Test engines | LightGBM RMSE | LSTM RMSE | LSTM RMSE, true RUL | LightGBM NASA/engine | LSTM NASA/engine |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FD001 | 1 | 100 | 15.88 | 14.40 ± 0.23 | 15.79 | 6.75 | 4.20 |
| FD002 | 6 | 259 | 15.78 | 14.29 ± 0.26 | 26.76 | 68.38 | 33.54 |
| FD003 | 1 | 100 | 17.37 | 14.65 ± 0.59 | 16.05 | 11.46 | 7.52 |
| FD004 | 6 | 248 | 18.01 | 14.52 ± 0.44 | 26.95 | 26.41 | 21.13 |

RMSE is against the true RUL capped at 125 unless marked. LSTM figures are the mean over 3 seeds, ± one standard deviation.

## Global against per-condition scaling

| Subset | LightGBM, global | LightGBM, per condition | LSTM, global | LSTM, per condition |
| --- | --- | --- | --- | --- |
| FD002 | 17.31 | 15.78 | 16.25 ± 0.39 | 14.29 ± 0.26 |
| FD004 | 19.63 | 18.01 | 19.28 ± 0.04 | 14.52 ± 0.44 |

## Train on one subset, test on another

Rows are the training subset, columns the test subset. LSTM test RMSE (capped), mean over seeds, no retraining; target sensors are scaled with the source subset's statistics.

| Trained on | FD001 | FD002 | FD003 | FD004 |
| --- | --- | --- | --- | --- |
| FD001 | 14.4 | 42.4 | 39.9 | 46.2 |
| FD002 | 15.5 | 14.3 | 34.2 | 30.9 |
| FD003 | 15.2 | 49.0 | 14.6 | 47.9 |
| FD004 | 16.4 | 14.8 | 14.3 | 14.5 |

## Health monitor

Distance from each engine's own baseline (its first 20 cycles). An alarm needs 5 cycles in a row above the threshold. Lead time and early alarms are measured on held-out validation engines that run to failure; AUROC is measured on the test engines at their last observed cycle. An early alarm is one that fires with 125 or more cycles left.

| Subset | Reference | Engines alarmed before failure | Median lead (cycles) | 10th pct lead | Early alarms | AUROC, RUL ≤ 30 | AUROC, RUL ≤ 50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FD001 | own baseline | 100% | 76.5 | 46 | 5% | 0.967 | 0.971 |
| FD001 | fleet mean | 50% | 28.0 | 14 | 0% | 0.932 | 0.949 |
| FD002 | own baseline | 100% | 64.5 | 42 | 2% | 0.985 | 0.967 |
| FD002 | fleet mean | 46% | 16.0 | 4 | 0% | 0.950 | 0.942 |
| FD003 | own baseline | 100% | 72.0 | 44 | 0% | 0.974 | 0.948 |
| FD003 | fleet mean | 90% | 21.0 | 4 | 0% | 0.952 | 0.922 |
| FD004 | own baseline | 100% | 70.0 | 45 | 10% | 0.965 | 0.984 |
| FD004 | fleet mean | 76% | 24.0 | 11 | 4% | 0.928 | 0.944 |
