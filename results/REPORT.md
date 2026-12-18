# Detector comparison

Trained on 2 days of normal traffic, thresholds set on 1 separate normal day for a 0.5% target false positive rate, tested on 3 days with 90 injected incidents across 3 services.

## Point-level (every 10 s sample)

Normal samples in the 5 minutes after an incident are excluded here, because the rolling windows still contain the incident. Incident-level numbers below include everything.

| detector | precision | recall | F1 | FPR | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| static_3sigma | 0.936 | 0.789 | 0.856 | 0.0035 | 0.928 | 0.854 |
| rolling_zscore | 0.514 | 0.080 | 0.139 | 0.0049 | 0.655 | 0.177 |
| isolation_forest | 0.877 | 0.490 | 0.629 | 0.0044 | 0.949 | 0.735 |
| autoencoder | 0.826 | 0.881 | 0.852 | 0.0119 | 0.967 | 0.908 |

## Incident-level (after debouncing: open after 3 anomalous points, close after 12 normal)

| detector | incident recall | median delay (s) | false incidents/day | recall: traffic_spike | recall: latency_degradation | recall: resource_exhaustion | recall: error_burst |
|---|---|---|---|---|---|---|---|
| static_3sigma | 0.89 | 40.0 | 0.7 | 0.57 | 1.00 | 1.00 | 1.00 |
| rolling_zscore | 0.53 | 30.0 | 0.3 | 0.65 | 0.48 | 0.26 | 0.93 |
| isolation_forest | 0.74 | 90.0 | 5.7 | 0.83 | 0.84 | 1.00 | 0.00 |
| autoencoder | 1.00 | 50.0 | 3.3 | 1.00 | 1.00 | 1.00 | 1.00 |
