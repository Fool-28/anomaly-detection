# Real-time ML service anomaly detection

[![CI](https://github.com/Fool-28/anomaly-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Fool-28/anomaly-detection/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/Fool-28/anomaly-detection)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](.)

Simulated production metrics for three services, four injected failure types, time-series features,
a comparison of two statistical baselines against Isolation Forest and an autoencoder, and a Kafka
streaming pipeline (ingest, features, scoring, incidents) with a live FastAPI dashboard.

## Layout

| path | what it does |
|---|---|
| `anomaly/simulator.py` | Metrics generator: request rate, p95 latency, CPU, memory, error rate every 10 s. Diurnal traffic, AR noise, GC sawtooth, latency and CPU derived from load. Injects `traffic_spike`, `latency_degradation`, `resource_exhaustion` (memory leak) and `error_burst` with ground-truth labels. |
| `anomaly/features.py` | 46 features: rolling mean/std and z-score over 5 min, 1 min moving average, short/long EMA gap, rate of change (1 tick and 1 min), rolling cross-metric correlations, load-normalised ratios. One function serves batch training and streaming. |
| `anomaly/detectors.py` | `static_3sigma` and `rolling_zscore` baselines, `isolation_forest`, `autoencoder` (bottleneck MLP 46→48→12→48→46, reconstruction error). |
| `anomaly/incidents.py` | Debouncing: open an incident after 3 anomalous points, close after 12 normal ones. |
| `anomaly/evaluate.py` | Trains on normal data, calibrates thresholds, scores a labelled test period, writes `results/` and `models/`. |
| `pipeline/` | Kafka stages: `producer` → `metrics.raw` → `feature_service` → `metrics.features` → `scorer` → `anomaly.scores` + `incidents`. `run_local.py` runs everything in one process without Kafka. |
| `dashboard/` | FastAPI app consuming scores and incidents; serves the live page and a JSON API. |

## Run it

```bash
pip install -r requirements.txt

# 1. train and compare the detectors (about 30 s); writes models/ and results/REPORT.md
python -m anomaly.evaluate

# 2a. whole pipeline in one process, no Kafka needed
python -m pipeline.run_local --speed 5          # open http://localhost:8000

# 2b. or the real thing: Kafka + one container per stage
docker compose up --build                       # open http://localhost:8000
SPEED=20 MODEL=isolation_forest docker compose up --build   # faster sim, different model

pytest tests
```

`--speed` / `SPEED` is simulated 10-second ticks per real second (5 means 50× real time).
The dashboard shows all 4 models side by side — toggle any on/off from the chart.

API: `GET /api/summary`, `GET /api/series/{service}?n=360`, `GET /api/incidents`, `GET /healthz`.

## Results

Trained on 2 days of normal traffic, thresholds set on a separate normal day for a 0.5% false
positive rate, tested on 3 days with 90 injected incidents (full table in
[results/REPORT.md](results/REPORT.md)).

| detector | precision | recall | F1 | FPR | PR-AUC | incident recall | false incidents/day |
|---|---|---|---|---|---|---|---|
| static 3-sigma | 0.936 | 0.789 | 0.856 | 0.0035 | 0.854 | 0.89 | 0.7 |
| rolling z-score | 0.514 | 0.080 | 0.139 | 0.0049 | 0.177 | 0.53 | 0.3 |
| Isolation Forest | 0.877 | 0.490 | 0.629 | 0.0044 | 0.735 | 0.74 | 5.7 |
| autoencoder | 0.826 | 0.881 | 0.852 | 0.0119 | 0.908 | 1.00 | 3.3 |

What the numbers say:

- The **autoencoder** catches every incident type (100% of the 90 incidents, median 50 s to alert) and
  has the best threshold-free score (PR-AUC 0.91). Its cost is a higher false positive rate than
  the 0.5% it was calibrated for, mostly at load levels the 2 training days rarely visited.
- A **static per-metric 3-sigma rule** is a strong baseline: the most precise, with the fewest false
  incidents, but it misses 43% of traffic spikes because a spike at night stays inside the
  normal daytime range.
- **Isolation Forest** misses every error burst: one extreme feature out of 46 does not isolate a point
  quickly, while the autoencoder's reconstruction error picks it up directly.
- A pure **rolling z-score** adapts to sustained problems within minutes (memory leaks, slow latency
  degradation), so it is a poor detector on its own.

## Notes

- The autoencoder is built with scikit-learn's `MLPRegressor` (trained to reproduce its input)
  rather than PyTorch, to keep the install light. Swapping in a PyTorch model only means
  implementing `fit`/`score` in `anomaly/detectors.py`.
- One model serves all services: features are standardised per service first.
- Kafka messages are keyed by service, so each service's events stay ordered within a partition.
- Rerunning `anomaly.evaluate` is deterministic (fixed seeds).
