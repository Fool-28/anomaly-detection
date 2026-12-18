"""Stage 3 and 4, anomaly scoring and incident generation.

Loads ALL trained detectors and scores every feature vector against all of
them, so the dashboard can compare models side by side.
"""
from __future__ import annotations

import os
from pathlib import Path

import joblib
import pandas as pd

from anomaly.incidents import IncidentTracker
from anomaly.simulator import METRICS

from .bus import TOPIC_FEATURES, TOPIC_INCIDENTS, TOPIC_SCORES, get_bus

MODELS = Path(__file__).resolve().parent.parent / "models"

MODEL_NAMES = ["autoencoder", "isolation_forest", "static_3sigma", "rolling_zscore"]

# Colours for the dashboard (in the same order as MODEL_NAMES)
MODEL_COLORS = {
    "autoencoder": "#f85149",       # red
    "isolation_forest": "#3fb950",  # green
    "static_3sigma": "#58a6ff",     # blue
    "rolling_zscore": "#d29922",    # yellow/gold
}


def top_metrics(features: dict, k: int = 2) -> list[str]:
    """Which metrics moved the most against their recent baseline."""
    z = {m: abs(features.get(f"{m}_z_30", 0.0)) for m in METRICS}
    return [m for m, v in sorted(z.items(), key=lambda kv: -kv[1])[:k] if v > 2]


def run():
    """Load all models and score every incoming feature vector against each."""
    # Load all model bundles
    bundles = {}
    for name in MODEL_NAMES:
        path = MODELS / f"{name}.joblib"
        if not path.exists():
            print(f"scorer: WARNING {path} not found, skipping", flush=True)
            continue
        bundles[name] = joblib.load(path)
        det = bundles[name]["detector"]
        print(f"scorer: loaded {name}  threshold={det.threshold:.4g}", flush=True)

    if not bundles:
        raise RuntimeError("no model files found in " + str(MODELS))

    # One incident tracker per model (each has different alert patterns)
    trackers = {name: IncidentTracker() for name in bundles}

    bus = get_bus()
    cols = next(iter(bundles.values()))["columns"]  # same columns for all

    for _, msg in bus.subscribe([TOPIC_FEATURES], group="scorer"):
        X = pd.DataFrame([[msg["features"][c] for c in cols]], columns=cols)
        svc = pd.Series([msg["service"]])

        scores = {}
        thresholds = {}
        anomalies = {}
        top_metrics_by_model = {}

        for name, bundle in bundles.items():
            det = bundle["detector"]
            score = float(det.score(X, svc)[0])
            flag = score > det.threshold
            scores[name] = score
            thresholds[name] = float(det.threshold)
            anomalies[name] = flag
            top_metrics_by_model[name] = top_metrics(msg["features"]) if flag else []

        # Publish one combined score message with all model results
        bus.publish(TOPIC_SCORES, {
            "service": msg["service"],
            "ts": msg["ts"],
            "raw": msg["raw"],
            "scores": scores,
            "thresholds": thresholds,
            "anomalies": anomalies,
            "top_metrics": top_metrics_by_model,
            "label": msg["label"],
            "scenario": msg["scenario"],
        }, key=msg["service"])

        # Track incidents per model
        for name in bundles:
            for ev in trackers[name].update(
                msg["service"], msg["ts"], anomalies[name],
                scores[name] / thresholds[name], top_metrics_by_model[name]
            ):
                ev["model"] = name
                ev["color"] = MODEL_COLORS.get(name, "#fff")
                bus.publish(TOPIC_INCIDENTS, ev, key=msg["service"])
                if ev["event"] != "updated":
                    print(f"incident {ev['event']}: #{ev['id']} "
                          f"{ev['service']} [{name}] at ts={msg['ts']}", flush=True)


if __name__ == "__main__":
    run()
