"""FastAPI dashboard: consumes anomaly scores and incidents and serves them to a live web page.

Shows all 4 model scores side by side for comparison.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from pipeline.bus import TOPIC_INCIDENTS, TOPIC_SCORES, get_bus

STATIC = Path(__file__).resolve().parent / "static"
HISTORY = 720  # points per service kept in memory (2 simulated hours)

MODEL_NAMES = ["autoencoder", "isolation_forest", "static_3sigma", "rolling_zscore"]
MODEL_COLORS = ["#f85149", "#3fb950", "#58a6ff", "#d29922"]


class Store:
    def __init__(self):
        self.lock = threading.Lock()
        self.series: dict[str, deque] = {}
        self.incidents: dict[int, dict] = {}
        self.received = 0
        self.started = time.time()
        # Confusion matrix per model
        self.confusion: dict[str, dict] = {
            name: {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
            for name in MODEL_NAMES
        }

    def add_score(self, m: dict):
        with self.lock:
            self.series.setdefault(m["service"], deque(maxlen=HISTORY)).append(m)
            self.received += 1
            # Update confusion per model
            label = bool(m.get("label", 0))
            for name in MODEL_NAMES:
                if name in m.get("anomalies", {}):
                    pred = m["anomalies"][name]
                    key = ("t" if pred == label else "f") + ("p" if pred else "n")
                    self.confusion[name][key] += 1

    def add_incident(self, ev: dict):
        with self.lock:
            inc = self.incidents.setdefault(ev["id"], {})
            inc.update({k: v for k, v in ev.items() if k != "event"})
            inc["status"] = "resolved" if ev["event"] == "closed" else "open"
            # Carry model info
            if "model" not in inc and ev.get("model"):
                inc["model"] = ev["model"]
            if len(self.incidents) > 200:
                del self.incidents[min(self.incidents)]


store = Store()


def consume():
    for topic, msg in get_bus().subscribe([TOPIC_SCORES, TOPIC_INCIDENTS], group="dashboard"):
        if topic == TOPIC_SCORES:
            store.add_score(msg)
        else:
            store.add_incident(msg)


@asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=consume, daemon=True, name="dashboard-consumer").start()
    yield


app = FastAPI(title="Service anomaly detection", lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/summary")
def summary():
    with store.lock:
        latest = {s: d[-1] for s, d in store.series.items() if d}

        # Per-model precision/recall
        model_stats = {}
        for name in MODEL_NAMES:
            c = store.confusion.get(name, {})
            tp, fp, fn = c.get("tp", 0), c.get("fp", 0), c.get("fn", 0)
            prec = tp / (tp + fp) if tp + fp > 0 else None
            rec = tp / (tp + fn) if tp + fn > 0 else None
            model_stats[name] = {"precision": prec, "recall": rec, **c}

        return {
            "events": store.received,
            "events_per_sec": store.received / max(1.0, time.time() - store.started),
            "services": sorted(store.series),
            "open_incidents": sum(1 for i in store.incidents.values() if i["status"] == "open"),
            "total_incidents": len(store.incidents),
            "models": model_stats,
            "latest": {
                s: {
                    "scores": m.get("scores", {}),
                    "anomalies": m.get("anomalies", {}),
                }
                for s, m in latest.items()
            }
        }


@app.get("/api/series/{service}")
def series(service: str, n: int = HISTORY):
    with store.lock:
        if service not in store.series:
            raise HTTPException(404, f"unknown service {service}")
        pts = list(store.series[service])[-n:]
    return [
        {
            "ts": p["ts"],
            "scores": p.get("scores", {}),
            "thresholds": p.get("thresholds", {}),
            "anomalies": p.get("anomalies", {}),
            "top_metrics": p.get("top_metrics", {}),
            "label": p.get("label", 0),
            "scenario": p.get("scenario", ""),
            "raw": p.get("raw", {}),
        }
        for p in pts
    ]


@app.get("/api/incidents")
def incidents(limit: int = 50):
    with store.lock:
        items = sorted(store.incidents.values(), key=lambda i: -i["id"])[:limit]
    return items


@app.get("/healthz")
def healthz():
    return {"ok": True}
