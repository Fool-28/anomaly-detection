"""Runs the whole pipeline in one process (in-memory bus, no Kafka) plus the dashboard.

    python -m pipeline.run_local --speed 5        then open http://localhost:8000
"""
from __future__ import annotations

import argparse
import os
import threading
import time

import uvicorn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=5, help="simulated 10 s ticks per wall-clock second")
    ap.add_argument("--incidents-per-hour", type=float, default=3)
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    os.environ.pop("KAFKA_BOOTSTRAP", None)

    from dashboard.app import app
    from pipeline import feature_service, producer, scorer

    # consumers first, so nothing the producer publishes is missed
    threading.Thread(target=scorer.run, daemon=True).start()
    threading.Thread(target=feature_service.run, daemon=True).start()

    def start_producer():
        time.sleep(1.5)
        producer.run(speed=args.speed, incidents_per_hour=args.incidents_per_hour)

    threading.Thread(target=start_producer, daemon=True).start()
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
