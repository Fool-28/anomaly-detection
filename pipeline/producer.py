"""Stage 1, ingestion: simulates live services and publishes one metrics event per service per tick.

SPEED is simulated ticks per wall-clock second (each tick is 10 s of service time), so SPEED=1
is 10x real time. Incidents are injected at random so there is something to detect.
"""
from __future__ import annotations

import os
import time

import numpy as np

from anomaly.simulator import DEFAULT_SERVICES, ServiceSimulator, random_incidents

from .bus import TOPIC_RAW, get_bus


def run(speed: float | None = None, incidents_per_hour: float | None = None, seed: int | None = None):
    speed = speed or float(os.environ.get("SPEED", "2"))
    rate = incidents_per_hour or float(os.environ.get("INCIDENTS_PER_HOUR", "3"))
    seed = seed if seed is not None else int(os.environ.get("SEED", str(int(time.time()) % 10_000)))
    bus = get_bus()
    rng = np.random.default_rng(seed)
    horizon = 360 * 24 * 7  # one simulated week of incidents scheduled up front
    sims = [ServiceSimulator(p, seed=seed + i,
                             incidents=random_incidents(horizon, rng, rate_per_day=rate * 24, warmup=60))
            for i, p in enumerate(DEFAULT_SERVICES)]
    print(f"producer: {len(sims)} services at {speed} ticks/s, ~{rate} incidents/hour/service", flush=True)
    period = 1.0 / speed
    nxt = time.monotonic()
    while True:
        for sim in sims:
            ev = sim.step()
            bus.publish(TOPIC_RAW, ev, key=ev["service"])
        bus.flush()
        nxt += period
        time.sleep(max(0.0, nxt - time.monotonic()))


if __name__ == "__main__":
    run()
