"""Simulated production metrics for a few services, with injectable failure scenarios.

Each tick is one 10-second scrape of five metrics: request_rate (req/s), latency_ms (p95),
cpu_pct, memory_pct and error_rate (fraction of requests failing). Normal behaviour follows a
diurnal traffic curve, and latency/CPU are derived from load, so a traffic spike drags them
along the way it would in a real service. Anomalies are injected as scenarios with ground-truth
labels so detectors can be scored.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd

TICK_SECONDS = 10
TICKS_PER_DAY = 86400 // TICK_SECONDS
METRICS = ["request_rate", "latency_ms", "cpu_pct", "memory_pct", "error_rate"]
SCENARIOS = ["traffic_spike", "latency_degradation", "resource_exhaustion", "error_burst"]


@dataclass
class ServiceProfile:
    name: str
    base_rps: float
    capacity_rps: float
    base_latency_ms: float
    base_memory_pct: float
    base_error_rate: float = 0.002


DEFAULT_SERVICES = [
    ServiceProfile("checkout", base_rps=120, capacity_rps=400, base_latency_ms=180, base_memory_pct=55),
    ServiceProfile("search", base_rps=600, capacity_rps=1800, base_latency_ms=90, base_memory_pct=62),
    ServiceProfile("auth", base_rps=300, capacity_rps=1200, base_latency_ms=40, base_memory_pct=40, base_error_rate=0.004),
]


@dataclass
class Incident:
    scenario: str
    start: int
    duration: int
    intensity: float  # 0..1, scales how strong the anomaly is

    def envelope(self, t: int) -> float:
        """0..1 shape of the anomaly over its lifetime: fast ramp in, plateau, ramp out."""
        k = t - self.start
        if k < 0 or k >= self.duration:
            return 0.0
        ramp = max(2, self.duration // 6)
        if self.scenario == "resource_exhaustion":  # slow leak building up, then a quick recovery (restart)
            return min(1.0, (k + 1) / (self.duration * 0.85))
        return min(1.0, (k + 1) / ramp, (self.duration - k) / ramp)


class ServiceSimulator:
    """Generates one service's metrics tick by tick (usable both in batch and streaming)."""

    def __init__(self, profile: ServiceProfile, seed: int = 0, incidents: list[Incident] | None = None):
        self.p = profile
        self.rng = np.random.default_rng(seed)
        self.incidents = sorted(incidents or [], key=lambda i: i.start)
        self.t = 0
        self.phase = self.rng.uniform(0, 2 * np.pi)
        self._load_noise = 0.0  # AR(1) noise so traffic wanders realistically
        self._mem_drift = 0.0

    def active(self, t: int) -> list[tuple[Incident, float]]:
        return [(i, i.envelope(t)) for i in self.incidents if i.start <= t < i.start + i.duration]

    def step(self) -> dict:
        p, rng, t = self.p, self.rng, self.t
        day_frac = (t % TICKS_PER_DAY) / TICKS_PER_DAY
        diurnal = 1.0 + 0.45 * np.sin(2 * np.pi * day_frac + self.phase) + 0.12 * np.sin(4 * np.pi * day_frac)
        self._load_noise = 0.97 * self._load_noise + rng.normal(0, 0.02)
        rps = p.base_rps * diurnal * (1 + self._load_noise) * rng.lognormal(0, 0.04)

        lat_mult, cpu_add, mem_add, err_add = 1.0, 0.0, 0.0, 0.0
        label, scenario = 0, ""
        for inc, e in self.active(t):
            if e <= 0:
                continue
            label, scenario = 1, inc.scenario
            s = inc.intensity
            if inc.scenario == "traffic_spike":
                rps *= 1 + e * (0.4 + 1.6 * s)
            elif inc.scenario == "latency_degradation":
                lat_mult *= 1 + e * (0.3 + 1.5 * s)
                err_add += e * 0.004 * s
            elif inc.scenario == "resource_exhaustion":
                mem_add += e * (95 - p.base_memory_pct) * (0.45 + 0.55 * s)
                cpu_add += e * (8 + 25 * s)
            elif inc.scenario == "error_burst":
                err_add += e * (0.008 + 0.08 * s)

        util = rps / p.capacity_rps
        memory = p.base_memory_pct + 4 * ((t % 360) / 360) + mem_add + rng.normal(0, 0.8)  # GC sawtooth
        memory = float(np.clip(memory, 5, 99.5))
        mem_pressure = max(0.0, memory - 85) / 15  # swapping/GC thrash once memory is high
        cpu = 8 + 70 * util + cpu_add + 25 * mem_pressure + rng.normal(0, 2.0)
        cpu = float(np.clip(cpu, 1, 100))
        queueing = 1 + 0.6 * util ** 3 / max(1e-3, 1 - min(util, 0.97)) + 3 * mem_pressure ** 2
        latency = p.base_latency_ms * queueing * lat_mult * rng.lognormal(0, 0.06)
        overload_err = max(0.0, util - 0.9) * 0.5 + 0.08 * mem_pressure ** 2
        err = p.base_error_rate * rng.lognormal(0, 0.35) + overload_err + err_add
        err = float(np.clip(err, 0, 1))

        self.t += 1
        return {
            "service": p.name, "t": t, "ts": t * TICK_SECONDS,
            "request_rate": round(float(rps), 3), "latency_ms": round(float(latency), 3),
            "cpu_pct": round(cpu, 3), "memory_pct": round(memory, 3), "error_rate": round(err, 6),
            "label": label, "scenario": scenario,
        }


def random_incidents(n_ticks: int, rng: np.random.Generator, rate_per_day: float = 10,
                     warmup: int = 120) -> list[Incident]:
    """Non-overlapping incidents of random type, 2-15 minutes long, with random intensity."""
    n = max(1, int(round(rate_per_day * n_ticks / TICKS_PER_DAY)))
    incidents, t = [], warmup
    gap_mean = (n_ticks - warmup) / n
    for _ in range(n):
        t += int(rng.uniform(0.4, 1.0) * gap_mean)
        dur = int(rng.integers(12, 91))
        if t + dur >= n_ticks:
            break
        incidents.append(Incident(str(rng.choice(SCENARIOS)), t, dur, float(rng.uniform(0.0, 1.0))))
        t += dur
    return incidents


def generate(n_ticks: int, seed: int, with_incidents: bool,
             services: list[ServiceProfile] = DEFAULT_SERVICES) -> tuple[pd.DataFrame, list[dict]]:
    """Batch dataset for all services. Returns (metrics, incident list)."""
    rng = np.random.default_rng(seed)
    frames, incident_log = [], []
    for i, prof in enumerate(services):
        incs = random_incidents(n_ticks, rng) if with_incidents else []
        sim = ServiceSimulator(prof, seed=seed * 100 + i, incidents=incs)
        frames.append(pd.DataFrame([sim.step() for _ in range(n_ticks)]))
        incident_log += [{"service": prof.name, **inc.__dict__} for inc in incs]
    return pd.concat(frames, ignore_index=True), incident_log
