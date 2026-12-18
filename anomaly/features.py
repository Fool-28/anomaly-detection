"""Time-series features describing a service's recent behaviour.

The same function is used offline (on a whole history) and online (on a short trailing buffer,
taking the last row), so training and streaming features are identical by construction.
Rolling statistics use the trailing window *excluding* the current point, so a sudden jump
shows up as a large deviation instead of being absorbed into its own baseline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .simulator import METRICS

SHORT, LONG = 6, 30  # 1 minute and 5 minutes at 10 s ticks
WARMUP = LONG + 2    # rows needed before features are defined
CORR_PAIRS = [("request_rate", "latency_ms"), ("request_rate", "cpu_pct"),
              ("latency_ms", "error_rate"), ("cpu_pct", "memory_pct")]


def _service_features(g: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=g.index)
    for m in METRICS:
        x = g[m].astype(float)
        if m == "error_rate":
            x = np.log10(x + 1e-4)  # error rates are heavy-tailed; log keeps bursts comparable
        prev = x.shift(1)
        mean_l = prev.rolling(LONG).mean()
        std_l = prev.rolling(LONG).std().clip(lower=1e-6)
        out[f"{m}"] = x
        out[f"{m}_mean_{LONG}"] = mean_l
        out[f"{m}_std_{LONG}"] = std_l
        out[f"{m}_z_{LONG}"] = ((x - mean_l) / std_l).clip(-50, 50)
        out[f"{m}_ma_{SHORT}"] = x.rolling(SHORT).mean()
        out[f"{m}_ema_gap"] = x.ewm(span=SHORT, adjust=False).mean() - x.ewm(span=LONG, adjust=False).mean()
        out[f"{m}_roc_1"] = x.diff(1)
        out[f"{m}_roc_{SHORT}"] = x.diff(SHORT)
    for a, b in CORR_PAIRS:
        out[f"corr_{a}__{b}"] = g[a].rolling(LONG).corr(g[b]).fillna(0.0).clip(-1, 1)
    # load-normalised ratios: cost per request should be stable when healthy
    out["cpu_per_krps"] = g["cpu_pct"] / (g["request_rate"] / 1000 + 1e-3)
    out["latency_per_util"] = g["latency_ms"] / (g["cpu_pct"] + 1)
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features for every row of a multi-service frame; rows still in warm-up are dropped."""
    parts = []
    for _, g in df.sort_values(["service", "t"]).groupby("service", sort=False):
        f = _service_features(g)
        keep = ["service", "t", "ts"] + [c for c in ("label", "scenario") if c in g]
        parts.append(pd.concat([g[keep], f], axis=1).iloc[WARMUP:])
    return pd.concat(parts).replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ("service", "t", "ts", "label", "scenario")]


class StreamingFeatureExtractor:
    """Keeps a per-service trailing buffer and emits the newest feature row for each metric event."""

    def __init__(self, buffer: int = LONG * 3):
        self.buffer = buffer
        self.rows: dict[str, list[dict]] = {}

    def update(self, event: dict) -> dict | None:
        buf = self.rows.setdefault(event["service"], [])
        buf.append(event)
        if len(buf) > self.buffer:
            del buf[0]
        if len(buf) <= WARMUP:
            return None
        feats = build_features(pd.DataFrame(buf))
        if feats.empty:
            return None
        return feats.iloc[-1].to_dict()
