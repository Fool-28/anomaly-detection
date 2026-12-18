"""Stage 2, feature extraction: raw metrics in, feature vectors out (same code as offline training)."""
from __future__ import annotations

from anomaly.features import StreamingFeatureExtractor
from anomaly.simulator import METRICS

from .bus import TOPIC_FEATURES, TOPIC_RAW, get_bus


def run():
    bus = get_bus()
    fx = StreamingFeatureExtractor()
    print("feature service: consuming", TOPIC_RAW, flush=True)
    for _, ev in bus.subscribe([TOPIC_RAW], group="feature-service"):
        row = fx.update(ev)
        if row is None:
            continue
        msg = {"service": ev["service"], "ts": ev["ts"],
               "raw": {m: ev[m] for m in METRICS},
               "label": ev.get("label", 0), "scenario": ev.get("scenario", ""),
               "features": {k: float(v) for k, v in row.items()
                            if k not in ("service", "t", "ts", "label", "scenario")}}
        bus.publish(TOPIC_FEATURES, msg, key=ev["service"])


if __name__ == "__main__":
    run()
