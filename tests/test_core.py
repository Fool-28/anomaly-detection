import numpy as np
import pandas as pd

from anomaly.features import StreamingFeatureExtractor, build_features, feature_columns
from anomaly.incidents import IncidentTracker
from anomaly.simulator import DEFAULT_SERVICES, Incident, ServiceSimulator


def test_injected_incident_is_labelled_and_visible():
    sim = ServiceSimulator(DEFAULT_SERVICES[0], seed=1, incidents=[Incident("error_burst", 100, 30, 1.0)])
    rows = pd.DataFrame([sim.step() for _ in range(200)])
    inside, outside = rows[rows.label == 1], rows[rows.label == 0]
    assert inside.t.min() == 100 and inside.t.max() == 129
    assert inside.error_rate.median() > 10 * outside.error_rate.median()


def test_streaming_features_match_batch():
    sim = ServiceSimulator(DEFAULT_SERVICES[1], seed=2)
    events = [sim.step() for _ in range(150)]
    batch = build_features(pd.DataFrame(events)).set_index("t")
    fx = StreamingFeatureExtractor()
    online = {r["t"]: r for e in events if (r := fx.update(e)) is not None}
    cols = feature_columns(batch.reset_index())
    for t in (120, 149):
        a = batch.loc[t, cols].astype(float).to_numpy()
        b = np.array([online[t][c] for c in cols], dtype=float)
        # only the EMA warm-up differs between a full history and a 90-point buffer
        assert np.allclose(a, b, rtol=0.02, atol=0.02)


def test_incident_tracker_debounces():
    tr = IncidentTracker(open_after=3, close_after=2)
    flags = [1, 0, 1, 1, 1, 1, 0, 0, 1]
    events = [e["event"] for i, f in enumerate(flags) for e in tr.update("svc", i, bool(f), 1.0)]
    assert [e for e in events if e != "updated"] == ["opened", "closed"]
