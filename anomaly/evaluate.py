"""Train every detector on normal traffic, calibrate thresholds on separate normal traffic,
then score a held-out period with injected incidents.

    python -m anomaly.evaluate            # writes results/ and models/
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .detectors import ALL_DETECTORS
from .features import LONG, build_features, feature_columns
from .incidents import IncidentTracker
from .simulator import SCENARIOS, TICK_SECONDS, TICKS_PER_DAY, generate

ROOT = Path(__file__).resolve().parent.parent
# Rolling features look back 5 minutes, so the first 5 minutes after an incident still "remember" it.
# Those points are neither clearly normal nor anomalous and are left out of point-level scoring.
RECOVERY_TICKS = LONG


def recovery_mask(test: pd.DataFrame) -> np.ndarray:
    """True for normal points that fall within RECOVERY_TICKS after an anomalous point (same service)."""
    mask = np.zeros(len(test), dtype=bool)
    for _, g in test.groupby("service"):
        lab = g["label"].to_numpy()
        last = -10**9
        for k, (idx, l) in enumerate(zip(g.index, lab)):
            if l:
                last = k
            elif k - last <= RECOVERY_TICKS:
                mask[idx] = True
    return mask


def point_metrics(y: np.ndarray, pred: np.ndarray, score: np.ndarray) -> dict:
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "fpr": fp / (fp + tn) if fp + tn else 0.0,
            "roc_auc": float(roc_auc_score(y, score)), "pr_auc": float(average_precision_score(y, score))}


def event_metrics(test: pd.DataFrame, pred: np.ndarray, truth: list[dict], days: float) -> dict:
    """Run the same incident debouncing as the live pipeline and compare against true incidents."""
    tracker = IncidentTracker()
    opened = []
    for svc, ts, p in zip(test["service"], test["ts"], pred):
        for ev in tracker.update(svc, int(ts), bool(p)):
            if ev["event"] == "opened":
                opened.append((svc, ev["start_ts"]))
    windows = [(t["service"], t["start"] * TICK_SECONDS, (t["start"] + t["duration"]) * TICK_SECONDS, t["scenario"])
               for t in truth]
    # an alert counts for an incident if it opens during it or within the recovery window after it
    grace = RECOVERY_TICKS * TICK_SECONDS
    detected, delays, per_scn = set(), [], {s: [0, 0] for s in SCENARIOS}
    for i, (svc, a, b, scn) in enumerate(windows):
        hits = [ts for s, ts in opened if s == svc and a <= ts <= b + grace]
        per_scn[scn][1] += 1
        if hits:
            detected.add(i); per_scn[scn][0] += 1
            delays.append(min(hits) - a)
    false_alarms = sum(1 for s, ts in opened
                       if not any(s == svc and a <= ts <= b + grace for svc, a, b, _ in windows))
    return {"incident_recall": len(detected) / max(1, len(windows)),
            "median_detection_delay_s": float(np.median(delays)) if delays else None,
            "false_incidents_per_day": false_alarms / days,
            "alerts_opened": len(opened),
            "recall_by_scenario": {s: (d / n if n else None) for s, (d, n) in per_scn.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-days", type=float, default=2)
    ap.add_argument("--test-days", type=float, default=3)
    ap.add_argument("--target-fpr", type=float, default=0.005)
    args = ap.parse_args()

    t0 = time.time()
    train_raw, _ = generate(int(args.train_days * TICKS_PER_DAY), seed=1, with_incidents=False)
    calib_raw, _ = generate(int(1 * TICKS_PER_DAY), seed=2, with_incidents=False)
    test_raw, truth = generate(int(args.test_days * TICKS_PER_DAY), seed=3, with_incidents=True)
    train, calib, test = (build_features(d) for d in (train_raw, calib_raw, test_raw))
    cols = feature_columns(train)
    print(f"data: train={len(train)} calib={len(calib)} test={len(test)} rows, {len(cols)} features, "
          f"{len(truth)} incidents, anomalous points={test['label'].mean():.1%} ({time.time() - t0:.1f}s)")

    (ROOT / "results").mkdir(exist_ok=True); (ROOT / "models").mkdir(exist_ok=True)
    recovery = recovery_mask(test)
    results, scores = {}, {"service": test["service"], "ts": test["ts"], "label": test["label"], "scenario": test["scenario"]}
    for cls in ALL_DETECTORS:
        det = cls()
        t1 = time.time()
        det.fit(train[cols], train["service"])
        det.calibrate(calib[cols], calib["service"], args.target_fpr)
        s = det.score(test[cols], test["service"])
        pred = (s > det.threshold).astype(int)
        keep = ~recovery
        r = {**point_metrics(test["label"].to_numpy()[keep], pred[keep], s[keep]),
             **event_metrics(test, pred, truth, args.test_days),
             "threshold": det.threshold, "fit_seconds": round(time.time() - t1, 1)}
        results[det.name] = r
        scores[det.name] = s
        joblib.dump({"detector": det, "columns": cols}, ROOT / "models" / f"{det.name}.joblib")
        print(f"{det.name:18s} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} FPR={r['fpr']:.4f} "
              f"PR-AUC={r['pr_auc']:.3f} incident-recall={r['incident_recall']:.2f} "
              f"false-incidents/day={r['false_incidents_per_day']:.1f}")

    (ROOT / "results" / "metrics.json").write_text(json.dumps(results, indent=2))
    (ROOT / "results" / "incidents_truth.json").write_text(json.dumps(truth, indent=2))
    pd.DataFrame(scores).to_csv(ROOT / "results" / "test_scores.csv.gz", index=False)
    write_report(results, args, len(truth))


def write_report(results: dict, args, n_incidents: int):
    names = list(results)
    lines = ["# Detector comparison", "",
             f"Trained on {args.train_days:g} days of normal traffic, thresholds set on 1 separate normal day "
             f"for a {args.target_fpr:.1%} target false positive rate, tested on {args.test_days:g} days with "
             f"{n_incidents} injected incidents across 3 services.", "",
             "## Point-level (every 10 s sample)", "",
             "Normal samples in the 5 minutes after an incident are excluded here, because the rolling "
             "windows still contain the incident. Incident-level numbers below include everything.", "",
             "| detector | precision | recall | F1 | FPR | ROC-AUC | PR-AUC |", "|---|---|---|---|---|---|---|"]
    for n in names:
        r = results[n]
        lines.append(f"| {n} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['fpr']:.4f} "
                     f"| {r['roc_auc']:.3f} | {r['pr_auc']:.3f} |")
    lines += ["", "## Incident-level (after debouncing: open after 3 anomalous points, close after 12 normal)", "",
              "| detector | incident recall | median delay (s) | false incidents/day | " +
              " | ".join(f"recall: {s}" for s in SCENARIOS) + " |",
              "|---|---|---|---|" + "---|" * len(SCENARIOS)]
    for n in names:
        r = results[n]
        d = r["median_detection_delay_s"]
        lines.append(f"| {n} | {r['incident_recall']:.2f} | {d if d is not None else '-'} | "
                     f"{r['false_incidents_per_day']:.1f} | " +
                     " | ".join(f"{r['recall_by_scenario'][s]:.2f}" if r['recall_by_scenario'][s] is not None else "-"
                                for s in SCENARIOS) + " |")
    (ROOT / "results" / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
