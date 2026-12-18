"""Turns a stream of per-point anomaly flags into incidents (debounced open/close)."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class OpenIncident:
    id: int
    service: str
    start_ts: int
    last_anomalous_ts: int
    peak_score: float
    top_metrics: list[str] = field(default_factory=list)
    points: int = 0


class IncidentTracker:
    """Opens an incident after `open_after` consecutive anomalous points and closes it after
    `close_after` consecutive normal ones. Debouncing is what keeps single noisy points from paging."""

    def __init__(self, open_after: int = 3, close_after: int = 12, update_every: int = 6):
        self.open_after, self.close_after, self.update_every = open_after, close_after, update_every
        self.streak: dict[str, int] = {}
        self.calm: dict[str, int] = {}
        self.open: dict[str, OpenIncident] = {}
        self._next_id = 1

    def update(self, service: str, ts: int, is_anomaly: bool, score: float = 0.0,
               top_metrics: list[str] | None = None) -> list[dict]:
        """Returns the incident events ("opened" / "updated" / "closed") produced by this point."""
        events = []
        if is_anomaly:
            self.streak[service] = self.streak.get(service, 0) + 1
            self.calm[service] = 0
            inc = self.open.get(service)
            if inc:
                inc.last_anomalous_ts, inc.points = ts, inc.points + 1
                if score > inc.peak_score:
                    inc.peak_score, inc.top_metrics = score, top_metrics or inc.top_metrics
                if inc.points % self.update_every == 0:  # periodic refresh for live views
                    events.append({"event": "updated", **inc.__dict__})
            elif self.streak[service] >= self.open_after:
                inc = OpenIncident(self._next_id, service, ts, ts, score, top_metrics or [], 1)
                self._next_id += 1
                self.open[service] = inc
                events.append({"event": "opened", **inc.__dict__})
        else:
            self.streak[service] = 0
            self.calm[service] = self.calm.get(service, 0) + 1
            inc = self.open.get(service)
            if inc and self.calm[service] >= self.close_after:
                del self.open[service]
                events.append({"event": "closed", "end_ts": inc.last_anomalous_ts, **inc.__dict__})
        return events
