"""Message bus used by every pipeline stage.

With KAFKA_BOOTSTRAP set (as in docker-compose) stages talk through Kafka topics. Without it,
an in-process bus with the same interface is used, so `python -m pipeline.run_local` runs the
whole pipeline in one process for development.
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
from typing import Iterator

TOPIC_RAW = "metrics.raw"
TOPIC_FEATURES = "metrics.features"
TOPIC_SCORES = "anomaly.scores"
TOPIC_INCIDENTS = "incidents"
ALL_TOPICS = [TOPIC_RAW, TOPIC_FEATURES, TOPIC_SCORES, TOPIC_INCIDENTS]


class MemoryBus:
    def __init__(self):
        self._subs: dict[str, list[queue.Queue]] = {}
        self._lock = threading.Lock()

    def publish(self, topic: str, msg: dict, key: str | None = None):
        with self._lock:
            subs = list(self._subs.get(topic, []))
        for q in subs:
            q.put(msg)

    def flush(self):
        pass

    def subscribe(self, topics: list[str], group: str) -> Iterator[tuple[str, dict]]:
        q: queue.Queue = queue.Queue(maxsize=100_000)
        with self._lock:
            for t in topics:
                self._subs.setdefault(t, []).append(_Tagged(q, t))
        while True:
            yield q.get()


class _Tagged:
    """Wraps a shared queue so one subscriber can listen to several topics and know which one fired."""

    def __init__(self, q: queue.Queue, topic: str):
        self.q, self.topic = q, topic

    def put(self, msg):
        self.q.put((self.topic, msg))


class KafkaBus:
    def __init__(self, bootstrap: str):
        from kafka import KafkaProducer
        from kafka.errors import NoBrokersAvailable

        self.bootstrap = bootstrap
        for attempt in range(60):  # the broker may still be starting
            try:
                self.producer = KafkaProducer(
                    bootstrap_servers=bootstrap, linger_ms=20,
                    key_serializer=lambda k: k.encode() if k else None,
                    value_serializer=lambda v: json.dumps(v).encode())
                break
            except NoBrokersAvailable:
                print(f"waiting for Kafka at {bootstrap} ({attempt})", flush=True)
                time.sleep(2)
        else:
            raise RuntimeError(f"Kafka not reachable at {bootstrap}")

    def publish(self, topic: str, msg: dict, key: str | None = None):
        # keyed by service so a service's events stay ordered within one partition
        self.producer.send(topic, value=msg, key=key)

    def flush(self):
        self.producer.flush()

    def subscribe(self, topics: list[str], group: str) -> Iterator[tuple[str, dict]]:
        from kafka import KafkaConsumer

        consumer = KafkaConsumer(*topics, bootstrap_servers=self.bootstrap, group_id=group,
                                 auto_offset_reset="latest", enable_auto_commit=True,
                                 value_deserializer=lambda b: json.loads(b.decode()))
        for rec in consumer:
            yield rec.topic, rec.value


_bus = None


def get_bus():
    global _bus
    if _bus is None:
        bootstrap = os.environ.get("KAFKA_BOOTSTRAP")
        _bus = KafkaBus(bootstrap) if bootstrap else MemoryBus()
    return _bus
