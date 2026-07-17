"""Structured logging and in-process metrics.

Kept dependency-free on purpose: Prometheus/OTel would be the right call for a real
deployment, but this is a thesis demo that must run from a clone with no sidecars.
The exposed shape is Prometheus-compatible so swapping in a real client later is a
find-and-replace, not a redesign.

What is tracked is chosen to answer the questions this system will actually be asked:
how often does the gate reject, how often does the model abstain, what is the latency
of each stage, and -- the one that matters for a medical demo -- what is the observed
distribution of predictions, so drift away from the training prior is visible.
"""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock


class JsonFormatter(logging.Formatter):
    """One JSON object per line: greppable by humans, parseable by machines."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if hasattr(record, "extra_fields"):
            payload.update(record.extra_fields)  # type: ignore[attr-defined]
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def setup_logging(level: str = "INFO") -> logging.Logger:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
    return logging.getLogger("dermai")


def log_event(logger: logging.Logger, msg: str, **fields) -> None:
    logger.info(msg, extra={"extra_fields": fields})


@dataclass
class Metrics:
    """Counters, latency histograms, and a rolling window of recent predictions."""

    counters: Counter = field(default_factory=Counter)
    latencies: dict[str, deque] = field(default_factory=dict)
    predictions: Counter = field(default_factory=Counter)
    recent: deque = field(default_factory=lambda: deque(maxlen=200))
    _lock: Lock = field(default_factory=Lock)

    def inc(self, name: str, n: int = 1) -> None:
        with self._lock:
            self.counters[name] += n

    def observe(self, name: str, seconds: float) -> None:
        with self._lock:
            self.latencies.setdefault(name, deque(maxlen=1000)).append(seconds)

    def record_prediction(self, label: str, prob: float, urgency: str | None) -> None:
        with self._lock:
            self.predictions[label] += 1
            self.recent.append(
                {"label": label, "prob": round(prob, 4), "urgency": urgency, "ts": time.time()}
            )

    def quantile(self, name: str, q: float) -> float | None:
        with self._lock:
            vals = sorted(self.latencies.get(name, []))
        if not vals:
            return None
        # Nearest-rank; exact interpolation is meaningless at these sample sizes.
        return vals[min(int(q * len(vals)), len(vals) - 1)]

    def snapshot(self) -> dict:
        with self._lock:
            counters = dict(self.counters)
            predictions = dict(self.predictions)
            recent = list(self.recent)
        lat = {
            name: {
                "count": len(self.latencies[name]),
                "p50": self.quantile(name, 0.50),
                "p95": self.quantile(name, 0.95),
                "p99": self.quantile(name, 0.99),
            }
            for name in self.latencies
        }
        total = counters.get("requests_total", 0)
        return {
            "counters": counters,
            "latency_seconds": lat,
            "predictions": predictions,
            "recent": recent,
            "rates": {
                # These three are the health of the product, not of the process.
                "gate_reject_rate": _safe_div(counters.get("gate_rejected", 0), total),
                "abstain_rate": _safe_div(counters.get("abstained", 0), total),
                "error_rate": _safe_div(counters.get("errors", 0), total),
            },
        }

    def prometheus(self) -> str:
        snap = self.snapshot()
        lines: list[str] = []
        for name, value in snap["counters"].items():
            lines.append(f"# TYPE dermai_{name} counter")
            lines.append(f"dermai_{name} {value}")
        for name, stats in snap["latency_seconds"].items():
            safe = name.replace("-", "_")
            for q in ("p50", "p95", "p99"):
                if stats[q] is not None:
                    lines.append(
                        f'dermai_latency_seconds{{stage="{safe}",quantile="{q}"}} {stats[q]:.6f}'
                    )
        for label, n in snap["predictions"].items():
            safe = label.replace('"', "")
            lines.append(f'dermai_predictions_total{{label="{safe}"}} {n}')
        return "\n".join(lines) + "\n"


def _safe_div(a: float, b: float) -> float:
    return round(a / b, 4) if b else 0.0


METRICS = Metrics()


@contextmanager
def timed(stage: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        METRICS.observe(stage, time.perf_counter() - start)


def request_id() -> str:
    return uuid.uuid4().hex[:12]
