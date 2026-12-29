from __future__ import annotations

import threading
from collections import defaultdict
from typing import Any


class MetricsRegistry:
    """
    Lightweight native Prometheus-compatible metrics collector (zero external daemon required):
    Tracks counters, latency samples (P50/P95), model failure/fallback rate, HITL escalation rate,
    estimated token cost, and renders standard Prometheus text exposition format on /metrics.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = defaultdict(float)
        self._latencies: dict[str, list[float]] = defaultdict(list)

    def inc(self, name: str, value: float = 1.0, labels: dict[str, str] | None = None) -> None:
        label_key = tuple(sorted((labels or {}).items()))
        with self._lock:
            self._counters[(name, label_key)] += float(value)

    def observe_latency(self, name: str, duration_ms: float) -> None:
        with self._lock:
            bucket = self._latencies[name]
            bucket.append(float(duration_ms))
            if len(bucket) > 2000:
                del bucket[:1000]

    def summary(self) -> dict[str, Any]:
        with self._lock:
            counters = {
                f"{name}{{{','.join(f'{k}={v}' for k, v in lbls)}}}" if lbls else name: round(val, 6)
                for (name, lbls), val in self._counters.items()
            }
            lat_stats: dict[str, dict[str, float]] = {}
            for name, vals in self._latencies.items():
                if not vals:
                    continue
                s = sorted(vals)
                p50 = s[int(0.50 * (len(s) - 1))]
                p95 = s[int(0.95 * (len(s) - 1))]
                lat_stats[name] = {
                    "count": len(s),
                    "avg_ms": round(sum(s) / len(s), 2),
                    "p50_ms": round(p50, 2),
                    "p95_ms": round(p95, 2),
                }
        return {"counters": counters, "latencies": lat_stats}

    def render_prometheus_text(self) -> str:
        lines: list[str] = []
        with self._lock:
            emitted_help: set[str] = set()
            for (name, lbls), val in sorted(self._counters.items()):
                if name not in emitted_help:
                    lines.append(f"# TYPE {name} counter")
                    emitted_help.add(name)
                if lbls:
                    lbl_str = ",".join(f'{k}="{v}"' for k, v in lbls)
                    lines.append(f"{name}{{{lbl_str}}} {val}")
                else:
                    lines.append(f"{name} {val}")
            for name, vals in sorted(self._latencies.items()):
                if not vals:
                    continue
                s = sorted(vals)
                p95 = s[int(0.95 * (len(s) - 1))]
                lines.append(f"# TYPE {name}_p95_ms gauge")
                lines.append(f"{name}_p95_ms {round(p95, 3)}")
                lines.append(f"# TYPE {name}_count counter")
                lines.append(f"{name}_count {len(s)}")
        return "\n".join(lines) + "\n"


metrics_registry = MetricsRegistry()
