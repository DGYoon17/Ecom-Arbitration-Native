from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterator

from engine.config import settings


@dataclass
class SpanRecord:
    name: str
    trace_id: str
    started_at: str
    duration_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    output: dict[str, Any] = field(default_factory=dict)


class LocalTraceStore:
    """In-memory ring buffer of recent traces for local inspection & Streamlit display."""

    def __init__(self, max_traces: int = 200) -> None:
        self._traces: dict[str, list[SpanRecord]] = {}
        self._order: list[str] = []
        self._max_traces = max_traces

    def record(self, span: SpanRecord) -> None:
        if span.trace_id not in self._traces:
            self._traces[span.trace_id] = []
            self._order.append(span.trace_id)
            if len(self._order) > self._max_traces:
                evict = self._order.pop(0)
                self._traces.pop(evict, None)
        self._traces[span.trace_id].append(span)

    def get_trace(self, trace_id: str) -> list[dict[str, Any]]:
        spans = self._traces.get(trace_id, [])
        return [
            {
                "name": s.name,
                "started_at": s.started_at,
                "duration_ms": round(s.duration_ms, 2),
                "metadata": s.metadata,
                "output": s.output,
            }
            for s in spans
        ]


local_trace_store = LocalTraceStore()


class TelemetryTracer:
    """Wraps Langfuse & optional OpenTelemetry SDK when enabled; always records spans locally for UI & debugging."""

    def __init__(self, trace_id: str, name: str = "arbitration_workflow") -> None:
        self.trace_id = trace_id
        self.name = name
        self._lf_client = None
        self._otel_tracer = None
        if settings.langfuse_enabled and settings.langfuse_public_key and settings.langfuse_secret_key:
            try:
                from langfuse import Langfuse

                self._lf_client = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                )
            except Exception:
                self._lf_client = None
        if settings.otel_enabled:
            try:
                from opentelemetry import trace as otel_trace

                self._otel_tracer = otel_trace.get_tracer(settings.otel_service_name)
            except Exception:
                self._otel_tracer = None

    @contextmanager
    def span(self, name: str, metadata: dict[str, Any] | None = None) -> Iterator[SpanRecord]:
        rec = SpanRecord(
            name=name,
            trace_id=self.trace_id,
            started_at=datetime.now(timezone.utc).isoformat(),
            metadata=dict(metadata or {}),
        )
        t0 = time.perf_counter()
        otel_cm = self._otel_tracer.start_as_current_span(name) if self._otel_tracer is not None else None
        if otel_cm is not None:
            otel_cm.__enter__()
        try:
            yield rec
        finally:
            rec.duration_ms = (time.perf_counter() - t0) * 1000.0
            local_trace_store.record(rec)
            if otel_cm is not None:
                try:
                    otel_cm.__exit__(None, None, None)
                except Exception:
                    pass
            if self._lf_client is not None:
                try:
                    if hasattr(self._lf_client, "start_as_current_span"):
                        with self._lf_client.start_as_current_span(name=name, metadata=rec.metadata):
                            pass
                except Exception:
                    pass

    def flush(self) -> None:
        if self._lf_client is not None:
            try:
                self._lf_client.flush()
            except Exception:
                pass
