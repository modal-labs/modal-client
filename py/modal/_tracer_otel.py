# Copyright Modal Labs 2026
"""Records OpenTelemetry spans onto the trace open where they start, without importing OpenTelemetry for others."""

import functools
import os
import threading
import weakref
from typing import Any

from ._tracer import Trace, _active_trace

try:
    from opentelemetry.sdk.trace import SpanProcessor as _SpanProcessorBase  # type: ignore
except ImportError:
    _SpanProcessorBase = object  # type: ignore

# Held from the tracer's bound for each open span the processor tracks, about what tracking it costs, so spans that
# never end cannot grow without bound.
OPEN_SPAN_BYTES = 256


class SpanProcessor(_SpanProcessorBase):  # type: ignore
    """For `TracerProvider.add_span_processor`. A span that starts inside a recorded trace is recorded on that trace
    when it ends, in any context. Its parent is its OpenTelemetry parent when that parent started inside the same
    trace and was still open, and otherwise the trace's span open where it started.

    Each open span holds a little of the tracer's `max_pending_bytes` until it or its trace ends; a span that finds no
    room counts as dropped, as does one still open when its trace ends.
    """

    def __init__(self) -> None:
        _processors.add(self)
        self._lock = threading.Lock()
        # Weak, so a span that never ends does not keep its trace alive.
        self._traces: weakref.WeakValueDictionary[int, Trace] = weakref.WeakValueDictionary()
        self._parents: weakref.WeakKeyDictionary[Trace, dict[int, str | None]] = weakref.WeakKeyDictionary()

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        trace = _active_trace()
        if trace is None:
            return
        open_span = trace._open_span()
        span_id = span.context.span_id
        parent_span_id = None if span.parent is None else span.parent.span_id
        # Registered before the trace holds bytes for it, so a trace that ends meanwhile can forget it.
        with self._lock:
            parent = None if parent_span_id is None else self._traces.get(parent_span_id)
            self._traces[span_id] = trace
            parent_id = f"{parent_span_id:016x}" if parent is trace else open_span
            self._parents.setdefault(trace, {})[span_id] = parent_id
        # Keyed by processor too, since a provider with two of them reports each span to both.
        if not trace._hold_span((self, span_id), OPEN_SPAN_BYTES, functools.partial(self._forget, span_id)):
            self._forget(span_id)

    def _on_ending(self, span: Any) -> None:
        pass

    def on_end(self, span: Any) -> None:
        popped = self._pop_span(span_id := span.context.span_id)
        if popped is None:
            return
        trace, parent_id = popped
        record_id = f"{span_id:016x}"
        trace._release_span((self, span_id), OPEN_SPAN_BYTES, record_id)
        failed = span.status.status_code.name == "ERROR"
        trace._record_span(
            record_id,
            parent_id,
            "custom",
            span.name,
            span.start_time,
            span.end_time,
            (span.status.description or "error") if failed else None,
            dict(span.attributes or {}),
        )

    def _pop_span(self, span_id: int) -> tuple[Trace, str | None] | None:
        with self._lock:
            if (trace := self._traces.pop(span_id, None)) is None:
                return None
            parents = self._parents.get(trace)
            if parents is None:
                return trace, None
            parent_id = parents.pop(span_id, None)
            if not parents:
                self._parents.pop(trace, None)
            return trace, parent_id

    def _forget(self, span_id: int) -> None:
        self._pop_span(span_id)

    def shutdown(self) -> None:
        pass

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


_processors: "weakref.WeakSet[SpanProcessor]" = weakref.WeakSet()


def _after_fork_in_child() -> None:
    # Another thread of the parent may have held the lock, and the parent's traces are not the child's.
    for processor in list(_processors):
        processor._lock = threading.Lock()
        processor._traces = weakref.WeakValueDictionary()
        processor._parents = weakref.WeakKeyDictionary()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)
