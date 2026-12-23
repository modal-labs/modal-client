# Copyright Modal Labs 2026
"""Records OpenTelemetry spans onto the trace open where they start, without importing OpenTelemetry for others."""

import collections
import functools
import os
import threading
import weakref
from typing import Any

from ._tracer import SpanKind, Trace, _active_trace, _suppressed

try:
    from opentelemetry.sdk.trace import SpanProcessor as _SpanProcessorBase  # type: ignore
except ImportError:
    _SpanProcessorBase = object  # type: ignore

# Held from the tracer's bound for each open span the processor tracks, about what tracking it costs, so spans that
# never end cannot grow without bound.
OPEN_SPAN_BYTES = 256
# Bounds ended span ids retained for explicit-parent lookup across long-lived traces.
MAX_SEEN_SPANS = 4096
_GEN_AI_KINDS: dict[str, SpanKind] = {
    "chat": "llm",
    "text_completion": "llm",
    "generate_content": "llm",
    "embeddings": "llm",
    "execute_tool": "tool",
    "invoke_agent": "agent",
    "create_agent": "agent",
}
_OPENINFERENCE_KINDS: dict[str, SpanKind] = {
    "llm": "llm",
    "embedding": "llm",
    "tool": "tool",
    "agent": "agent",
    "chain": "chain",
    "retriever": "retriever",
}


def _span_kind(attributes: Any) -> SpanKind:
    gen_ai = attributes.get("gen_ai.operation.name")
    if isinstance(gen_ai, str) and (kind := _GEN_AI_KINDS.get(gen_ai)) is not None:
        return kind
    openinference = attributes.get("openinference.span.kind")
    return _OPENINFERENCE_KINDS.get(openinference.lower(), "custom") if isinstance(openinference, str) else "custom"


def _link(link: Any) -> dict[str, Any]:
    return {
        "trace_id": f"{link.context.trace_id:032x}",
        "span_id": f"{link.context.span_id:016x}",
        "attrs": dict(link.attributes or {}),
    }


class SpanProcessor(_SpanProcessorBase):  # type: ignore
    """For `TracerProvider.add_span_processor`. A span that starts inside a recorded trace, or with a recorded parent
    span from a live trace, is recorded on that trace when it ends. Its parent is its OpenTelemetry parent when that
    parent was recorded on the same trace, and otherwise the trace's span open where it started.

    Each open span holds a little of the tracer's `max_pending_bytes` until it or its trace ends; a span that finds no
    room counts as dropped, as does one still open when its trace ends.
    """

    def __init__(self) -> None:
        _processors.add(self)
        self._lock = threading.Lock()
        # Weak, so a span that never ends does not keep its trace alive.
        self._open: weakref.WeakValueDictionary[int, Trace] = weakref.WeakValueDictionary()
        self._seen: collections.OrderedDict[int, weakref.ref[Trace]] = collections.OrderedDict()
        self._parents: weakref.WeakKeyDictionary[Trace, dict[int, str | None]] = weakref.WeakKeyDictionary()

    def _seen_trace(self, span_id: int) -> Trace | None:
        if (trace := self._open.get(span_id)) is not None:
            return trace if trace._recording() else None
        ref = self._seen.get(span_id)
        if ref is None:
            return None
        trace = ref()
        if trace is None or not trace._recording():
            self._seen.pop(span_id, None)
            return None
        self._seen.move_to_end(span_id)
        return trace

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        if _suppressed.get():
            return
        span_id = span.context.span_id
        parent_id = 0 if span.parent is None else span.parent.span_id
        with self._lock:
            trace = _active_trace() or (self._seen_trace(parent_id) if parent_id else None)
            if trace is None or not trace._recording():
                return
            # Registered before the trace holds bytes for it, so a trace that ends meanwhile can forget it.
            self._open[span_id] = trace
            same_trace = parent_id and self._seen_trace(parent_id) is trace
            parent = f"{parent_id:016x}" if same_trace else trace._open_span()
            self._parents.setdefault(trace, {})[span_id] = parent
        # Keyed by processor too, since a provider with two of them reports each span to both.
        if not trace._hold_span((self, span_id), OPEN_SPAN_BYTES, functools.partial(self._forget, span_id)):
            self._forget(span_id)

    def _on_ending(self, span: Any) -> None:
        pass

    def on_end(self, span: Any) -> None:
        popped = self._pop_span(span_id := span.context.span_id, remember=True)
        if popped is None:
            return
        trace, parent_id = popped
        record_id = f"{span_id:016x}"
        trace._release_span((self, span_id), OPEN_SPAN_BYTES, record_id)
        for event in getattr(span, "events", ()):
            trace._record(
                {
                    "kind": "event",
                    "trace_id": trace.ref,
                    "parent_id": record_id,
                    "name": event.name,
                    "ts_ns": event.timestamp,
                    "attrs": dict(event.attributes or {}),
                }
            )
        failed = span.status.status_code.name == "ERROR"
        attrs = dict(span.attributes or {})
        if links := getattr(span, "links", None):
            attrs.setdefault("otel.links", [_link(link) for link in links])
        trace._record_span(
            record_id,
            parent_id,
            _span_kind(attrs),
            span.name,
            span.start_time,
            span.end_time,
            (span.status.description or "error") if failed else None,
            attrs,
        )

    def _pop_span(self, span_id: int, *, remember: bool = False) -> tuple[Trace, str | None] | None:
        with self._lock:
            if (trace := self._open.pop(span_id, None)) is None:
                return None
            if remember and trace._recording():
                self._seen[span_id] = weakref.ref(trace)
                self._seen.move_to_end(span_id)
                if len(self._seen) > MAX_SEEN_SPANS:
                    self._seen.popitem(last=False)
            parents = self._parents.get(trace)
            if parents is None:
                return trace, None
            parent_id = parents.pop(span_id, None)
            if not parents:
                self._parents.pop(trace, None)
            return trace, parent_id

    def _forget(self, span_id: int) -> None:
        with self._lock:
            self._seen.pop(span_id, None)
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
        processor._open = weakref.WeakValueDictionary()
        processor._seen = collections.OrderedDict()
        processor._parents = weakref.WeakKeyDictionary()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)
