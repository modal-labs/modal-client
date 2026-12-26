# Copyright Modal Labs 2026
"""Rollout traces on Modal Streams.

A trace records one rollout (one end-to-end attempt, such as an agent run) in a Stream of its own,
`<name>_<ref>`: span records (named, timed, nested operations) and event records, then a `trace_end` marker
that says how many records were emitted and dropped.

A tracer is a naming convention over Streams in one environment. Its settings Stream, `<name>_settings`, holds
the sample rate and retention `configure` saves for every process that records under the name, each record
changing only the settings it names. Finished traces record a `completion` summary in
`<name>_completions_<yyyymmdd>_<seconds>`, and outcomes attach results later in `<name>_outcomes_<yyyymm>_<s>`.
A Stream's retention is fixed when created, so a handle records nothing until it knows its retention.
"""

import asyncio
import atexit
import builtins
import concurrent.futures
import contextvars
import hashlib
import json
import math
import os
import re
import secrets
import threading
import time
import weakref
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from ._object import _get_environment_name
from ._stream import (
    MAX_INTEGER,
    MAX_VALUE_BYTES,
    MIN_INTEGER,
    WRITER_ENTRY_OVERHEAD_BYTES,
    AppendResult,
    Entry,
    _Budget,
    _check_metadata,
    _check_retention,
    _serialize,
    _Stream,
    _StreamWriter,
    _TooLarge,
    _WideIntegerError,
)
from ._utils.async_utils import synchronize_api, synchronizer
from .client import _Client
from .config import logger
from .exception import InvalidError, NotFoundError, PermissionDeniedError

# Stream names are at most 64 characters, reserving `_` and a 32-character trace ref inside the limit.
TRACER_NAME = re.compile(r"[A-Za-z0-9-]{1,31}")
TRACE_REF = re.compile(r"[0-9a-f]{32}")
# Trace data must expire, and the streams service keeps a stream without a retention forever.
TRACE_RETENTION: timedelta = timedelta(days=7)
# Caps retention below values that overflow Stream timestamp math while Streams enforces no service cap.
MAX_TRACE_RETENTION: timedelta = timedelta(days=3650)
SETTINGS_RETRY_S = 60.0
# Bounds buffered records in memory when a trace outpaces the streams service so tracing cannot OOM the caller.
TRACE_MAX_PENDING_BYTES = 8 * 1024 * 1024
# Keeps a long exception message from making a span or a trace's end too large to write.
ERROR_MAX_CHARS: int = 1000
# Held for each recording trace until its end is written, and enough for an end without attributes or names (an
# error escapes each character to at most 6 bytes), so every trace that starts recording can write its end.
TRACE_RESERVED_BYTES: int = 8 * 1024
# Bounds how long a finished trace waits on the streams service, once for its own Stream and once for its
# completion record.
TRACE_CLOSE_TIMEOUT_S = 5.0
# Bounds raw byte previews in sanitized attributes so binary payloads stay compact inside inline records.
BYTES_ATTR_PREVIEW = 64
# Bounds concurrent shard reads when listing completion or outcome Streams.
READ_CONCURRENCY = 8
# Bounds outcome Stream scans per list or read call even when a tracer configures multi-year retention.
OUTCOME_MONTHS = 3
RESERVED_TRACE_METADATA = frozenset({"tracer", "kind", "trace_ref", "name", "session_id"})

SpanKind = Literal["turn", "llm", "tool", "subagent", "stage", "agent", "chain", "retriever", "custom"]
OutcomeKey = tuple[str, str | None, str | None]

# Counts forks of this process, so a trace can tell it was inherited from a parent.
_forks = 0
# Open traces and spans in this context as `(trace, span_id or None)`, innermost last.
_current: contextvars.ContextVar[tuple[tuple["Trace", str | None], ...]] = contextvars.ContextVar(
    "modal_tracer_current", default=()
)
# Set while the tracer's own background writes run so nested OTel spans do not re-enter the active trace.
_suppressed: contextvars.ContextVar[bool] = contextvars.ContextVar("modal_tracer_suppressed", default=False)


def _stringify_wide_ints(attrs: dict[str, Any]) -> dict[str, Any]:
    def parse_int(text: str) -> int | str:
        value = int(text)
        return value if MIN_INTEGER <= value <= MAX_INTEGER else text

    return json.loads(_serialize(attrs), parse_int=parse_int)


def _clean_key(key: Any) -> str:
    if isinstance(key, str):
        return str.encode(key, errors="replace").decode()
    if key is None:
        return "null"
    if isinstance(key, bool):
        return "true" if key else "false"
    if isinstance(key, int):
        return int.__repr__(key)
    if isinstance(key, float):
        return float.__repr__(key) if math.isfinite(key) else "null"
    return f"<{type(key).__name__}>"


def _sanitize_attrs(attrs: Any) -> dict[str, Any]:
    """Attributes that JSON can store, keeping every valid value and replacing each value that cannot be stored."""

    def clean(value: Any) -> Any:
        if isinstance(value, str):
            return str.encode(value, errors="replace").decode()
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, int):
            return value if MIN_INTEGER <= value <= MAX_INTEGER else int.__repr__(value)
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        if isinstance(value, (bytes, bytearray)):
            data = bytes(value[:BYTES_ATTR_PREVIEW])
            try:
                return data.decode()
            except UnicodeDecodeError:
                return data.hex()
        if isinstance(value, dict):
            return {_clean_key(k): clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set, frozenset)):
            return [clean(v) for v in value]
        return f"<{type(value).__name__}>"

    return clean(attrs)


@dataclass(frozen=True)
class Outcome:
    """The value recorded at the highest revision of one outcome scope `(name, target, source)`."""

    name: str
    value: Any
    revision: int
    target: str | None = None
    source: str | None = None


@dataclass(frozen=True)
class OutcomeConflict:
    """Disagreeing values at the winning revision of one scope, or across trace-level sources, in write order."""

    name: str
    revision: int
    values: tuple[Any, ...]
    target: str | None = None
    source: str | None = None


_Resolved = tuple[
    dict[str, Outcome], dict[str, OutcomeConflict], dict[OutcomeKey, Outcome], dict[OutcomeKey, OutcomeConflict]
]


@dataclass(frozen=True)
class TraceSummary:
    """A finished trace with its outcomes (`outcomes`/`conflicts` collapse trace-level entries; `scoped_*` keeps every
    `(name, target, source)` entry). Can be incomplete even if its Stream holds all records when `close` timed out."""

    trace_ref: str
    name: str | None
    session_id: str | None
    attrs: dict[str, Any]
    status: Literal["ok", "error"]
    error: str | None
    start_ns: int
    end_ns: int
    complete: bool
    records_emitted: int
    records_dropped: int
    outcomes: dict[str, Outcome]
    conflicts: dict[str, OutcomeConflict]
    scoped_outcomes: dict[OutcomeKey, Outcome]
    scoped_conflicts: dict[OutcomeKey, OutcomeConflict]


@dataclass(frozen=True)
class TraceSnapshot:
    """A trace read from its own Stream with resolved outcomes (`outcomes`/`conflicts` collapse trace-level
    entries; `scoped_*` keeps every `(name, target, source)` entry). It is `complete` only if the Stream holds its
    `trace_end` marker, the marker counts no dropped record, and every record it counts is present. A trace that
    has not finished has no status or end, and counts the records found."""

    trace_ref: str
    name: str | None
    session_id: str | None
    attrs: dict[str, Any]
    status: Literal["ok", "error"] | None
    error: str | None
    start_ns: int | None
    end_ns: int | None
    complete: bool
    records_emitted: int
    records_dropped: int
    outcomes: dict[str, Outcome]
    conflicts: dict[str, OutcomeConflict]
    scoped_outcomes: dict[OutcomeKey, Outcome]
    scoped_conflicts: dict[OutcomeKey, OutcomeConflict]
    spans: list[dict[str, Any]]
    events: list[dict[str, Any]]


class _Tracer:
    """Records rollouts under one name in one environment; see `Tracer.from_name`."""

    def __init__(
        self,
        name: str,
        environment_name: str,
        client: _Client | None,
        sample_rate: float | None,
        retention: timedelta | None,
        max_pending_bytes: int,
    ):
        """mdmd:hidden"""
        self._name = name
        self._environment_name = environment_name
        self._client = client
        self._sample_rate = sample_rate
        self._retention = retention
        self._budget = _Budget(max_pending_bytes, strict=True)
        self._refused = 0
        self._settings: dict[str, Any] | None = None
        self._settings_retry_at = float("-inf")
        self._loading: asyncio.Task[None] | None = None
        self._loading_soon: concurrent.futures.Future[None] | None = None
        self._lock = _TraceLock()
        self._finishing: set[concurrent.futures.Future[None]] = set()
        self._shared: dict[str, _Stream] = {}
        _tracers.add(self)

    @property
    def name(self) -> str:
        """Tracer name passed to `from_name`."""
        return self._name

    @synchronizer.no_io_translation
    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _from_pickle,
            (self._name, self._environment_name, self.sample_rate, self.retention, self._budget.limit),
        )

    @staticmethod
    def from_name(
        name: str,
        *,
        environment_name: str | None = None,
        client: _Client | None = None,
        sample_rate: float | None = None,
        retention: timedelta | None = None,
        max_pending_bytes: int = TRACE_MAX_PENDING_BYTES,
    ) -> "_Tracer":
        """Reference a tracer by name; nothing is sent until `hydrate`, `configure`, or the first trace runs.

        `sample_rate` and `retention`, when given, override those settings for this handle immediately. A trace
        decides when it starts whether to record, so until settings load, or while they cannot be read (as in a
        container that may only write), the handle records nothing unless given both. `max_pending_bytes` bounds
        what the handle's traces hold in records and ends not yet written; each open recorded trace reserves 8 KiB
        of it. Names are 1-31 alphanumeric characters and dashes.
        """
        if not TRACER_NAME.fullmatch(name):
            raise InvalidError(f"Invalid tracer name: '{name}'. Names are 1-31 alphanumeric characters and dashes.")
        _check_settings(sample_rate, retention)
        if max_pending_bytes < TRACE_RESERVED_BYTES:
            raise InvalidError(f"`max_pending_bytes` must be at least {TRACE_RESERVED_BYTES}.")
        return _Tracer(name, _get_environment_name(environment_name), client, sample_rate, retention, max_pending_bytes)

    @property
    def sample_rate(self) -> float | None:
        """The fraction of traces this handle records: `from_name`'s, else the saved one, else 1.0. None until
        the settings are loaded, or while they cannot be read, unless passed to `from_name`."""
        if self._sample_rate is not None:
            return self._sample_rate
        if self._settings is None:
            return None
        return 1.0 if (rate := self._settings.get("sample_rate")) is None else rate

    @property
    def retention(self) -> timedelta | None:
        """How long the Streams this handle writes are kept after their last write: `from_name`'s, else the saved
        one, else 7 days. None until the settings are loaded, or while they cannot be read, unless passed to
        `from_name`."""
        if self._retention is not None:
            return self._retention
        if self._settings is None:
            return None
        retention_s = self._settings.get("retention_s")
        return TRACE_RETENTION if retention_s is None else timedelta(seconds=retention_s)

    @property
    def refused(self) -> int:
        """Sampled traces this handle did not record because its `max_pending_bytes` were in use."""
        with self._lock:
            return self._refused

    async def hydrate(self) -> "_Tracer":
        """Load the settings `configure` saved. Settings that cannot be read are read again by a call a minute
        or more later."""
        await self._ensure_settings()
        return self

    async def configure(self, *, sample_rate: float | None = None, retention: timedelta | None = None) -> None:
        """Save the settings handles load from now on; each call changes only the settings it names, and handles
        already loaded keep theirs."""
        _check_settings(sample_rate, retention)
        changed = {"sample_rate": sample_rate, "retention_s": None if retention is None else _seconds(retention)}
        stream = _Stream.from_name(
            self._stream_name("settings"),
            environment_name=self._environment_name,
            create_if_missing=True,
            metadata={"tracer": self.name, "kind": "settings"},
            client=self._client,
        )
        await stream.append({k: v for k, v in changed.items() if v is not None})

    @synchronizer.no_io_translation
    def trace(
        self,
        *,
        name: str | None = None,
        session_id: str | None = None,
        attrs: dict[str, Any] | None = None,
        metadata: Mapping[str, str] | None = None,
    ) -> "Trace":
        """A rollout boundary for `with` or `async with`; see `Trace`."""
        clean_meta: dict[str, str] = {}
        if metadata is not None:
            _check_metadata(metadata)
            if reserved := RESERVED_TRACE_METADATA & metadata.keys():
                raise InvalidError(f"`metadata` cannot use reserved keys: {', '.join(sorted(reserved))}.")
            clean_meta = dict(metadata)
            _check_metadata({**clean_meta, "tracer": self.name, "kind": "trace", "trace_ref": "0" * 32})
        return Trace(self, name, session_id, attrs, clean_meta)

    async def flush(self, *, timeout: float | None = None) -> bool:
        """Wait until pending trace writes finish; False if `timeout` seconds pass first."""
        with self._lock:
            waits = [asyncio.wrap_future(finishing) for finishing in list(self._finishing)]
        if not waits:
            return True
        _, late = await asyncio.wait(waits, timeout=timeout)
        return not late

    def _load_soon(self) -> None:
        """Start loading unknown settings in the background, from any thread, without waiting for them."""
        if self._sample_rate is not None and self._retention is not None:
            return
        with self._lock:
            loading = self._loading_soon is not None and not self._loading_soon.done()
            if self._settings is not None or loading or time.monotonic() < self._settings_retry_at:
                return
            self._loading_soon = _without_current(
                asyncio.run_coroutine_threadsafe, self._ensure_settings(), synchronizer._get_loop(start=True)
            )

    def _track(self, finishing: concurrent.futures.Future) -> None:
        with self._lock:
            self._finishing.add(finishing)
        finishing.add_done_callback(self._untrack)

    def _untrack(self, finishing: concurrent.futures.Future) -> None:
        with self._lock:
            self._finishing.discard(finishing)

    async def _ensure_settings(self) -> None:
        if self._settings is None and time.monotonic() >= self._settings_retry_at:
            if self._loading is None or self._loading.done():
                self._loading = asyncio.create_task(self._load())
            # Shielded so a caller that is cancelled does not cancel the load others wait on.
            await asyncio.shield(self._loading)

    async def _load(self) -> None:
        try:
            settings: dict[str, Any] = {}
            for entry in await self._read_all(self._stream_name("settings")):
                settings.update(entry.value)
            retention_s = settings.get("retention_s")
            _check_settings(
                settings.get("sample_rate"), None if retention_s is None else timedelta(seconds=retention_s)
            )
            self._settings = settings
        except Exception as exc:
            self._settings_retry_at = time.monotonic() + SETTINGS_RETRY_S
            logger.warning(f"Tracer '{self.name}' could not read its settings: {exc}")

    async def _read_all(self, name: str, *, allow_missing: bool = True) -> list[Entry]:
        """Every value in a Stream, or none if it does not exist and `allow_missing`."""
        stream = _Stream.from_name(name, environment_name=self._environment_name, client=self._client)
        try:
            return [entry async for entry in stream.read() if entry.kind == "value"]
        except NotFoundError:
            if not allow_missing:
                raise
            return []

    def _stream_name(self, suffix: str) -> str:
        return f"{self.name}_{suffix}"

    async def list(
        self,
        *,
        limit: int = 100,
        session_id: str | None = None,
        attrs: dict[str, Any] | None = None,
        status: Literal["ok", "error"] | None = None,
        outcome: dict[str, Any] | None = None,
        outcome_source: str | None = None,
    ) -> builtins.list[TraceSummary]:
        """Up to `limit` finished traces, newest first, that match every filter given; `attrs` and `outcome` name
        the exact values required, and a conflicted outcome matches no value. `outcome` matches trace-level outcomes
        (from `outcome_source` when given), while `outcome_source` alone matches traces with any outcome from that
        source; outcomes are scanned across the newest 3 UTC months. Walks daily completion Streams newest day first."""
        if limit < 1:
            raise InvalidError("`limit` must be positive.")
        if outcome_source is not None and (not isinstance(outcome_source, str) or not outcome_source):
            raise InvalidError("`outcome_source` must be a non-empty string.")
        # Recorded values went through JSON, which turns dictionary keys and wide integers into strings.
        attrs = None if attrs is None else _stringify_wide_ints(attrs)
        outcome = None if outcome is None else json.loads(_serialize(outcome))
        by_trace = await self._outcomes_by_trace() if (outcome is not None or outcome_source is not None) else None
        matched: builtins.list[tuple[dict[str, Any], _Resolved | None]] = []
        async for entries in self._completion_days():
            for entry in sorted(entries, key=lambda e: (e.value["end_ns"], e.value["trace_id"]), reverse=True):
                done = entry.value
                if (
                    (session_id is not None and done["session_id"] != session_id)
                    or (status is not None and done["status"] != status)
                    or not _matches(done["attrs"], attrs)
                ):
                    continue
                resolved = None
                if by_trace is not None:
                    resolved = _resolve(by_trace.get(done["trace_id"], []))
                    if not _matches_outcome(resolved, outcome, outcome_source):
                        continue
                matched.append((done, resolved))
                if len(matched) == limit:
                    break
            if len(matched) == limit:
                break
        if not matched:
            return []
        if by_trace is None:
            by_trace = await self._outcomes_by_trace()
        return [_summary(done, resolved or _resolve(by_trace.get(done["trace_id"], []))) for done, resolved in matched]

    async def record_outcome(
        self,
        trace_ref: str,
        name: str,
        value: Any,
        *,
        target: str | None = None,
        source: str | None = None,
        revision: int = 1,
        idempotency_key: str | None = None,
    ) -> AppendResult:
        """Attach `value` to a trace (or step via `target`) under `name`, scoped by `(name, target, source)`.

        Highest `revision` wins per scope, visible to `list` and `read` across the newest 3 UTC months. Records max
        out at 64 KiB JSON; repeated `idempotency_key` deduplicates within one month and retention or raises conflict.
        """
        if not isinstance(trace_ref, str) or not TRACE_REF.fullmatch(trace_ref):
            raise InvalidError("A trace ref is 32 lowercase hex characters.")
        if not isinstance(name, str) or not name:
            raise InvalidError("`name` must be a non-empty string.")
        for field_name, val in (("target", target), ("source", source)):
            if val is not None and (not isinstance(val, str) or not val):
                raise InvalidError(f"`{field_name}` must be a non-empty string.")
        if idempotency_key is not None and not isinstance(idempotency_key, str):
            raise InvalidError("`idempotency_key` must be a string.")
        if isinstance(revision, bool) or not isinstance(revision, int):
            raise InvalidError("`revision` must be an integer.")
        record: dict[str, Any] = {
            "kind": "outcome",
            "trace_id": trace_ref,
            "name": name,
            "value": value,
            "revision": revision,
            **{k: v for k, v in (("target", target), ("source", source)) if v is not None},
        }
        if len(_serialize(record)) > MAX_VALUE_BYTES:
            raise InvalidError(f"Outcome '{name}' is larger than {MAX_VALUE_BYTES} bytes as JSON.")
        if self._retention is None:
            await self._ensure_settings()
        if (retention := self.retention) is None:
            raise InvalidError(f"Tracer '{self.name}' cannot read its settings; pass `retention` to `from_name`.")
        stream_name = self._stream_name(f"outcomes_{datetime.now(UTC):%Y%m}_{_seconds(retention)}")
        if idempotency_key is None:
            key = f"o:{secrets.token_hex(16)}"
        else:
            key = f"o:{hashlib.sha256(_serialize([trace_ref, name, target, source, idempotency_key])).hexdigest()}"
        return await self._append_shared(stream_name, record, key, retention, "outcomes")

    async def read(self, trace_ref: str) -> TraceSnapshot:
        """One trace with its records and outcomes from the newest 3 UTC months; `NotFoundError` if missing."""
        if not isinstance(trace_ref, str) or not TRACE_REF.fullmatch(trace_ref):
            raise InvalidError("A trace ref is 32 lowercase hex characters.")
        name = self._stream_name(trace_ref)
        info = await _Stream.from_name(name, environment_name=self._environment_name, client=self._client).info()
        entries, by_trace = await asyncio.gather(self._read_all(name, allow_missing=False), self._outcomes_by_trace())
        outcomes, conflicts, scoped_outcomes, scoped_conflicts = _resolve(by_trace.get(trace_ref, []))
        records = [entry for entry in entries if entry.value.get("kind") in ("span", "event")]
        end: dict[str, Any] = next((entry.value for entry in entries if entry.value.get("kind") == "trace_end"), {})
        emitted, dropped = end.get("records_emitted", len(records)), end.get("records_dropped", 0)
        complete = (
            end.get("complete") is True
            and dropped == 0
            and len(records) == emitted
            and {e.idempotency_key for e in records} == {f"r{n}" for n in range(1, emitted + 1)}
        )
        return TraceSnapshot(
            trace_ref=trace_ref,
            name=info.metadata.get("name") if end.get("name") is None else end["name"],
            session_id=info.metadata.get("session_id") if end.get("session_id") is None else end["session_id"],
            attrs=end.get("attrs", {}),
            status=end.get("status"),
            error=end.get("error"),
            start_ns=end.get("start_ns"),
            end_ns=end.get("end_ns"),
            complete=complete,
            records_emitted=emitted,
            records_dropped=dropped,
            outcomes=outcomes,
            conflicts=conflicts,
            scoped_outcomes=scoped_outcomes,
            scoped_conflicts=scoped_conflicts,
            spans=[entry.value for entry in records if entry.value["kind"] == "span"],
            events=[entry.value for entry in records if entry.value["kind"] == "event"],
        )

    async def _outcomes_by_trace(self) -> Mapping[str, Sequence[dict[str, Any]]]:
        """Outcome records from up to the newest `OUTCOME_MONTHS` UTC months, in write order."""
        if self._retention is None:
            await self._ensure_settings()
        prefix = self._stream_name("outcomes_")
        infos = await _Stream.objects.list(prefix=prefix, environment_name=self._environment_name, client=self._client)
        names = {info.name for info in infos}
        month = datetime.now(UTC)
        retentions = {_seconds(TRACE_RETENTION)} | (set() if self.retention is None else {_seconds(self.retention)})
        target_names = []
        for i in range(OUTCOME_MONTHS):
            month_prefix = f"{prefix}{month:%Y%m}_"
            month_names = {
                name for name in names if name.startswith(month_prefix) and name.removeprefix(month_prefix).isdigit()
            }
            if i < 2:
                month_names.update(f"{month_prefix}{ret_s}" for ret_s in retentions)
            target_names.extend(sorted(month_names))
            month = month.replace(day=1) - timedelta(days=1)
        entries = sorted(await self._read_streams(target_names), key=lambda entry: (entry.ts, entry.seq))
        by_trace: dict[str, builtins.list[dict[str, Any]]] = {}
        for entry in entries:
            by_trace.setdefault(entry.value["trace_id"], []).append(entry.value)
        return by_trace

    # The stub writes `builtins.list` as `list`, which below `list` names the method, so helpers return `Sequence`.
    async def _read_streams(self, names: Iterable[str]) -> Sequence[Entry]:
        """Read `names` with bounded concurrency."""
        sem = asyncio.Semaphore(READ_CONCURRENCY)

        async def _one(name: str) -> builtins.list[Entry]:
            async with sem:
                return await self._read_all(name)

        streams = await asyncio.gather(*(_one(name) for name in names))
        return [entry for entries in streams for entry in entries]

    async def _completion_days(self) -> AsyncIterator[Sequence[Entry]]:
        if self._retention is None:
            await self._ensure_settings()
        prefix = self._stream_name("completions_")
        infos = await _Stream.objects.list(prefix=prefix, environment_name=self._environment_name, client=self._client)
        names = {info.name for info in infos}
        retentions = {_seconds(TRACE_RETENTION)} | (set() if self.retention is None else {_seconds(self.retention)})
        # A newly created Stream can lag Stream listing, so recent UTC day shards are also checked by name.
        now_ns = max(0, time.time_ns())
        for day_ns in (now_ns, max(0, now_ns - 86_400_000_000_000)):
            day = _utc_day(day_ns)
            for ret_s in retentions:
                names.add(self._stream_name(f"completions_{day}_{ret_s}"))
        by_day: dict[str, builtins.list[str]] = {}
        for name in sorted(names):
            rest = name.removeprefix(prefix)
            if len(rest) > 8 and rest[:8].isdigit() and rest[8] == "_" and rest[9:].isdigit():
                by_day.setdefault(rest[:8], []).append(name)
        for day in sorted(by_day, reverse=True):
            yield await self._read_streams(by_day[day])

    def _completions_name(self, end_ns: int, retention: timedelta) -> str:
        return self._stream_name(f"completions_{_utc_day(end_ns)}_{_seconds(retention)}")

    async def _append_shared(self, name: str, value: Any, key: str, retention: timedelta, kind: str) -> AppendResult:
        """Append to a Stream this handle keeps writing, creating it again if it expired."""
        try:
            return await self._shared_stream(name, retention, kind).append(value, idempotency_key=key)
        except NotFoundError:
            # A handle creates its Stream only on its first request, so a new one creates an expired Stream again.
            self._shared.pop(name, None)
            return await self._shared_stream(name, retention, kind).append(value, idempotency_key=key)

    def _shared_stream(self, name: str, retention: timedelta, kind: str) -> _Stream:
        if (stream := self._shared.get(name)) is None:
            # Bound cached shard handles on a long-lived Tracer across rotating UTC days and months.
            if len(self._shared) >= 64:
                self._shared.clear()
            stream = self._shared[name] = _Stream.from_name(
                name,
                environment_name=self._environment_name,
                create_if_missing=True,
                retention=retention,
                metadata={"tracer": self.name, "kind": kind},
                client=self._client,
            )
        return stream


_tracers: weakref.WeakSet[_Tracer] = weakref.WeakSet()


class _TraceLock:
    """Guards a trace's state. Garbage collection can end a span or the trace on the thread already holding the lock,
    inside another call on the trace: `with` gives that call False, and what it defers runs before the holder leaves."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._depth = 0
        self.deferred: list[Callable[[], None]] = []

    def __enter__(self) -> bool:
        self._lock.acquire()
        self._depth += 1
        return self._depth == 1

    def __exit__(self, *exc: object) -> None:
        try:
            while self._depth == 1 and self.deferred:
                self.deferred.pop(0)()
        finally:
            self._depth -= 1
            self._lock.release()


def _release_reservation(pid: int, forks: int, budget: _Budget) -> None:
    # A forked child has a fresh budget, and the parent budget's lock may stay held across fork.
    if os.getpid() == pid and _forks == forks:
        budget.give(TRACE_RESERVED_BYTES)


class _WriteState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.records_written = 0
        self.end_written = False

    def on_written(self, key: str, _result: AppendResult) -> None:
        with self.lock:
            if key == "end":
                self.end_written = True
            else:
                self.records_written += 1


# Not wrapped by synchronicity, which runs async methods on its own event loop rather than the caller's context.
class Trace:
    """One rollout. `ref` is a random 128-bit id, made for every trace whether or not it is recorded.

    A recorded trace writes its own Stream through a drop-mode writer: once a record fails or finds no room, it and
    subsequent records in this trace are dropped, and a span still open when the trace is left counts as dropped
    too. Leaving the trace returns at once; what it recorded and its `trace_end` marker are written in the
    background, which `Tracer.flush` waits for. Entering and leaving track active spans in the current context
    (`contextvars`) so spans nest.
    """

    ref: str
    name: str | None
    session_id: str | None
    attrs: dict[str, Any]

    def __init__(
        self,
        tracer: _Tracer,
        name: str | None,
        session_id: str | None,
        attrs: dict[str, Any] | None,
        metadata: dict[str, str],
    ):
        self.ref = secrets.token_hex(16)
        self.name = name
        self.session_id = session_id
        self.attrs = dict(attrs or {})
        self._metadata = metadata
        self._tracer = tracer
        self._writer: _StreamWriter | None = None
        self._retention = TRACE_RETENTION
        self._lock = _TraceLock()
        self._emitted = 0
        self._dropped = 0
        self._open_spans: set[str] = set()
        self._held = 0
        self._forget: dict[Any, Callable[[], None]] = {}
        self._begun = False
        self._ended = False
        self._forks = _forks
        self._epoch_ns = time.time_ns()
        self._monotonic_ns = time.monotonic_ns()
        self._release_reserved: weakref.finalize | None = None

    def __enter__(self) -> "Trace":
        self._begin()
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: object) -> None:
        self._leave(exc)

    async def __aenter__(self) -> "Trace":
        self._begin()
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: object) -> None:
        self._leave(exc)

    def span(self, name: str, *, kind: SpanKind = "custom", attrs: dict[str, Any] | None = None) -> "Span":
        """A single-use timed operation for `with` or `async with`, the child of the open span on this trace."""
        return Span(self, name, kind, attrs)

    def log_event(self, name: str, attrs: dict[str, Any] | None = None) -> None:
        """Record a point in time under the open span."""
        self._record(
            {
                "kind": "event",
                "trace_id": self.ref,
                "parent_id": self._open_span(),
                "name": name,
                "ts_ns": self._now_ns(),
                "attrs": dict(attrs or {}),
            }
        )

    def _begin(self) -> None:
        with self._span_lock:
            if self._begun:
                raise InvalidError("A trace can only be entered once. Call tracer.trace() for each rollout.")
            self._begun = True
        tracer = self._tracer
        tracer._load_soon()
        rate, retention = tracer.sample_rate, tracer.retention
        # Without a known retention nothing is recorded, so no Stream outlives the retention the settings name.
        if (
            rate is not None
            and retention is not None
            and (rate >= 1.0 or (rate > 0.0 and int(self.ref[:13], 16) < rate * (1 << 52)))
        ):
            if tracer._budget.take(TRACE_RESERVED_BYTES):
                release = weakref.finalize(self, _release_reservation, os.getpid(), _forks, tracer._budget)
                setattr(release, "atexit", False)
                self._release_reserved = release
                try:
                    self._writer, self._retention = self._open_writer(retention), retention
                except BaseException:
                    release()
                    raise
            else:
                with tracer._lock:
                    tracer._refused += 1
                    first_refusal = tracer._refused == 1
                if first_refusal:
                    limit = tracer._budget.limit
                    logger.warning(
                        f"Tracer '{tracer.name}' refused a trace because max_pending_bytes ({limit}) is full."
                    )
        self._forks = _forks
        self._epoch_ns, self._monotonic_ns = time.time_ns(), time.monotonic_ns()
        self._push_current(None)

    def _open_writer(self, retention: timedelta) -> _StreamWriter:
        tracer = self._tracer
        base_meta = {**self._metadata, "tracer": tracer.name, "kind": "trace", "trace_ref": self.ref}
        metadata = {
            **base_meta,
            **{k: v for k, v in (("name", self.name), ("session_id", self.session_id)) if v is not None},
        }
        try:
            _check_metadata(metadata)
        except InvalidError as exc:
            # Keep caller filter keys and trace identity when optional names exceed stream metadata rules.
            logger.debug(f"Trace '{self.ref}' omitted name/session_id from Stream metadata: {exc}")
            metadata = base_meta
        stream = _Stream.from_name(
            tracer._stream_name(self.ref),
            environment_name=tracer._environment_name,
            create_if_missing=True,
            retention=retention,
            metadata=metadata,
            client=tracer._client,
        )
        self._writes = _WriteState()
        return _StreamWriter(stream, tracer._budget, "drop", self._writes.on_written, None, None)

    @property
    def _span_lock(self) -> _TraceLock:
        # Only the tracer's lock is reset after fork, so the trace's own lock may still be held by a parent thread.
        return self._lock if self._forks == _forks else self._tracer._lock

    def _leave(self, exc: BaseException | None, deferred: bool = False) -> None:
        with self._span_lock as first:
            if not (first or deferred):
                self._span_lock.deferred.append(lambda: self._leave(exc, deferred=True))
                return
            self._pop_current(None)
            if not self._begun or self._ended:
                return
            self._ended = True
            unfinished = len(self._open_spans) + len(self._forget)
            self._open_spans.clear()
            if self._forks != _forks or self._writer is None:
                return
            held, self._held = self._held, 0
            forget, self._forget = list(self._forget.values()), {}
            emitted, dropped = self._emitted + unfinished, self._dropped + unfinished
        for forget_span in forget:
            forget_span()
        self._tracer._budget.give(held)
        end = {
            "kind": "trace_end",
            "trace_id": self.ref,
            "complete": dropped == 0,
            "records_emitted": emitted,
            "records_dropped": dropped,
            "start_ns": self._epoch_ns,
            "end_ns": self._now_ns(),
            "status": "ok" if exc is None else "error",
            "error": _describe(exc),
            "attrs": self.attrs,
            "name": self.name,
            "session_id": self.session_id,
        }
        writer, tracer = self._writer, self._tracer
        release = self._release_reserved
        self._release_reserved = None
        reserved = TRACE_RESERVED_BYTES if release is not None and release.detach() is not None else 0
        try:
            snapshot = self._queue_end(writer, end, reserved)
        except BaseException:
            if reserved:
                tracer._budget.give(reserved)
            raise
        if snapshot is None:
            if reserved:
                # Nothing consumed the reservation, so it goes back now; a queued end returns its bytes with the writer.
                tracer._budget.give(reserved)
            snapshot = {**end, "complete": False, "attrs": {}, "name": None, "session_id": None}
        finish = _finish(tracer, self._writes, writer, snapshot, self._retention)
        tracer._track(_without_current(asyncio.run_coroutine_threadsafe, finish, synchronizer._get_loop(start=True)))

    def _queue_end(self, writer: _StreamWriter, end: dict[str, Any], reserved: int) -> dict[str, Any] | None:
        """Queue the end, paid for by the trace's reservation, returning its snapshot or None if dropped."""
        try:
            try:
                if (snapshot := _without_current(writer._append_reserved, end, "end", reserved)) is not None:
                    return snapshot
            except _WideIntegerError:
                if end.get("attrs"):
                    try:
                        safe = {**end, "attrs": _without_current(_stringify_wide_ints, end["attrs"])}
                        if (snapshot := _without_current(writer._append_reserved, safe, "end", reserved)) is not None:
                            return snapshot
                    except Exception:
                        pass
            except Exception:
                pass
            end.update(complete=False, attrs={}, name=None, session_id=None)
            return _without_current(writer._append_reserved, end, "end", reserved)
        except Exception as exc:
            logger.debug(f"Trace '{self.ref}' could not queue its end: {exc}")
            return None

    def _push_current(self, span_id: str | None) -> None:
        opened = tuple(
            (trace, sid)
            for trace, sid in _current.get()
            if not trace._ended and (sid is None or sid in trace._open_spans)
        )
        _current.set((*opened, (self, span_id)))

    def _pop_current(self, span_id: str | None) -> None:
        current = _current.get()
        kept = tuple(
            (trace, sid) for trace, sid in current if trace is not self or (span_id is not None and sid != span_id)
        )
        if len(kept) != len(current):
            _current.set(kept)

    def _open_span(self) -> str | None:
        # A span closed in another context than it was opened in is still listed in the one that opened it.
        for trace, span_id in reversed(_current.get()):
            if trace is self and span_id in self._open_spans:
                return span_id
        return None

    def _now_ns(self) -> int:
        """Epoch nanoseconds that never run backwards within the trace, whatever the wall clock does."""
        return self._epoch_ns + time.monotonic_ns() - self._monotonic_ns

    def _recording(self) -> bool:
        return not self._ended and self._writer is not None

    def _hold_span(self, key: Any, size: int, forget: Callable[[], None]) -> bool:
        """Count a span another library opened in the trace, holding `size` bytes of the bound until it ends or the
        trace does, when `forget` is called first. False if the trace records nothing more, counting the span as
        dropped when the bound is full or records have already been dropped."""
        if self._writer is None or self._forks != _forks:
            return False
        budget = self._tracer._budget
        taken = budget.take(size)
        with self._span_lock:
            if not self._ended:
                if taken and self._dropped == 0:
                    self._held += size
                    self._forget[key] = forget
                    return True
                self._emitted += 1
                self._dropped += 1
        if taken:
            budget.give(size)
        return False

    def _release_span(self, key: Any, size: int, span_id: str) -> None:
        """Give back what `_hold_span` held, unless the trace already did when it ended, leaving `span_id` open until
        its record closes it."""
        with self._span_lock:
            if self._ended:
                return
            self._held -= size
            del self._forget[key]
            self._open_spans.add(span_id)
        self._tracer._budget.give(size)

    def _record_span(
        self,
        span_id: str,
        parent_id: str | None,
        kind: str,
        name: str,
        start_ns: int,
        end_ns: int,
        error: str | None,
        attrs: dict[str, Any],
    ) -> None:
        self._record(
            {
                "kind": "span",
                "trace_id": self.ref,
                "span_id": span_id,
                "parent_id": parent_id,
                "span_kind": kind,
                "name": name,
                "start_ns": start_ns,
                "end_ns": end_ns,
                "status": "ok" if error is None else "error",
                "error": None if error is None else _clean_error(error),
                "attrs": attrs,
            },
            closes_span=span_id,
        )

    def _record(self, value: dict[str, Any], *, closes_span: str | None = None, deferred: bool = False) -> None:
        with self._span_lock as first:
            if self._ended:
                return
            if not (first or deferred):
                # The writer cannot be entered twice on one thread, so the interrupted call writes this next, and the
                # span stays open until then for a trace that ends first to count it as dropped.
                self._span_lock.deferred.append(lambda: self._record(value, closes_span=closes_span, deferred=True))
                return
            if closes_span is not None:
                self._open_spans.discard(closes_span)
            if self._forks != _forks or self._writer is None:
                return
            self._emitted += 1
            if self._dropped == 0:
                key = f"r{self._emitted}"
                try:
                    try:
                        if _without_current(self._writer.append_nowait, value, idempotency_key=key):
                            return
                    except _TooLarge:
                        stripped = {**value, "attrs": {"attrs_omitted": True}}
                        if _without_current(self._writer.append_nowait, stripped, idempotency_key=key):
                            return
                    except Exception:
                        try:
                            safe = {**value, "attrs": _without_current(_sanitize_attrs, value.get("attrs"))}
                            if _without_current(self._writer.append_nowait, safe, idempotency_key=key):
                                return
                        except Exception:
                            pass
                        stripped = {**value, "attrs": {"attrs_omitted": True}}
                        if _without_current(self._writer.append_nowait, stripped, idempotency_key=key):
                            return
                except Exception as exc:
                    logger.debug(f"Trace '{self.ref}' stops recording: {exc}")
            self._dropped += 1


class Span:
    """A timed operation in a trace; its record is written when it ends, with status `error` if an exception
    left it."""

    trace: Trace
    name: str
    kind: SpanKind
    attrs: dict[str, Any]
    span_id: str
    parent_id: str | None

    def __init__(self, trace: Trace, name: str, kind: SpanKind, attrs: dict[str, Any] | None):
        self.trace = trace
        self.name = name
        self.kind = kind
        self.attrs = dict(attrs or {})
        self.span_id = secrets.token_hex(8)
        self.parent_id = None
        self._start_ns = 0
        self._entered = False
        self._ended = False

    def __enter__(self) -> "Span":
        trace = self.trace
        with trace._span_lock:
            if self._entered:
                raise InvalidError("A span can only be entered once. Call trace.span() for each operation.")
            self._entered = True
            self.parent_id = trace._open_span()
            self._start_ns = trace._now_ns()
            if not trace._ended:
                trace._open_spans.add(self.span_id)
            trace._push_current(self.span_id)
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: object) -> None:
        trace = self.trace
        with trace._span_lock as first:
            if not self._entered or self._ended:
                return
            self._ended = True
            # Before Python 3.12, changing the context from inside a call that is itself changing it corrupts memory.
            if first:
                trace._pop_current(self.span_id)
            else:
                trace._span_lock.deferred.append(lambda: trace._pop_current(self.span_id))
        trace._record_span(
            self.span_id,
            self.parent_id,
            self.kind,
            self.name,
            self._start_ns,
            trace._now_ns(),
            _describe(exc),
            dict(self.attrs),
        )

    async def __aenter__(self) -> "Span":
        return self.__enter__()

    async def __aexit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: object) -> None:
        self.__exit__(exc_type, exc, tb)


async def _finish(
    tracer: _Tracer, writes: _WriteState, writer: _StreamWriter, end: dict[str, Any], retention: timedelta
) -> None:
    """Write what a trace queued, its end last, then its completion record, without holding the trace."""
    ref = end["trace_id"]
    try:
        await writer.close(timeout=TRACE_CLOSE_TIMEOUT_S)
    except Exception as exc:
        logger.debug(f"Trace '{ref}' was not written: {exc}")
    with writes.lock:
        queued = end["records_emitted"] - end["records_dropped"]
        records_unwritten = max(0, queued - writes.records_written)
        end_written = writes.end_written
    completion = {
        **end,
        "kind": "completion",
        "complete": end["complete"] and end_written and records_unwritten == 0,
        "records_dropped": end["records_dropped"] + records_unwritten,
    }
    comp_bytes = len(_serialize(completion)) + WRITER_ENTRY_OVERHEAD_BYTES
    taken = tracer._budget.take(comp_bytes)
    if not taken:
        completion = {**completion, "complete": False, "attrs": {}, "name": None, "session_id": None}
        comp_bytes = len(_serialize(completion)) + WRITER_ENTRY_OVERHEAD_BYTES
        taken = tracer._budget.take(comp_bytes)
    try:
        append = tracer._append_shared(
            tracer._completions_name(end["end_ns"], retention), completion, ref, retention, "completions"
        )
        await asyncio.wait_for(append, TRACE_CLOSE_TIMEOUT_S)
    except PermissionDeniedError as exc:
        logger.warning(f"Trace '{ref}' could not write to shared completion Stream: {exc}")
    except Exception as exc:
        logger.debug(f"Trace '{ref}' has no completion record, so `Tracer.list` will miss it: {exc}")
    finally:
        if taken:
            tracer._budget.give(comp_bytes)


def _summary(done: dict[str, Any], resolved: _Resolved) -> TraceSummary:
    outcomes, conflicts, scoped_outcomes, scoped_conflicts = resolved
    return TraceSummary(
        trace_ref=done["trace_id"],
        name=done["name"],
        session_id=done["session_id"],
        attrs=done["attrs"],
        status=done["status"],
        error=done["error"],
        start_ns=done["start_ns"],
        end_ns=done["end_ns"],
        complete=done["complete"],
        records_emitted=done["records_emitted"],
        records_dropped=done["records_dropped"],
        outcomes=outcomes,
        conflicts=conflicts,
        scoped_outcomes=scoped_outcomes,
        scoped_conflicts=scoped_conflicts,
    )


def _resolve(records: Sequence[dict[str, Any]]) -> _Resolved:
    """The highest revision of each `(name, target, source)` scope wins; trace-level outcomes also collapse."""
    top: dict[OutcomeKey, tuple[int, dict[str, tuple[int, Any]]]] = {}
    for position, record in enumerate(records):
        scope: OutcomeKey = (record["name"], record.get("target"), record.get("source"))
        revision, value = record["revision"], record["value"]
        entry = top.get(scope)
        if entry is None or revision > entry[0]:
            top[scope] = (revision, {_canonical(value): (position, value)})
        elif revision == entry[0]:
            entry[1].setdefault(_canonical(value), (position, value))
    scoped_outcomes: dict[OutcomeKey, Outcome] = {}
    scoped_conflicts: dict[OutcomeKey, OutcomeConflict] = {}
    by_name: dict[str, list[OutcomeKey]] = {}
    for scope, (revision, values) in top.items():
        name, target, source = scope
        if target is None:
            by_name.setdefault(name, []).append(scope)
        ordered = tuple(value for _, value in values.values())
        if len(ordered) == 1:
            scoped_outcomes[scope] = Outcome(name, ordered[0], revision, target, source)
        else:
            scoped_conflicts[scope] = OutcomeConflict(name, revision, ordered, target, source)
    outcomes: dict[str, Outcome] = {}
    conflicts: dict[str, OutcomeConflict] = {}
    for name, scopes in by_name.items():
        first = scopes[0]
        max_rev = max(top[scope][0] for scope in scopes)
        ordered_items = sorted(
            ((pos, key, val) for scope in scopes for key, (pos, val) in top[scope][1].items()),
            key=lambda item: item[0],
        )
        distinct = {key: val for _, key, val in ordered_items}
        if len(distinct) == 1:
            sole_out = Outcome(name, next(iter(distinct.values())), max_rev)
            outcomes[name] = scoped_outcomes[first] if len(scopes) == 1 else sole_out
        else:
            sole = first[2] if len(scopes) == 1 else None
            conflicts[name] = OutcomeConflict(name, max_rev, tuple(distinct.values()), source=sole)
    return outcomes, conflicts, scoped_outcomes, scoped_conflicts


def _matches_outcome(resolved: _Resolved, outcome: dict[str, Any] | None, outcome_source: str | None) -> bool:
    outcomes, _, scoped_outcomes, scoped_conflicts = resolved
    if outcome_source is None:
        return _matches({name: o.value for name, o in outcomes.items()}, outcome)
    if not outcome:
        return any(src == outcome_source for _, _, src in (*scoped_outcomes, *scoped_conflicts))
    for_source = {k[0]: o.value for k, o in scoped_outcomes.items() if k[1] is None and k[2] == outcome_source}
    return _matches(for_source, outcome)


def _utc_day(ns: int) -> str:
    return datetime.fromtimestamp(max(0, ns) / 1_000_000_000, tz=UTC).strftime("%Y%m%d")


def _matches(have: dict[str, Any], want: dict[str, Any] | None) -> bool:
    return all(key in have and _canonical(have[key]) == _canonical(value) for key, value in (want or {}).items())


def _canonical(value: Any) -> str:
    """Distinguishes 1, 1.0, and True, which compare equal in Python."""
    return json.dumps(value, sort_keys=True)


def _check_settings(sample_rate: Any, retention: timedelta | None) -> None:
    if sample_rate is not None and (
        isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, float)) or not 0 <= sample_rate <= 1
    ):
        raise InvalidError("`sample_rate` must be a number from 0 to 1.")
    _check_retention(retention)
    if retention is not None and retention > MAX_TRACE_RETENTION:
        raise InvalidError(f"`retention` must be at most {MAX_TRACE_RETENTION.days} days.")


def _seconds(retention: timedelta) -> int:
    return int(retention.total_seconds())


def _active_trace() -> Trace | None:
    """The innermost live trace in the current context, skipping ended traces from outer copied contexts."""
    return next((trace for trace, _ in reversed(_current.get()) if not trace._ended), None)


def _without_current(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Clear the active trace context so background trace writes are not treated as child work."""
    sup = _suppressed.set(True)
    cur = _current.set(()) if _current.get() else None
    try:
        return fn(*args, **kwargs)
    finally:
        if cur is not None:
            _current.reset(cur)
        _suppressed.reset(sup)


def _clean_error(text: str) -> str:
    """Clip and sanitize error text so one exception cannot break JSON serialization or trace limits."""
    return text[:ERROR_MAX_CHARS].encode(errors="replace").decode()


def _describe(exc: BaseException | None) -> str | None:
    """The exception as a span or trace error; lone surrogates, which JSON cannot store, become `?`."""
    if exc is None:
        return None
    try:
        text = f"{type(exc).__name__}: {exc}"
    except Exception:
        text = type(exc).__name__
    return _clean_error(text)


def _finish_at_exit() -> None:
    """Traces finish on Modal's event loop, which stops at exit, so exit waits for them first."""
    finishing = [future for tracer in list(_tracers) for future in list(tracer._finishing)]
    concurrent.futures.wait(finishing, timeout=2 * TRACE_CLOSE_TIMEOUT_S)


def _after_fork_in_child() -> None:
    global _forks
    _forks += 1
    for tracer in list(_tracers):
        # Another thread of the parent may have held the lock, and what the parent was loading or finishing runs
        # on an event loop the child does not have.
        tracer._lock = _TraceLock()
        tracer._finishing = set()
        tracer._loading = tracer._loading_soon = None
        tracer._budget = _Budget(tracer._budget.limit, strict=True)
        tracer._shared = {}


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _from_pickle(
    name: str,
    environment_name: str,
    sample_rate: float | None,
    retention: timedelta | None,
    max_pending_bytes: int = TRACE_MAX_PENDING_BYTES,
) -> Any:
    return synchronizer._translate_out(
        _Tracer.from_name(
            name,
            environment_name=environment_name,
            sample_rate=sample_rate,
            retention=retention,
            max_pending_bytes=max_pending_bytes,
        )
    )


atexit.register(_finish_at_exit)


Tracer = synchronize_api(_Tracer, target_module=__name__)
