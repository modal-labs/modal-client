# Copyright Modal Labs 2026
import asyncio
import concurrent.futures
import contextvars
import gc
import os
import pytest
import random
import re
import signal
import threading
import time
import types
import warnings
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any

from modal import _stream
from modal._serialization import deserialize, serialize
from modal._stream import AppendResult, IdempotencyConflict, Stream, _Stream, _StreamWriter
from modal._tracer import (
    ERROR_MAX_CHARS,
    TRACE_RESERVED_BYTES,
    TRACE_RETENTION,
    Outcome,
    OutcomeConflict,
    Tracer,
    TraceSummary,
    _current,
)
from modal._tracer_otel import SpanProcessor
from modal.exception import InvalidError, NotFoundError
from test import stream_test

service = stream_test.service


def _settings_reads(service) -> int:
    return sum(r.method == "GET" and r.path == "/v1/runs/t_settings" for r in service.requests)


def _records(service, ref: str) -> list[dict]:
    return [{"op_id": e["op_id"], **e["value"]} for e in service.runs[f"t_{ref}"]["events"]]


def _otel_span(span_id: int, parent: int | None = None, error: str | None = None) -> SimpleNamespace:
    """The parts of an OpenTelemetry ReadableSpan that `SpanProcessor` reads."""
    return SimpleNamespace(
        name=f"otel-{span_id}",
        context=SimpleNamespace(span_id=span_id),
        parent=None if parent is None else SimpleNamespace(span_id=parent),
        start_time=time.time_ns(),
        end_time=time.time_ns(),
        status=SimpleNamespace(
            status_code=SimpleNamespace(name="UNSET" if error is None else "ERROR"), description=error
        ),
        attributes={"gen_ai.operation.name": "chat"},
    )


@pytest.mark.asyncio
async def test_settings(client, service):
    for name, sample_rate, retention, error in [
        ("has_underscore", None, None, "tracer name"),
        ("x" * 32, None, None, "tracer name"),
        ("t", 1.5, None, "sample_rate"),
        ("t", None, timedelta(minutes=5), "retention"),
        ("t", None, timedelta(days=3651), "at most 3650 days"),
    ]:
        with pytest.raises(InvalidError, match=error):
            Tracer.from_name(name, client=client, sample_rate=sample_rate, retention=retention)

    tracer = Tracer.from_name("t", client=client)
    assert tracer.name == "t"
    assert (tracer.sample_rate, tracer.retention) == (None, None)
    await tracer.hydrate.aio()
    assert (tracer.sample_rate, tracer.retention) == (1.0, timedelta(days=7))
    await tracer.configure.aio(sample_rate=0.25)
    assert service.runs["t_settings"]["meta"] == {"tracer": "t", "kind": "settings"}
    await tracer.configure.aio(retention=timedelta(days=2))
    loaded = await Tracer.from_name("t", client=client).hydrate.aio()
    assert (loaded.sample_rate, loaded.retention) == (0.25, timedelta(days=2))
    overridden = await Tracer.from_name("t", sample_rate=1, client=client).hydrate.aio()
    assert (overridden.sample_rate, overridden.retention) == (1, timedelta(days=2))
    # A handle keeps the settings it loaded.
    assert (tracer.sample_rate, tracer.retention) == (1.0, timedelta(days=7))


@pytest.mark.asyncio
async def test_settings_are_read_once_and_again_after_a_failure(client, service, monkeypatch):
    tracer = Tracer.from_name("t", client=client)
    await asyncio.gather(*(tracer.hydrate.aio() for _ in range(16)))
    assert _settings_reads(service) == 1

    await Stream.from_name("t_settings", create_if_missing=True, client=client).append.aio({"sample_rate": 5})
    tracer = await Tracer.from_name("t", client=client).hydrate.aio()
    assert (tracer.sample_rate, tracer.retention) == (None, None)
    reads = _settings_reads(service)
    await tracer.hydrate.aio()
    assert _settings_reads(service) == reads
    monkeypatch.setattr("modal._tracer.SETTINGS_RETRY_S", 0.0)
    tracer = await Tracer.from_name("t", retention=timedelta(days=1), client=client).hydrate.aio()
    assert (tracer.sample_rate, tracer.retention) == (None, timedelta(days=1))
    await tracer.hydrate.aio()
    assert _settings_reads(service) == reads + 2
    await Stream.from_name("t_settings", create_if_missing=True, client=client).append.aio(
        {"sample_rate": None, "retention_s": None}
    )
    recovered = await Tracer.from_name("t", client=client).hydrate.aio()
    assert (recovered.sample_rate, recovered.retention) == (1.0, timedelta(days=7))


@pytest.mark.asyncio
async def test_a_trace_records_nested_spans_events_and_its_end(client, service):
    tracer = Tracer.from_name("t", sample_rate=1, retention=timedelta(days=1), client=client)
    meta = {"agent": "deven"}
    async with tracer.trace(
        name="checkout", session_id="s1", attrs={"user": "u1", "tags": ["a"]}, metadata=meta
    ) as trace:
        with trace.span("turn", kind="turn") as turn:

            async def tool(n: int) -> None:
                async with trace.span(f"tool:{n}", kind="tool", attrs={"n": n}):
                    pass

            await asyncio.gather(tool(1), tool(2))
            trace.log_event("answered", {"tokens": 3})
            turn.attrs["model"] = "m"
        with pytest.raises(InvalidError, match="once"):
            async with turn:
                pass
        with pytest.raises(ValueError):
            with trace.span("failing"):
                raise ValueError("boom")
    meta["agent"] = "mutated"
    trace.attrs["tags"].append("b")
    with pytest.raises(InvalidError, match="reserved"):
        tracer.trace(metadata={"kind": "other"})
    with pytest.raises(InvalidError, match="limited"):
        tracer.trace(metadata={"pad": "x" * 4080})
    async with tracer.trace(name="x" * 4090, metadata={"agent": "deven"}) as long_name:
        pass
    with pytest.raises(InvalidError, match="once"):
        with trace:
            pass
    # Exiting twice or pickling a handle preserves invariants and captured settings.
    trace.__exit__(None, None, None)
    restored = deserialize(serialize(lambda: tracer), client=client)()
    async with restored.trace(name="pickled"):
        pass
    hydrated = await Tracer.from_name("t", client=client).hydrate.aio()
    unpickled = deserialize(serialize(lambda: hydrated), client=client)()
    assert (unpickled.sample_rate, unpickled.retention) == (1.0, timedelta(days=7))

    class Lazy(dict):
        def items(self):
            raise RuntimeError("lazy items")

    with tracer.trace() as lazy:
        lazy.attrs["lazy"] = Lazy(x=1)
    assert await tracer.flush.aio(timeout=10)

    run = service.runs[f"t_{trace.ref}"]
    assert run["meta"] == {
        "agent": "deven",
        "tracer": "t",
        "kind": "trace",
        "trace_ref": trace.ref,
        "name": "checkout",
        "session_id": "s1",
    }
    assert run["retention_s"] == timedelta(days=1).total_seconds()
    assert service.runs[f"t_{long_name.ref}"]["meta"] == {
        "agent": "deven",
        "tracer": "t",
        "kind": "trace",
        "trace_ref": long_name.ref,
    }
    records = _records(service, trace.ref)
    assert [r.pop("op_id") for r in records] == ["r1", "r2", "r3", "r4", "r5", "end"]
    spans = {r["name"]: r for r in records if r["kind"] == "span"}
    root = spans["turn"]
    assert (root["span_id"], root["parent_id"], root["span_kind"], root["attrs"]) == (
        turn.span_id,
        None,
        "turn",
        {"model": "m"},
    )
    for n in (1, 2):
        child = spans[f"tool:{n}"]
        assert (child["parent_id"], child["span_kind"], child["attrs"]) == (turn.span_id, "tool", {"n": n})
        assert root["start_ns"] <= child["start_ns"] <= child["end_ns"] <= root["end_ns"]
    assert (spans["failing"]["parent_id"], spans["failing"]["error"]) == (None, "ValueError: boom")
    [event] = [r for r in records if r["kind"] == "event"]
    assert (event["parent_id"], event["attrs"]) == (turn.span_id, {"tokens": 3})
    end = records[-1]
    assert (end["kind"], end["complete"], end["records_emitted"], end["records_dropped"]) == ("trace_end", True, 5, 0)
    assert (end["status"], end["attrs"], end["name"], end["session_id"]) == (
        "ok",
        {"user": "u1", "tags": ["a"]},
        "checkout",
        "s1",
    )
    # A span still open when its trace is left counts as emitted and dropped.
    started, release = asyncio.Event(), asyncio.Event()
    async with tracer.trace() as left_open:

        async def lingering() -> None:
            with left_open.span("late"):
                started.set()
                await release.wait()

        task = asyncio.create_task(lingering())
        await started.wait()
    release.set()
    await task

    class Unprintable(Exception):
        def __str__(self) -> str:
            raise AttributeError

    elsewhere = tracer.trace().__enter__()
    closed = elsewhere.span("closed elsewhere").__enter__()
    contextvars.copy_context().run(closed.__exit__, None, None, None)
    elsewhere.log_event("after")
    contextvars.copy_context().run(elsewhere.__exit__, None, None, None)
    with pytest.raises(Unprintable):
        with tracer.trace() as unprintable:
            unprintable.attrs["bad"] = {1}
            raise Unprintable()
    with tracer.trace() as nested:
        with nested.span("outer") as outer:
            with nested.span("inner"):
                inherited = contextvars.copy_context()
            inherited.run(nested.log_event, "after inner")
    with tracer.trace() as out_of_order:
        s1 = out_of_order.span("s1").__enter__()
        s2 = out_of_order.span("s2").__enter__()
        s1.__exit__(None, None, None)
        out_of_order.log_event("in_s2")
        s2.__exit__(None, None, None)
    assert await tracer.flush.aio(timeout=10)
    [open_end] = _records(service, left_open.ref)
    assert (open_end["complete"], open_end["records_emitted"], open_end["records_dropped"]) == (False, 1, 1)
    assert [(r["kind"], r.get("parent_id")) for r in _records(service, elsewhere.ref)] == [
        ("span", None),
        ("event", None),
        ("trace_end", None),
    ]
    bad_end = _records(service, unprintable.ref)[-1]
    assert (bad_end["complete"], bad_end["attrs"], bad_end["error"]) == (False, {}, "Unprintable")
    assert (_records(service, lazy.ref)[-1]["complete"], _records(service, lazy.ref)[-1]["attrs"]) == (False, {})
    assert [r["parent_id"] for r in _records(service, nested.ref) if r["kind"] == "event"] == [outer.span_id]
    assert [r.get("parent_id") for r in _records(service, out_of_order.ref) if r["kind"] == "event"] == [s2.span_id]


@pytest.mark.asyncio
async def test_traces_share_the_bound_and_always_write_their_end(client, service, monkeypatch):
    # Room for one trace's reservation and three small events.
    tracer = Tracer.from_name(
        "t", sample_rate=1, retention=timedelta(days=1), max_pending_bytes=TRACE_RESERVED_BYTES + 2000, client=client
    )
    service.hold_appends = asyncio.Event()
    with tracer.trace(name="full") as full:
        with tracer.trace() as refused:
            pass
        for i in range(6):
            full.log_event("e", {"i": i})
        # An end this large needs more room than the bound has left, so it is written without attributes or names.
        full.attrs["transcript"] = "x" * 20_000
    # Strict budget denies a second open trace from borrowing past max_pending_bytes even on its first record.
    tight = Tracer.from_name(
        "t", sample_rate=1, retention=timedelta(days=1), max_pending_bytes=2 * TRACE_RESERVED_BYTES + 100, client=client
    )
    with tight.trace() as t1, tight.trace() as t2:
        t2.log_event("denied", {"pad": "x" * 200})
    service.hold_appends.set()
    assert await tracer.flush.aio(timeout=10)
    assert await tight.flush.aio(timeout=10)
    assert tracer.refused == 1 and f"t_{refused.ref}" not in service.runs
    [t2_end] = _records(service, t2.ref)
    assert (t2_end["complete"], t2_end["records_emitted"], t2_end["records_dropped"]) == (False, 1, 1)
    *events, end = _records(service, full.ref)
    assert [e["op_id"] for e in events] == ["r1", "r2", "r3"]
    assert (end["op_id"], end["complete"], end["records_emitted"], end["records_dropped"]) == ("end", False, 6, 3)
    assert (end["attrs"], end["name"]) == ({}, None)

    # Oversized, non-JSON, or throwing attributes omit only the failing fields, and close-timeout frees budget.
    with tracer.trace(name="drop") as too_deep:
        too_deep.log_event("kept")
        too_deep.log_event("huge", {"x": "x" * 70_000})
        too_deep.log_event("not json", {"x": {1, 2}, "nan": float("nan"), "blob": b"\xffok", "t": (1,)})
        too_deep.log_event("x" * 70_000)
        too_deep.log_event("after")
        too_deep.attrs["huge"] = "x" * 70_000
    assert await tracer.flush.aio(timeout=10)
    *events, end = _records(service, too_deep.ref)
    assert [(e["name"], e["attrs"]) for e in events] == [
        ("kept", {}),
        ("huge", {"attrs_omitted": True}),
        ("not json", {"x": [1, 2], "nan": None, "blob": "ff6f6b", "t": [1]}),
    ]
    assert (end["complete"], end["records_emitted"], end["records_dropped"], end["attrs"], end["name"]) == (
        False,
        5,
        2,
        {},
        None,
    )

    class Reentering:
        def __repr__(self):
            sanitized.log_event("deadlock")
            return "reentered"

    class ReenteringStr(str):
        def encode(self, *args, **kwargs):
            sanitized.log_event("deadlock")
            return super().encode(*args, **kwargs)

    with tracer.trace() as sanitized:
        sanitized.log_event(
            "bad",
            {
                "ok": 1,
                "surr": ReenteringStr("hi \ud800"),
                "big": b"\xaa" * 40_000,
                "obj": Reentering(),
                "nums": {1: "a", 2: "b"},
            },
        )
    assert await tracer.flush.aio(timeout=10)
    assert _records(service, sanitized.ref)[0]["attrs"] == {
        "ok": 1,
        "surr": "hi ?",
        "big": "aa" * 64,
        "obj": "<Reentering>",
        "nums": {"1": "a", "2": "b"},
    }

    class Lazy(dict):
        def items(self):
            raise RuntimeError("lazy items")

    with tracer.trace() as raising:
        raising.log_event("kept")
        raising.log_event("lazy", {"result": Lazy(nonempty="x")})
        raising.attrs["result"] = Lazy(nonempty="x")
    assert await tracer.flush.aio(timeout=10)
    with tracer.trace() as after_raising:
        after_raising.log_event("still recording")
    assert await tracer.flush.aio(timeout=10)
    kept_ev, lazy_ev, stripped_end = _records(service, raising.ref)
    assert (kept_ev["name"], lazy_ev["name"], lazy_ev["attrs"]) == ("kept", "lazy", {"attrs_omitted": True})
    assert (stripped_end["complete"], stripped_end["records_emitted"], stripped_end["attrs"]) == (False, 2, {})
    assert [(r["kind"], r["name"]) for r in _records(service, after_raising.ref)] == [
        ("event", "still recording"),
        ("trace_end", None),
    ]

    with tracer.trace(name="checkout", session_id="s1", attrs={"user": "u1", "wei": 25 * 10**18}) as wide:
        wide.log_event("pay", {"wei": 25 * 10**18})
    assert await tracer.flush.aio(timeout=10)
    pay_ev, wide_end = _records(service, wide.ref)
    assert pay_ev["attrs"] == {"wei": str(25 * 10**18)}
    assert (wide_end["complete"], wide_end["name"], wide_end["session_id"], wide_end["attrs"]) == (
        True,
        "checkout",
        "s1",
        {"user": "u1", "wei": str(25 * 10**18)},
    )
    assert [t.trace_ref for t in await tracer.list.aio(attrs={"wei": 25 * 10**18})] == [wide.ref]

    monkeypatch.setattr("modal._tracer.TRACE_CLOSE_TIMEOUT_S", 0.2)
    with tracer.trace() as lost:
        service.failures[f"POST /v1/runs/t_{lost.ref}/append"] = [503] * 10_000
        lost.log_event("e")
    assert await tracer.flush.aio(timeout=10)
    service.failures.clear()
    with tracer.trace() as recovered:
        recovered.log_event("e")
    assert await tracer.flush.aio(timeout=10)
    assert tracer.refused == 1
    assert [r["op_id"] for r in _records(service, recovered.ref)] == ["r1", "end"]

    # Traces entered without being left give their reservation back once collected, without double-refunding cycles.
    abandoned = Tracer.from_name(
        "t", sample_rate=1, retention=timedelta(days=1), max_pending_bytes=TRACE_RESERVED_BYTES, client=client
    )
    contextvars.copy_context().run(lambda: abandoned.trace().__enter__())
    gc.collect()

    def cyclic_rollout(cycle: list):
        with abandoned.trace():
            yield

    cycle: list = []
    cycle.append(cyclic_rollout(cycle))
    contextvars.copy_context().run(next, cycle[0])
    with abandoned.trace():
        pass
    assert abandoned.refused == 1
    del cycle
    gc.collect()
    assert await abandoned.flush.aio(timeout=10)
    with abandoned.trace() as after_abandoned, abandoned.trace() as over_budget:
        pass
    assert await abandoned.flush.aio(timeout=10)
    assert abandoned.refused == 2
    assert [r["op_id"] for r in _records(service, after_abandoned.ref)] == ["end"]
    assert f"t_{over_budget.ref}" not in service.runs


@pytest.mark.timeout(10, method="thread")
@pytest.mark.asyncio
async def test_a_trace_and_span_ended_during_a_record_are_written_after_it(client, service, monkeypatch):
    tracer = Tracer.from_name("t", sample_rate=1, retention=timedelta(days=1), client=client)
    on_serialize: list = []

    class Hooked(dict):
        def items(self):
            on_serialize.pop()()
            return super().items()

    def rollout(cycle):
        with tracer.trace() as owned, owned.span("abandoned"):
            yield owned

    cycle: list = []
    cycle.append(rollout(cycle))
    trace = next(cycle[0])
    held = [cycle]
    del cycle

    def drop_and_collect() -> None:
        held.clear()
        gc.collect()

    on_serialize.append(drop_and_collect)
    # Serializing the event collects the generator, which ends its span and its trace on this thread inside the record.
    trace.log_event("tick", {"hook": Hooked(n=1)})
    with tracer.trace() as outer, tracer.trace() as inner:
        late = outer.span("late").__enter__()
        on_serialize.append(lambda: late.__exit__(None, None, None))
        outer.log_event("tick", {"hook": Hooked(n=1)})
        assert _current.get()[-1][0] is inner  # not the outer trace's ended span
    left_open = tracer.trace().__enter__()
    unfinished = left_open.span("unfinished").__enter__()

    def leave_then_end_span():
        left_open.__exit__(None, None, None)
        unfinished.__exit__(None, None, None)

    on_serialize.append(leave_then_end_span)
    left_open.log_event("tick", {"hook": Hooked(n=1)})
    assert await tracer.flush.aio(timeout=10)
    _, open_end = _records(service, left_open.ref)
    assert (open_end["complete"], open_end["records_emitted"], open_end["records_dropped"]) == (False, 2, 1)
    *records, end = _records(service, trace.ref)
    assert [(r["op_id"], r["name"]) for r in records] == [("r1", "tick"), ("r2", "abandoned")] and end["complete"]

    with tracer.trace() as wt:
        writer: Any = getattr(wt, "_writer")
        assert writer is not None
        after_batch, after_remove = wt.span("after_batch").__enter__(), wt.span("after_remove").__enter__()
        done: concurrent.futures.Future[None] = concurrent.futures.Future()
        ended = [False, False]

        class HookedQueue(list):
            def __getitem__(self, item):
                out = super().__getitem__(item)
                if isinstance(item, slice) and not ended[0]:
                    ended[0] = True
                    after_batch.__exit__(None, None, None)
                return out

        orig_give = writer._budget.give

        def give_and_end(size: int) -> None:
            orig_give(size)
            if not ended[1]:
                ended[1] = True
                after_remove.__exit__(None, None, None)
                done.set_result(None)

        writer._queue = HookedQueue()
        monkeypatch.setattr(writer._budget, "give", give_and_end)
        wt.log_event("trigger")
        await asyncio.wait_for(asyncio.wrap_future(done), 5)
    assert await tracer.flush.aio(timeout=10)
    *writer_records, writer_end = _records(service, wt.ref)
    expected = [("r1", "trigger"), ("r2", "after_batch"), ("r3", "after_remove")]
    assert [(r["op_id"], r["name"]) for r in writer_records] == expected and writer_end["complete"]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.asyncio
@pytest.mark.parametrize("held_at_fork", [False, True])
async def test_a_process_forked_inside_a_trace_leaves_it_to_the_parent(client, service, held_at_fork, monkeypatch):
    tracer = Tracer.from_name("t", sample_rate=1, retention=timedelta(days=1), client=client)
    processor = SpanProcessor()
    parent_span = _otel_span(1)
    with tracer.trace() as trace:
        trace.log_event("parent")
        processor.on_start(parent_span)
        held, release = threading.Event(), threading.Event()
        inherited = contextvars.copy_context().run(lambda: tracer.trace().__enter__())
        if held_at_fork:
            # Another thread holds the trace, processor and budget locks across the fork.
            lock = vars(trace)["_lock"]

            def hold_trace_lock():
                with lock, vars(processor)["_lock"], vars(trace)["_tracer"]._budget._lock:
                    held.set()
                    release.wait()

            holder = threading.Thread(target=hold_trace_lock)
            holder.start()
            assert held.wait(5)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            pid = os.fork()
        release.set()
        if pid == 0:
            try:
                # A call that waits on the inherited lock ends the child here, instead of hanging the test runner.
                signal.signal(signal.SIGALRM, lambda *_: os._exit(3))
                signal.alarm(10)
                warnings.simplefilter("ignore")
                del inherited
                gc.collect()
                processor.on_end(parent_span)
                child_span = _otel_span(2)
                processor.on_start(child_span)
                processor.on_end(child_span)
                trace.log_event("child")
                # Reading the clock ends this span inside the next span's entry, as garbage collection can.
                late = trace.span("late").__enter__()
                on_clock: list = [lambda: late.__exit__(None, None, None)]
                monkeypatch.setattr(time, "monotonic_ns", lambda: (on_clock and on_clock.pop()()) or 0)
                with trace.span("child") as child:
                    with trace.span("nested") as nested:
                        assert nested.parent_id == child.span_id
                    trace.__exit__(None, None, None)
                reused = trace.span("reused")
                reused.__enter__()
                try:
                    reused.__enter__()
                except InvalidError:
                    pass
                else:
                    os._exit(4)
                trace.__exit__(None, None, None)
                os._exit(0 if tracer.flush(timeout=0) else 1)
            except BaseException:
                os._exit(2)
        processor.on_end(parent_span)
        inherited.__exit__(None, None, None)
    if held_at_fork:
        holder.join()
    assert os.waitpid(pid, 0)[1] == 0
    assert await tracer.flush.aio(timeout=10)
    assert [(r["kind"], r.get("name")) for r in _records(service, trace.ref)] == [
        ("event", "parent"),
        ("span", "otel-1"),
        ("trace_end", None),
    ]


@pytest.mark.asyncio
async def test_nested_rollouts_keep_their_own_span_parents(client, service):
    tracer = Tracer.from_name("t", sample_rate=1, retention=TRACE_RETENTION, client=client)
    with tracer.trace() as outer, outer.span("turn") as turn:
        with tracer.trace() as inner, inner.span("stage") as stage:
            outer.log_event("progress")
            with outer.span("tool"):
                inner.log_event("inside")
    assert await tracer.flush.aio(timeout=10)
    progress, tool, _, _ = _records(service, outer.ref)
    inside, root, _ = _records(service, inner.ref)
    assert progress["parent_id"] == tool["parent_id"] == turn.span_id
    assert inside["parent_id"] == stage.span_id
    assert root["parent_id"] is None


@pytest.mark.asyncio
async def test_a_trace_records_only_under_a_known_retention(client, service):
    tracer = Tracer.from_name("t", sample_rate=1, client=client)
    with tracer.trace() as before:
        pass
    async with asyncio.timeout(5):
        while tracer.retention is None:
            await asyncio.sleep(0)
    with tracer.trace() as after:
        pass
    assert await tracer.flush.aio(timeout=10)
    assert f"t_{before.ref}" not in service.runs and _settings_reads(service) == 1
    assert service.runs[f"t_{after.ref}"]["retention_s"] == TRACE_RETENTION.total_seconds()

    await Stream.from_name("u_settings", create_if_missing=True, client=client).append.aio({"sample_rate": 5})
    unreadable = await Tracer.from_name("u", sample_rate=1, client=client).hydrate.aio()
    unsampled = Tracer.from_name("v", sample_rate=0, retention=timedelta(days=1), client=client)
    cyclic: dict = {}
    cyclic["self"] = cyclic
    rng_state = random.getstate()
    for tracer in (unreadable, unsampled):
        with tracer.trace(attrs=cyclic) as trace, trace.span("turn") as turn:
            with trace.span("tool") as tool:
                assert tool.parent_id == turn.span_id
        assert re.fullmatch(r"[0-9a-f]{32}", trace.ref)
        assert await tracer.flush.aio(timeout=10)
    assert random.getstate() == rng_state
    assert not any(name.startswith(("u_", "v_")) and name != "u_settings" for name in service.runs)


@pytest.mark.asyncio
async def test_pending_completions_stay_within_budget_and_strip_oversized_attrs(client, service, monkeypatch):
    tracer = Tracer.from_name("t", sample_rate=1, retention=TRACE_RETENTION, client=client)
    with tracer.trace() as oversized:
        oversized.attrs["transcript"] = "x" * _stream.MAX_VALUE_BYTES
    assert await tracer.flush.aio(timeout=10)
    [summary] = await tracer.list.aio()
    assert not summary.complete and summary.attrs == {}

    tight = Tracer.from_name(
        "u", sample_rate=1, retention=TRACE_RETENTION, max_pending_bytes=TRACE_RESERVED_BYTES + 2000, client=client
    )
    stalled, release, comp_done, closed, resume_finish = (concurrent.futures.Future[None]() for _ in range(5))
    orig_append, orig_close = _Stream.append, _StreamWriter.close

    async def hook_append(self, value, *args, **kwargs):
        if self.name.startswith("u_completions_"):
            if not stalled.done():
                stalled.set_result(None)
            await asyncio.wrap_future(release)
        elif self.name.startswith("w_completions_"):
            try:
                return await orig_append(self, value, *args, **kwargs)
            finally:
                if not comp_done.done():
                    comp_done.set_result(None)
        return await orig_append(self, value, *args, **kwargs)

    async def pause_after_close(writer_self, *args, **kwargs):
        res = await orig_close(writer_self, *args, **kwargs)
        if writer_self._stream.name.startswith("w_") and not closed.done():
            closed.set_result(None)
            await asyncio.wrap_future(resume_finish)
        return res

    monkeypatch.setattr(_Stream, "append", hook_append)
    monkeypatch.setattr(_StreamWriter, "close", pause_after_close)
    with tight.trace(attrs={"p": "x" * 3000}) as first_trace:
        pass
    await asyncio.wrap_future(stalled)
    with tight.trace() as refused:
        pass
    release.set_result(None)
    assert await tight.flush.aio(timeout=10)
    assert tight.refused == 1 and f"u_{refused.ref}" not in service.runs
    [u_summary] = await tight.list.aio()
    assert u_summary.trace_ref == first_trace.ref and u_summary.attrs == {"p": "x" * 3000}

    w = Tracer.from_name(
        "w", sample_rate=1, retention=TRACE_RETENTION, max_pending_bytes=TRACE_RESERVED_BYTES, client=client
    )
    with w.trace(attrs={"k": "v"}) as w1:
        pass
    await asyncio.wrap_future(closed)
    with w.trace() as w2:
        resume_finish.set_result(None)
        await asyncio.wrap_future(comp_done)
    assert await w.flush.aio(timeout=10)
    by_ref = {s.trace_ref: s for s in await w.list.aio()}
    assert not by_ref[w1.ref].complete and by_ref[w1.ref].attrs == {} and w2.ref in by_ref


@pytest.mark.asyncio
async def test_list_reads_every_handles_completions_newest_first(client, service, monkeypatch):
    now_ns = 1_000_000_000

    def tick_ns() -> int:
        nonlocal now_ns
        now_ns += 1_000_000
        return now_ns

    monkeypatch.setattr(
        "modal._tracer.time",
        types.SimpleNamespace(monotonic=time.monotonic, time_ns=tick_ns, monotonic_ns=tick_ns),
    )
    first, second = (Tracer.from_name("t", sample_rate=1, retention=timedelta(days=1), client=client) for _ in "12")
    steps = {2: "retry", 10: "done"}
    with first.trace(name="a", session_id="s1", attrs={"env": "prod", "steps": steps}) as a:
        a.log_event("e")
    # The completion record is written later from a copy taken when the trace was left.
    a.attrs["env"] = "changed"
    with pytest.raises(ValueError):
        with second.trace(name="b", session_id="s2") as b:
            raise ValueError("boom")
    with first.trace(name="c", session_id="s1", attrs={"env": "dev"}) as c:
        pass
    for tracer in (first, second):
        assert await tracer.flush.aio(timeout=10)
    completions = [name for name in service.runs if name.startswith("t_completions_")]
    assert completions == ["t_completions_19700101_86400"]
    assert service.runs[completions[0]]["retention_s"] == timedelta(days=1).total_seconds()
    summaries = await first.list.aio()
    assert [s.trace_ref for s in summaries] == [c.ref, b.ref, a.ref]
    end = _records(service, a.ref)[-1]
    assert summaries[2] == TraceSummary(
        trace_ref=a.ref,
        name="a",
        session_id="s1",
        attrs={"env": "prod", "steps": {"2": "retry", "10": "done"}},
        status="ok",
        error=None,
        start_ns=end["start_ns"],
        end_ns=end["end_ns"],
        complete=True,
        records_emitted=1,
        records_dropped=0,
        outcomes={},
        conflicts={},
        scoped_outcomes={},
        scoped_conflicts={},
    )
    assert (summaries[1].status, summaries[1].error) == ("error", "ValueError: boom")
    checks: list[tuple[dict[str, Any], list[str]]] = [
        ({"session_id": "s1"}, [c.ref, a.ref]),
        ({"attrs": {"env": "prod", "steps": steps}}, [a.ref]),
        ({"status": "error"}, [b.ref]),
        ({"limit": 1}, [c.ref]),
    ]
    for kwargs, refs in checks:
        assert [s.trace_ref for s in await second.list.aio(**kwargs)] == refs

    # A trace whose own writes are refused counts what it lost.
    with first.trace() as refused:
        service.failures[f"POST /v1/runs/t_{refused.ref}/append"] = [403]
        refused.log_event("e")
    assert await first.flush.aio(timeout=10)
    [summary] = await first.list.aio(limit=1)
    assert (summary.trace_ref, summary.complete, summary.records_emitted, summary.records_dropped) == (
        refused.ref,
        False,
        1,
        1,
    )

    # Circular attributes cannot serialize and are left out rather than raised from leaving the trace.
    deep: list = []
    deep.append(deep)
    with first.trace() as too_deep:
        too_deep.attrs["deep"] = deep
    assert await first.flush.aio(timeout=10)
    [summary] = await first.list.aio(limit=1)
    assert (summary.trace_ref, summary.complete, summary.attrs) == (too_deep.ref, False, {})

    # A completion Stream that expired is created again.
    await Stream.objects.delete.aio("t_completions_19700101_86400", client=client)
    with first.trace() as after_expiry:
        pass
    assert await first.flush.aio(timeout=10)
    assert [s.trace_ref for s in await first.list.aio()] == [after_expiry.ref]

    # Moving to the next UTC day opens a new daily shard, and `list(limit=1)` stops without reading older days.
    now_ns += 86_400 * 1_000_000_000
    with first.trace() as next_day:
        pass
    assert await first.flush.aio(timeout=10)
    assert sorted(n for n in service.runs if n.startswith("t_completions_")) == [
        "t_completions_19700101_86400",
        "t_completions_19700102_86400",
    ]
    service.failures["GET /v1/runs/t_completions_19700101_86400/events"] = [403]
    assert [s.trace_ref for s in await first.list.aio(limit=1)] == [next_day.ref]
    service.failures.pop("GET /v1/runs/t_completions_19700101_86400/events", None)
    assert [s.trace_ref for s in await first.list.aio(limit=3)] == [next_day.ref, after_expiry.ref]

    # Deterministic today/yesterday lookup finds recent completions even if Stream listing lags.
    async def empty_list(self, *args, **kwargs):
        return []

    monkeypatch.setattr("modal._stream._StreamManager.list", empty_list)
    fresh = Tracer.from_name("t", sample_rate=1, retention=timedelta(days=1), client=client)
    assert [s.trace_ref for s in await fresh.list.aio()] == [next_day.ref, after_expiry.ref]


@pytest.fixture
def january_clock(monkeypatch):
    class January(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2027, 1, 9, tzinfo=tz)

    monkeypatch.setattr("modal._tracer.datetime", January)


@pytest.mark.asyncio
async def test_outcomes_resolve_by_revision_and_read_returns_the_whole_trace(client, service, january_clock):
    tracer = Tracer.from_name("t", sample_rate=1, retention=timedelta(days=1), client=client)
    with tracer.trace(name="checkout", session_id="s1") as trace:
        with trace.span("tool", kind="tool") as tool_span:
            trace.log_event("e")
    assert await tracer.flush.aio(timeout=10)

    rec = tracer.record_outcome.aio
    first = await rec(trace.ref, "graded:v1", True, idempotency_key="k")
    assert await rec(trace.ref, "graded:v1", True, idempotency_key="k") == AppendResult(first.seq, True)
    with pytest.raises(IdempotencyConflict):
        await rec(trace.ref, "graded:v1", False, idempotency_key="k")
    await rec(trace.ref, "graded:v1", False, revision=2)
    for value in ("a", "b"):
        await rec(trace.ref, "label", value)
    await rec(trace.ref, "judge", False, target=tool_span.span_id, source="judge_a", idempotency_key="k")
    await rec(trace.ref, "judge", True, source="judge_a", idempotency_key="k")
    await rec(trace.ref, "judge", False, source="judge_b", idempotency_key="k")
    other = Tracer.from_name("t", retention=timedelta(days=2), client=client)
    await other.record_outcome.aio(trace.ref, "reviewed", 1.0)
    streams = sorted(name for name in service.runs if name.startswith("t_outcomes_"))
    assert [re.sub(r"_\d{6}_", "_m_", n) for n in streams] == ["t_outcomes_m_172800", "t_outcomes_m_86400"]

    snap = await other.read.aio(trace.ref)
    assert snap.outcomes == {"graded:v1": Outcome("graded:v1", False, 2), "reviewed": Outcome("reviewed", 1.0, 1)}
    assert snap.conflicts == {
        "label": OutcomeConflict("label", 1, ("a", "b")),
        "judge": OutcomeConflict("judge", 1, (True, False)),
    }
    step_out = Outcome("judge", False, 1, tool_span.span_id, "judge_a")
    assert snap.scoped_outcomes[("judge", tool_span.span_id, "judge_a")] == step_out
    assert (snap.name, snap.session_id) == ("checkout", "s1")
    assert (snap.status, snap.complete, snap.records_emitted) == ("ok", True, 2)
    assert [s["name"] for s in snap.spans] == ["tool"] and [e["name"] for e in snap.events] == ["e"]
    [summary] = await tracer.list.aio(outcome={"graded:v1": False})
    assert (summary.outcomes, summary.conflicts, summary.scoped_outcomes) == (
        snap.outcomes,
        snap.conflicts,
        snap.scoped_outcomes,
    )
    by_a = await tracer.list.aio(outcome={"judge": True}, outcome_source="judge_a")
    assert [s.trace_ref for s in by_a] == [trace.ref]
    assert [s.trace_ref for s in await tracer.list.aio(outcome_source="judge_b")] == [trace.ref]
    assert await tracer.list.aio(outcome={"judge": True}) == []
    for bad_outcome in ({"graded:v1": True}, {"label": "a"}, {"reviewed": 1}):
        assert await tracer.list.aio(outcome=bad_outcome) == []
    grade = {1: "correct", "summary": "pass"}
    written = [await rec(trace.ref, "grade", grade, idempotency_key="") for _ in "12"]
    assert written[1] == AppendResult(written[0].seq, True)
    [summary] = await tracer.list.aio(outcome={"grade": grade})
    assert summary.outcomes["grade"] == Outcome("grade", {"1": "correct", "summary": "pass"}, 1)

    ev = {"kind": "event", "name": "e"}
    counted = Stream.from_name(f"t_{'a' * 32}", create_if_missing=True, metadata={"name": "degraded"}, client=client)
    await counted.append.aio(ev, idempotency_key="r1")
    end = dict(kind="trace_end", complete=True, records_emitted=2, records_dropped=0, status="ok", name=None)
    await counted.append.aio(end, idempotency_key="end")
    huge = Stream.from_name(f"t_{'d' * 32}", create_if_missing=True, client=client)
    await huge.append.aio(dict(kind="trace_end", complete=False, records_emitted=10**7, records_dropped=10**7 - 1))
    unfinished = Stream.from_name(f"t_{'b' * 32}", create_if_missing=True, client=client)
    await unfinished.append.aio(ev, idempotency_key="r1")
    cases = [("a" * 32, 2, "ok", "degraded"), ("d" * 32, 10**7, None, None), ("b" * 32, 1, None, None)]
    for ref, em, st_val, nm in cases:
        got = await tracer.read.aio(ref)
        assert (got.complete, got.records_emitted, got.status, got.name) == (False, em, st_val, nm)
    service.failures[f"GET /v1/runs/t_{'a' * 32}/events"] = [404]
    for missing in ("a" * 32, "c" * 32):
        with pytest.raises(NotFoundError):
            await tracer.read.aio(missing)
    with pytest.raises(InvalidError, match="larger than"):
        await rec(trace.ref, "big", "x" * 70_000)
    await Stream.from_name("u_settings", create_if_missing=True, client=client).append.aio({"sample_rate": 5})
    with pytest.raises(InvalidError, match="retention"):
        await Tracer.from_name("u", client=client).record_outcome.aio(trace.ref, "graded", True)

    step = Tracer.from_name("s", sample_rate=1, retention=TRACE_RETENTION, client=client)
    with step.trace() as st:
        pass
    assert await step.flush.aio(timeout=10)
    await step.record_outcome.aio(st.ref, "grade", True, target="step", source="judge")
    assert await step.list.aio(outcome={}, outcome_source="missing") == []
    assert [s.trace_ref for s in await step.list.aio(outcome={}, outcome_source="judge")] == [st.ref]
    for src, rev, val in (("a", 1, "pending"), ("b", 1, "pass"), ("a", 2, "fail"), ("b", 1, "review")):
        await step.record_outcome.aio(st.ref, "judge", val, revision=rev, source=src)
    assert (await step.read.aio(st.ref)).conflicts["judge"] == OutcomeConflict("judge", 2, ("pass", "fail", "review"))


@pytest.mark.asyncio
async def test_opentelemetry_spans_are_recorded_on_the_trace_they_start_in(client, service, monkeypatch):
    tracer = Tracer.from_name("t", sample_rate=1, retention=timedelta(days=1), client=client)
    processor = SpanProcessor()
    processor.on_start(_otel_span(1))
    with tracer.trace() as trace:
        with trace.span("turn") as turn:
            started = [
                _otel_span(2),
                _otel_span(3, parent=2),
                _otel_span(4, parent=99, error="boom"),
                _otel_span(5, error="bad \ud800 " + "x" * 70_000),
            ]
            for span in started:
                processor.on_start(span)
        # Parents are settled when spans start, so they may end in an empty context.
        for span in reversed(started):
            await asyncio.to_thread(contextvars.Context().run, processor.on_end, span)
        trace.log_event("after")
        with tracer.trace():
            stale = contextvars.copy_context()
        stale.run(processor.on_start, _otel_span(6))
        stale.run(processor.on_end, _otel_span(6))
    processor.on_end(_otel_span(1))
    assert await tracer.flush.aio(timeout=10)
    recs = _records(service, trace.ref)
    by_name = {r["name"]: r for r in recs if r["kind"] == "span"}
    assert sorted(by_name) == ["otel-2", "otel-3", "otel-4", "otel-5", "otel-6", "turn"]
    assert (by_name["otel-2"]["span_id"], by_name["otel-2"]["parent_id"]) == (f"{2:016x}", turn.span_id)
    assert by_name["otel-2"]["attrs"] == {"gen_ai.operation.name": "chat"}
    assert by_name["otel-3"]["parent_id"] == f"{2:016x}"
    assert (by_name["otel-4"]["parent_id"], by_name["otel-4"]["error"]) == (turn.span_id, "boom")
    assert by_name["otel-5"]["error"] == ("bad ? " + "x" * (ERROR_MAX_CHARS - 6))
    assert recs[-1]["complete"] and any(r["name"] == "after" for r in recs)

    # A second processor on the same provider sees the same spans and holds its own bytes for them.
    second = SpanProcessor()
    with tracer.trace() as doubled:
        for each in (processor, second):
            each.on_start(_otel_span(30))
        for each in (processor, second):
            each.on_end(_otel_span(30))
    assert await tracer.flush.aio(timeout=10)
    assert [r["kind"] for r in _records(service, doubled.ref)] == ["span", "span", "trace_end"]

    # Each open span holds part of the bound until it or its trace ends; one with no room counts as dropped.
    monkeypatch.setattr("modal._tracer_otel.OPEN_SPAN_BYTES", 4000)
    tracer = Tracer.from_name(
        "t", sample_rate=1, retention=timedelta(days=1), max_pending_bytes=TRACE_RESERVED_BYTES + 5000, client=client
    )
    with tracer.trace() as one_at_a_time:
        for span_id in (10, 11):
            processor.on_start(_otel_span(span_id))
            processor.on_end(_otel_span(span_id))
    assert await tracer.flush.aio(timeout=10)
    with tracer.trace() as no_room:
        for span_id in (12, 13):
            processor.on_start(_otel_span(span_id))
        for span_id in (12, 13):
            processor.on_end(_otel_span(span_id))
    assert await tracer.flush.aio(timeout=10)
    with tracer.trace() as left_open:
        processor.on_start(_otel_span(14))
    assert 14 not in vars(processor)["_open"] and left_open not in vars(processor)["_parents"]
    assert await tracer.flush.aio(timeout=10)
    with tracer.trace() as after:
        processor.on_start(_otel_span(15))
        processor.on_end(_otel_span(15))
    assert await tracer.flush.aio(timeout=10)
    for trace, counts in ((one_at_a_time, (2, 0)), (no_room, (2, 2)), (left_open, (1, 1)), (after, (1, 0))):
        end = _records(service, trace.ref)[-1]
        assert (end["records_emitted"], end["records_dropped"]) == counts


@pytest.mark.asyncio
async def test_spans_from_an_opentelemetry_provider(client, service, monkeypatch):
    sdk_trace = pytest.importorskip("opentelemetry.sdk.trace")
    provider = sdk_trace.TracerProvider()
    provider.add_span_processor(SpanProcessor())
    otel = provider.get_tracer("test")
    called: concurrent.futures.Future[None] = concurrent.futures.Future()
    orig_call = _Stream._call

    async def instrumented_call(self, *args, **kwargs):
        with otel.start_as_current_span("http"):
            if not called.done():
                called.set_result(None)
            return await orig_call(self, *args, **kwargs)

    monkeypatch.setattr(_Stream, "_call", instrumented_call)
    tracer = Tracer.from_name("t", sample_rate=1, retention=timedelta(days=1), client=client)
    async with tracer.trace() as trace:
        with otel.start_as_current_span("llm", attributes={"gen_ai.request.model": "m"}) as llm:
            with otel.start_as_current_span("tool"):
                pass
        trace.log_event("app")
        await asyncio.wrap_future(called)
    assert await tracer.flush.aio(timeout=10)
    spans = {r["name"]: r for r in _records(service, trace.ref) if r["kind"] == "span"}
    llm_id = f"{llm.get_span_context().span_id:016x}"
    assert set(spans) == {"llm", "tool"}
    assert (spans["llm"]["span_id"], spans["llm"]["parent_id"], spans["llm"]["attrs"]) == (
        llm_id,
        None,
        {"gen_ai.request.model": "m"},
    )
    assert spans["tool"]["parent_id"] == llm_id
    end = _records(service, trace.ref)[-1]
    assert (end["complete"], end["records_emitted"], end["records_dropped"]) == (True, 3, 0)

    # A span given an ended parent by explicit context joins its trace from a context with no active one, keeps that
    # parent, and carries its span kind, events and links.
    from opentelemetry.context import Context
    from opentelemetry.trace import Link, set_span_in_context, use_span

    kinds = {"chat": "llm", "invoke_agent": "agent", "execute_tool": "tool", "RETRIEVER": "retriever"}
    async with tracer.trace() as second:
        with otel.start_as_current_span("parent") as parent:
            pass
        outside = contextvars.copy_context()
        outside.run(_current.set, ())
        linked = Link(parent.get_span_context(), {"reason": "retry"})
        for op in kinds:

            def run_span(op=op):
                if op == "RETRIEVER":
                    with use_span(parent), otel.start_as_current_span(op) as span:
                        span.set_attribute("openinference.span.kind", op)
                        span.add_event("cached", {"hit": True})
                        span.add_link(linked.context, linked.attributes)
                    return
                span = otel.start_span(op, context=set_span_in_context(parent, Context()))
                span.set_attribute("gen_ai.operation.name", op)
                span.add_event("cached", {"hit": True})
                span.add_link(linked.context, linked.attributes)
                span.end()

            outside.run(run_span)
    assert await tracer.flush.aio(timeout=10)
    spans = {r["name"]: r for r in _records(service, second.ref) if r["kind"] == "span"}
    parent_id = f"{parent.get_span_context().span_id:016x}"
    assert {name: s["span_kind"] for name, s in spans.items() if name != "parent"} == kinds
    assert {spans[name]["parent_id"] for name in kinds} == {parent_id}
    events = [r for r in _records(service, second.ref) if r["kind"] == "event"]
    assert [(e["name"], e["attrs"]) for e in events] == [("cached", {"hit": True})] * len(kinds)
    assert {e["parent_id"] for e in events} == {spans[name]["span_id"] for name in kinds}
    link = {"trace_id": f"{linked.context.trace_id:032x}", "span_id": parent_id, "attrs": {"reason": "retry"}}
    assert spans["chat"]["attrs"]["otel.links"] == [link]

    # Unsampled traces never grow `_seen`, and unhashable GenAI attributes fall back cleanly.
    unsampled = Tracer.from_name("u-otel", sample_rate=0, retention=timedelta(days=1), client=client)
    isolated = SpanProcessor()
    with unsampled.trace():
        isolated.on_start(_otel_span(99))
    assert not vars(isolated)["_seen"]
    bad_span = _otel_span(100)
    bad_span.attributes = {"gen_ai.operation.name": ["chat"]}
    with tracer.trace() as bad_trace:
        isolated.on_start(bad_span)
        isolated.on_end(bad_span)
    assert await tracer.flush.aio(timeout=10)
    assert [r["span_kind"] for r in _records(service, bad_trace.ref) if r["kind"] == "span"] == ["custom"]

    # Leaving a trace while a span is flushing its events marks the trace incomplete rather than dropping silently.
    race_span = _otel_span(101)
    with tracer.trace() as raced:
        isolated.on_start(race_span)

        def leave_mid_events():
            raced._leave(None)
            yield SimpleNamespace(name="late", timestamp=1, attributes={})

        race_span.events = leave_mid_events()
        isolated.on_end(race_span)
    assert await tracer.flush.aio(timeout=10)
    raced_end = _records(service, raced.ref)[-1]
    assert raced_end["complete"] is False and raced_end["records_dropped"] >= 1

    # Open parents stay resolvable even after more than MAX_SEEN_SPANS newer spans finish.
    monkeypatch.setattr("modal._tracer_otel.MAX_SEEN_SPANS", 2)
    with tracer.trace() as deep:
        with otel.start_as_current_span("root-open") as root_open:
            for i in range(4):
                with otel.start_as_current_span(f"sib-{i}"):
                    pass
            with otel.start_as_current_span("late-child"):
                pass
    assert await tracer.flush.aio(timeout=10)
    deep_spans = {r["name"]: r for r in _records(service, deep.ref) if r["kind"] == "span"}
    assert deep_spans["late-child"]["parent_id"] == f"{root_open.get_span_context().span_id:016x}"


@pytest.mark.asyncio
async def test_outcome_scan_excludes_older_month_when_third_month_is_missing(client, service, january_clock):
    tracer = Tracer.from_name("t", sample_rate=1, retention=timedelta(days=365), client=client)
    async with tracer.trace() as trace:
        pass
    assert await tracer.flush.aio(timeout=10)
    service.failures["GET /v1/runs/t_outcomes_202610_31536000/events"] = [403]
    await Stream.from_name("t_outcomes_202701_backup", create_if_missing=True, client=client).append.aio({"note": "x"})
    for month, name, expected in (("202610", "stale", set()), ("202611", "kept", {"kept"})):
        stream = Stream.from_name(f"t_outcomes_{month}_31536000", create_if_missing=True, client=client)
        await stream.append.aio({"kind": "outcome", "trace_id": trace.ref, "name": name, "value": 1, "revision": 1})
        assert set((await tracer.read.aio(trace.ref)).outcomes) == expected
