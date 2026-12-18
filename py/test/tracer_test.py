# Copyright Modal Labs 2026
import asyncio
import pytest
import random
import re
from datetime import timedelta

from modal._serialization import deserialize, serialize
from modal._stream import Stream
from modal._tracer import TRACE_RETENTION, Tracer
from modal.exception import InvalidError
from test import stream_test

service = stream_test.service


def _settings_reads(service) -> int:
    return sum(r.method == "GET" and r.path == "/v1/runs/t_settings/events" for r in service.requests)


def _records(service, ref: str) -> list[dict]:
    return [{"op_id": e["op_id"], **e["value"]} for e in service.runs[f"t_{ref}"]["events"]]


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
async def test_a_trace_records_events_and_its_end(client, service):
    tracer = Tracer.from_name("t", sample_rate=1, retention=timedelta(days=1), client=client)
    meta = {"agent": "deven"}
    async with tracer.trace(
        name="checkout", session_id="s1", attrs={"user": "u1", "tags": ["a"]}, metadata=meta
    ) as trace:
        trace.log_event("answered", {"tokens": 3})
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

    class Unprintable(Exception):
        def __str__(self) -> str:
            raise AttributeError

    class Lazy(dict):
        def items(self):
            raise RuntimeError("lazy items")

    with pytest.raises(Unprintable):
        with tracer.trace() as unprintable:
            unprintable.attrs["bad"] = {1}
            raise Unprintable()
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
    event, end = _records(service, trace.ref)
    assert (event.pop("op_id"), event["parent_id"], event["attrs"]) == ("r1", None, {"tokens": 3})
    assert (end["kind"], end["complete"], end["records_emitted"], end["records_dropped"]) == ("trace_end", True, 1, 0)
    assert (end["status"], end["attrs"], end["name"], end["session_id"]) == (
        "ok",
        {"user": "u1", "tags": ["a"]},
        "checkout",
        "s1",
    )
    bad_end = _records(service, unprintable.ref)[-1]
    assert (bad_end["complete"], bad_end["attrs"], bad_end["error"]) == (False, {}, "Unprintable")
    assert (_records(service, lazy.ref)[-1]["complete"], _records(service, lazy.ref)[-1]["attrs"]) == (False, {})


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
        with tracer.trace(attrs=cyclic) as trace:
            pass
        assert re.fullmatch(r"[0-9a-f]{32}", trace.ref)
        assert await tracer.flush.aio(timeout=10)
    assert random.getstate() == rng_state
    assert not any(name.startswith(("u_", "v_")) and name != "u_settings" for name in service.runs)
