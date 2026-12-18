# Copyright Modal Labs 2026
import asyncio
import pytest
from datetime import timedelta

from modal._stream import Stream
from modal._tracer import Tracer
from modal.exception import InvalidError
from test import stream_test

service = stream_test.service


def _settings_reads(service) -> int:
    return sum(r.method == "GET" and r.path == "/v1/runs/t_settings/events" for r in service.requests)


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
