# Copyright Modal Labs 2026
import ipaddress
import pytest
from datetime import UTC, datetime, timedelta, timezone

from google.protobuf.timestamp_pb2 import Timestamp

from modal import Sandbox
from modal.exception import ClientClosed, InvalidError
from modal.types import SandboxExecEvent, SandboxHTTPEvent, SandboxTCPEvent
from modal_proto import api_pb2

_RECEIVED = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
_STARTED = _RECEIVED + timedelta(seconds=1)
_FINISHED = _RECEIVED + timedelta(seconds=3)


def _timestamp(value: datetime) -> Timestamp:
    timestamp = Timestamp()
    timestamp.FromDatetime(value)
    return timestamp


@pytest.mark.asyncio
async def test_sandbox_events_fetch_pages_and_filters(client, servicer):
    sb = Sandbox.from_id("sb-test", client=client)
    exec_event = api_pb2.SandboxEvent(
        exec=api_pb2.SandboxExecEvent(
            command="python",
            exit_code=0,
            bytes_in=0,
            bytes_stdout=5,
            bytes_stderr=0,
            received_at=_timestamp(_RECEIVED),
            started_at=_timestamp(_STARTED),
            finished_at=_timestamp(_FINISHED),
        )
    )
    servicer.sandbox_events_pages[""] = api_pb2.SandboxGetEventsResponse(events=[exec_event], next_page_token="next")
    servicer.sandbox_events_pages["next"] = api_pb2.SandboxGetEventsResponse(
        events=[
            api_pb2.SandboxEvent(
                exec=api_pb2.SandboxExecEvent(received_at=_timestamp(_STARTED), finished_at=_timestamp(_FINISHED))
            )
        ]
    )
    since = datetime(2026, 10, 1)
    until = datetime(2026, 10, 2, tzinfo=timezone(timedelta(hours=2)))
    first, second = [
        event
        async for event in sb.events.fetch.aio(since=since, until=until, event_type="exec", event_state="completed")
    ]
    assert isinstance(first, SandboxExecEvent)
    assert first == SandboxExecEvent("python", 0, 0, 5, 0, _RECEIVED, _STARTED, _FINISHED)
    assert first.type == "exec"
    assert first.received_at.tzinfo is UTC
    assert first.duration == timedelta(seconds=2)
    assert isinstance(second, SandboxExecEvent)
    assert second == SandboxExecEvent("", None, None, None, None, _STARTED, None, _FINISHED)
    assert second.duration is None

    first_request, second_request = servicer.sandbox_events_requests
    assert first_request == api_pb2.SandboxGetEventsRequest(
        sandbox_id=sb.object_id,
        range=api_pb2.SandboxGetEventsRequest.Range(since=_timestamp(since.astimezone(UTC)), until=_timestamp(until)),
        event_type=api_pb2.SANDBOX_EVENT_TYPE_EXEC,
        state=api_pb2.SANDBOX_EVENT_STATE_COMPLETED,
    )
    first_request.page_token = "next"
    assert second_request == first_request


def test_sandbox_events_tail_single_request_and_mapping(client, servicer):
    sb = Sandbox.from_id("sb-test", client=client)
    servicer.sandbox_events_pages[""] = api_pb2.SandboxGetEventsResponse(
        events=[
            api_pb2.SandboxEvent(
                tcp=api_pb2.SandboxTcpEvent(source_ip="::1", port=443, received_at=_timestamp(_RECEIVED))
            ),
            api_pb2.SandboxEvent(
                tcp=api_pb2.SandboxTcpEvent(
                    source_ip="192.0.2.1",
                    port=443,
                    bytes_in=10,
                    bytes_out=2,
                    error_reason="io_connection_reset",
                    received_at=_timestamp(_STARTED),
                    connected_at=_timestamp(_STARTED),
                    closed_at=_timestamp(_FINISHED),
                )
            ),
        ],
        next_page_token="ignored",
    )
    ongoing, closed = list(sb.events.tail(event_type="tcp"))
    assert isinstance(ongoing, SandboxTCPEvent)
    assert ongoing.type == "tcp"
    assert ongoing == SandboxTCPEvent(ipaddress.IPv6Address("::1"), 443, None, None, None, _RECEIVED, None, None)
    assert ongoing.duration is None
    assert isinstance(closed, SandboxTCPEvent)
    assert closed == SandboxTCPEvent(
        ipaddress.IPv4Address("192.0.2.1"), 443, 10, 2, "io_connection_reset", _STARTED, _STARTED, _FINISHED
    )
    assert closed.duration == timedelta(seconds=2)
    assert servicer.sandbox_events_requests == [
        api_pb2.SandboxGetEventsRequest(
            sandbox_id=sb.object_id,
            tail=api_pb2.SandboxGetEventsRequest.Tail(count=100),
            event_type=api_pb2.SANDBOX_EVENT_TYPE_TCP,
        )
    ]


def test_sandbox_events_http_mapping(client, servicer):
    sb = Sandbox.from_id("sb-test", client=client)
    servicer.sandbox_events_pages[""] = api_pb2.SandboxGetEventsResponse(
        events=[
            api_pb2.SandboxEvent(
                http=api_pb2.SandboxHttpEvent(
                    method="GET",
                    path="/ws",
                    status_code=101,
                    source_ip="::1",
                    port=8080,
                    bytes_in=12,
                    bytes_out=13,
                    received_at=_timestamp(_RECEIVED),
                    connected_at=_timestamp(_STARTED),
                    upgraded_at=_timestamp(_STARTED),
                    finished_at=_timestamp(_FINISHED),
                )
            ),
            api_pb2.SandboxEvent(
                http=api_pb2.SandboxHttpEvent(method="POST", path="/open", received_at=_timestamp(_STARTED))
            ),
        ]
    )
    websocket, ongoing = list(sb.events.fetch())
    assert isinstance(websocket, SandboxHTTPEvent)
    assert websocket.type == "http"
    assert websocket == SandboxHTTPEvent(
        "GET", "/ws", 101, ipaddress.IPv6Address("::1"), 8080, 12, 13, _RECEIVED, _STARTED, _STARTED, _FINISHED
    )
    assert websocket.websocket
    assert websocket.duration == timedelta(seconds=3)
    assert isinstance(ongoing, SandboxHTTPEvent)
    assert ongoing == SandboxHTTPEvent("POST", "/open", None, None, 0, None, None, _STARTED, None, None, None)
    assert not ongoing.websocket
    assert ongoing.duration is None
    request = api_pb2.SandboxGetEventsRequest(sandbox_id=sb.object_id, range=api_pb2.SandboxGetEventsRequest.Range())
    assert servicer.sandbox_events_requests == [request]


@pytest.mark.parametrize("source_ip", ["", "not-an-ip"])
def test_sandbox_events_unavailable_source_ip(client, servicer, source_ip):
    sb = Sandbox.from_id("sb-test", client=client)
    received_at = _timestamp(_RECEIVED)
    servicer.sandbox_events_pages[""] = api_pb2.SandboxGetEventsResponse(
        events=[
            api_pb2.SandboxEvent(tcp=api_pb2.SandboxTcpEvent(source_ip=source_ip, received_at=received_at)),
            api_pb2.SandboxEvent(http=api_pb2.SandboxHttpEvent(source_ip=source_ip, received_at=received_at)),
        ]
    )
    tcp, http = list(sb.events.fetch())
    assert isinstance(tcp, SandboxTCPEvent) and tcp.source_ip is None
    assert isinstance(http, SandboxHTTPEvent) and http.source_ip is None


def test_sandbox_events_empty_and_in_progress_filter(client, servicer):
    sb = Sandbox.from_id("sb-test", client=client)
    assert list(sb.events.tail(1, event_type="http", event_state="in_progress")) == []
    assert servicer.sandbox_events_requests == [
        api_pb2.SandboxGetEventsRequest(
            sandbox_id=sb.object_id,
            tail=api_pb2.SandboxGetEventsRequest.Tail(count=1),
            event_type=api_pb2.SANDBOX_EVENT_TYPE_HTTP,
            state=api_pb2.SANDBOX_EVENT_STATE_IN_PROGRESS,
        )
    ]


def test_sandbox_events_validation(client, servicer):
    sb = Sandbox.from_id("sb-test", client=client)
    for count in (0, 1001):
        with pytest.raises(InvalidError, match=r"^`count` must be between 1 and 1000, inclusive\.$"):
            list(sb.events.tail(count))
    with pytest.raises(InvalidError, match="must be before"):
        list(sb.events.fetch(since=_RECEIVED, until=_RECEIVED))
    persistent = Sandbox.from_id("sx-test", client=client)
    with pytest.raises(NotImplementedError, match="persistent Sandboxes"):
        _ = persistent.events
    ev = sb.events
    sb.detach()
    with pytest.raises(ClientClosed):
        list(ev.tail())
    assert servicer.sandbox_events_requests == []


@pytest.mark.parametrize("method", ["fetch", "tail"])
def test_sandbox_events_invalid_filters(client, servicer, method):
    sb = Sandbox.from_id("sb-test", client=client)
    get_events = getattr(sb.events, method)
    with pytest.raises(InvalidError) as exc:
        list(get_events(event_type="tpc"))
    assert str(exc.value) == "Invalid event_type 'tpc'. Expected one of: 'exec', 'tcp', 'http'."

    with pytest.raises(InvalidError) as exc:
        list(get_events(event_state="done"))
    assert str(exc.value) == "Invalid event_state 'done'. Expected one of: 'in_progress', 'completed'."
    assert servicer.sandbox_events_requests == []
