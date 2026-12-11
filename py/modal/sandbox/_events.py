# Copyright Modal Labs 2026
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator
from datetime import UTC, datetime
from typing import Literal, TypeVar

from modal_proto import api_pb2

from ..client import _Client
from ..exception import InvalidError
from ..types import SandboxEvent, SandboxExecEvent, SandboxHTTPEvent, SandboxTCPEvent

_EVENT_TYPES = {
    None: api_pb2.SANDBOX_EVENT_TYPE_UNSPECIFIED,
    "exec": api_pb2.SANDBOX_EVENT_TYPE_EXEC,
    "tcp": api_pb2.SANDBOX_EVENT_TYPE_TCP,
    "http": api_pb2.SANDBOX_EVENT_TYPE_HTTP,
}
_EVENT_STATES = {
    None: api_pb2.SANDBOX_EVENT_STATE_UNSPECIFIED,
    "in_progress": api_pb2.SANDBOX_EVENT_STATE_IN_PROGRESS,
    "completed": api_pb2.SANDBOX_EVENT_STATE_COMPLETED,
}

_FilterValue = TypeVar("_FilterValue")


def _validate_filter(name: str, value: str | None, choices: dict[str | None, _FilterValue]) -> _FilterValue:
    try:
        return choices[value]
    except (KeyError, TypeError):
        expected = ", ".join(repr(choice) for choice in choices if choice is not None)
        raise InvalidError(f"Invalid {name} {value!r}. Expected one of: {expected}.") from None


def _events_from_proto(response: api_pb2.SandboxGetEventsResponse) -> Iterator[SandboxEvent]:
    for event in response.events:
        variant = event.WhichOneof("event_oneof")
        if variant == "exec":
            yield SandboxExecEvent._from_proto(event.exec)
        elif variant == "tcp":
            yield SandboxTCPEvent._from_proto(event.tcp)
        elif variant == "http":
            yield SandboxHTTPEvent._from_proto(event.http)


class _SandboxEvents:
    """mdmd:namespace"""

    def __init__(self, sandbox_id: str, get_client: Callable[[], Awaitable[_Client]]) -> None:
        """mdmd:hidden"""
        self._sandbox_id = sandbox_id
        self._get_client = get_client

    async def fetch(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        event_type: Literal["exec", "tcp", "http"] | None = None,
        event_state: Literal["in_progress", "completed"] | None = None,
    ) -> AsyncGenerator[SandboxEvent, None]:
        """Fetch Sandbox events in a time range, oldest first.

        Each result reflects the event's latest known state when it was fetched.
        Recent events may not appear yet.

        Events correspond to command executions, HTTP requests, or TCP connections.
        Exec events only capture the first command passed to `.exec(...)`. HTTP paths exclude query strings.

        Args:
            since: Start date to fetch events from, inclusive. Must be in UTC or timezone-naive,
                which is interpreted as local time. Defaults to when the Sandbox was created.
            until: Defaults to current date if None. Must be in UTC or timezone-naive, which is interpreted
                as local time.
            event_type: Filter to `"exec"`, `"tcp"`, or `"http"`. If None, include all types.
            event_state: Filter to `"in_progress"` or `"completed"`. By default, include both.

        Examples:
        ```python notest
        from datetime import UTC, datetime, timedelta

        sb = modal.Sandbox.from_id("sb-...")
        for event in sb.events.fetch(
            since=datetime.now(UTC) - timedelta(hours=1),
            event_type="exec",
            event_state="completed",
        ):
            if event.type == "exec":
                print(event.command, event.exit_code)
        ```
        """
        if since is not None:
            since = since.astimezone(UTC)
        if until is not None:
            until = until.astimezone(UTC)
        if since is not None and until is not None and since >= until:
            raise InvalidError("`since` must be before `until`.")

        time_range = api_pb2.SandboxGetEventsRequest.Range()
        if since is not None:
            time_range.since.FromDatetime(since)
        if until is not None:
            time_range.until.FromDatetime(until)

        request = api_pb2.SandboxGetEventsRequest(
            sandbox_id=self._sandbox_id,
            range=time_range,
            event_type=_validate_filter("event_type", event_type, _EVENT_TYPES),
            state=_validate_filter("event_state", event_state, _EVENT_STATES),
        )
        client = await self._get_client()
        while True:
            response = await client._stub.SandboxGetEvents(request)
            for event in _events_from_proto(response):
                yield event
            if not response.next_page_token:
                return
            request.page_token = response.next_page_token

    async def tail(
        self,
        count: int = 100,
        *,
        event_type: Literal["exec", "tcp", "http"] | None = None,
        event_state: Literal["in_progress", "completed"] | None = None,
    ) -> AsyncGenerator[SandboxEvent, None]:
        """Fetch up to `count` of the most newest matching Sandbox events, oldest first.

        Args:
            count: Maximum number of events to return, between 1 and 1,000.
            event_type: Filter to `"exec"`, `"tcp"`, or `"http"`. If None, include all types.
            event_state: Filter to `"in_progress"` or `"completed"`. By default, include both.

        Examples:
        ```python notest
        sb = modal.Sandbox.from_id("sb-...")
        for event in sb.events.tail(10, event_type="http"):
            if event.type == "http":
                print(event.method, event.path, event.status_code)
        ```
        """
        if not 1 <= count <= 1000:
            raise InvalidError("`count` must be between 1 and 1000, inclusive.")

        request = api_pb2.SandboxGetEventsRequest(
            sandbox_id=self._sandbox_id,
            tail=api_pb2.SandboxGetEventsRequest.Tail(count=count),
            event_type=_validate_filter("event_type", event_type, _EVENT_TYPES),
            state=_validate_filter("event_state", event_state, _EVENT_STATES),
        )
        client = await self._get_client()
        response = await client._stub.SandboxGetEvents(request)
        for event in _events_from_proto(response):
            yield event
