# Copyright Modal Labs 2026
import asyncio
import atexit
import builtins
import concurrent.futures.thread
import hashlib
import inspect
import json
import os
import re
import socket
import threading
import time
import urllib.parse
import uuid
import weakref
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine, Iterable, Mapping, Sequence
from contextlib import aclosing, nullcontext, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from io import BytesIO
from typing import Any, Literal, NoReturn

from grpclib.exceptions import StreamTerminatedError
from synchronicity import classproperty

from . import exception
from ._environments import _Environment
from ._object import _get_environment_name
from ._utils.async_utils import synchronize_api, synchronizer
from ._utils.blob_utils import UploadForbiddenError, UploadRejectedError, _ByteBudget, perform_multipart_upload
from ._utils.grpc_utils import is_closed_connection_error
from ._utils.hash_utils import get_part_sha256s_base64
from ._utils.http_utils import ClientSessionRegistry
from .client import _Client
from .config import DEFAULT_STREAMS_URL, config, logger
from .exception import (
    AlreadyExistsError,
    AuthError,
    ConflictError,
    Error,
    ExecutionError,
    InvalidError,
    NotFoundError,
    PermissionDeniedError,
    ServiceError,
    VersionError,
)
from .sandbox._sandbox import _Sandbox

ENVIRONMENT_HEADER = "x-streams-environment"
INCARNATION_HEADER = "x-streams-incarnation"
# URL-safe characters only, since names appear in URL paths; 64 matches other Modal object names.
STREAM_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
STREAM_NAME_PREFIX = re.compile(r"[A-Za-z0-9_-]{0,64}")
STORAGE_ERROR_CODE = re.compile(rb"<Code>(\w+)</Code>")
# The service's limit on a value stored in its entry; a larger one is uploaded separately and its entry refers to it.
MAX_VALUE_BYTES: int = 64 * 1024
# An inline value holds 64-bit numbers only, so an integer outside this range reads back as a float.
MIN_INTEGER: int = -(1 << 63)
MAX_INTEGER: int = (1 << 64) - 1
# The service's limit on an uploaded value, checked here so an oversized value fails before it is uploaded.
MAX_BLOB_BYTES = 1 << 30
# Reject metadata larger than the service's 4 KiB JSON limit before sending it.
MAX_METADATA_BYTES: int = 4096
# Uploads one handle runs at once; a value over MAX_SINGLE_PART_BYTES adds connections for its parts.
MAX_CONCURRENT_UPLOADS = 4
# Serialized bytes one handle holds for uploads in flight; a new upload waits while this many are held, so a
# value larger than this uploads with little else and memory stays near the budget plus one value.
UPLOAD_BUDGET_BYTES = 64 * 1024 * 1024
# A larger value uploads in parts of UPLOAD_PART_BYTES, and both sizes set its reference, which a retry deduplicates on.
MAX_SINGLE_PART_BYTES = 128 * 1024 * 1024
UPLOAD_PART_BYTES = 64 * 1024 * 1024
# Memory the parts of one value may hold beyond the value itself while they upload; sending a part holds about
# 64 MiB, so four upload at once.
UPLOAD_PARTS_BUDGET_BYTES = 256 * 1024 * 1024
# The service's limit on an `append_many` idempotency key, checked here so a bad key fails before values upload.
MAX_REQUEST_KEY_BYTES = 256
# The service expires streams in an hourly pass, so a shorter retention would not be honored.
MIN_RETENTION = timedelta(hours=1)
# Tokens cannot be revoked, so the service caps their lifetime to bound what a leaked one exposes.
MAX_TOKEN_TTL = timedelta(hours=1)
# Generous for one append, or for a gap in a page of reads; a request that exceeds it is retried.
REQUEST_TIMEOUT_S: float = 30.0
# Moves the largest value at about 2 MiB/s, and matches the 10 minutes an upload or download URL is valid.
BLOB_TIMEOUT_S = 600.0
# Followed reads receive a keep-alive every 15 s, so only a dead connection goes this long without data.
FOLLOW_IDLE_TIMEOUT_S = 60.0
# The service answers a waited read within 30 s, with no entries if none arrived.
WAITED_READ_TIMEOUT_S = 30.0 + REQUEST_TIMEOUT_S
# Transient failures are retried for this long, which covers the streams service recovering from a full restart.
RETRY_DEADLINE_S = 60.0
# Waits between retries double from 0.1 s up to 5 s.
RETRY_BASE_DELAY_S = 0.1
RETRY_MAX_DELAY_S = 5.0
# A writer retries without a deadline, so its waits grow further to keep a long outage from being hammered.
WRITER_RETRY_MAX_DELAY_S = 30.0
# Memory a writer charges for each queued value beyond its JSON, so many small values cannot outgrow the bound.
WRITER_ENTRY_OVERHEAD_BYTES: int = 512
# Pause before reopening a follow the service ended cleanly, so one that ends follows at once is not hammered.
FOLLOW_REOPEN_DELAY_S = 0.1
# Raised by Modal's API when it is unreachable, throttling or failing during a handle's credential lookups.
_MODAL_TRANSIENT_ERRORS = (
    exception.InternalError,
    exception.ConnectionError,
    exception.TimeoutError,
    exception.ResourceExhaustedError,
    StreamTerminatedError,
)
# Only shared handles retry a rejected write under the new writer's generation.
FENCED_RETRIES = 10
# The most entries the service returns per read request.
READ_PAGE_SIZE = 1000
# Blob downloads that one read has started and not yet consumed, which bounds its open connections.
READ_BLOB_CONCURRENCY = 4
# Serialized bytes one read holds for downloads of later entries; the entry a read has reached is always
# downloaded, so a value larger than this downloads with little else and memory stays near the budget plus
# one value.
READ_BLOB_BUDGET_BYTES = UPLOAD_BUDGET_BYTES
# The most streams the service returns per listing request.
LIST_PAGE_SIZE = 100
# Values per write request, which keeps a request to a few MiB at the largest values.
WRITER_MAX_BATCH = 100
# Exit waits at most this long in total for open writers to write what they still hold.
WRITER_EXIT_TIMEOUT_S = 10.0


@dataclass(frozen=True)
class StreamInfo:
    """A Stream's state: `last_seq` is the sequence number of its latest entry, or 0 while it is empty, and
    `first_seq` is where a read without `start` begins, which `trim` moves forward.
    `metadata` is the current metadata. It is empty for `write` tokens and for callers with only write
    access to a sensitive Stream.
    `meta_version` counts the changes made by `update_metadata`. `annotations_seq` is the sequence number
    of the latest annotation, or 0."""

    name: str
    last_seq: int
    sealed: bool
    created_at: datetime
    last_written_at: datetime
    expires_at: datetime | None
    metadata: Mapping[str, str] = field(default_factory=dict, hash=False)
    first_seq: int = 1
    meta_version: int = 0
    annotations_seq: int = 0


# Synchronicity emits the dataclass default as `<factory>`, which is invalid Python in a generated stub.
_info_init = inspect.signature(StreamInfo.__init__)
StreamInfo.__init__.__signature__ = _info_init.replace(  # type: ignore[attr-defined]
    parameters=[p.replace(default={}) if p.name == "metadata" else p for p in _info_init.parameters.values()]
)


@dataclass(frozen=True)
class AppendResult:
    """Where an appended value landed; `deduped` when its idempotency key had already been written."""

    seq: int
    deduped: bool


@dataclass(frozen=True)
class Entry:
    """One entry read from a Stream: an appended value, or the final `seal` entry (with `value=None`)."""

    seq: int
    idempotency_key: str
    kind: Literal["value", "seal"]
    value: Any
    ts: datetime


@dataclass(frozen=True)
class Annotation:
    """A judgment attached to a Stream, turn or span. The writer supplies `author`. The service sets
    `principal` from the writer's credentials and omits it on a replay if the caller cannot read annotations."""

    seq: int
    name: str
    value: Any
    source: Literal["human", "judge", "rule"]
    author: str
    target_kind: Literal["conversation", "turn", "span"]
    target_id: str | None
    idempotency_key: str
    created_at: datetime
    principal: str | None = None


@dataclass(frozen=True)
class StreamToken:
    """An access token for one Stream, for use with `Stream.from_token` until `expires_at`."""

    # The token grants access to the stream, so it must not appear in logs or tracebacks.
    token: str = field(repr=False)
    expires_at: datetime


class IdempotencyConflict(ConflictError):
    """An idempotency key was reused with different values; `seq` is where the original value, or the first
    of the original values, landed."""

    idempotency_key: str | None
    seq: int | None

    def __init__(self, message: str, *, idempotency_key: str | None = None, seq: int | None = None):
        super().__init__(message)
        self.idempotency_key = idempotency_key
        self.seq = seq


class HeadMismatch(ConflictError):
    """A write with `expected_last_seq` found the stream's latest entry at `last_seq`; nothing was written."""

    expected_last_seq: int | None
    last_seq: int | None

    def __init__(self, message: str, *, expected_last_seq: int | None = None, last_seq: int | None = None):
        super().__init__(message)
        self.expected_last_seq = expected_last_seq
        self.last_seq = last_seq


class StreamFencedError(ConflictError):
    """The stream refused this write attempt because the handle's generation was stale.
    Stop writing with this handle. An earlier append may have succeeded."""


class StreamTrimmedError(Error):
    """The entries asked for were dropped by `Stream.trim`; `first_seq` is the first entry the stream kept."""

    first_seq: int | None

    def __init__(self, message: str, *, first_seq: int | None = None):
        super().__init__(message)
        self.first_seq = first_seq


@dataclass(frozen=True)
class Rejected:
    """A refused value and the reason the writer could not store it."""

    key: str
    reason: Literal["conflict", "too_large", "unstorable"]
    value: Any
    error: Exception


class _Transient(ServiceError):
    pass


class _Deferred(Exception):
    pass


class _TooLarge(InvalidError):
    pass


@dataclass
class _Upload:
    data: bytes
    sha256: str | None = None
    part_sha256s: list[str] | None = None


class _Fenced(ConflictError):
    pass


StreamRegion = Literal["us-east", "us-west"]
DEFAULT_STREAMS_US_WEST_URL = "https://modal-labs-streams--streams-service-us-west-proxy-direct.us-west.modal.direct"


def _check_region(region: str) -> StreamRegion:
    if region == "us-east":
        return "us-east"
    if region == "us-west":
        return "us-west"
    raise InvalidError(f"`region` must be 'us-east' or 'us-west', not {region!r}.")


def _service_url(region: StreamRegion) -> str:
    url = config.get("streams_url")
    if not url or url == DEFAULT_STREAMS_URL:
        return DEFAULT_STREAMS_US_WEST_URL if region == "us-west" else DEFAULT_STREAMS_URL
    # Requests carry Modal credentials, so they may only be redirected to a service on this machine.
    if urllib.parse.urlsplit(url).hostname not in ("localhost", "127.0.0.1", "::1"):
        raise InvalidError("`MODAL_STREAMS_URL` can only point at a streams service on localhost.")
    return url.rstrip("/")


def _backoff(attempt: int, max_delay: float | None = None) -> float:
    # Capped so a writer that retries without limit cannot overflow the float.
    return min(RETRY_BASE_DELAY_S * 2 ** min(attempt - 1, 32), RETRY_MAX_DELAY_S if max_delay is None else max_delay)


def _check_name(name: str) -> None:
    if not STREAM_NAME.fullmatch(name):
        raise InvalidError(
            f"Invalid Stream name: '{name}'. Names must be 1-64 alphanumeric characters, dashes, and underscores."
        )


def _check_metadata(metadata: Mapping[str, str | None] | None, *, deletes: bool = False) -> None:
    """With `deletes`, `metadata` is a patch: None values remove keys, and the service sizes the merged result."""
    if metadata is None and not deletes:
        return
    if not isinstance(metadata, Mapping) or not all(
        isinstance(key, str) and key and (isinstance(value, str) or (deletes and value is None))
        for key, value in metadata.items()
    ):
        values = "string values or None" if deletes else "string values"
        raise InvalidError(f"`metadata` must map non-empty string keys to {values}.")
    try:
        size = len(json.dumps(dict(metadata), separators=(",", ":"), ensure_ascii=False).encode())
    except UnicodeEncodeError:
        raise InvalidError("`metadata` keys and values must be valid UTF-8 strings.") from None
    if not deletes and size > MAX_METADATA_BYTES:
        raise InvalidError(f"`metadata` is limited to {MAX_METADATA_BYTES} bytes as JSON; this is {size} bytes.")


def _check_retention(retention: timedelta | None) -> None:
    if retention is not None and retention < MIN_RETENTION:
        raise InvalidError("`retention` must be at least one hour.")


def _check_target(target_kind: str | None, target_id: str | None) -> None:
    if target_kind not in (None, "conversation", "turn", "span"):
        raise InvalidError("`target_kind` must be 'conversation', 'turn' or 'span'.")
    if target_id is not None and (not isinstance(target_id, str) or not target_id):
        raise InvalidError("`target_id` must be a non-empty string.")
    if target_id is not None and target_kind in (None, "conversation"):
        raise InvalidError("`target_id` names a turn or span, so it needs `target_kind='turn'` or `'span'`.")


def _subject(stream_name: str) -> str:
    """How errors name the stream a request was for; requests for no one stream, such as listing, name none."""
    return f"Stream '{stream_name}'" if stream_name else "Streams"


def _error_for(status: int, body: bytes, stream_name: str) -> Exception:
    err: dict[str, Any] = {}
    detail: str | None = None
    try:
        raw = json.loads(body)["error"]
        if isinstance(raw, dict):
            err = raw
            detail = err.get("message")
        elif isinstance(raw, str):
            detail = raw
    except (ValueError, KeyError, TypeError):
        pass
    code: str = err.get("code") or ""
    message = f"{_subject(stream_name)}: {detail or body.decode(errors='replace')[:500] or status}"
    if code == "too_large":
        return _TooLarge(message)
    if status in (429, 500, 502, 503, 504):
        return _Transient(message)
    if status == 409:
        if code == "idempotency_conflict":
            key = err.get("op_id") or err.get("request_id")
            return IdempotencyConflict(message, idempotency_key=key, seq=err.get("seq"))
        return {"already_exists": AlreadyExistsError, "fenced": _Fenced}.get(code, ConflictError)(message)
    if status == 412 and code == "head_mismatch":
        return HeadMismatch(message, expected_last_seq=err.get("expected_head"), last_seq=err.get("head_seq"))
    if status == 416 and code == "trimmed":
        return StreamTrimmedError(message, first_seq=err.get("first_seq"))
    errors = {400: InvalidError, 413: InvalidError, 401: AuthError, 403: PermissionDeniedError, 404: NotFoundError}
    return errors.get(status, NotFoundError if status == 410 else ServiceError)(message)


def _storage_error_for(status: int, body: bytes, stream_name: str) -> Exception:
    """Names only the error code, since the rest of a storage error can repeat parts of the presigned request."""
    match = STORAGE_ERROR_CODE.search(body)
    code = match[1] if match else b""
    # S3 answers an upload that stalls with this code and status 400, and accepts the same request when resent.
    if code == b"RequestTimeout":
        return _Transient(f"{_subject(stream_name)}: a storage transfer stalled (RequestTimeout)")
    return _error_for(status, b"storage transfer: " + code if code else b"", stream_name)


def _read_stop(first: int, end: int | None, limit: int | None) -> int | None:
    """The sequence number a read from `first` stops before: `end`, or `limit` entries on if sooner."""
    if limit is None:
        return end
    return first + limit if end is None else min(end, first + limit)


class _WideIntegerError(InvalidError):
    pass


def _stream_integer(text: str) -> int:
    value = int(text)
    if not MIN_INTEGER <= value <= MAX_INTEGER:
        raise _WideIntegerError(
            "Stream values up to 64 KiB cannot contain integers outside the 64-bit range (-2^63 to 2^64 - 1);"
            " store large integers as strings."
        )
    return value


def _serialize(value: Any) -> bytes:
    try:
        data = json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise InvalidError(f"Stream values must be JSON-serializable: {exc}") from None
    if len(data) > MAX_BLOB_BYTES:
        raise _TooLarge(f"Stream values are limited to {MAX_BLOB_BYTES} bytes of JSON; this one is {len(data)} bytes.")
    return data


def _inline_value(data: bytes) -> Any:
    return json.loads(data, parse_int=_stream_integer)


def _identity_token() -> str | None:
    """This container's Modal identity token, if it has one; a token file is reread since it is rewritten
    as the token renews."""
    if path := os.environ.get("MODAL_IDENTITY_TOKEN_FILE"):
        try:
            with open(path) as f:
                return f.read().strip() or None
        except OSError:
            pass
    return os.environ.get("MODAL_IDENTITY_TOKEN") or None


def _blob_ref(event: dict[str, Any]) -> str | None:
    ref = event.get("ref") or ""
    return ref if ref.startswith("blob:") else None


def _entry(event: dict[str, Any], blob: bytes | None) -> Entry:
    idempotency_key = event.get("op_id", "")
    # Matches dlog's reserved SEAL_OP_ID so user-appended entries with kind="seal" keep their value.
    value = None if idempotency_key == "dlog:seal" else (event.get("value") if blob is None else json.loads(blob))
    return Entry(
        seq=int(event["seq"]),
        idempotency_key=idempotency_key,
        kind=event.get("kind", "value"),
        value=value,
        ts=_utc(event.get("ts_us", 0)),
    )


def _utc(ts_us: int) -> datetime:
    try:
        return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(microseconds=ts_us)
    except OverflowError:
        return datetime.max.replace(tzinfo=UTC)


def _info(name: str, run: dict[str, Any]) -> StreamInfo:
    expires_us = run.get("expires_ts_us")
    raw_meta = run.get("meta")
    return StreamInfo(
        name=name,
        last_seq=int(run["head_seq"]),
        sealed=bool(run["sealed"]),
        created_at=_utc(run["created_ts_us"]),
        last_written_at=_utc(run["last_event_ts_us"]),
        expires_at=None if expires_us is None else _utc(expires_us),
        metadata={k: v for k, v in raw_meta.items() if isinstance(k, str) and isinstance(v, str)}
        if isinstance(raw_meta, Mapping)
        else {},
        first_seq=int(run.get("first_seq", 1)),
        meta_version=int(run.get("meta_version", 0)),
        annotations_seq=int(run.get("annotations_seq", 0)),
    )


def _annotation(record: dict[str, Any]) -> Annotation:
    return Annotation(
        seq=int(record["seq"]),
        name=record["name"],
        value=record.get("value"),
        source=record["source"],
        author=record["author"],
        target_kind=record["target_kind"],
        target_id=record.get("target_id"),
        idempotency_key=record.get("op_id", ""),
        created_at=_utc(record.get("ts_us", 0)),
        principal=record.get("principal"),
    )


async def _sse_messages(content: Any) -> AsyncGenerator[tuple[str, str], None]:
    """The (event, data) of each server-sent event; lines are split by hand since values can exceed
    aiohttp's 64 KiB line limit."""
    event, data, pending = "message", [], b""
    async for chunk in content.iter_any():
        pending += chunk
        *lines, pending = pending.split(b"\n")
        for raw in lines:
            line = raw.decode().removesuffix("\r")
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].removeprefix(" "))
            elif not line:
                if data or event != "message":
                    yield event, "\n".join(data)
                event, data = "message", []


class _StreamManager:
    """Namespace with methods for managing named Streams."""

    async def list(
        self,
        *,
        max_objects: int | None = None,
        prefix: str | None = None,
        metadata: Mapping[str, str] | None = None,
        created_after: datetime | str | None = None,
        created_before: datetime | str | None = None,
        environment_name: str = "",
        client: _Client | None = None,
        region: StreamRegion = "us-east",
    ) -> builtins.list[StreamInfo]:
        """List the Streams in the workspace environment, with each one's state as `Stream.info` reports it.

        Results are ordered by name. By default, all Streams are returned.
        Creation times accept UTC datetimes or ISO date strings. Times without a time zone are interpreted as UTC.

        Args:
            max_objects: Maximum number of Streams to return.
            prefix: Only include Streams whose names start with this prefix.
            metadata: Only include Streams with every one of these metadata keys set to its value.
            created_after: Only include Streams created at or after this time.
            created_before: Only include Streams created before this time.
            environment_name: Environment to list from; defaults to the active environment.
            client: Modal client to use; defaults to `Client.from_env()` when omitted.
            region: Region the Streams live in; defaults to `us-east`.

        Returns:
            A `StreamInfo` for each Stream in the listing. Reference one with
            `Stream.from_name(info.name, environment_name=environment_name, region=region)` to preserve
            the listed environment and region.

        Examples:
            ```python notest
            from modal._stream import Stream

            streams = Stream.objects.list()
            print([s.name for s in streams])
            ```

            Streams will be retrieved from the active environment, or another one can be specified:

            ```python notest
            dev_streams = Stream.objects.list(environment_name="dev")
            ```

            It's also possible to limit the number of results and to filter by name:

            ```python notest
            streams = Stream.objects.list(max_objects=10, prefix="chat-")
            ```
        """
        if max_objects is not None and max_objects < 0:
            raise InvalidError("max_objects cannot be negative")
        if prefix is not None and not STREAM_NAME_PREFIX.fullmatch(prefix):
            raise InvalidError(
                f"Invalid Stream name prefix: '{prefix}'. Names are 1-64 alphanumeric characters, dashes, and"
                " underscores."
            )
        _check_metadata(metadata)
        query: dict[str, Any] = {f"meta.{key}": value for key, value in (metadata or {}).items()}
        if prefix:
            query["prefix"] = prefix
        for name, bound in (("created_after", created_after), ("created_before", created_before)):
            if bound is None:
                continue
            dt = datetime.fromisoformat(bound) if isinstance(bound, str) else bound
            offset = dt.utcoffset()
            if offset is None:
                dt = dt.replace(tzinfo=UTC)
            elif offset != timedelta(0):
                raise InvalidError(f"Timezone-aware '{name}' parameter must be in UTC.")
            query[f"{name}_us"] = round(dt.timestamp() * 1_000_000)
        # A handle with no name makes requests for the whole namespace, with the same credentials and retries.
        handle = _Stream("", _get_environment_name(environment_name), False, None, client, region=_check_region(region))
        infos: builtins.list[StreamInfo] = []
        cursor: str | None = None
        while max_objects is None or len(infos) < max_objects:
            limit = LIST_PAGE_SIZE if max_objects is None else min(LIST_PAGE_SIZE, max_objects - len(infos))
            params = {"limit": limit, **query}
            if cursor:
                params["cursor"] = cursor
            data, _ = await handle._call("GET", "/v1/runs", params=params)
            page = json.loads(data)
            infos.extend(_info(run["run_id"], run) for run in page["runs"])
            # A page can hold fewer than `limit` streams, so only a missing cursor ends the listing.
            cursor = page.get("next_cursor")
            if not cursor:
                break
        return infos

    async def delete(
        self,
        name: str,
        *,
        allow_missing: bool = False,
        environment_name: str | None = None,
        client: _Client | None = None,
        region: StreamRegion = "us-east",
    ) -> None:
        """Delete a named Stream and all of its entries.

        Deletion is irreversible; handles to the Stream then raise `NotFoundError`.

        Args:
            name: Name of the Stream to delete.
            allow_missing: If True, do nothing when the Stream does not exist.
            environment_name: Environment to delete from; defaults to the active environment.
            client: Modal client to use; defaults to `Client.from_env()` when omitted.
            region: Region the Stream lives in; defaults to `us-east`.

        Examples:
            ```python notest
            from modal._stream import Stream

            Stream.objects.delete("my-stream")
            ```
        """
        stream = _Stream.from_name(name, environment_name=environment_name, client=client, region=region)
        try:
            # Not retried: a resent delete could remove a stream re-created under the same name meanwhile.
            await stream._call("DELETE", stream._path, retry=False)
        except NotFoundError:
            if not allow_missing:
                raise


StreamManager = synchronize_api(_StreamManager, target_module=__name__)


class _Stream:
    """A named, durable, append-only stream of JSON values.

    Each value gets a dense sequence number starting at 1. Readers can replay a stream from any point
    and follow it for new values until it is sealed. Any number of handles, in any
    process, may append to the same stream. Writers can use `acquire` to prevent earlier acquired
    handles from adding new values or sealing the stream.

    Streams are internal to Modal and not available to customers: other workspaces get a `PermissionDeniedError`.

    **Usage**

    ```python notest
    from modal._stream import Stream

    stream = Stream.from_name("my-stream", create_if_missing=True)
    stream.append({"role": "user", "content": "hi"}, idempotency_key="turn-1")
    for entry in stream.read(follow=True):
        print(entry.seq, entry.value)
    ```
    """

    def __init__(
        self,
        name: str,
        environment_name: str,
        create_if_missing: bool,
        retention: timedelta | None,
        client: _Client | None,
        token: str | None = None,
        metadata: Mapping[str, str] | None = None,
        region: StreamRegion = "us-east",
    ):
        """mdmd:hidden"""
        self.name = name
        self._path = f"/v1/runs/{name}"
        self._environment_name = environment_name
        self._create_if_missing = create_if_missing
        self._retention = retention
        self._metadata = dict(metadata or {})
        self._client = client
        self._token = token
        self._region: StreamRegion = region
        self._incarnation: str | None = None
        self._gen: int | None = None
        self._exclusive = False
        self._reset_in_flight()
        _live_streams.add(self)

    def _reset_in_flight(self) -> None:
        """Forget requests in flight, which in a forked child belong to the parent and never release what they hold."""
        self._refreshing: asyncio.Task[bool | ServiceError] | None = None
        self._uploads = asyncio.Semaphore(MAX_CONCURRENT_UPLOADS)
        self._upload_bytes = 0
        self._upload_room = asyncio.Condition()
        self._lock = asyncio.Lock()

    @synchronizer.no_io_translation
    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _from_pickle,
            (
                self.name,
                self._environment_name,
                self._create_if_missing,
                self._retention,
                self._token,
                self._metadata,
                self._incarnation,
                self._gen,
                self._exclusive,
                *(() if self._region == "us-east" else (self._region,)),
            ),
        )

    @classproperty
    @classmethod
    def objects(cls) -> _StreamManager:
        return _StreamManager()

    @staticmethod
    def from_name(
        name: str,
        *,
        environment_name: str | None = None,
        create_if_missing: bool = False,
        retention: timedelta | None = None,
        metadata: Mapping[str, str] | None = None,
        client: _Client | None = None,
        region: StreamRegion = "us-east",
    ) -> "_Stream":
        """Reference a Stream by name; nothing is sent until its first use, which creates it if asked.

        `retention` sets how long a stream this call creates is kept after its last write, from one hour
        up to the service's maximum; without it the service's default applies. `metadata`, string keys to
        string values of at most 4 KiB as JSON, is recorded on a stream this call creates and changed only by
        `update_metadata`; `StreamInfo.metadata` returns it and `Stream.objects.list` filters on it. Neither
        has an effect on a stream that already exists. `update_metadata`, `annotate` and
        `annotations` never create a stream.

        `region` selects the region the Stream lives in, `us-east` or `us-west`; every request this handle
        makes goes to that region's service, and a Stream is only visible in the region it was created in.

        Once this handle reaches a Stream, it stays with that Stream. If the Stream is deleted or expires,
        open a new handle to use another Stream with the same name.
        """
        _check_retention(retention)
        _check_metadata(metadata)
        _check_name(name)
        return _Stream(
            name,
            _get_environment_name(environment_name),
            create_if_missing,
            retention,
            client,
            metadata=metadata,
            region=_check_region(region),
        )

    @staticmethod
    def from_token(token: str, *, name: str, region: StreamRegion = "us-east") -> "_Stream":
        """Reference the Stream named `name` with an access token from `Stream.create_token`, in place of Modal
        credentials.

        The handle supports the operations the token's access allows until it expires; others raise
        `PermissionDeniedError`, and an expired token raises `AuthError`. A handle inside the Sandbox a
        token was created for (`sandbox=`) instead replaces the expired token with a new one and continues;
        the Sandbox must be created with `include_oidc_identity_token=True`.

        `region` selects the region the Stream lives in, `us-east` or `us-west`, and must match the handle
        that created `token`.
        """
        if not isinstance(token, str) or not token:
            raise InvalidError("`token` must be a non-empty string.")
        _check_name(name)
        return _Stream(name, "", False, None, None, token, region=_check_region(region))

    async def create_token(
        self,
        *,
        access: Literal["read", "write", "write_metadata", "write_annotations"] = "write",
        ttl: timedelta = timedelta(hours=1),
        create_if_missing: bool = False,
        retention: timedelta | None = None,
        sandbox: _Sandbox | None = None,
    ) -> StreamToken:
        """Create an access token for this Stream, for code without Modal credentials such as a Sandbox
        or a browser; see `Stream.from_token`.

        A `read` token can read entries and list annotations, including their authors and principals.
        A `write` token can append and acquire the stream, even from the writer that created the token.
        Outside sensitive environments it can also read entries and seal the stream. It cannot list or add
        annotations. The token is valid for `ttl`, at most one hour.
        `create_if_missing` and `retention` create the stream as `Stream.from_name` does, with this handle's
        `metadata`. Once the handle has reached a Stream, `create_if_missing` cannot recreate it.

        A `write_metadata` token can only call `update_metadata`, and a `write_annotations` token can only
        call `annotate`. Neither can be bound to a Sandbox.

        A `read` or `write` token for a `sandbox` keeps working inside that Sandbox beyond `ttl`: a handle from
        `Stream.from_token` there replaces it when it expires, proving it runs in the Sandbox with the
        Sandbox's identity token. The Sandbox must be created with `include_oidc_identity_token=True`.
        """
        if self._token is not None:
            raise InvalidError("Access tokens can only be created with Modal credentials.")
        if access not in ("read", "write", "write_metadata", "write_annotations"):
            raise InvalidError("`access` must be 'read', 'write', 'write_metadata' or 'write_annotations'.")
        if not timedelta(seconds=1) <= ttl <= MAX_TOKEN_TTL:
            raise InvalidError("`ttl` must be between one second and one hour.")
        body: dict[str, Any] = {"access": access, "ttl_s": int(ttl.total_seconds())}
        if retention is not None and not create_if_missing:
            raise InvalidError("`retention` requires `create_if_missing=True`.")
        _check_retention(retention)
        if sandbox is not None:
            body["sandbox_id"] = sandbox.object_id
        async with self._lock if self._incarnation is None else nullcontext():
            if self._incarnation is None and (self._create_if_missing or create_if_missing):
                # The service checks ownership before creating a stream for a read token.
                body["create_if_missing"] = True
                body.update(self._creation_options(self._retention if self._create_if_missing else retention))
            data, headers = await self._call("POST", f"{self._path}/tokens", body)
            if self._incarnation is None:
                self._bind(headers.get(INCARNATION_HEADER))
        out = json.loads(data)
        return StreamToken(out["token"], datetime.fromtimestamp(out["expires_at"], tz=UTC))

    async def _headers(self) -> dict[str, str]:
        if self._token is not None:
            return {"Authorization": f"Bearer {self._token}"}
        if self._client is None:
            self._client = await _Client.from_env()
        if not self._environment_name:
            self._environment_name = (await _Environment.from_context(client=self._client).hydrate()).name or ""
        manager = self._client._environment_auth_token_manager(self._environment_name)
        held = manager._token
        token = await manager.get_token()
        if token == held and manager._is_expired():
            # The client returns its expired token when Modal fails to renew it, so the outage is what to report.
            raise ServiceError(f"Stream '{self.name}': Modal could not renew this client's expired credentials")
        headers = {"Authorization": f"Bearer {token}", ENVIRONMENT_HEADER: self._environment_name}
        if self._incarnation is not None:
            headers[INCARNATION_HEADER] = self._incarnation
        return headers

    async def _call(
        self,
        method: str,
        path: str,
        body: Any = None,
        params: Mapping[str, Any] | None = None,
        retry: bool = True,
        headers: Mapping[str, str] | None = None,
        content: bytes | None = None,
        timeout: float = REQUEST_TIMEOUT_S,
        admit: Callable[[int | None], Awaitable[bool]] | None = None,
        read_idle_timeout: float | None = None,
        unbounded: bool = False,
    ) -> tuple[bytes, Mapping[str, str]]:
        """One request to the streams service, or to an absolute `path`, retried on transient failures until
        `RETRY_DEADLINE_S` passes, if `retry`, and once with a refreshed token if its token has expired.
        `headers` replaces the handle's credentials. `admit` sees the response's Content-Length before its body is
        read; when it returns False the response is closed unread and `_Deferred` is raised. `unbounded` sends a request
        that the service holds open on the session without a connection limit."""
        import aiohttp

        client_timeout = (
            aiohttp.ClientTimeout(total=None, connect=REQUEST_TIMEOUT_S, sock_read=read_idle_timeout)
            if read_idle_timeout is not None
            else aiohttp.ClientTimeout(total=timeout)
        )
        deadline = time.monotonic() + RETRY_DEADLINE_S
        attempt, renewed = 0, False
        while True:
            _resolve_on_daemon_threads()
            attempt += 1
            sent = headers if headers is not None else await self._headers()
            token = self._token
            try:
                async with ClientSessionRegistry.get_session(unbounded=unbounded).request(
                    method,
                    path if "://" in path else _service_url(self._region) + path,
                    json=body,
                    data=content,
                    params=params,
                    headers=sent,
                    timeout=client_timeout,
                ) as resp:
                    if admit is not None and resp.status < 400 and not await admit(resp.content_length):
                        raise _Deferred
                    data = await resp.read()
                    if resp.status < 400:
                        return data, resp.headers
                    error_for = _storage_error_for if "://" in path else _error_for
                    raise error_for(resp.status, data, self.name)
            except _Deferred:
                raise
            except AuthError:
                if headers is not None or token is None:
                    raise
                if self._token == token:
                    if renewed or not await self._renew(token):
                        raise
                    renewed = True
            except (TimeoutError, aiohttp.ClientError, _Transient) as exc:
                delay = _backoff(attempt)
                if not retry or time.monotonic() + delay > deadline:
                    raise self._unreachable(exc) from None
                await asyncio.sleep(delay)

    async def _put_blob(self, upload: _Upload, *, retry: bool) -> str:
        """Upload a value for this stream and return the reference an entry holds in its place."""
        await self._ensure_bound(retry=retry)
        if len(upload.data) > MAX_SINGLE_PART_BYTES:
            if upload.part_sha256s is None:
                try:
                    upload.part_sha256s = await asyncio.to_thread(
                        get_part_sha256s_base64, upload.data, UPLOAD_PART_BYTES
                    )
                except RuntimeError:
                    # Hashing needs the thread pool, which stops at exit before threads that can still append do.
                    if not concurrent.futures.thread._shutdown:
                        raise
                    upload.part_sha256s = get_part_sha256s_base64(upload.data, UPLOAD_PART_BYTES)
            parts = {
                "size": len(upload.data),
                "part_length": UPLOAD_PART_BYTES,
                "part_sha256s_base64": upload.part_sha256s,
            }
            # Storage can drop an upload it never refused, so new URLs may take the same parts before they expire.
            deadline = time.monotonic() + RETRY_DEADLINE_S
            attempt = 0
            while True:
                try:
                    response, _ = await self._call("POST", f"{self._path}/blobs", parts, retry=retry)
                except _TooLarge:
                    raise
                except InvalidError as exc:
                    # A service that predates uploads in parts refuses their fields, and takes the value in one part.
                    logger.warning(f"Stream '{self.name}': uploading a value in one part: {exc}")
                    break
                attempt += 1
                try:
                    out = json.loads(response)
                    await self._put_parts(out, upload.data, upload.part_sha256s)
                    return out["ref"]
                except ServiceError as exc:
                    delay = _backoff(attempt)
                    if not retry or time.monotonic() + delay > deadline:
                        raise
                    logger.debug(f"Stream '{self.name}': retrying a value uploaded in parts: {exc}")
                    await asyncio.sleep(delay)
        if upload.sha256 is None:
            upload.sha256 = hashlib.sha256(upload.data).hexdigest()
        body = {"sha256": upload.sha256, "size": len(upload.data)}
        response, _ = await self._call("POST", f"{self._path}/blobs", body, retry=retry)
        out = json.loads(response)
        await self._transfer("PUT", out["url"], out["headers"], upload.data, retry=retry)
        return out["ref"]

    async def _put_parts(self, out: dict[str, Any], data: bytes, part_sha256s: list[str]) -> None:
        import aiohttp

        try:
            async with asyncio.timeout(BLOB_TIMEOUT_S):
                await perform_multipart_upload(
                    BytesIO(data),
                    content_length=len(data),
                    max_part_size=UPLOAD_PART_BYTES,
                    part_urls=out["part_urls"],
                    completion_url=out["completion_url"],
                    verify_etag=False,
                    part_sha256s_base64=part_sha256s,
                    byte_budget=_ByteBudget(UPLOAD_PARTS_BUDGET_BYTES),
                    completion_headers=out["completion_headers"],
                )
        # The errors raised here drop their causes, which carry the upload URLs.
        except UploadForbiddenError:
            raise PermissionDeniedError(f"{_subject(self.name)}: storage refused a value uploaded in parts") from None
        except UploadRejectedError as exc:
            # The parts themselves were refused, so signing them again produces the same rejection.
            raise InvalidError(f"{_subject(self.name)}: storage rejected a value uploaded in parts: {exc}") from None
        except (TimeoutError, aiohttp.ClientError, ExecutionError) as exc:
            raise ServiceError(
                f"{_subject(self.name)}: could not upload a value in parts: {type(exc).__name__}"
            ) from None

    async def _get_blob(self, ref: str, *, admit: Callable[[int | None], Awaitable[bool]] | None = None) -> bytes:
        out, _ = await self._call("GET", f"{self._path}/blobs/{ref.removeprefix('blob:')}")
        return await self._transfer("GET", json.loads(out)["url"], {}, admit=admit)

    async def _transfer(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        content: bytes | None = None,
        *,
        retry: bool = True,
        admit: Callable[[int | None], Awaitable[bool]] | None = None,
    ) -> bytes:
        # The URL carries its own authorization, so the handle's credentials are not sent with it.
        data, _ = await self._call(
            method, url, headers=headers, content=content, timeout=BLOB_TIMEOUT_S, retry=retry, admit=admit
        )
        return data

    async def _payload(self, value: Any, *, upload: _Upload | None = None, retry: bool = True) -> dict[str, Any]:
        """The entry fields that carry `value`: the value, or a reference to its upload."""
        async with self._uploads:
            async with self._upload_room:
                await self._upload_room.wait_for(lambda: self._upload_bytes < UPLOAD_BUDGET_BYTES)
                data = upload.data if upload else _serialize(value)
                if len(data) <= MAX_VALUE_BYTES:
                    return {"value": _inline_value(data)}
                self._upload_bytes += len(data)
            try:
                return {"ref": await self._put_blob(upload or _Upload(data), retry=retry)}
            finally:
                async with self._upload_room:
                    self._upload_bytes -= len(data)
                    self._upload_room.notify_all()

    async def _resolve(self, event: dict[str, Any]) -> Entry:
        ref = _blob_ref(event)
        return _entry(event, await self._get_blob(ref) if ref else None)

    async def _renew(self, stale: str) -> bool:
        """Whether the access token `stale` has been replaced, refreshing it if this handle can; concurrent
        callers share one refresh."""
        if self._token != stale:
            return True
        if self._refreshing is None or self._refreshing.done():
            self._refreshing = asyncio.create_task(self._refresh())
        # Shielded so a caller that is cancelled does not cancel the refresh others wait on.
        result = await asyncio.shield(self._refreshing)
        if isinstance(result, ServiceError):
            raise result
        return result

    async def _refresh(self) -> bool | ServiceError:
        identity_token = _identity_token()
        if identity_token is None:
            return False
        try:
            data, _ = await self._call(
                "POST",
                "/v1/tokens/refresh",
                {"identity_token": identity_token},
                headers={"Authorization": f"Bearer {self._token}"},
            )
        except Error as exc:
            # Tokens created without a Sandbox cannot be refreshed, so a refused refresh is expected.
            logger.debug(f"Stream '{self.name}': could not refresh the access token: {exc}")
            return exc if isinstance(exc, ServiceError) else False
        self._token = json.loads(data)["token"]
        return True

    def _unreachable(self, exc: Exception) -> Exception:
        if isinstance(exc, _Transient):
            return exc
        # aiohttp exceptions carry the request's URL and headers, which hold credentials.
        return ServiceError(f"{_subject(self.name)}: could not reach the streams service: {type(exc).__name__}")

    def _creation_options(self, retention: timedelta | None) -> dict[str, Any]:
        options: dict[str, Any] = {}
        if retention is not None:
            options["retention_s"] = int(retention.total_seconds())
        if self._metadata:
            options["meta"] = self._metadata
        return options

    def _bind(self, incarnation: str | None) -> None:
        if not incarnation:
            raise VersionError(f"{_subject(self.name)}: the Streams service is too old for this client.")
        self._incarnation = incarnation

    def _bind_writer(self, data: bytes, headers: Mapping[str, str]) -> None:
        self._bind(headers.get(INCARNATION_HEADER))
        self._gen = json.loads(data)["gen"]

    async def _get_run(self, *, retry: bool = True) -> dict[str, Any]:
        data, _ = await self._call("GET", self._path, retry=retry)
        return json.loads(data)

    async def _ensure_bound(self, *, retry: bool = True, existing_only: bool = False) -> dict[str, Any] | None:
        """Bind once, returning the record if the caller can reuse the initial lookup."""
        # An access token is already scoped to one incarnation.
        if self._token is not None or self._incarnation is not None:
            return None
        async with self._lock:
            if self._incarnation is not None:
                return None
            if self._create_if_missing and not existing_only:
                body = {"run_id": self.name, **self._creation_options(self._retention)}
                try:
                    data, headers = await self._call("POST", "/v1/runs", body, retry=retry)
                except AlreadyExistsError:
                    pass
                else:
                    self._bind_writer(data, headers)
                    return None
            run = await self._get_run(retry=retry)
            self._bind(run.get("incarnation"))
            self._gen = run["gen"]
            return run

    async def _lease(self, *, retry: bool = True) -> int:
        """An acquired handle keeps its own generation. Shared handles follow the current one."""
        await self._ensure_bound(retry=retry)
        async with self._lock:
            if self._gen is None:
                run = await self._get_run(retry=retry)
                self._gen = int(run["gen"])
            return self._gen

    async def _write(self, path: str, body: dict[str, Any], retry: bool = True) -> dict[str, Any]:
        """A write under the stream's current generation, resent under the new one if it changes, or under the
        generation an exclusive handle acquired, which is never replaced."""
        for attempt in range(1, FENCED_RETRIES + 1):
            gen = await self._lease(retry=retry)
            try:
                data, _ = await self._call("POST", self._path + path, {**body, "gen": gen}, retry=retry)
                return json.loads(data)
            except _Fenced as exc:
                if self._exclusive:
                    raise StreamFencedError(
                        f"Stream '{self.name}' refused this write attempt because the writer generation changed. "
                        "Please stop using this handle for writes. An earlier append may have succeeded."
                    ) from None
                async with self._lock:
                    if self._gen == gen:
                        self._gen = None
                if attempt == FENCED_RETRIES:
                    raise ConflictError(str(exc)) from None
                await asyncio.sleep(_backoff(attempt))
        raise AssertionError("unreachable")

    async def acquire(self) -> "_Stream":
        """Take over writing to this stream from any handle that acquired it before, and return a handle
        for the new writer.

        An acquired handle can append new values until another writer acquires the stream.
        It can seal the stream only if the caller already has permission to do so.
        A write with a stale generation raises `StreamFencedError`. Without `expected_last_seq`, repeating
        only values already stored under their original idempotency keys can still succeed.

        Handles that never acquired the stream continue to share it with the latest acquired handle.
        Every writer that needs to exclude the others should acquire. Acquisition leaves `trim` permissions
        unchanged. Acquiring a sealed stream raises `ConflictError`.

        The SDK does not retry an acquire after a transient failure because it could take the stream back
        from a newer writer. A `ServiceError` leaves the outcome uncertain.

        Examples:
            ```python notest
            from modal._stream import Stream

            exclusive = Stream.from_name("my-stream", create_if_missing=True).acquire()
            exclusive.append({"role": "user", "content": "hi"}, idempotency_key="turn-1")
            ```
        """
        await self._ensure_bound()
        try:
            data, headers = await self._call("POST", f"{self._path}/acquire", {}, retry=False)
        except ServiceError as exc:
            raise ServiceError(
                f"It is unknown whether `acquire` took the stream '{self.name}'. "
                "Call `acquire` again only if this writer should take over from any writer that acquired it since."
            ) from exc
        handle = _Stream(self.name, self._environment_name, False, None, self._client, self._token, region=self._region)
        handle._bind_writer(data, headers)
        handle._exclusive = True
        return handle

    async def append(
        self, value: Any, *, idempotency_key: str | None = None, expected_last_seq: int | None = None
    ) -> AppendResult:
        """Append a JSON-serializable value of at most 1 GiB and return its sequence number. A value over
        64 KiB is uploaded before its entry is written; reads return it like any other.

        An unconditional retry with the same `idempotency_key` and value returns the original result with
        `deduped=True`. The same key with a different value raises `IdempotencyConflict`.

        With `expected_last_seq`, the value is written only if the stream's latest entry is at that sequence
        number (0 for an empty stream), else `HeadMismatch` is raised. It needs an `idempotency_key`, since a
        retry with the same key and value can return the original result even after later appends.

        A `StreamFencedError` means the stream refused this attempt because the handle's generation was
        stale. An earlier attempt may have stored the value, even when a conditional retry is refused.
        """
        keys = None if idempotency_key is None else [idempotency_key]
        return (await self.append_many([value], idempotency_keys=keys, expected_last_seq=expected_last_seq))[0]

    async def append_many(
        self,
        values: Iterable[Any],
        *,
        idempotency_keys: Sequence[str] | None = None,
        idempotency_key: str | None = None,
        expected_last_seq: int | None = None,
    ) -> list[AppendResult]:
        """Append several values in one request, in order; see `append`. If any key conflicts, none
        of the values is written.

        `idempotency_key` is one key for the whole call, in place of `idempotency_keys`: repeating the call
        returns the original results with `deduped=True`, and a different number of values or any changed
        value raises `IdempotencyConflict`. It never matches a key given per value, including `append`'s
        `idempotency_key`, and the entries it writes read back with keys derived from it.

        `expected_last_seq` applies to the call as a whole, as in `append`, and needs a key of either kind.
        """
        if isinstance(values, (str, bytes, bytearray, Mapping)):
            raise InvalidError("`values` must be an iterable of JSON values, not a single string, bytes or mapping.")
        if isinstance(idempotency_keys, str):
            raise InvalidError(
                "`idempotency_keys` takes one key per value; pass one key for the call as `idempotency_key`."
            )
        if idempotency_key is not None and not isinstance(idempotency_key, str):
            raise InvalidError("`idempotency_key` must be a string.")
        if idempotency_key is not None and idempotency_keys is not None:
            raise InvalidError("Pass `idempotency_key` or `idempotency_keys`, not both.")
        values = list(values)
        if idempotency_key is not None and not values:
            raise InvalidError("`idempotency_key` needs at least one value.")
        if idempotency_key is not None and not 1 <= len(idempotency_key.encode()) <= MAX_REQUEST_KEY_BYTES:
            raise InvalidError(f"`idempotency_key` must be 1 to {MAX_REQUEST_KEY_BYTES} bytes of UTF-8.")
        if expected_last_seq is not None and (
            isinstance(expected_last_seq, bool)
            or not isinstance(expected_last_seq, int)
            or not 0 <= expected_last_seq < 2**64
        ):
            raise InvalidError("`expected_last_seq` must be an unsigned 64-bit integer.")
        if not values:
            return []
        condition: dict[str, Any] = {} if expected_last_seq is None else {"expected_head": expected_last_seq}
        if condition and idempotency_key is None and not (idempotency_keys and all(idempotency_keys)):
            raise InvalidError(
                "`expected_last_seq` needs idempotency keys, so a retry is recognized as the same write."
            )
        if idempotency_key is not None:
            payloads = await asyncio.gather(*(self._payload(value) for value in values))
            events = [{"kind": "value", **payload} for payload in payloads]
            return await self._append_events(events, request_id=idempotency_key, **condition)
        if idempotency_keys is None:
            idempotency_keys = [uuid.uuid4().hex for _ in values]
        elif len(idempotency_keys) != len(values):
            raise InvalidError("`idempotency_keys` must have one key per value.")
        if len(set(idempotency_keys)) != len(idempotency_keys):
            raise InvalidError("`idempotency_keys` must be distinct within one call.")
        payloads = await asyncio.gather(*(self._payload(value) for value in values))
        return await self._append(list(zip(idempotency_keys, payloads)), **condition)

    async def _append(
        self, entries: list[tuple[str, dict[str, Any]]], retry: bool = True, **fields: Any
    ) -> list[AppendResult]:
        events = [{"op_id": key, "kind": "value", **payload} for key, payload in entries]
        return await self._append_events(events, retry, **fields)

    async def _append_events(
        self, events: list[dict[str, Any]], retry: bool = True, **fields: Any
    ) -> list[AppendResult]:
        # A route of its own, so a service without conditional appends refuses one instead of ignoring the condition.
        path = "/append_if_head" if "expected_head" in fields else "/append"
        out = await self._write(path, {**fields, "events": events}, retry)
        return [AppendResult(int(r["seq"]), bool(r.get("deduped"))) for r in out["results"]]

    async def info(self) -> StreamInfo:
        """The stream's latest sequence number, whether it is sealed, and when it was created, last written
        and is due to expire."""
        run = await self._ensure_bound() or await self._get_run()
        return _info(self.name, run)

    async def update_metadata(
        self, metadata: Mapping[str, str | None], *, expected_version: int | None = None
    ) -> StreamInfo:
        """Update metadata on an existing stream and return the stream's state.

        Set a key to `None` to remove it. Omitted keys keep their values. The resulting metadata must
        fit in 4 KiB of JSON. Updates work on sealed streams and do not extend retention.

        Callers without read access, including holders of a `write_metadata` token, receive empty `metadata`.

        With `expected_version`, the patch raises `ConflictError` if `StreamInfo.meta_version` differs.
        Even without a version, a patch that changes nothing can raise `ConflictError` if a concurrent
        patch changes the stream's metadata while it waits.

        Without `expected_version`, the SDK does not retry the patch because it could overwrite a later
        edit. With or without a version, a `ServiceError` can mean the patch already applied.
        """
        _check_metadata(metadata, deletes=True)
        # One key for every attempt, so a retried request that already applied is answered, not refused.
        body: dict[str, Any] = {"op_id": uuid.uuid4().hex, "meta": dict(metadata)}
        if expected_version is not None:
            body["expected_version"] = expected_version
        await self._ensure_bound(existing_only=True)
        data, _ = await self._call("PATCH", f"{self._path}/metadata", body, retry=expected_version is not None)
        return _info(self.name, json.loads(data))

    async def annotate(
        self,
        name: str,
        value: Any,
        *,
        source: Literal["human", "judge", "rule"],
        author: str,
        target_kind: Literal["conversation", "turn", "span"] = "conversation",
        target_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> Annotation:
        """Attach the JSON `value` to the stream under `name`, or to one of its turns or spans by `target_kind`
        and `target_id`, and return it as stored. `source` says what made the judgment and `author` who.

        Annotations are separate from entries and can be added to a sealed stream. They expire or are
        deleted with the stream and do not extend its retention. To annotate the stream you read, reuse
        the same handle. If the stream has since been replaced, the annotation raises `NotFoundError`.

        Repeating an annotation with the same `idempotency_key` returns the original. Reusing the key for
        a different annotation raises `IdempotencyConflict`. The latest annotation for a target, name, source
        and author supersedes earlier ones, and a `None` value retracts them.
        """
        _check_target(target_kind, target_id)
        body = {
            "op_id": uuid.uuid4().hex if idempotency_key is None else idempotency_key,
            "name": name,
            "value": value,
            "source": source,
            "author": author,
            "target_kind": target_kind,
            "target_id": target_id,
        }
        # Retries reuse `op_id`, so they must send the same value even if the caller changes `value` meanwhile.
        body = json.loads(_serialize(body))
        await self._ensure_bound(existing_only=True)
        data, _ = await self._call("POST", f"{self._path}/annotations", body)
        return _annotation(json.loads(data))

    async def annotations(
        self,
        *,
        target_kind: Literal["conversation", "turn", "span"] | None = None,
        target_id: str | None = None,
        after_seq: int | None = None,
        limit: int | None = None,
    ) -> list[Annotation]:
        """The stream's annotations in the order they were added, superseded ones included: those after
        sequence number `after_seq`, for `target_kind` (and `target_id`) if given, up to `limit` of them."""
        if limit is not None and limit < 0:
            raise InvalidError("`limit` cannot be negative.")
        _check_target(target_kind, target_id)
        if limit == 0:
            return []
        await self._ensure_bound(existing_only=True)
        query = {k: v for k, v in (("target_kind", target_kind), ("target_id", target_id)) if v is not None}
        found: list[Annotation] = []
        while limit is None or len(found) < limit:
            # The service counts annotations it examines toward `limit`, not those it returns, so a filtered
            # listing asks for full pages and keeps only `limit` of what matches.
            page_size = READ_PAGE_SIZE if limit is None or query else min(READ_PAGE_SIZE, limit - len(found))
            params: dict[str, Any] = {"limit": page_size, **query}
            if after_seq is not None:
                params["after_seq"] = after_seq
            data, _ = await self._call("GET", f"{self._path}/annotations", params=params)
            page = json.loads(data)
            found.extend(_annotation(record) for record in page["annotations"])
            # A page can hold fewer than `limit` annotations, so only a missing cursor ends the listing.
            after_seq = page.get("next_after_seq")
            if after_seq is None:
                break
        return found[:limit]

    async def __getitem__(self, seq: int) -> Entry:
        """The entry at sequence number `seq`; raises `IndexError` past the end of the stream and
        `StreamTrimmedError` before its first kept entry. Use `read` for a range of entries."""
        if not isinstance(seq, int):
            raise TypeError("Streams are indexed by sequence number; use `read` for a range of entries.")
        if seq < 1:
            raise IndexError(f"Stream '{self.name}' sequence numbers start at 1.")
        await self._ensure_bound()
        data, _ = await self._call("GET", f"{self._path}/events", params={"from_seq": seq, "limit": 1})
        line = next((line for line in data.splitlines() if line.strip()), None)
        if line is None:
            raise IndexError(f"Stream '{self.name}' has no entry {seq}.")
        return await self._resolve(json.loads(line))

    def __aiter__(self) -> NoReturn:
        raise TypeError("Streams are not directly iterable. Use `stream.read()` or `stream.read.aio()`.")

    def __contains__(self, value: object) -> NoReturn:
        raise TypeError("Streams do not support membership tests. Use `stream.read()` to iterate over entries.")

    async def read(
        self,
        start: int | None = None,
        *,
        follow: bool = False,
        end: int | None = None,
        limit: int | None = None,
        wait: bool = False,
        include_seal: bool = False,
    ) -> AsyncGenerator[Entry, None]:
        """Iterate over the stream's entries from sequence number `start`, or from its first kept entry,
        stopping before sequence number `end` or after `limit` entries. Reading entries that `trim` dropped
        raises `StreamTrimmedError`, including entries dropped while the read waits or follows.

        The final `seal` entry is omitted unless `include_seal=True`, which a loop of `wait=True` reads
        needs to see that the stream has ended.

        With `wait=True`, a read that finds no entries waits up to 30 seconds for the first one, in a single
        request, and yields nothing if none arrives in that time or the stream is sealed.

        With `follow=True`, keep waiting for new entries until the stream is sealed or the read reaches
        `end` or `limit`, reconnecting after the last entry when the connection drops.
        """
        if wait and follow:
            raise InvalidError("`wait` applies only without `follow`, which already waits for new entries.")
        if limit is not None and limit < 1:
            raise InvalidError("`limit` must be at least 1.")
        if start == 0:
            # A start of 0 means sequence number 1, so on a trimmed stream it raises like any earlier start.
            start = 1
        if end is not None and end <= max(start or 1, 1):
            if self._create_if_missing:
                await self._ensure_bound()
            return
        run = await self._ensure_bound()
        if follow and start is None:
            # Fixed before connecting so a concurrent trim raises instead of skipping entries.
            run = run or await self._get_run()
            start = int(run.get("first_seq", 1))
        first = 1 if start is None else max(start, 1)
        # Without `start`, `limit` counts from the first entry kept, which the read learns from its first response.
        stop = end if start is None else _read_stop(first, end, limit)
        if stop is not None and stop <= first:
            return
        entries = (
            self._follow(first if start is None else start, stop) if follow else self._replay(start, stop, limit, wait)
        )
        async with aclosing(entries):
            async for entry in entries:
                if include_seal or entry.idempotency_key != "dlog:seal":
                    yield entry

    async def _replay(
        self, start: int | None, stop: int | None, limit: int | None, wait: bool
    ) -> AsyncGenerator[Entry, None]:
        async def read_page(start: int | None, stop: int | None, wait: bool = False) -> tuple[bytes, Mapping[str, str]]:
            params: dict[str, Any] = {"limit": READ_PAGE_SIZE}
            if start is not None:
                params["from_seq"] = start
            elif limit is not None:
                params["limit"] = min(limit, READ_PAGE_SIZE)
            if stop is not None:
                params["to_seq"] = stop - 1
            if wait:
                params["wait"] = "true"
            return await self._call(
                "GET",
                f"{self._path}/events",
                params=params,
                read_idle_timeout=WAITED_READ_TIMEOUT_S if wait else REQUEST_TIMEOUT_S,
                unbounded=wait,
            )

        # Only the first page waits; the rest of the range is read as far as it has been written.
        data, headers = await read_page(start, stop, wait)
        prefetch = None
        downloads: dict[int, asyncio.Task[bytes]] = {}
        held_bytes, current = 0, 0
        room = asyncio.Condition()
        charges: dict[int, int] = {}

        async def release(index: int) -> None:
            nonlocal held_bytes
            async with room:
                held_bytes -= charges.pop(index, 0)
                room.notify_all()

        async def download(index: int, ref: str) -> bytes:
            size = 0

            def fits() -> bool:
                # The entry the reader has reached is always downloaded, however large; a later one needs room,
                # and one of unknown size reserves the whole budget.
                return index <= current or held_bytes + size <= READ_BLOB_BUDGET_BYTES

            async def admit(content_length: int | None) -> bool:
                nonlocal size, held_bytes
                size = READ_BLOB_BUDGET_BYTES if content_length is None else content_length
                async with room:
                    held_bytes -= charges.pop(index, 0)
                    if not fits():
                        room.notify_all()
                        return False
                    charges[index] = size
                    held_bytes += size
                    return True

            try:
                while True:
                    try:
                        return await self._get_blob(ref, admit=admit)
                    except _Deferred:
                        async with room:
                            await room.wait_for(fits)
            except BaseException:
                # A download that fails or is cancelled returns what it reserved, as no entry will release it.
                await release(index)
                raise

        try:
            while True:
                events = [json.loads(line) for line in data.splitlines() if line.strip()]
                del data
                if not events:
                    return
                if start is None:
                    stop = _read_stop(int(events[0]["seq"]), stop, limit)
                start = int(headers["x-dlog-next-seq"])
                has_more = start <= int(headers["x-dlog-head-seq"]) and (stop is None or start < stop)
                if has_more:
                    prefetch = asyncio.create_task(read_page(start, stop))

                lookahead = 0
                for i, event in enumerate(events):
                    while lookahead < len(events) and len(downloads) < READ_BLOB_CONCURRENCY:
                        if ref := _blob_ref(events[lookahead]):
                            downloads[lookahead] = asyncio.create_task(download(lookahead, ref))
                        lookahead += 1
                    async with room:
                        current = i
                        room.notify_all()
                    # The body is not kept in a local, so it is free once the entry has been decoded.
                    yield _entry(event, await downloads.pop(i) if i in downloads else None)
                    await release(i)

                if not has_more:
                    return
                if prefetch is None:
                    prefetch = asyncio.create_task(read_page(start, stop))
                data, headers = await prefetch
                prefetch = None
        finally:
            pending: list[asyncio.Task[Any]] = list(downloads.values())
            if prefetch is not None:
                pending.append(prefetch)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            for index in list(charges):
                await release(index)

    async def _follow(self, start: int, stop: int | None) -> AsyncGenerator[Entry, None]:
        import aiohttp

        timeout = aiohttp.ClientTimeout(total=None, sock_connect=REQUEST_TIMEOUT_S, sock_read=FOLLOW_IDLE_TIMEOUT_S)
        failures, deadline, renewed = 0, 0.0, False
        while True:
            _resolve_on_daemon_threads()
            params: dict[str, Any] = {"follow": "true", "from_seq": start}
            headers = await self._headers()
            token = self._token
            try:
                async with ClientSessionRegistry.get_session(unbounded=True).get(
                    _service_url(self._region) + self._path + "/events",
                    params=params,
                    headers=headers,
                    timeout=timeout,
                ) as resp:
                    if resp.status >= 400:
                        raise _error_for(resp.status, await resp.read(), self.name)
                    async for event, data in _sse_messages(resp.content):
                        if event == "sealed":
                            return
                        if event == "error":
                            err = json.loads(data)
                            raise _error_for(
                                int(err.get("status", 500)), json.dumps({"error": err}).encode(), self.name
                            )
                        if event != "message":
                            continue
                        raw = json.loads(data)
                        if stop is not None and int(raw["seq"]) >= stop:
                            return
                        entry = await self._resolve(raw)
                        start, failures, renewed = entry.seq + 1, 0, False
                        yield entry
                        if stop is not None and start >= stop:
                            return
            except AuthError:
                if token is None or renewed or not await self._renew(token):
                    raise
                renewed = True
                continue
            except (TimeoutError, aiohttp.ClientError, _Transient) as exc:
                failures += 1
                if failures == 1:
                    deadline = time.monotonic() + RETRY_DEADLINE_S
                delay = _backoff(failures)
                if time.monotonic() + delay > deadline:
                    raise self._unreachable(exc) from None
                await asyncio.sleep(delay)
                continue
            # The service ended the follow without a seal, as it does every few minutes; reopen it after the last entry.
            failures = 0
            await asyncio.sleep(FOLLOW_REOPEN_DELAY_S)

    async def fork(self, name: str, *, at: int | None = None, retention: timedelta | None = None) -> "_Stream":
        """Create a Stream named `name` that starts with this stream's entries through sequence number `at`,
        or all of them but a final `seal` by default, and continues independently from there.

        The fork reads those entries from this stream without copying them, and keeps them even if this
        stream is deleted or expires. Entries this stream has trimmed stay trimmed in the fork. `retention`
        applies to the fork as in `Stream.from_name`; without it the fork keeps this stream's retention.
        """
        _check_name(name)
        _check_retention(retention)
        parent = await self._ensure_bound()
        if at is None:
            # A fixed fork point lets a retry recognize the fork its first attempt created.
            parent = parent or await self._get_run()
            at = int(parent["sealed_seq"]) - 1 if parent.get("sealed") else int(parent["head_seq"])
        body: dict[str, Any] = {"run_id": name, "parent_run_id": self.name, "fork_seq": at}
        if retention is not None:
            body["retention_s"] = int(retention.total_seconds())
        fork = _Stream(name, self._environment_name, False, None, self._client, region=self._region)
        try:
            data, headers = await self._call("POST", "/v1/runs", body)
            fork._bind_writer(data, headers)
        except AlreadyExistsError:
            # A retried create whose first attempt succeeded finds the fork it made.
            run = await fork._ensure_bound()
            assert run is not None
            if run.get("parent_incarnation") != self._incarnation or run.get("fork_seq") != at:
                raise
        return fork

    async def seal(self) -> int:
        """Close the stream to writers and return the sequence number of its final `seal` entry."""
        return int((await self._write("/seal", {}))["sealed_seq"])

    async def trim(self, *, until: int) -> int:
        """Drop the entries before sequence number `until` from reads and return the sequence number of the
        first entry kept, where reads without `start` then begin; `until` is at most one past the latest entry.

        Reading a dropped entry raises `StreamTrimmedError`, but appending with its idempotency key still
        returns its original result. Trimming never renumbers entries, and an `until` before the first kept
        entry changes nothing. Trimming requires Modal credentials.
        """
        await self._ensure_bound()
        data, _ = await self._call("POST", f"{self._path}/trim", {"until_seq": until})
        return int(json.loads(data)["first_seq"])

    def writer(
        self,
        *,
        max_pending_bytes: int = 64 * 1024 * 1024,
        overflow: Literal["block", "drop"] = "block",
        on_written: Callable[[str, AppendResult], None] | None = None,
        on_reject: Callable[[Rejected], tuple[str, Any] | None] | None = None,
        on_drop: Callable[[str, Any], None] | None = None,
    ) -> "_StreamWriter":
        """A writer that appends in the background, batching values that arrive while a write is in flight."""
        if max_pending_bytes < 1:
            raise InvalidError("`max_pending_bytes` must be positive.")
        if overflow not in ("block", "drop"):
            raise InvalidError("`overflow` must be 'block' or 'drop'.")
        return _StreamWriter(self, _Budget(max_pending_bytes), overflow, on_written, on_reject, on_drop)


def _snapshot(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _snapshot(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_snapshot(v) for v in value]
    return value


class _Budget:
    """Bytes queued by the writers that share it. A writer with nothing queued may go over `limit` with one value,
    unless the budget is `strict`."""

    limit: int
    strict: bool
    used: int

    def __init__(self, limit: int, *, strict: bool = False):
        self.limit = limit
        self.strict = strict
        self.used = 0
        self._lock = threading.Lock()

    def take(self, size: int, *, force: bool = False) -> bool:
        with self._lock:
            if self.used + size > self.limit and (self.strict or not force):
                return False
            self.used += size
            return True

    def give(self, size: int) -> None:
        if size:
            with self._lock:
                self.used -= size


class _Queued:
    def __init__(self, key: str, value: Any, *, keep_value: bool):
        self.key = key
        try:
            self.value = _snapshot(value) if keep_value else None
        except (TypeError, ValueError, RecursionError) as exc:
            raise InvalidError(f"Stream values must be JSON-serializable: {exc}") from None
        data = _serialize(self.value if keep_value else value)
        self.payload: dict[str, Any] | _Upload
        if len(data) <= MAX_VALUE_BYTES:
            if keep_value:
                _inline_value(data)
                self.payload = {"value": self.value}
            else:
                self.payload = {"value": _inline_value(data)}
        else:
            self.payload = _Upload(data)
        self.size = len(data) + WRITER_ENTRY_OVERHEAD_BYTES
        self.too_large_rejected = False


def _finish_open_writers(
    finish: Callable[..., Coroutine[Any, Any, int]],
) -> list[tuple["_StreamWriter", concurrent.futures.Future]]:
    """Run `finish` on every writer this process has open. Exit does this twice, each for half of its timeout."""
    timeout = WRITER_EXIT_TIMEOUT_S / 2
    for _ in range(3):
        try:
            open_writers = list(_open_writers)
            break
        except RuntimeError:
            # Another thread created a writer while the registry was being read.
            continue
    else:
        open_writers = []
    finishing = []
    for writer in open_writers:
        # A forked child inherits the registry, but the loop that runs these writers stayed in the parent.
        if writer._pid == os.getpid():
            setattr(writer._loop, "getaddrinfo", _getaddrinfo_on_daemon_thread)
            finishing.append((writer, asyncio.run_coroutine_threadsafe(finish(writer, timeout=timeout), writer._loop)))
    # One deadline for every writer, so a stalled stream cannot use up the time of the others. The extra second lets
    # a writer that times out return its own count of what is left.
    concurrent.futures.wait([future for _, future in finishing], timeout=timeout + 1)
    return finishing


def _resolve_on_daemon_threads() -> None:
    """Make the running loop resolve hostnames on daemon threads once CPython has stopped its thread pool."""
    loop = asyncio.get_running_loop()
    if "getaddrinfo" in vars(loop):
        return
    on_thread_pool = loop.getaddrinfo

    async def getaddrinfo(*args: Any, **kwargs: Any) -> Any:
        try:
            return await on_thread_pool(*args, **kwargs)
        except RuntimeError:
            # The pool refuses work once CPython starts shutting down; another RuntimeError is a real failure.
            if not concurrent.futures.thread._shutdown:
                raise
        return await _getaddrinfo_on_daemon_thread(*args, **kwargs)

    loop.getaddrinfo = getaddrinfo  # type: ignore[method-assign]


async def _getaddrinfo_on_daemon_thread(*args: Any, **kwargs: Any) -> Any:
    """Look up a hostname without the event loop's thread pool, which CPython stops before it joins other threads."""
    loop = asyncio.get_running_loop()
    future = loop.create_future()

    def finish(addresses: Any, error: Exception | None) -> None:
        if future.cancelled():
            return
        if error is not None:
            future.set_exception(error)
        else:
            future.set_result(addresses)

    def look_up() -> None:
        addresses, error = None, None
        try:
            addresses = socket.getaddrinfo(*args, **kwargs)
        except Exception as exc:
            error = exc
        # The loop may have closed during the lookup.
        with suppress(RuntimeError):
            loop.call_soon_threadsafe(finish, addresses, error)

    try:
        threading.Thread(target=look_up, daemon=True).start()
    except RuntimeError:
        # Early CPython 3.12 releases refuse new threads once shutdown begins.
        return socket.getaddrinfo(*args, **kwargs)
    return await future


def _flush_writers_at_exit() -> None:
    """Write what open writers hold, leaving them open for threads that outlive the main thread."""
    _finish_open_writers(_StreamWriter.flush)


def _close_writers_at_exit() -> None:
    """Close the writers a program leaves open, and name the values that could not be confirmed written."""
    for writer, closing in _finish_open_writers(_StreamWriter.close):
        try:
            unconfirmed = closing.result(timeout=0)
        except Exception:
            unconfirmed = len(writer._queue)
        if unconfirmed:
            logger.warning(writer._exit_warning(unconfirmed))


class _StreamWriter:
    """Appends to a Stream from a background task, in order and in batches.

    `append` queues a snapshot and returns True. When there is no room under `max_pending_bytes`
    (JSON bytes plus 512 per value), it waits by default. With `overflow="drop"`, it increments
    `dropped`, calls `on_drop(key, value)` and returns False. An empty queue admits one larger value.
    `append_nowait` works from any thread and runs `on_drop` on the calling thread. It raises `InvalidError`
    for invalid values or more than 64 KiB of JSON, even with `on_reject` set.

    Large uploads run in the background. Transient failures retry indefinitely with waits up to 30 s.

    Invalid values raise on `append`. Conflicts and refused uploads stop the writer and raise on the next
    `append`, `flush` or `close`. To handle these errors, pass `on_reject` and return None to skip the value or a
    `(key, value)` replacement. Change the key on conflict. A replacement can exceed the queue limit.
    `Rejected.value` preserves dictionary keys and represents JSON arrays as lists.
    `on_written` receives each written key and result. Except for drops from `append_nowait`, callbacks run
    on Modal's event loop thread.
    An exception from `on_reject` stops the writer. Use a context manager or call `close` to drain it.
    """

    def __init__(
        self,
        stream: _Stream,
        budget: _Budget,
        overflow: Literal["block", "drop"],
        on_written: Callable[[str, AppendResult], None] | None,
        on_reject: Callable[[Rejected], tuple[str, Any] | None] | None,
        on_drop: Callable[[str, Any], None] | None,
    ):
        """mdmd:hidden"""
        self._stream = stream
        self._budget = budget
        self._overflow = overflow
        self._on_written = on_written
        self._on_reject = on_reject
        self._on_drop = on_drop
        self._loop = synchronizer._get_loop(start=True)
        # Guards the queue and counters against `append_nowait` on other threads.
        self._lock = threading.Lock()
        self._queue: list[_Queued] = []
        self._admission = asyncio.Lock()
        self._dropped = 0
        self._unwritten = 0
        self._waking = False
        self._error: BaseException | None = None
        self._progress = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._closed = False
        self._pid = os.getpid()
        _open_writers.add(self)

    @property
    def dropped(self) -> int:
        """Values dropped under `overflow="drop"` for want of room."""
        if os.getpid() != self._pid:
            return self._dropped
        with self._lock:
            return self._dropped

    def _exit_warning(self, unconfirmed: int) -> str:
        """Name the values a writer left open could not confirm written, and how to write them."""
        values = "value" if unconfirmed == 1 else "values"
        return (
            f"Stream '{self._stream.name}' writer left open at exit with {unconfirmed} {values} not confirmed written."
            " Use `with stream.writer() as w:` to write them before the program ends."
        )

    def _check_forked(self) -> None:
        if os.getpid() != self._pid:
            raise InvalidError("A StreamWriter belongs to the parent process and cannot be used after fork.")

    async def append(self, value: Any, *, idempotency_key: str | None = None) -> bool:
        """Queue a value for background writing. Return False only when dropped for lack of space."""
        self._check_forked()
        # Only one caller may hold encoded bytes while waiting for room.
        async with self._admission:
            with self._lock:
                self._check()
            key = uuid.uuid4().hex if idempotency_key is None else idempotency_key
            try:
                queued = _Queued(key, value, keep_value=self._on_reject is not None)
            except InvalidError as exc:
                reason: Literal["too_large", "unstorable"] = "too_large" if isinstance(exc, _TooLarge) else "unstorable"
                replacement = self._rejected(Rejected(key, reason, value, exc))
                if replacement is None:
                    return True
                key, value = replacement
                queued = _Queued(key, value, keep_value=self._on_reject is not None)
                queued.too_large_rejected = True
            while not self._try_enqueue(queued):
                if self._overflow == "drop":
                    return self._drop(key, value)
                self._progress.clear()
                await self._progress.wait()
        self._start()
        return True

    def append_nowait(self, value: Any, *, idempotency_key: str | None = None) -> bool:
        """Queue up to 64 KiB of JSON from any thread. Without room, drop under `overflow="drop"`
        or raise `asyncio.QueueFull` under `"block"`."""
        self._check_forked()
        with self._lock:
            self._check()
        key = uuid.uuid4().hex if idempotency_key is None else idempotency_key
        queued, _ = self._inline(key, value)
        if not self._try_enqueue(queued):
            if self._overflow == "block":
                raise asyncio.QueueFull
            return self._drop(key, value)
        self._wake_soon()
        return True

    def _append_reserved(self, value: Any, key: str, reserved: int) -> dict[str, Any] | None:
        """Queue an inline value using reserved bytes and return its snapshot, or None with the reservation intact."""
        queued, snapshot = self._inline(key, value)
        if not self._try_enqueue(queued, reserved):
            return None
        self._wake_soon()
        return snapshot

    def _inline(self, key: str, value: Any) -> tuple[_Queued, dict[str, Any]]:
        queued = _Queued(key, value, keep_value=self._on_reject is not None)
        if not isinstance(queued.payload, dict):
            raise _TooLarge(f"`append_nowait` takes values of at most {MAX_VALUE_BYTES} bytes of JSON. Use `append`.")
        return queued, queued.payload["value"]

    def _wake_soon(self) -> None:
        with self._lock:
            if self._waking:
                return
            self._waking = True
        self._loop.call_soon_threadsafe(self._woken)

    def _woken(self) -> None:
        with self._lock:
            self._waking = False
            if self._closed or self._error is not None or not self._queue:
                return
        self._start()

    def _drop(self, key: str, value: Any) -> bool:
        with self._lock:
            self._dropped += 1
        if self._on_drop is not None:
            self._report(self._on_drop, key, value)
        return False

    def _check(self) -> None:
        if self._closed:
            raise InvalidError("This StreamWriter is closed.")
        if self._error is not None:
            raise self._error

    def _try_enqueue(self, queued: _Queued, reserved: int = 0) -> bool:
        with self._lock:
            self._check()
            extra = queued.size - reserved
            if extra > 0 and not self._budget.take(extra, force=not self._queue):
                return False
            if extra < 0:
                self._budget.give(-extra)
            self._queue.append(queued)
            return True

    def _start(self) -> asyncio.Task:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run())
            self._task.add_done_callback(self._settled)
        return self._task

    def _settled(self, task: asyncio.Task) -> None:
        if self._task is task and (self._error is not None or self._unwritten):
            self._discard()

    async def flush(self, *, timeout: float | None = None) -> bool:
        """Wait for queued writes. Return False on timeout or if close discarded any values."""
        self._check_forked()
        with self._lock:
            pending = self._error is None and bool(self._queue)
        if pending:
            try:
                await asyncio.wait_for(self._written(), timeout)
            except TimeoutError:
                if self._error is None:
                    return False
        if self._error is not None:
            raise self._error
        return self._unwritten == 0

    async def _written(self) -> None:
        while True:
            with self._lock:
                if self._error is not None:
                    raise self._error
                if not self._queue or self._unwritten:
                    return
            await asyncio.wait([self._start()])

    async def close(self, *, timeout: float | None = None) -> int:
        """Flush and stop writing. Return the number of values discarded after a timeout."""
        if os.getpid() != self._pid:
            return 0
        with self._lock:
            self._closed = True
        self._progress.set()
        try:
            if not await self.flush(timeout=timeout):
                with self._lock:
                    if self._queue:
                        self._unwritten = len(self._queue)
        finally:
            if self._task is not None:
                self._task.cancel()
                await asyncio.gather(self._task, return_exceptions=True)
        # A cancelled close leaves the queue intact for the next close.
        self._discard()
        _open_writers.discard(self)
        return self._unwritten

    def _discard(self) -> None:
        discarded = len(self._queue)
        if not discarded:
            return
        self._remove(0, discarded)
        logger.warning(f"Stream '{self._stream.name}' writer discarded {discarded} unwritten values")

    async def __aenter__(self) -> "_StreamWriter":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    async def _run(self) -> None:
        try:
            await self._write_queue()
        except Exception as exc:
            # Detach queued payloads without clearing frames that may belong to a suspended caller.
            self._stop(exc.with_traceback(None))

    def _next_batch(self) -> list[_Queued]:
        with self._lock:
            stopped = self._error is not None or not self._queue
        if stopped:
            return []
        batch = self._queue[:WRITER_MAX_BATCH]
        # Hashing a caller's key can call back into the writer.
        keys = set()
        for i, queued in enumerate(batch):
            if queued.key in keys or (i and isinstance(queued.payload, _Upload)):
                del batch[i:]
                break
            keys.add(queued.key)
        return batch

    async def _write_queue(self) -> None:
        failures = 0
        while batch := self._next_batch():
            entries = []
            try:
                for queued in batch:
                    if isinstance(queued.payload, _Upload):
                        queued.payload = await self._stream._payload(queued.value, upload=queued.payload, retry=False)
                    entries.append((queued.key, queued.payload))
                results = await self._stream._append(entries, retry=False)
            except _TooLarge as exc:
                if not isinstance(batch[0].payload, _Upload) or batch[0].too_large_rejected:
                    raise
                self._replace(0, Rejected(batch[0].key, "too_large", batch[0].value, exc.with_traceback(None)))
                continue
            except IdempotencyConflict as exc:
                i = next((i for i, q in enumerate(batch) if q.key == exc.idempotency_key), None)
                if i is None:
                    raise
                self._replace(i, Rejected(batch[i].key, "conflict", batch[i].value, exc.with_traceback(None)))
                continue
            except (ServiceError, AttributeError, *_MODAL_TRANSIENT_ERRORS) as exc:
                if isinstance(exc, AttributeError) and not is_closed_connection_error(exc):
                    raise
                failures += 1
                delay = _backoff(failures, WRITER_RETRY_MAX_DELAY_S)
                log = logger.warning if failures == 1 else logger.debug
                log(f"Stream '{self._stream.name}' writer retrying in {delay:.1f}s: {exc}")
                await asyncio.sleep(delay)
                continue
            failures = 0
            if self._on_written is not None:
                for (key, _), result in zip(entries, results):
                    self._report(self._on_written, key, result)
            self._remove(0, len(batch))

    def _replace(self, i: int, rejected: Rejected) -> None:
        replacement = self._rejected(rejected)
        if replacement is None:
            self._remove(i, i + 1)
            return
        if rejected.reason == "conflict" and replacement[0] == rejected.key:
            raise InvalidError("`on_reject` must return a different idempotency key for a conflicting value.")
        queued = _Queued(*replacement, keep_value=True)
        with self._lock:
            refused = self._queue[i]
            delta = queued.size - refused.size
            if delta > 0:
                self._budget.take(delta, force=True)
            elif delta < 0:
                self._budget.give(-delta)
            queued.too_large_rejected = refused.too_large_rejected or rejected.reason == "too_large"
            self._queue[i] = queued
        self._progress.set()

    def _rejected(self, rejected: Rejected) -> tuple[str, Any] | None:
        if self._on_reject is None:
            raise rejected.error
        try:
            return self._on_reject(rejected)
        except Exception as exc:
            self._stop(exc)
            raise

    def _remove(self, start: int, end: int) -> None:
        bounds = slice(start, end)
        removed = self._queue[bounds]
        self._budget.give(sum(q.size for q in removed))
        # Building the slice or freeing the items under the lock could run finalizers that re-enter this writer.
        with self._lock:
            del self._queue[bounds]
        self._progress.set()

    def _stop(self, exc: Exception) -> None:
        with self._lock:
            if self._error is not None:
                return
            self._error = exc
        logger.warning(f"Stream '{self._stream.name}' writer stopped: {exc}")
        if self._task is None or self._task.done():
            self._discard()
        elif self._task is not asyncio.current_task():
            self._task.cancel()
        self._progress.set()

    def _report(self, callback: Callable[..., None], *args: Any) -> None:
        try:
            callback(*args)
        except Exception:
            logger.exception(f"Stream '{self._stream.name}' writer callback raised")


# Writers that were never closed, held weakly so an abandoned one can still be collected.
_open_writers: weakref.WeakSet[_StreamWriter] = weakref.WeakSet()

# CPython runs these hooks last to first, before joining threads. Importing `concurrent.futures.thread` registers its
# hook, so doing that above lets this one run while the thread pool that resolves hostnames still accepts work.
if hasattr(threading, "_register_atexit"):
    threading._register_atexit(_flush_writers_at_exit)  # pyright: ignore[reportAttributeAccessIssue]
# Runs after threads are joined, when only daemon threads can still append.
atexit.register(_close_writers_at_exit)


# Held weakly so an unused handle can still be collected.
_live_streams: weakref.WeakSet[_Stream] = weakref.WeakSet()


def _after_fork_in_child() -> None:
    for stream in list(_live_streams):
        stream._reset_in_flight()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _from_pickle(
    name: str,
    environment_name: str,
    create_if_missing: bool,
    retention: timedelta | None,
    token: str | None,
    metadata: dict[str, str],
    incarnation: str | None,
    gen: int | None,
    exclusive: bool,
    region: StreamRegion = "us-east",
) -> Any:
    stream = _Stream(name, environment_name, create_if_missing, retention, None, token, metadata, region)
    stream._incarnation = incarnation
    stream._gen = gen
    stream._exclusive = exclusive
    return synchronizer._translate_out(stream)


Stream = synchronize_api(_Stream, target_module=__name__)
StreamWriter = synchronize_api(_StreamWriter, target_module=__name__)
