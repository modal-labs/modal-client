# Copyright Modal Labs 2025
import asyncio
import base64
import contextlib
import contextvars
import io
import json
import socket
import ssl
import time
import typing
import urllib.parse
import weakref
from collections.abc import AsyncGenerator, AsyncIterable, Awaitable, Callable
from contextlib import suppress
from typing import Any, BinaryIO, Protocol, TypeVar

import grpclib.client
import grpclib.events
from grpclib import GRPCError, Status
from grpclib.exceptions import StreamTerminatedError

from modal.config import config, logger
from modal.exception import (
    AuthError,
    ClientClosed,
    ExecTimeoutError,
    InternalError,
    ServiceError,
    TimeoutError as ModalTimeoutError,
)
from modal_proto import api_pb2, task_command_router_pb2 as sr_pb2
from modal_proto.task_command_router_grpc import TaskCommandRouterStub

from .._grpc_client import grpc_error_converter
from .._utils.async_utils import aclosing, retry
from .._utils.grpc_utils import (
    RETRYABLE_GRPC_STATUS_CODES,
    ModalChannel,
    create_channel_config,
    custom_detail_codec,
    is_closed_connection_error,
    listen_for_server_warnings,
)
from .._utils.idle_countdown import IdleCountdown
from .._utils.ssl_utils import create_client_ssl_context

STREAMING_STDIN_CHUNK_SIZE = 256 * 1024

# Both failures occur before the router receives the request.
ROUTER_CONNECT_ERRORS = (ConnectionRefusedError, socket.gaierror)

_STREAMING_STDIN_RESUMABLE_EXCEPTIONS = (
    AuthError,
    InternalError,
    ServiceError,
    StreamTerminatedError,
    OSError,
    asyncio.TimeoutError,
)


# gRPC runs over HTTP/2, which a TLS client asks for by offering "h2" through ALPN.
# A proxy or server that honors ALPN serves HTTP/1.1 to a client that offers nothing.
_ALPN_PROTOCOLS = ["h2"]

_shared_verifying_ssl_context_instance: ssl.SSLContext | None = None


def _shared_verifying_ssl_context() -> ssl.SSLContext:
    """Process-wide TLS context that verifies certificates against certifi and Modal's configured CAs.

    Creating a context parses the CA bundle while holding the GIL, so one
    per channel blocks the event loop when many Sandboxes connect at once. Every
    Sandbox's command router channel shares this context, so it must never be
    modified; a change would apply to every connection in the process.
    """
    global _shared_verifying_ssl_context_instance
    if _shared_verifying_ssl_context_instance is None:
        ssl_context = create_client_ssl_context()
        ssl_context.set_alpn_protocols(_ALPN_PROTOCOLS)
        _shared_verifying_ssl_context_instance = ssl_context
    return _shared_verifying_ssl_context_instance


def _unverified_ssl_context() -> ssl.SSLContext:
    """New TLS context that skips certificate and hostname checks.

    Only for local e2e servers on localhost, which use self-signed certificates.
    Built per call so that turning verification off cannot reach the shared
    verifying context.
    """
    ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ssl_context.check_hostname = False
    ssl_context.verify_mode = ssl.CERT_NONE
    ssl_context.set_alpn_protocols(_ALPN_PROTOCOLS)
    return ssl_context


@retry(n_attempts=34, base_delay=1, max_delay=10, attempt_timeout=10, total_timeout=310)
async def _connect_channel(channel: grpclib.client.Channel):
    """Connect to the command router channel.

    Uses a longer retry budget than grpc_utils.create_channel_with_fallbacks. In rare cases the
    sandbox may take a long time to start on the worker after scheduling.

    Retries with exponential backoff (1, 2, 4, 8, 10, 10, ...) capped at 10s per delay.
    Total sleep between attempts: 1 + 2 + 4 + 8 + 10*29 = 305s (~5 min).
    """
    await channel.__connect__()


def _b64url_decode(data: str) -> bytes:
    """Decode a base64url string with missing padding tolerated."""
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def _parse_jwt_expiration(jwt_token: str) -> float | None:
    """Parse exp from a JWT without verification. Returns UNIX time seconds or None.

    This is best-effort; if parsing fails or claim missing, returns None.
    """
    try:
        parts = jwt_token.split(".")
        if len(parts) != 3:
            return None
        payload_b = _b64url_decode(parts[1])
        payload = json.loads(payload_b)
        exp = payload.get("exp")
        if isinstance(exp, (int, float)):
            return float(exp)
    except Exception:
        # Avoid raising on malformed tokens; fall back to server-driven refresh logic.
        logger.warning("Failed to parse JWT expiration")
        return None
    return None


# Enough consecutive failures to distinguish a connection that keeps breaking from
# an isolated blip, without leaving a stuck call silent for long.
RETRY_WARNING_THRESHOLD = 3

_throttle_retry_attempt: contextvars.ContextVar[int] = contextvars.ContextVar("throttle_retry_attempt", default=0)


def server_retry_after_secs(details: Any) -> float | None:
    for entry in details or []:
        if isinstance(entry, api_pb2.RPCRetryPolicy):
            return max(entry.retry_after_secs, 0.1)
    return None


def has_shutdown_detail(details: Any) -> bool:
    return any(isinstance(detail, sr_pb2.TaskShuttingDown) for detail in details or ())


def task_error_detail(details: Any) -> sr_pb2.TaskErrorDetail | None:
    """The TaskErrorDetail among an error's details, if the server sent one."""
    for entry in details or []:
        if isinstance(entry, sr_pb2.TaskErrorDetail):
            return entry
    return None


def request_not_started(details: Any) -> bool:
    detail = task_error_detail(details)
    return detail is not None and detail.request_progress == sr_pb2.TaskErrorDetail.REQUEST_PROGRESS_NOT_STARTED


async def call_with_retries_on_transient_errors(
    func,
    *,
    base_delay_secs: float = 0.01,
    delay_factor: float = 2,
    max_retries: int | None = 10,
    exclude_status_codes: list[Status] | None = None,
    timeout_deadline: float | None = None,
    rpc_name: str = "RPC",
    exec_id: str | None = None,
    warning_message: str | None = None,
    on_transient_error: Callable[[int, float], Awaitable[None]] | None = None,
):
    """Call func() with transient error retries and exponential backoff.

    Authentication retries are expected to be handled by the caller.

    RESOURCE_EXHAUSTED is retried only when the server attaches a retry policy to the error.

    Args:
        exclude_status_codes: gRPC status codes to exclude from retry logic even if
            they are in RETRYABLE_GRPC_STATUS_CODES. Use this to let certain errors
            (e.g. DEADLINE_EXCEEDED) propagate immediately rather than being retried.
        timeout_deadline: Optional monotonic deadline (`time.monotonic()` value).
            When set, retries are not attempted once the deadline is reached and
            the backoff sleep is clamped so we don't sleep past it. It's up to
            the caller to decide whether to further translate the surfaced
            exception (e.g., into a TimeoutError) based on the deadline check.
            The caller is also responsible for propagating the remaining budget
            into `func()` (typically as the per-call gRPC timeout). A server-requested
            throttle wait that doesn't fit before the deadline raises a TimeoutError.
        rpc_name: RPC name to include in retry diagnostics.
        exec_id: Execution ID to include in retry diagnostics, for correlating
            the retries of concurrent executions.
        warning_message: Optional warning to emit once after
            RETRY_WARNING_THRESHOLD consecutive non-timeout failures.
    """
    delay_secs = base_delay_secs
    num_retries = 0
    num_throttled_retries = 0
    consecutive_failures = 0
    warned = False
    started_at: float | None = None
    exclude_status_codes = exclude_status_codes or []
    called_for = f" for exec {exec_id}" if exec_id is not None else ""
    throttle_wait_total = 0.0
    max_throttle_wait: int | None = config.get("max_throttle_wait")

    def is_retryable_status(status: Status) -> bool:
        return status in RETRYABLE_GRPC_STATUS_CODES and status not in exclude_status_codes

    def server_retry_after(e: GRPCError) -> float | None:
        if max_throttle_wait == 0 or e.status != Status.RESOURCE_EXHAUSTED or e.status in exclude_status_codes:
            return None
        return server_retry_after_secs(e.details)

    def fits_deadline(delay: float) -> bool:
        return timeout_deadline is None or time.monotonic() + delay < timeout_deadline

    def can_retry() -> bool:
        if max_retries is not None and num_retries >= max_retries:
            return False
        return fits_deadline(0.0)

    def fits_throttle_budget(delay: float) -> bool:
        return max_throttle_wait is None or throttle_wait_total + delay <= max_throttle_wait

    async def sleep_and_advance(e: Exception, *, count_failure: bool = True, throttle_delay: float | None = None):
        nonlocal delay_secs, num_retries, num_throttled_retries, throttle_wait_total, consecutive_failures, warned
        # Clamp the backoff sleep to the remaining deadline so we don't sleep
        # past it just to fail on the next iteration's deadline check.
        sleep_for = delay_secs if throttle_delay is None else throttle_delay
        if timeout_deadline is not None:
            sleep_for = min(sleep_for, max(0.0, timeout_deadline - time.monotonic()))
        now = time.monotonic()
        elapsed = now - attempt_started_at
        logger.debug(
            f"{rpc_name}{called_for} attempt {num_retries + num_throttled_retries + 1} failed after {elapsed:.3f}s, "
            f"retrying in {sleep_for}s: {e!r}"
        )
        if count_failure:
            consecutive_failures += 1
            if warning_message is not None and consecutive_failures >= RETRY_WARNING_THRESHOLD and not warned:
                logger.warning(
                    f"{warning_message} Retrying after {consecutive_failures} consecutive failures. "
                    "Set MODAL_LOGLEVEL=DEBUG for details."
                )
                warned = True
        else:
            consecutive_failures = 0
        if on_transient_error is not None and throttle_delay is None:
            await on_transient_error(consecutive_failures, now - (started_at if started_at is not None else now))
        await asyncio.sleep(sleep_for)
        if throttle_delay is None:
            delay_secs *= delay_factor
            num_retries += 1
        else:
            num_throttled_retries += 1
            _throttle_retry_attempt.set(num_throttled_retries)
            throttle_wait_total += throttle_delay

    token = _throttle_retry_attempt.set(num_throttled_retries)
    try:
        while True:
            attempt_started_at = time.monotonic()
            if started_at is None:
                started_at = attempt_started_at
            try:
                return await func()
            except GRPCError as e:
                retry_after = server_retry_after(e)
                if retry_after is not None:
                    if not fits_deadline(retry_after):
                        raise ModalTimeoutError("Timeout expired") from e
                    if not fits_throttle_budget(retry_after):
                        raise
                    # Throttling says nothing about the connection's health.
                    await sleep_and_advance(e, count_failure=False, throttle_delay=retry_after)
                    continue
                if not is_retryable_status(e.status) or not can_retry():
                    raise
                # Long-poll deadlines can expire while the process is still running on a healthy connection.
                await sleep_and_advance(e, count_failure=e.status != Status.DEADLINE_EXCEEDED)
            except AttributeError as e:
                # grpclib's error for a call on a connection that already closed; see `is_closed_connection_error`.
                if not is_closed_connection_error(e) or not can_retry():
                    raise
                await sleep_and_advance(e)
            except StreamTerminatedError as e:
                if not can_retry():
                    raise
                await sleep_and_advance(e)
            except (TimeoutError, OSError) as e:
                if not can_retry():
                    # Client-side timeout / network OSError surfaces as a generic
                    # ConnectionError once we stop retrying. Callers that pass
                    # `timeout_deadline` can further translate this based on
                    # whether the deadline has elapsed.
                    raise ConnectionError(str(e)) from e
                # A client-side timeout says nothing about the connection's health, so it
                # doesn't count toward the warning.
                await sleep_and_advance(e, count_failure=not isinstance(e, asyncio.TimeoutError))
    finally:
        _throttle_retry_attempt.reset(token)


_StdioReq = TypeVar("_StdioReq")
_StdioResp = TypeVar("_StdioResp", sr_pb2.TaskExecStdioReadResponse, sr_pb2.SandboxStdioReadV2Response)


_V2_SANDBOX_TASK_KIND_MARKER = "V"


def _is_v2_task_id(task_id: str) -> bool:
    """Whether a task ID belongs to a V2 sandbox."""
    return task_id.startswith("ta-") and task_id.endswith(_V2_SANDBOX_TASK_KIND_MARKER)


CommandRouterAccessFetcher = Callable[[], Awaitable[api_pb2.CommandRouterAccess]]
"""Fetches the URL and a fresh JWT for a task's command router from the Modal server."""


def _finalize_channel(loop, channel):
    if not loop.is_closed():
        # only run if loop has not shut down
        # call_soon_threadsafe could throw if the loop is torn down after calling
        # is_closed. This is safe to ignore.
        with suppress(Exception):
            loop.call_soon_threadsafe(channel.close)


class ExecCommandRouterClient(Protocol):
    """Command router interface used by ContainerProcess and exec I/O streams."""

    async def exec_start(self, request: sr_pb2.TaskExecStartRequest) -> sr_pb2.TaskExecStartResponse: ...

    async def exec_poll(
        self, task_id: str, exec_id: str, deadline: float | None = None
    ) -> sr_pb2.TaskExecPollResponse: ...

    async def exec_wait(
        self, task_id: str, exec_id: str, deadline: float | None = None
    ) -> sr_pb2.TaskExecWaitResponse: ...

    async def exec_terminate(self, task_id: str, exec_id: str) -> None: ...

    def exec_stdio_read(
        self,
        task_id: str,
        exec_id: str,
        file_descriptor: "api_pb2.FileDescriptor.ValueType",
        deadline: float | None = None,
        start_offset: int = 0,
    ) -> AsyncGenerator[sr_pb2.TaskExecStdioReadResponse, None]: ...

    async def exec_stdin_write(
        self, task_id: str, exec_id: str, offset: int, data: bytes, eof: bool
    ) -> sr_pb2.TaskExecStdinWriteResponse: ...

    async def exec_stdin_write_stream(self, task_id: str, exec_id: str, source: BinaryIO) -> int: ...

    async def exec_stdin_status(self, task_id: str, exec_id: str) -> sr_pb2.TaskExecStdinStatusResponse: ...

    async def close(self) -> None: ...

    async def close_when_idle(self) -> None: ...


class TaskCommandRouterClient:
    """
    Client used to talk directly to TaskCommandRouter service on worker hosts.

    A new instance should be created per task.
    """

    @classmethod
    async def connect(
        cls,
        server_client,
        task_id: str,
        fetch_access: CommandRouterAccessFetcher,
        *,
        access: api_pb2.CommandRouterAccess | None = None,
    ) -> "TaskCommandRouterClient":
        """Connect to the command router of a task.

        `fetch_access` is used to get the router's URL and JWT, and later to refresh the JWT.
        Pass `access` to connect with access the caller already holds, without fetching it.
        """
        if access is None:
            access = await fetch_access()
        logger.debug(f"Using command router access for task {task_id}")
        return await cls._connect(server_client, task_id, access.url, access.jwt, fetch_access=fetch_access)

    @classmethod
    async def _connect(
        cls,
        server_client,
        task_id: str,
        url: str,
        jwt: str,
        *,
        fetch_access: CommandRouterAccessFetcher,
    ) -> "TaskCommandRouterClient":
        """Build a connected client from a jwt and url."""
        o = urllib.parse.urlparse(url)
        is_localhost_client = server_client._is_localhost
        if o.scheme == "http":
            # plain http serving should only be used for unit tests
            if not is_localhost_client:
                raise ValueError(f"Task router URL must be https, got: {url}")
            ssl_context = None
        elif o.scheme == "https":
            if is_localhost_client:
                logger.warning("Using insecure TLS for task command router because server client points to localhost")
                ssl_context = _unverified_ssl_context()
            else:
                ssl_context = _shared_verifying_ssl_context()
        else:
            raise ValueError(f"Task router URL must be https, got: {url}")

        host, _, port_str = o.netloc.partition(":")
        port = int(port_str) if port_str else (443 if o.scheme == "https" else 80)

        channel = ModalChannel(
            host,
            port,
            ssl=ssl_context,
            config=create_channel_config(sustained_keepalive=True),
            status_details_codec=custom_detail_codec,
            closed_error_message="Unable to perform operation on a detached sandbox",
        )

        async def send_request(event: grpclib.events.SendRequest) -> None:
            idempotency_key = typing.cast(str | None, event.metadata.get("x-idempotency-key"))
            if idempotency_key is None:
                logger.debug(f"Sending request to {event.method_name}")
            else:
                logger.debug(f"Sending request to {event.method_name} ({idempotency_key[:8]})")

        grpclib.events.listen(channel, grpclib.events.SendRequest, send_request)
        listen_for_server_warnings(channel)

        try:
            await _connect_channel(channel)
        except socket.gaierror as exc:
            raise ConnectionError(f"Could not resolve hostname '{host}': {exc}") from exc
        loop = asyncio.get_running_loop()
        jwt_refresh_lock = asyncio.Lock()

        client = cls(task_id, url, jwt, channel, loop, jwt_refresh_lock, fetch_access=fetch_access)
        # An unused client releases its connection too.
        client._arm_idle_release()
        return client

    def __init__(
        self,
        task_id: str,
        server_url: str,
        jwt: str,
        channel: ModalChannel,
        loop: asyncio.AbstractEventLoop,
        jwt_refresh_lock: asyncio.Lock,
        *,
        fetch_access: CommandRouterAccessFetcher,
        stream_stdio_retry_delay_secs: float = 0.01,
        stream_stdio_retry_delay_factor: float = 2,
        stream_stdio_max_retries: int = 10,
    ) -> None:
        """Callers should not use this directly. Use TaskCommandRouterClient.connect() instead."""
        # Record the loop this instance is bound to so __del__ can safely schedule cleanup
        # even if finalization happens from a different thread (e.g. via synchronicity).
        self._loop = loop

        # Attach the bearer token to every request.
        self._task_id = task_id
        self._fetch_access = fetch_access
        self._server_url = server_url
        self._jwt = jwt
        self._channel = channel
        # Retry configuration for stdio streaming
        self.stream_stdio_retry_delay_secs = stream_stdio_retry_delay_secs
        self.stream_stdio_retry_delay_factor = stream_stdio_retry_delay_factor
        self.stream_stdio_max_retries = stream_stdio_max_retries

        # JWT refresh coordination
        self._jwt_exp: float | None = _parse_jwt_expiration(jwt)
        # This is passed in as an argument to ensure it's created from within the correct event loop.
        self._jwt_refresh_lock = jwt_refresh_lock

        self._closed = False

        self.idle_timeout_secs: float = config["sandbox_channel_idle_timeout"]
        self._inflight = 0
        self._idle = IdleCountdown(loop)
        self._release_seq = 0

        self._channel_finalizer = weakref.finalize(
            self,
            _finalize_channel,
            loop,
            channel,
        )

        self._stub = TaskCommandRouterStub(self._channel)

    def _ensure_open(self) -> None:
        if self._closed:
            raise ClientClosed("Unable to perform operation on a detached sandbox")

    def _get_metadata(self):
        self._ensure_open()
        return {
            "authorization": f"Bearer {self._jwt}",
            "x-throttle-retry-attempt": str(_throttle_retry_attempt.get()),
        }

    @contextlib.asynccontextmanager
    async def _lease(self):
        """Keep the connection active for the duration of an operation."""
        self._ensure_open()
        self._take_lease()
        try:
            yield
        finally:
            self._drop_lease()

    def _assert_owning_loop(self) -> None:
        assert asyncio.get_running_loop() is self._loop, "Channel bookkeeping must run on its owning event loop"

    def _take_lease(self) -> None:
        """Acquire a lease on the owning event loop without yielding control."""
        self._idle.stop()
        self._inflight += 1

    def _drop_lease(self) -> None:
        """Release a lease on the owning event loop without yielding control."""
        self._assert_owning_loop()
        self._inflight -= 1
        if self._inflight == 0:
            self._arm_idle_release()

    def _arm_idle_release(self) -> None:
        """Arm idle release on the owning event loop without yielding control."""
        self._idle.arm(self.idle_timeout_secs, self._release_if_idle)

    def _release_if_idle(self) -> None:
        """Release the inactive connection, permanently if the client is closed.

        Must run on the owning event loop without yielding control.
        """
        self._assert_owning_loop()
        if self._inflight:
            return
        if self._closed:
            self._close_channel()
            return
        if not self._channel._connected:
            return
        logger.debug(f"Releasing idle command router channel for task {self._task_id}")
        self._release_seq += 1
        self._channel.release_connection()

    @contextlib.asynccontextmanager
    async def _lease_suspended(self):
        """Temporarily suspend the caller's lease."""
        self._drop_lease()
        try:
            yield
        finally:
            self._take_lease()

    def _was_released_since(self, release_seq: int) -> bool:
        """Whether an idle release invalidated the current stream."""
        return self._release_seq != release_seq

    async def close_when_idle(self) -> None:
        """Request the "close soon" behavior used by Sandbox.detach().

        Reject new operations and close the channel as soon as active leases
        finish, without waiting for or interrupting those operations.
        """
        self._assert_owning_loop()
        self._closed = True
        self._idle.expire_when_idle()
        self._release_if_idle()

    async def close(self) -> None:
        """Close the client permanently; later use raises `ClientClosed`."""
        self._assert_owning_loop()
        self._closed = True
        self._idle.retire()
        self._close_channel()

    def _close_channel(self) -> None:
        """Close on the owning event loop without yielding, including from an idle timer."""
        self._assert_owning_loop()
        if self._channel_finalizer.alive:
            self._channel.close()
            self._channel_finalizer.detach()

    async def exec_start(self, request: sr_pb2.TaskExecStartRequest) -> sr_pb2.TaskExecStartResponse:
        """Start an exec'd command, properly retrying on transient errors."""
        # The first failure after which the command may have started: the request may have reached the router.
        # Retrying is only safe on the same task, where the router dedupes on the exec ID.
        maybe_started_error: Exception | None = None
        # The latest attempt's failure, if that attempt is known not to have started the command. It need not be
        # retryable: a closed client or a missing Secret also lands here.
        not_started_error: Exception | None = None

        async def attempt() -> sr_pb2.TaskExecStartResponse:
            nonlocal maybe_started_error, not_started_error
            not_started_error = None
            try:
                return await self._call_with_auth_retry(self._stub.TaskExecStart, request)
            except GRPCError as exc:
                # The router answers NOT_FOUND before starting anything. It can't tell the caller whether the task
                # is gone or has yet to register, so the caller checks the Sandbox's status to find out.
                if (
                    exc.status == Status.NOT_FOUND
                    or has_shutdown_detail(exc.details)
                    or request_not_started(exc.details)
                ):
                    not_started_error = exc
                elif exc.status in RETRYABLE_GRPC_STATUS_CODES:
                    maybe_started_error = maybe_started_error or exc
                raise
            except Exception as exc:
                if isinstance(exc, ROUTER_CONNECT_ERRORS) or isinstance(exc, ClientClosed):
                    not_started_error = exc
                else:
                    maybe_started_error = maybe_started_error or exc
                raise

        with grpc_error_converter():
            try:
                return await call_with_retries_on_transient_errors(attempt)
            except Exception:
                # The last attempt didn't start the command, but an earlier one may have. Report that one, so the
                # caller doesn't start the command a second time on another task.
                if not_started_error is not None:
                    raise (maybe_started_error or not_started_error) from None
                raise

    async def container_create(self, request: sr_pb2.TaskContainerCreateRequest) -> sr_pb2.TaskContainerCreateResponse:
        """Create an additional container via task command router."""
        with grpc_error_converter():
            return await call_with_retries_on_transient_errors(
                lambda: self._call_with_auth_retry(self._stub.TaskContainerCreate, request)
            )

    async def container_terminate(
        self,
        request: sr_pb2.TaskContainerTerminateRequest,
    ) -> sr_pb2.TaskContainerTerminateResponse:
        """Terminate an additional container via task command router."""
        with grpc_error_converter():
            return await call_with_retries_on_transient_errors(
                lambda: self._call_with_auth_retry(self._stub.TaskContainerTerminate, request)
            )

    async def container_wait(self, request: sr_pb2.TaskContainerWaitRequest) -> sr_pb2.TaskContainerWaitResponse:
        """Wait for an additional container via task command router."""
        with grpc_error_converter():
            return await call_with_retries_on_transient_errors(
                lambda: self._call_with_auth_retry(self._stub.TaskContainerWait, request)
            )

    async def container_get(self, request: sr_pb2.TaskContainerGetRequest) -> sr_pb2.TaskContainerGetResponse:
        """Get the latest tracked container for a logical name via task command router."""
        with grpc_error_converter():
            return await call_with_retries_on_transient_errors(
                lambda: self._call_with_auth_retry(self._stub.TaskContainerGet, request)
            )

    async def container_list(self, request: sr_pb2.TaskContainerListRequest) -> sr_pb2.TaskContainerListResponse:
        """List sandbox containers via task command router."""
        with grpc_error_converter():
            return await call_with_retries_on_transient_errors(
                lambda: self._call_with_auth_retry(self._stub.TaskContainerList, request)
            )

    async def exec_stdio_read(
        self,
        task_id: str,
        exec_id: str,
        # Quotes around the type required for protobuf 3.19.
        file_descriptor: "api_pb2.FileDescriptor.ValueType",
        deadline: float | None = None,
        start_offset: int = 0,
    ) -> AsyncGenerator[sr_pb2.TaskExecStdioReadResponse, None]:
        """Stream stdout/stderr batches from an exec'd command, retrying on transient errors.

        Args:
            task_id: The task ID of the task running the exec'd command.
            exec_id: The execution ID of the command to read from.
            file_descriptor: The file descriptor to read from.
            deadline: The deadline by which all output must be streamed. If
              None, wait forever. If the deadline is exceeded, raises an
              ExecTimeoutError.
            start_offset: Byte offset into the output stream to start reading from.
        Returns:
            AsyncGenerator[sr_pb2.TaskExecStdioReadResponse, None]: A stream of stdout/stderr batches.
        Raises:
            ExecTimeoutError: If the deadline is exceeded.
            Other errors: If retries are exhausted on transient errors or if there's an error
              from the RPC itself.
        """
        if file_descriptor == api_pb2.FILE_DESCRIPTOR_STDOUT:
            sr_fd = sr_pb2.TASK_EXEC_STDIO_FILE_DESCRIPTOR_STDOUT
        elif file_descriptor == api_pb2.FILE_DESCRIPTOR_STDERR:
            sr_fd = sr_pb2.TASK_EXEC_STDIO_FILE_DESCRIPTOR_STDERR
        elif file_descriptor == api_pb2.FILE_DESCRIPTOR_INFO or file_descriptor == api_pb2.FILE_DESCRIPTOR_UNSPECIFIED:
            raise ValueError(f"Unsupported file descriptor: {file_descriptor}")
        else:
            raise ValueError(f"Invalid file descriptor: {file_descriptor}")

        with grpc_error_converter():
            async with aclosing(self._stream_stdio(task_id, exec_id, sr_fd, deadline, start_offset)) as stream:
                async for item in stream:
                    yield item

    async def sandbox_stdio_read(
        self,
        task_id: str,
        # Quotes around the type required for protobuf 3.19.
        file_descriptor: "api_pb2.FileDescriptor.ValueType",
        start_offset: int = 0,
    ) -> AsyncGenerator[sr_pb2.SandboxStdioReadV2Response, None]:
        """Stream stdout/stderr batches from a V2 sandbox.

        Serves both live reads and post-exit reads.

        Args:
            task_id: The task ID hosting the V2 sandbox.
            file_descriptor: The file descriptor to read from (stdout or stderr).
            start_offset: Byte offset into the output stream to start reading from.
        Returns:
            AsyncGenerator[sr_pb2.SandboxStdioReadV2Response, None]: A stream of stdout/stderr batches.
        Raises:
            Errors: If retries are exhausted on transient errors or if there is
              an error from the RPC itself.
        """
        if file_descriptor == api_pb2.FILE_DESCRIPTOR_STDOUT:
            sr_fd = sr_pb2.SANDBOX_STDIO_FILE_DESCRIPTOR_STDOUT
        elif file_descriptor == api_pb2.FILE_DESCRIPTOR_STDERR:
            sr_fd = sr_pb2.SANDBOX_STDIO_FILE_DESCRIPTOR_STDERR
        elif file_descriptor == api_pb2.FILE_DESCRIPTOR_INFO or file_descriptor == api_pb2.FILE_DESCRIPTOR_UNSPECIFIED:
            raise ValueError(f"Unsupported file descriptor: {file_descriptor}")
        else:
            raise ValueError(f"Invalid file descriptor: {file_descriptor}")

        with grpc_error_converter():
            async with aclosing(self._stream_sandbox_stdio(task_id, sr_fd, start_offset)) as stream:
                async for item in stream:
                    yield item

    async def exec_stdin_write(
        self, task_id: str, exec_id: str, offset: int, data: bytes, eof: bool
    ) -> sr_pb2.TaskExecStdinWriteResponse:
        """Write to the stdin stream of an exec'd command, properly retrying on transient errors.

        Args:
            task_id: The task ID of the task running the exec'd command.
            exec_id: The execution ID of the command to write to.
            offset: The offset to start writing to.
            data: The data to write to the stdin stream.
            eof: Whether to close the stdin stream after writing the data.
        Raises:
            Other errors: If retries are exhausted on transient errors or if there's an error
              from the RPC itself.
        """
        request = sr_pb2.TaskExecStdinWriteRequest(task_id=task_id, exec_id=exec_id, offset=offset, data=data, eof=eof)
        with grpc_error_converter():
            return await call_with_retries_on_transient_errors(
                lambda: self._call_with_auth_retry(self._stub.TaskExecStdinWrite, request)
            )

    async def exec_stdin_write_stream(
        self,
        task_id: str,
        exec_id: str,
        source: BinaryIO,
        chunk_size: int = STREAMING_STDIN_CHUNK_SIZE,
        max_resume_attempts: int = 9,
    ) -> int:
        """Stream `source` into the exec's stdin, with bounded resume on transient failures.

        Streams the full contents of `source` in one client-streaming RPC and
        closes stdin (EOF) on success. On a resumable error, queries
        `exec_stdin_status` for the server's canonical offset, seeks `source`
        to that point, and reopens the stream.

        Args:
            task_id: The task ID of the task running the exec'd command.
            exec_id: The execution ID of the command to write to.
            source: A seekable byte source (file, BytesIO, etc.).
            chunk_size: Bytes per outbound message.
            max_resume_attempts: Upper bound on resume retries before giving up.

        Returns:
            The total number of bytes streamed into the exec's stdin.
        """
        offset = 0
        attempt = 0
        while True:

            async def _chunks():
                while True:
                    chunk = source.read(chunk_size)
                    if not chunk:
                        return
                    yield chunk

            try:
                source.seek(offset)
                await self._exec_stdin_write_stream(task_id, exec_id, offset, _chunks())
                return source.tell()
            except (*_STREAMING_STDIN_RESUMABLE_EXCEPTIONS, AttributeError) as e:
                # grpclib's error for a call on a connection that already closed; see `is_closed_connection_error`.
                if isinstance(e, AttributeError) and not is_closed_connection_error(e):
                    raise
                attempt += 1
                if attempt > max_resume_attempts:
                    raise
                status = await self.exec_stdin_status(task_id=task_id, exec_id=exec_id)
                if status.closed:
                    pos = source.tell()
                    if status.num_bytes_written == pos and source.seek(0, io.SEEK_END) == pos:
                        logger.debug(f"exec_stdin_write_stream completed but response was lost: {e}")
                        return pos
                    raise
                offset = status.num_bytes_written
                logger.debug(f"exec_stdin_write_stream resuming from offset {offset} after error: {e}")

    async def _exec_stdin_write_stream(
        self,
        task_id: str,
        exec_id: str,
        start_offset: int,
        chunks: AsyncIterable[bytes],
    ) -> sr_pb2.TaskExecStdinWriteStreamResponse | None:
        """Single client-streaming attempt: Start, Data chunks, then End (EOF).

        Does not retry; `exec_stdin_write_stream` owns resume.
        """
        with grpc_error_converter():
            async with self._lease():
                stream = self._stub.TaskExecStdinWriteStream.open(metadata=self._get_metadata())
                async with stream as s:
                    start = sr_pb2.TaskExecStdinWriteStreamRequest(
                        start=sr_pb2.TaskExecStdinWriteStreamStart(
                            task_id=task_id,
                            exec_id=exec_id,
                            offset=start_offset,
                        ),
                    )
                    await s.send_message(start)
                    async for data in chunks:
                        if not data:
                            continue
                        await s.send_message(sr_pb2.TaskExecStdinWriteStreamRequest(data=data))
                    # Only an explicit End marks stdin as closed. A failed write
                    # stream remains resumable.
                    await s.send_message(
                        sr_pb2.TaskExecStdinWriteStreamRequest(end=sr_pb2.TaskExecStdinWriteStreamEnd()),
                        end=True,
                    )
                    return await s.recv_message()

    async def exec_stdin_status(self, task_id: str, exec_id: str) -> sr_pb2.TaskExecStdinStatusResponse:
        """Read the current stdin write status for an exec'd command, to support retries from the right offset.

        Used by streaming clients to find the resume offset after a stream
        failure. Evicts any in-flight stdin stream for the exec, so it is not
        safe to call for read-only observability.

        Args:
            task_id: The task ID of the task running the exec'd command.
            exec_id: The execution ID of the command to query.
        Raises:
            Other errors: If retries are exhausted on transient errors or if there's an error
              from the RPC itself.
        """
        request = sr_pb2.TaskExecStdinStatusRequest(task_id=task_id, exec_id=exec_id)
        with grpc_error_converter():
            return await call_with_retries_on_transient_errors(
                lambda: self._call_with_auth_retry(self._stub.TaskExecStdinStatus, request)
            )

    async def sandbox_stdin_write_v2(
        self, task_id: str, offset: int, data: bytes, eof: bool
    ) -> sr_pb2.SandboxStdinWriteV2Response:
        """Write to the stdin stream of a V2 sandbox's entrypoint process.

        Args:
            task_id: The task ID of the V2 sandbox.
            offset: The offset to start writing to.
            eof: Whether to close the stdin stream after writing the data.
        Raises:
            Other errors: If retries are exhausted on transient errors or if there's an error
              from the RPC itself.
        """
        request = sr_pb2.SandboxStdinWriteV2Request(task_id=task_id, offset=offset, data=data, eof=eof)
        with grpc_error_converter():
            return await call_with_retries_on_transient_errors(
                lambda: self._call_with_auth_retry(self._stub.SandboxStdinWriteV2, request)
            )

    async def sandbox_wait_until_ready(self, task_id: str, timeout: float) -> sr_pb2.SandboxWaitUntilReadyTcrResponse:
        """Wait until the Sandbox is ready.

        A Sandbox with a readiness probe is ready once the probe passes;
        a Sandbox without one is ready once it starts.

        Args:
            task_id: The task ID hosting the sandbox.
            timeout: Maximum time in seconds for the worker to wait.
        Raises:
            TimeoutError: If the sandbox does not become ready within `timeout`.
        """
        request = sr_pb2.SandboxWaitUntilReadyTcrRequest(task_id=task_id, timeout=timeout)
        return await self._unary_call_with_deadline(self._stub.SandboxWaitUntilReady, request, timeout=timeout)

    async def exec_poll(self, task_id: str, exec_id: str, deadline: float | None = None) -> sr_pb2.TaskExecPollResponse:
        """Poll for the exit status of an exec'd command, properly retrying on transient errors.

        Args:
            task_id: The task ID of the task running the exec'd command.
            exec_id: The execution ID of the command to poll on.
        Returns:
            sr_pb2.TaskExecPollResponse: The exit status of the command if it has completed.

        Raises:
            ExecTimeoutError: If the deadline is exceeded.
            Other errors: If retries are exhausted on transient errors or if there's an error
              from the RPC itself.
        """
        request = sr_pb2.TaskExecPollRequest(task_id=task_id, exec_id=exec_id)
        # The timeout here is really a backstop in the event of a hang contacting
        # the command router. Poll should usually be instantaneous.
        timeout = deadline - time.monotonic() if deadline is not None else None
        if timeout is not None and timeout <= 0:
            raise ExecTimeoutError(f"Deadline exceeded while polling for exec {exec_id}")

        with grpc_error_converter():
            try:
                return await asyncio.wait_for(
                    call_with_retries_on_transient_errors(
                        lambda: self._call_with_auth_retry(self._stub.TaskExecPoll, request)
                    ),
                    timeout=timeout,
                )
            except TimeoutError:
                raise ExecTimeoutError(f"Deadline exceeded while polling for exec {exec_id}")

    async def exec_terminate(self, task_id: str, exec_id: str) -> None:
        request = sr_pb2.TaskExecTerminateRequest(task_id=task_id, exec_id=exec_id)
        with grpc_error_converter():
            await call_with_retries_on_transient_errors(
                lambda: self._call_with_auth_retry(self._stub.TaskExecTerminate, request)
            )

    async def exec_wait_with_retry_hook(
        self,
        task_id: str,
        exec_id: str,
        deadline: float | None = None,
        *,
        on_transient_error: Callable[[int, float], Awaitable[None]] | None = None,
    ) -> sr_pb2.TaskExecWaitResponse:
        """Wait for an exec'd command to exit, invoking `on_transient_error` on retryable failures."""
        request = sr_pb2.TaskExecWaitRequest(task_id=task_id, exec_id=exec_id)
        timeout = deadline - time.monotonic() if deadline is not None else None
        if timeout is not None and timeout <= 0:
            raise ExecTimeoutError(f"Deadline exceeded while waiting for exec {exec_id}")

        with grpc_error_converter():
            try:
                return await asyncio.wait_for(
                    call_with_retries_on_transient_errors(
                        # We set a 60s timeout here to avoid waiting forever if there's an unanticipated hang
                        # due to a networking issue. call_with_retries_on_transient_errors will retry if the
                        # timeout is exceeded, so we'll retry every 60s until the command exits.
                        #
                        # Safety:
                        # * If just the task shuts down, the task command router will return a NOT_FOUND error,
                        #   and we'll stop retrying.
                        # * If the task shut down AND the worker shut down, this could
                        #   infinitely retry. For callers without an exec deadline, this
                        #   could hang indefinitely.
                        lambda: self._call_with_auth_retry(self._stub.TaskExecWait, request, timeout=60),
                        rpc_name="TaskExecWait",
                        exec_id=exec_id,
                        warning_message=(
                            f"Cannot retrieve the exit status for exec {exec_id} due to connection or service errors. "
                            "The command may have already exited."
                        ),
                        base_delay_secs=1,  # Retry after 1s since total time is expected to be long.
                        delay_factor=1,  # Fixed delay.
                        max_retries=None,  # Retry forever.
                        on_transient_error=on_transient_error,
                    ),
                    timeout=timeout,
                )
            except TimeoutError:
                raise ExecTimeoutError(f"Deadline exceeded while waiting for exec {exec_id}")

    async def exec_wait(
        self,
        task_id: str,
        exec_id: str,
        deadline: float | None = None,
    ) -> sr_pb2.TaskExecWaitResponse:
        """Wait for an exec'd command to exit and return the exit code, properly retrying on transient errors.

        Args:
            task_id: The task ID of the task running the exec'd command.
            exec_id: The execution ID of the command to wait on.
        Returns:
            Optional[sr_pb2.TaskExecWaitResponse]: The exit code of the command.
        Raises:
            ExecTimeoutError: If the deadline is exceeded.
            Other errors: If there's an error from the RPC itself.
        """
        return await self.exec_wait_with_retry_hook(task_id, exec_id, deadline)

    async def _refresh_jwt(self) -> None:
        """Refresh JWT from the server and update internal state."""
        async with self._jwt_refresh_lock:
            if self._closed:
                return

            # If the current JWT expiration is already far enough in the future, don't refresh.
            if self._jwt_exp is not None and self._jwt_exp - time.time() > 30:
                # This can happen if multiple concurrent requests to the task command router
                # get UNAUTHENTICATED errors and all refresh at the same time - one of them
                # will win and the others will not refresh.
                logger.debug(
                    f"Skipping JWT refresh for exec with task ID {self._task_id} "
                    "because its expiration is already far enough in the future"
                )
                return

            logger.debug(f"Refreshing JWT for exec with task ID {self._task_id}")
            access = await self._fetch_access()
            logger.debug(f"Finished refreshing JWT for exec with task ID {self._task_id}")
            jwt, url = access.jwt, access.url

            # Ensure the server URL remains stable for the lifetime of this client.
            if url != self._server_url:
                logger.warning("Task router URL changed during session")
            self._jwt = jwt
            self._jwt_exp = _parse_jwt_expiration(jwt)

    async def _call_with_auth_retry(self, func, *args, **kwargs):
        async with self._lease():
            try:
                return await func(*args, **kwargs, metadata=self._get_metadata())
            except GRPCError as exc:
                if exc.status == Status.UNAUTHENTICATED:
                    await self._refresh_jwt()
                    # Retry with the original arguments preserved
                    return await func(*args, **kwargs, metadata=self._get_metadata())
                raise

    async def _stream_stdio_with_retries(
        self,
        *,
        stub_method: "grpclib.client.UnaryStreamMethod[_StdioReq, _StdioResp]",
        request_factory: Callable[[int], _StdioReq],
        deadline_label: str,
        deadline: float | None = None,
        start_offset: int = 0,
    ) -> AsyncGenerator[_StdioResp, None]:
        """Read stdio with offset tracking, authentication, and transient retries.

        The connection is kept active while waiting for output and may be
        released while the caller holds a chunk.
        """
        offset = start_offset
        # Set when an idle release invalidates the stream while its lease is suspended.
        reopen_after_release = False
        delay_secs = self.stream_stdio_retry_delay_secs
        delay_factor = self.stream_stdio_retry_delay_factor
        num_retries_remaining = self.stream_stdio_max_retries
        # Flag to prevent infinite auth retries in the event that the JWT
        # refresh yields an invalid JWT somehow or that the JWT is otherwise invalid.
        did_auth_retry = False

        async def sleep_and_update_delay_and_num_retries_remaining(e: Exception):
            nonlocal delay_secs, num_retries_remaining
            self._ensure_open()
            logger.debug(f"Retrying stdio read with delay {delay_secs}s due to error: {e}")
            if deadline is not None and deadline - time.monotonic() <= delay_secs:
                raise ExecTimeoutError(f"Deadline exceeded while streaming stdio for {deadline_label}")

            await asyncio.sleep(delay_secs)
            delay_secs *= delay_factor
            num_retries_remaining -= 1

        while True:
            timeout = max(0, deadline - time.monotonic()) if deadline is not None else None
            try:
                async with self._lease():
                    release_seq_at_open = self._release_seq
                    stream = stub_method.open(timeout=timeout, metadata=self._get_metadata())
                    async with stream as s:
                        req = request_factory(offset)

                        # Auth retry is scoped to a single refresh per streaming attempt. While auth metadata is
                        # sent on request start, UNAUTHENTICATED may sometimes surface during iteration,
                        # so we handle it at both send and receive boundaries.
                        is_first_chunk_of_attempt = True
                        try:
                            await s.send_message(req, end=True)
                            async for item in s:
                                # We successfully authenticated after a JWT refresh, reset the auth retry flag.
                                if did_auth_retry:
                                    did_auth_retry = False
                                # A successful chunk ends the current run of transient failures.
                                delay_secs = self.stream_stdio_retry_delay_secs
                                num_retries_remaining = self.stream_stdio_max_retries
                                # Track it so transient reconnects request the
                                # correct next byte.
                                if is_first_chunk_of_attempt and isinstance(item, sr_pb2.SandboxStdioReadV2Response):
                                    offset = item.starting_offset
                                is_first_chunk_of_attempt = False
                                offset += len(item.data)
                                async with self._lease_suspended():
                                    yield item
                                # Reject output buffered while the consumer held the chunk
                                # if the Sandbox was detached during the yield.
                                self._ensure_open()
                                # Resume from the current offset if an idle release made
                                # this stream stale while the lease was suspended.
                                if self._was_released_since(release_seq_at_open):
                                    reopen_after_release = True
                                    break
                        except GRPCError as exc:
                            if exc.status == Status.UNAUTHENTICATED and not did_auth_retry:
                                await self._refresh_jwt()
                                # Mark that we've retried authentication for this streaming attempt, to
                                # prevent subsequent retries.
                                did_auth_retry = True
                                continue
                            raise

                if reopen_after_release:
                    # Idle release does not consume the transient-error retry budget.
                    reopen_after_release = False
                    continue
                # We successfully streamed all output.
                return
            except GRPCError as e:
                if num_retries_remaining > 0 and e.status in RETRYABLE_GRPC_STATUS_CODES:
                    await sleep_and_update_delay_and_num_retries_remaining(e)
                else:
                    raise e
            except AttributeError as e:
                # grpclib's error for a call on a connection that already closed; see `is_closed_connection_error`.
                if not is_closed_connection_error(e):
                    raise e
                if num_retries_remaining > 0:
                    await sleep_and_update_delay_and_num_retries_remaining(e)
                else:
                    raise e
            except StreamTerminatedError as e:
                if num_retries_remaining > 0:
                    await sleep_and_update_delay_and_num_retries_remaining(e)
                else:
                    raise e
            except TimeoutError as e:
                if num_retries_remaining > 0:
                    await sleep_and_update_delay_and_num_retries_remaining(e)
                else:
                    raise ConnectionError(str(e))
            except OSError as e:
                if num_retries_remaining > 0:
                    await sleep_and_update_delay_and_num_retries_remaining(e)
                else:
                    raise ConnectionError(str(e))

    async def _stream_stdio(
        self,
        task_id: str,
        exec_id: str,
        # Quotes around the type required for protobuf 3.19.
        file_descriptor: "sr_pb2.TaskExecStdioFileDescriptor.ValueType",
        deadline: float | None = None,
        start_offset: int = 0,
    ) -> AsyncGenerator[sr_pb2.TaskExecStdioReadResponse, None]:
        """Stream exec stdio from the task, retrying on transient errors.
        Raises ExecTimeoutError if the deadline is exceeded.
        """

        def request_factory(offset: int) -> sr_pb2.TaskExecStdioReadRequest:
            return sr_pb2.TaskExecStdioReadRequest(
                task_id=task_id,
                exec_id=exec_id,
                offset=offset,
                file_descriptor=file_descriptor,
            )

        async with aclosing(
            self._stream_stdio_with_retries(
                stub_method=self._stub.TaskExecStdioRead,
                request_factory=request_factory,
                deadline_label=f"exec {exec_id}",
                deadline=deadline,
                start_offset=start_offset,
            )
        ) as stream:
            async for item in stream:
                yield item

    async def _stream_sandbox_stdio(
        self,
        task_id: str,
        # Quotes around the type required for protobuf 3.19.
        file_descriptor: "sr_pb2.SandboxStdioFileDescriptor.ValueType",
        start_offset: int = 0,
    ) -> AsyncGenerator[sr_pb2.SandboxStdioReadV2Response, None]:
        """Stream V2 sandbox top-level stdio from the task, retrying on transient errors."""

        def request_factory(offset: int) -> sr_pb2.SandboxStdioReadV2Request:
            return sr_pb2.SandboxStdioReadV2Request(
                task_id=task_id,
                offset=offset,
                file_descriptor=file_descriptor,
            )

        async with aclosing(
            self._stream_stdio_with_retries(
                stub_method=self._stub.SandboxStdioReadV2,
                request_factory=request_factory,
                deadline_label=f"sandbox {task_id}",
                deadline=None,
                start_offset=start_offset,
            )
        ) as stream:
            async for item in stream:
                yield item

    async def mount_image(self, request: sr_pb2.TaskMountDirectoryRequest):
        with grpc_error_converter():
            return await call_with_retries_on_transient_errors(
                lambda: self._call_with_auth_retry(self._stub.TaskMountDirectory, request)
            )

    async def unmount_image(self, request: sr_pb2.TaskUnmountDirectoryRequest):
        with grpc_error_converter():
            return await call_with_retries_on_transient_errors(
                lambda: self._call_with_auth_retry(self._stub.TaskUnmountDirectory, request)
            )

    async def set_network_access(self, request: sr_pb2.TaskSetNetworkAccessRequest):
        with grpc_error_converter():
            return await call_with_retries_on_transient_errors(
                lambda: self._call_with_auth_retry(self._stub.TaskSetNetworkAccess, request)
            )

    async def set_experimental_outbound_policy(self, request: sr_pb2.TaskSetExperimentalOutboundPolicyRequest):
        """Replace the task's experimental outbound policy."""
        with grpc_error_converter():
            return await call_with_retries_on_transient_errors(
                lambda: self._call_with_auth_retry(self._stub.TaskSetOutboundPolicy, request)
            )

    async def reload_volumes(
        self, task_id: str, timeout: float, container_id: str = ""
    ) -> sr_pb2.TaskReloadVolumesResponse:
        """Reload Volumes mounted in the task to reflect their latest committed state.

        Args:
            task_id: The task whose mounted Volumes should be reloaded.
            timeout: Client-side deadline in seconds. If the reload does not complete within this
                window, the call is cancelled and a `modal.exception.TimeoutError` is raised.
            container_id: Target container whose Volumes should be reloaded. Empty targets the
                Sandbox's main container.
        """
        request = sr_pb2.TaskReloadVolumesRequest(task_id=task_id, container_id=container_id)
        return await self._unary_call_with_deadline(self._stub.TaskReloadVolumes, request, timeout=timeout)

    async def _unary_call_with_deadline(self, rpc, request, *, timeout: float, **kwargs):
        """Call a unary RPC with transient-error retries bounded by a total deadline.

        Raises `modal.exception.TimeoutError` once the deadline has elapsed, or when
        the server responds with `DEADLINE_EXCEEDED`.
        """
        timeout_deadline = time.monotonic() + timeout

        def call():
            call_timeout = timeout_deadline - time.monotonic()
            if call_timeout <= 0.0:
                # doesn't matter which exception type this is
                # as it will be caught by the catch all below
                raise ModalTimeoutError("Timeout expired")
            return self._call_with_auth_retry(rpc, request, timeout=call_timeout, **kwargs)

        try:
            with grpc_error_converter():
                return await call_with_retries_on_transient_errors(
                    call,
                    exclude_status_codes=[Status.DEADLINE_EXCEEDED, Status.CANCELLED],
                    timeout_deadline=timeout_deadline,
                )
        except Exception as exc:
            if time.monotonic() >= timeout_deadline or getattr(exc, "_grpc_status", None) == Status.DEADLINE_EXCEEDED:
                raise ModalTimeoutError("Timeout expired")
            raise

    async def snapshot_directory(
        self, request: sr_pb2.TaskSnapshotDirectoryRequest, *, timeout: float, **kwargs
    ) -> sr_pb2.TaskSnapshotDirectoryResponse:
        return await self._unary_call_with_deadline(
            self._stub.TaskSnapshotDirectory, request, timeout=timeout, **kwargs
        )

    async def snapshot_filesystem(
        self, request: sr_pb2.TaskSnapshotFilesystemRequest, *, timeout: float, **kwargs
    ) -> sr_pb2.TaskSnapshotFilesystemResponse:
        return await self._unary_call_with_deadline(
            self._stub.TaskSnapshotFilesystem, request, timeout=timeout, **kwargs
        )

    async def snapshot_memory(
        self, request: sr_pb2.TaskSnapshotMemoryRequest, *, timeout: float, **kwargs
    ) -> sr_pb2.TaskSnapshotMemoryResponse:
        return await self._unary_call_with_deadline(self._stub.TaskSnapshotMemory, request, timeout=timeout, **kwargs)


class LazyCommandRouterClient:
    """A connection to a task command router that is opened on first use and then shared.

    Concurrent first callers share a single `open` attempt, and its client is reused until
    `close`. After `close`, `get` raises `ClientClosed`, including for handles obtained earlier
    that resolve the connection lazily; a connection that finishes opening after `close` is
    closed instead of handed out.
    """

    def __init__(self, open: Callable[[str], Awaitable[TaskCommandRouterClient]]) -> None:
        self._open = open
        self._client: TaskCommandRouterClient | None = None
        self._lock: asyncio.Lock | None = None
        self._closed = False

    def ensure_open(self) -> None:
        if self._closed:
            raise ClientClosed("Unable to perform operation on a detached sandbox")

    async def get(self, task_id: str) -> TaskCommandRouterClient:
        self.ensure_open()
        if self._client is not None:
            return self._client
        # Create the lock lazily, on the event loop that first uses the connection.
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            self.ensure_open()
            if self._client is not None:
                return self._client
            client = await self._open(task_id)
            # Opening yields control, so `close` may have been called in the meantime.
            if self._closed:
                await client.close()
                self.ensure_open()
            self._client = client
            return client

    async def close(self) -> None:
        """Close permanently, releasing the connection once in-flight operations complete."""
        self._closed = True
        client, self._client = self._client, None
        if client is not None:
            try:
                await client.close_when_idle()
            except Exception as exc:
                logger.debug(f"Failed to close sandbox command router: {exc}")
