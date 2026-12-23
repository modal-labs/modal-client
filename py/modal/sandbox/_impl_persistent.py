# Copyright Modal Labs 2026
"""Persistent Sandbox lifecycle and session operations."""

import asyncio
import builtins
import copy
import dataclasses
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import suppress
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, BinaryIO, NoReturn, TypeVar

from google.protobuf.message import Message
from grpclib import Status
from grpclib.exceptions import StreamTerminatedError

from modal_proto import api_pb2, task_command_router_pb2 as sr_pb2

from .._experimental_outbound_policy import _OutboundPolicy as _ExperimentalOutboundPolicy
from .._image import _Image
from .._outbound_policy import _OutboundPolicy
from .._resolver import Resolver
from .._supports_logs import LogsFilters
from .._tunnel import Tunnel
from .._utils.grpc_utils import Retry, RetryTimeoutError, is_closed_connection_error
from ..client import _Client
from ..cloud_bucket_mount import _CloudBucketMount, cloud_bucket_mounts_to_proto
from ..config import config
from ..exception import (
    ClientClosed,
    ConflictError,
    ConnectionError,
    ExecTimeoutError,
    InternalError,
    InvalidError,
    NotFoundError,
    RemoteError,
    SandboxPaused,
    SandboxTerminatedError,
    ServiceError,
    SnapshotCreationError,
    TimeoutError,
)
from ..io_streams import (
    StreamReader,
    StreamWriter,
    _StreamReaderThroughSandboxCommandRouterParams,
    _StreamWriterThroughCommandRouterSandboxParams,
)
from ..secret import _resolvable_secrets, _secret_sources
from ..types import SandboxStatus
from ._common import (
    ExitSnapshotPoll,
    SandboxCreateArgs,
    SandboxCreateCommon,
    SandboxImpl,
    auth_metadata,
    command_router,
    sandbox_create_context,
    tag_protos,
    tags_from_protos,
    tunnels_from_protos,
)
from ._impl_v2 import SandboxImplV2
from ._snapshot import _SandboxSnapshot
from ._task_command_router_client import (
    ROUTER_CONNECT_ERRORS,
    ExecCommandRouterClient,
    TaskCommandRouterClient,
    request_not_started,
    task_error_detail,
)

if TYPE_CHECKING:
    import modal.app

_T = TypeVar("_T")

# Errors caused by the caller rather than by the session, which a new session can't fix.
_NON_RECOVERABLE_ERRORS = (InvalidError, SandboxTerminatedError, ClientClosed)

# Default lifetime limits of each session. A session that hits one is paused.
PERSISTENT_SANDBOX_SESSION_TIMEOUT = 60 * 60
PERSISTENT_SANDBOX_SESSION_IDLE_TIMEOUT = 5 * 60
# How long a session lets running commands finish before it stops, by default and at most.
PERSISTENT_SANDBOX_DRAIN_TIMEOUT = 60
PERSISTENT_SANDBOX_MAX_DRAIN_TIMEOUT = 10 * 60


# The duration an experimental option sets, in seconds, or `default` when it is unset.
def _option_secs(name: str, value: int | None, default: int, max_secs: int | None = None) -> int:
    if value is None:
        return default
    if max_secs is not None and not 0 < value <= max_secs:
        raise InvalidError(f'`experimental_options["{name}"]` must be between 1 and {max_secs} seconds.')
    if value <= 0:
        raise InvalidError(f'`experimental_options["{name}"]` must be positive.')
    return value


# Resuming is UNAVAILABLE while the previous session drains and saves its exit snapshot, or another resume is in
# progress, so it is retried for the longest drain plus time to save the snapshot.
_RESUME_RETRY = Retry(
    base_delay=1.0,
    max_delay=10.0,
    max_retries=None,
    total_timeout=float(PERSISTENT_SANDBOX_MAX_DRAIN_TIMEOUT + 10 * 60),
)
# Pausing is UNAVAILABLE while a session is starting, so it is retried this long.
_PAUSE_RETRY = Retry(base_delay=1.0, max_delay=10.0, max_retries=None, total_timeout=120.0)

# How often `wait()` checks whether the persistent Sandbox has been terminated.
_WAIT_POLL_INTERVAL = 1.0

_TERMINATED_RESULT = api_pb2.GenericResult(status=api_pb2.GenericResult.GENERIC_STATUS_TERMINATED)
# How many times one operation resumes a session that stopped while the operation was being sent.
_MAX_RESUMES_PER_OPERATION = 3
_PAUSED_MESSAGE = "The Sandbox session has stopped or is shutting down. Call `_experimental_resume()` and retry."
_STDIO_UNSUPPORTED_MESSAGE = (
    "Reading or writing the entrypoint's stdin, stdout or stderr isn't supported for persistent Sandboxes yet. "
    "Use `exec()` to run commands."
)


_STOPPING_TASK_STATES = frozenset(
    {
        sr_pb2.TaskErrorDetail.TASK_STATE_DRAINING,
        sr_pb2.TaskErrorDetail.TASK_STATE_TEARING_DOWN,
        sr_pb2.TaskErrorDetail.TASK_STATE_FINISHED,
    }
)


def _has_shutting_down_marker(exc: Exception) -> bool:
    details = getattr(exc, "_grpc_details", None) or []
    return any(isinstance(detail, sr_pb2.TaskShuttingDown) for detail in details)


def _session_stopping(exc: Exception) -> bool:
    """Whether the server said the session takes no new work."""
    detail = task_error_detail(getattr(exc, "_grpc_details", None))
    return _has_shutting_down_marker(exc) or (detail is not None and detail.task_state in _STOPPING_TASK_STATES)


def _can_report_paused(exc: Exception) -> bool:
    return _session_stopping(exc) or not isinstance(exc, _NON_RECOVERABLE_ERRORS)


def _is_transport_error(exc: Exception) -> bool:
    """A connection or service failure can also occur after the router starts a command."""
    return (
        isinstance(exc, (ConnectionError, OSError, StreamTerminatedError))
        or (isinstance(exc, ServiceError) and getattr(exc, "_grpc_status", None) == Status.UNAVAILABLE)
        or is_closed_connection_error(exc)
    )


# Maximum delay honored from a server `poll_after_ms` hint.
_MAX_POLL_AFTER_SECS = 30.0
# Client attempt timeout for ~50s server-side long-poll RPCs (`WaitStart` / `WaitStop`).
_LONG_POLL_ATTEMPT_TIMEOUT = 65.0
# Delay between `SxSandboxResume` retries on `wait_resume` when the server omits `poll_after_ms`.
_DEFAULT_WAIT_RESUME_DELAY = 1.0


def _poll_sleep_secs(wait: api_pb2.SxSandboxSessionWait, deadline: float | None, *, default: float = 0.0) -> float:
    """Compute how long to sleep for a `SxSandboxSessionWait` hint, clamped to ceiling and deadline."""
    delay = wait.poll_after_ms / 1000.0 if wait.HasField("poll_after_ms") else default
    delay = min(max(delay, 0.0), _MAX_POLL_AFTER_SECS)
    if deadline is not None:
        delay = min(delay, max(0.0, deadline - time.monotonic()))
    return delay


def _wait_retry(deadline: float | None, *, first_attempt: bool = False) -> tuple[Retry, float | None]:
    """Build a per-RPC retry policy for one long-poll call, bounded by `deadline`."""
    if deadline is None:
        return Retry(attempt_timeout=_LONG_POLL_ATTEMPT_TIMEOUT), None
    remaining = deadline - time.monotonic()
    if remaining <= 0 and first_attempt:
        # Caller requested an immediate probe (`timeout=0`): allow one quick RPC to observe an already-settled state.
        return Retry(max_retries=0, attempt_timeout=5.0, attempt_timeout_floor=5.0, total_timeout=5.0), 0.0
    remaining = max(0.001, remaining)
    attempt = min(_LONG_POLL_ATTEMPT_TIMEOUT, remaining)
    return (
        Retry(
            max_retries=None,
            attempt_timeout=attempt,
            attempt_timeout_floor=min(0.05, attempt),
            total_timeout=remaining,
        ),
        remaining,
    )


def _is_deadline_exceeded(exc: Exception) -> bool:
    return isinstance(exc, TimeoutError) or (
        isinstance(exc, ServiceError) and getattr(exc, "_grpc_status", None) == Status.DEADLINE_EXCEEDED
    )


# Check session liveness after this many consecutive transient errors during persistent exec waits.
_SESSION_LIVENESS_CHECK_INTERVAL = 3
# Elapsed time since the wait began before persistent exec wait probes session liveness.
_SESSION_LIVENESS_TIME_PROBE_INITIAL_SECS = 60.0
_SESSION_LIVENESS_TIME_PROBE_MAX_SECS = 300.0
# Per-call timeout for advisory session liveness probes (`SxSandboxSessionWaitStart` with `wait_until_ready=False`).
_LIVENESS_PROBE_TIMEOUT_SECS = 10.0


class _LivenessCheckError(Exception):
    """Carries a liveness-check error out of the transient-error retry loop."""

    def __init__(self, cause: Exception) -> None:
        self.cause = cause


class _PersistentCommandRouterClient:
    """Command-router wrapper for persistent Sandboxes.

    Delegates transport and stdio/stdin RPCs to the underlying `TaskCommandRouterClient`,
    while applying persistent-sandbox teardown and liveness probing to `exec_poll` and
    `exec_wait` so session pause or termination breaks out of retries cleanly.
    """

    def __init__(
        self,
        inner: TaskCommandRouterClient,
        check_session_alive: Callable[[bool], Awaitable[None]],
        is_handle_closed: Callable[[], bool] = lambda: False,
    ) -> None:
        self._inner = inner
        self._check_session_alive = check_session_alive
        self._is_handle_closed = is_handle_closed

    async def _check_liveness_with_deadline(
        self,
        mark_expired: bool,
        deadline: float | None,
        exec_id: str,
        op_name: str,
    ) -> None:
        if deadline is None:
            await self._check_session_alive(mark_expired)
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ExecTimeoutError(f"Deadline exceeded while {op_name} for exec {exec_id}")
        try:
            await asyncio.wait_for(self._check_session_alive(mark_expired), timeout=remaining)
        except builtins.TimeoutError:
            raise ExecTimeoutError(f"Deadline exceeded while {op_name} for exec {exec_id}")

    async def exec_start(self, request: sr_pb2.TaskExecStartRequest) -> sr_pb2.TaskExecStartResponse:
        return await self._inner.exec_start(request)

    def exec_stdio_read(
        self,
        task_id: str,
        exec_id: str,
        file_descriptor: "api_pb2.FileDescriptor.ValueType",
        deadline: float | None = None,
        start_offset: int = 0,
    ) -> AsyncGenerator[sr_pb2.TaskExecStdioReadResponse, None]:
        return self._inner.exec_stdio_read(
            task_id, exec_id, file_descriptor, deadline=deadline, start_offset=start_offset
        )

    async def exec_stdin_write(
        self, task_id: str, exec_id: str, offset: int, data: bytes, eof: bool
    ) -> sr_pb2.TaskExecStdinWriteResponse:
        return await self._inner.exec_stdin_write(task_id, exec_id, offset, data, eof)

    async def exec_stdin_write_stream(self, task_id: str, exec_id: str, source: BinaryIO) -> int:
        return await self._inner.exec_stdin_write_stream(task_id, exec_id, source)

    async def exec_stdin_status(self, task_id: str, exec_id: str) -> sr_pb2.TaskExecStdinStatusResponse:
        return await self._inner.exec_stdin_status(task_id, exec_id)

    async def exec_terminate(self, task_id: str, exec_id: str) -> None:
        try:
            await self._inner.exec_terminate(task_id, exec_id)
        except Exception as exc:
            if isinstance(exc, ClientClosed):
                if not self._is_handle_closed():
                    await self._check_session_alive(False)
                raise
            if isinstance(exc, (NotFoundError, ConflictError, ServiceError, InternalError)) or _is_transport_error(exc):
                await self._check_session_alive(False)
            raise

    async def close(self) -> None:
        await self._inner.close()

    async def close_when_idle(self) -> None:
        await self._inner.close_when_idle()

    async def exec_poll(self, task_id: str, exec_id: str, deadline: float | None = None) -> sr_pb2.TaskExecPollResponse:
        try:
            resp = await self._inner.exec_poll(task_id, exec_id, deadline=deadline)
        except Exception as exc:
            if isinstance(exc, ClientClosed):
                if not self._is_handle_closed():
                    await self._check_liveness_with_deadline(False, deadline, exec_id, "polling")
                raise
            if isinstance(exc, (NotFoundError, ConflictError, ServiceError, InternalError)) or _is_transport_error(exc):
                await self._check_liveness_with_deadline(False, deadline, exec_id, "polling")
            raise
        if resp.stop_reason == sr_pb2.TASK_EXEC_STOP_REASON_TASK_SHUTDOWN:
            await self._check_liveness_with_deadline(True, deadline, exec_id, "polling")
        return resp

    async def exec_wait(self, task_id: str, exec_id: str, deadline: float | None = None) -> sr_pb2.TaskExecWaitResponse:
        next_liveness_probe = _SESSION_LIVENESS_CHECK_INTERVAL
        liveness_probe_gap = _SESSION_LIVENESS_CHECK_INTERVAL
        time_probe_gap = _SESSION_LIVENESS_TIME_PROBE_INITIAL_SECS
        next_time_probe = time_probe_gap

        async def _on_transient_error(consecutive_failures: int, elapsed_secs: float) -> None:
            nonlocal next_liveness_probe, liveness_probe_gap, next_time_probe, time_probe_gap
            if consecutive_failures <= 1:
                next_liveness_probe = _SESSION_LIVENESS_CHECK_INTERVAL
                liveness_probe_gap = _SESSION_LIVENESS_CHECK_INTERVAL
            failure_due = consecutive_failures >= next_liveness_probe
            time_due = elapsed_secs >= next_time_probe
            if not failure_due and not time_due:
                return
            if failure_due:
                liveness_probe_gap = min(liveness_probe_gap * 2, 30)
                next_liveness_probe = consecutive_failures + liveness_probe_gap
            if time_due:
                time_probe_gap = min(time_probe_gap * 2, _SESSION_LIVENESS_TIME_PROBE_MAX_SECS)
            next_time_probe = elapsed_secs + time_probe_gap
            try:
                await self._check_liveness_with_deadline(False, deadline, exec_id, "waiting")
            except Exception as exc:
                raise _LivenessCheckError(exc) from None

        try:
            resp = await self._inner.exec_wait_with_retry_hook(
                task_id,
                exec_id,
                deadline=deadline,
                on_transient_error=_on_transient_error,
            )
        except _LivenessCheckError as stop:
            raise stop.cause from None
        except ClientClosed:
            if not self._is_handle_closed():
                await self._check_liveness_with_deadline(False, deadline, exec_id, "waiting")
            raise
        except (NotFoundError, ConflictError):
            await self._check_liveness_with_deadline(False, deadline, exec_id, "waiting")
            raise
        if resp.stop_reason == sr_pb2.TASK_EXEC_STOP_REASON_TASK_SHUTDOWN:
            await self._check_liveness_with_deadline(True, deadline, exec_id, "waiting")
        return resp


class SandboxImplPersistent:
    """Backs a persistent Sandbox, whose object ID is its persistent Sandbox ID (`sx-...`).

    Work that a new session can run resumes a stopped session, unless the `sandbox_explicit_resume`
    setting is turned on.
    """

    def __init__(
        self,
        client: _Client | None,
        sandbox_id: str,
        *,
        result: api_pb2.GenericResult | None = None,
        app_id: str = "",
    ) -> None:
        self.client = client
        self.sandbox_id = sandbox_id
        self.result = _TERMINATED_RESULT if result is not None and result.status else None
        # The session this handle sends work to, keyed by `_session_generation`.
        # It may reject work at any time, since it can expire without this handle knowing.
        self._current_session: SandboxImplV2 | None = None
        self._session_generation: int = 0
        # First generation discovered via `SxSandboxGet` before any session access is adopted.
        self._discovered_generation: int = 0
        # Set once this handle knows that the current session has expired. Only adopting live access clears it.
        self._session_expired = False
        self._metadata: api_pb2.SxSandboxInfo | None = None
        self._first_lookup_lock = asyncio.Lock()
        self._disable_implicit_resume = bool(config.get("sandbox_explicit_resume"))
        # Lets concurrent operations on this handle share one implicit resume.
        self._implicit_resume_lock = asyncio.Lock()
        self._closed = False

    @property
    def _terminated(self) -> bool:
        return self.result is not None

    async def _ensure_metadata(self) -> api_pb2.SxSandboxInfo:
        """Return the Sandbox's metadata, looking it up unless this handle already has it.

        The metadata may be out of date. Concurrent callers share one lookup.
        """
        if self._metadata is None:
            async with self._first_lookup_lock:
                if self._metadata is None:
                    await self._look_up()
        assert self._metadata is not None
        return self._metadata

    async def get_app_id(self) -> str:
        return (await self._ensure_metadata()).app_id

    @property
    def is_hydrated(self) -> bool:
        # An impl always has an object id, while its client is optional, so having a client
        # is equivalent to being hydrated.
        return self.client is not None

    async def hydrate(self, client: _Client | None = None) -> None:
        if self.client is not None and self.client._snapshotted:
            self.client = client or await _Client.from_env()
        else:
            self.client = client or self.client or await _Client.from_env()
        if self._current_session is not None:
            await self._current_session.hydrate(self.client)

    async def _get_client(self) -> _Client:
        await self.hydrate()
        assert self.client is not None
        return self.client

    def _get_object_metadata(self) -> None:
        return None

    @classmethod
    def _from_object_metadata(
        cls, client: _Client, sandbox_id: str, metadata: Message | None
    ) -> "SandboxImplPersistent":
        return cls(client, sandbox_id)

    @classmethod
    async def create(
        cls, create_args: SandboxCreateArgs, *, app: "modal.app._App | None", client: _Client | None
    ) -> "SandboxImpl":
        if create_args.timeout is not None or create_args.idle_timeout is not None:
            raise InvalidError("Persistent Sandboxes require `timeout=None` and don't support `idle_timeout`.")
        create_args = dataclasses.replace(
            create_args,
            timeout=_option_secs(
                "persistent_sandbox_session_timeout",
                create_args.session_timeout,
                PERSISTENT_SANDBOX_SESSION_TIMEOUT,
            ),
            idle_timeout=_option_secs(
                "persistent_sandbox_session_idle_timeout",
                create_args.session_idle_timeout,
                PERSISTENT_SANDBOX_SESSION_IDLE_TIMEOUT,
            ),
            drain_timeout=_option_secs(
                "drain_timeout_secs",
                create_args.drain_timeout,
                PERSISTENT_SANDBOX_DRAIN_TIMEOUT,
                PERSISTENT_SANDBOX_MAX_DRAIN_TIMEOUT,
            ),
        )
        if create_args.gpu is not None or create_args.pty_info is not None:
            raise InvalidError("GPUs and PTYs are not supported by persistent Sandboxes yet.")
        if create_args.enable_snapshot:
            raise InvalidError("Memory snapshots are not supported by persistent Sandboxes.")
        if create_args.env:
            raise InvalidError("`env` is not supported by persistent Sandboxes yet.")

        secrets = create_args.secrets or []
        common = SandboxCreateCommon(create_args, secrets=_resolvable_secrets(secrets))
        if create_args.outbound_policy and create_args.outbound_policy._ephemeral_secret_refs():
            raise InvalidError("Ephemeral credentials are not supported by persistent Sandboxes yet.")
        async with sandbox_create_context(app, client) as (client, load_context):
            await common.load_dependencies(Resolver(), load_context, load_ephemeral_bucket_secrets=False)
            cloud_bucket_mount_protos, cloud_bucket_credentials = cloud_bucket_mounts_to_proto(
                common.cloud_bucket_mounts, split_ephemeral_credentials=True
            )
            if cloud_bucket_credentials or any(source.HasField("env") for source in _secret_sources(secrets)):
                raise InvalidError("Ephemeral credentials are not supported by persistent Sandboxes yet.")
            req = api_pb2.SxSandboxCreateRequest(
                app_id=load_context.app_id or "",
                definition=common.definition(cloud_bucket_mounts=cloud_bucket_mount_protos),
                tags=tag_protos(create_args.tags),
            )
            resp = await client._stub.SxSandboxCreate(req, metadata=await auth_metadata(client))
        impl = cls(client, resp.sx_id)
        impl._apply_metadata(resp.sandbox)
        outcome = resp.WhichOneof("outcome")
        if outcome == "access":
            await impl._adopt_access(resp.access)
        elif outcome == "wait_start":
            try:
                access = await impl._wait_start(resp.wait_start.generation, raise_on_stopped_error=True)
            except SandboxPaused:
                # Session 1 stopped before the wait resolved (e.g. fast entrypoint or concurrent pause);
                # return the handle with its session marked expired so the caller keeps the Sandbox ID.
                impl._session_generation = resp.wait_start.generation
                impl._session_expired = True
            except ConflictError as exc:
                raise ConflictError(f"Persistent Sandbox {resp.sx_id} failed to start: {exc}") from exc
            else:
                await impl._adopt_access(access)
        else:
            raise ServiceError(f"SxSandboxCreate returned unexpected outcome {outcome!r}")
        return impl

    @classmethod
    async def lookup_by_id(cls, client: _Client, sandbox_id: str) -> "SandboxImplPersistent":
        impl = cls(client, sandbox_id)
        await impl._ensure_metadata()
        return impl

    @classmethod
    async def restore_from_memory_snapshot(cls, *args: Any, **kwargs: Any) -> "SandboxImpl":
        raise NotImplementedError

    def clone(self) -> "SandboxImplPersistent":
        return copy.copy(self)

    def make_stdio(self, check_open: Callable[[], None]) -> tuple[StreamReader[str], StreamReader[str], StreamWriter]:
        """Create stdio streams of the entrypoint, which raise when they're read from or written to.

        Each session runs its own entrypoint, so the streams can't follow one process across sessions.
        """

        def check_supported() -> NoReturn:
            check_open()
            raise NotImplementedError(_STDIO_UNSUPPORTED_MESSAGE)

        async def resolve_router() -> tuple[str, TaskCommandRouterClient]:
            check_supported()

        def reader(file_descriptor: "api_pb2.FileDescriptor.ValueType") -> StreamReader[str]:
            return StreamReader(
                _StreamReaderThroughSandboxCommandRouterParams(
                    file_descriptor=file_descriptor, sandbox_id=self.sandbox_id, resolve_router=resolve_router
                ),
                by_line=True,
            )

        stdin = StreamWriter(
            _StreamWriterThroughCommandRouterSandboxParams(resolve_router=resolve_router, check_open=check_supported)
        )
        return reader(api_pb2.FILE_DESCRIPTOR_STDOUT), reader(api_pb2.FILE_DESCRIPTOR_STDERR), stdin

    # Session lookup and resume

    def _make_fetch_access(self, generation: int) -> Callable[[], Any]:
        """Return a command-router access refresher backed by `SxSandboxSessionWaitStart`."""

        async def fetch() -> api_pb2.CommandRouterAccess:
            access = await self._wait_start(generation)
            if not access.HasField("command_router_access"):
                raise ServiceError("SxSandboxSessionWaitStart returned access without command_router_access")
            return access.command_router_access

        return fetch

    async def _probe_session_liveness(self, generation: int) -> bool:
        """Probe `generation` via a single `SxSandboxSessionWaitStart`; return True if stopped."""
        try:
            client = await self._get_client()
            req = api_pb2.SxSandboxSessionWaitStartRequest(
                sx_id=self.sandbox_id, generation=generation, wait_until_ready=False
            )
            retry = Retry(
                max_retries=0,
                attempt_timeout=_LIVENESS_PROBE_TIMEOUT_SECS,
                attempt_timeout_floor=0.05,
                total_timeout=_LIVENESS_PROBE_TIMEOUT_SECS,
            )
            resp = await client._stub.SxSandboxSessionWaitStart(req, metadata=await auth_metadata(client), retry=retry)
            if resp.sandbox.HasField("terminated_at") or self._session_generation == generation:
                self._apply_metadata(resp.sandbox)
            stopped = resp.WhichOneof("outcome") in ("wait_stop", "stopped")
            if stopped and self._session_generation == generation:
                self._session_expired = True
            return stopped
        except ConflictError:
            if self._session_generation == generation:
                self._session_expired = True
            raise
        except Exception:
            # Swallow transient liveness lookup errors so callers preserve their retry/error behavior.
            return False

    def _make_check_session_alive(self, generation: int) -> Callable[[bool], Awaitable[None]]:
        """Verify whether `generation` is still live; raise if stopped, terminated, or failed."""

        async def check(mark_expired: bool) -> None:
            if mark_expired and self._session_generation == generation:
                self._session_expired = True
            session_stopped = await self._probe_session_liveness(generation)
            self._check_not_terminated()
            if session_stopped or mark_expired:
                raise SandboxPaused(_PAUSED_MESSAGE)

        return check

    async def _adopt_access(self, access: api_pb2.SxSandboxSessionAccess) -> bool:
        """Install a live session from `SxSandboxSessionAccess`.

        Returns False if a newer generation has already been adopted, leaving the
        newer session and its router untouched.
        """
        previous = self._current_session
        prev_gen = self._session_generation
        if prev_gen > 0 and access.generation < prev_gen:
            return False
        self._session_generation = access.generation
        self._discovered_generation = max(self._discovered_generation, access.generation)
        self._session_expired = False
        if previous is not None and prev_gen == access.generation and previous.sandbox_id == access.sb_id:
            if access.HasField("command_router_access"):
                previous._init_command_router_access = access.command_router_access
            if access.task_id:
                previous._task_id = access.task_id
            return True
        session = SandboxImplV2(
            self.client,
            access.sb_id,
            task_id=access.task_id or None,
            command_router_access=(access.command_router_access if access.HasField("command_router_access") else None),
            fetch_access=self._make_fetch_access(access.generation),
        )
        self._current_session = session
        if previous is not None:
            await previous.close()
        if self._closed:
            await session.close()
        return True

    async def _long_poll(
        self,
        *,
        timeout: float | None,
        make_timeout_error: Callable[[], Exception],
        call: Callable[[Retry], Awaitable[tuple[_T, None] | tuple[None, api_pb2.SxSandboxSessionWait]]],
    ) -> _T:
        """Run `call` until it returns a result, handling long-poll rollovers and wait hints."""
        deadline = None if timeout is None else time.monotonic() + timeout
        attempts = 0
        while True:
            if attempts > 0 and deadline is not None and time.monotonic() >= deadline:
                raise make_timeout_error()
            retry, remaining = _wait_retry(deadline, first_attempt=(attempts == 0))
            attempts += 1
            try:
                step = await call(retry)
            except (TimeoutError, ServiceError) as exc:
                if deadline is not None:
                    if isinstance(exc, RetryTimeoutError) or (
                        _is_deadline_exceeded(exc) and time.monotonic() >= deadline
                    ):
                        raise make_timeout_error() from exc
                    if _is_deadline_exceeded(exc) and remaining is not None and remaining > _LONG_POLL_ATTEMPT_TIMEOUT:
                        continue
                raise
            if step[1] is None:
                return step[0]
            if deadline is not None and time.monotonic() >= deadline:
                raise make_timeout_error()
            delay = _poll_sleep_secs(step[1], deadline)
            if delay > 0:
                await asyncio.sleep(delay)

    async def _wait_start(
        self,
        generation: int,
        *,
        wait_until_ready: bool = False,
        timeout: float | None = None,
        raise_on_stopped_error: bool = False,
    ) -> api_pb2.SxSandboxSessionAccess:
        """Poll `SxSandboxSessionWaitStart` until `access` is returned or the session stops."""
        client = await self._get_client()
        target_gen = generation

        async def attempt(
            retry: Retry,
        ) -> tuple[api_pb2.SxSandboxSessionAccess, None] | tuple[None, api_pb2.SxSandboxSessionWait]:
            nonlocal target_gen
            req = api_pb2.SxSandboxSessionWaitStartRequest(
                sx_id=self.sandbox_id,
                generation=target_gen,
                wait_until_ready=wait_until_ready,
            )
            try:
                resp = await client._stub.SxSandboxSessionWaitStart(
                    req, metadata=await auth_metadata(client), retry=retry
                )
            except ConflictError:
                with suppress(Exception):
                    await self._look_up()
                self._check_not_terminated()
                raise
            self._apply_metadata(resp.sandbox)
            outcome = resp.WhichOneof("outcome")
            if outcome == "access":
                return resp.access, None
            if outcome == "wait_start":
                target_gen = resp.wait_start.generation or target_gen
                return None, resp.wait_start
            if outcome in ("wait_stop", "stopped"):
                stopped_gen = (
                    resp.wait_stop.generation if outcome == "wait_stop" else resp.stopped.generation
                ) or target_gen
                if stopped_gen > 0 and self._session_generation == 0:
                    self._discovered_generation = max(self._discovered_generation, stopped_gen)
                if self._session_generation == 0 or self._session_generation == stopped_gen:
                    self._session_expired = True
                stopped_err = (
                    resp.stopped.error
                    if outcome == "stopped" and resp.stopped.HasField("error") and resp.stopped.error
                    else ""
                )
                if self._terminated:
                    raise SandboxTerminatedError(
                        stopped_err or f"Persistent Sandbox {self.sandbox_id} has been terminated."
                    )
                if raise_on_stopped_error and stopped_err:
                    raise RemoteError(stopped_err)
                raise SandboxPaused(_PAUSED_MESSAGE)
            raise ServiceError(f"SxSandboxSessionWaitStart returned unexpected outcome {outcome!r}")

        return await self._long_poll(
            timeout=timeout,
            make_timeout_error=lambda: TimeoutError(
                f"Timed out waiting for persistent Sandbox {self.sandbox_id} to start."
            ),
            call=attempt,
        )

    async def _wait_stop(
        self,
        generation: int,
        *,
        timeout: float | None = None,
        timeout_error: Callable[[], Exception] | None = None,
    ) -> api_pb2.SxSandboxSessionStopped:
        """Poll `SxSandboxSessionWaitStop` until `generation` has finished stopping."""
        client = await self._get_client()

        def make_timeout_error() -> Exception:
            if timeout_error is not None:
                return timeout_error()
            return TimeoutError(f"Timed out waiting for persistent Sandbox {self.sandbox_id} to stop.")

        async def attempt(
            retry: Retry,
        ) -> tuple[api_pb2.SxSandboxSessionStopped, None] | tuple[None, api_pb2.SxSandboxSessionWait]:
            req = api_pb2.SxSandboxSessionWaitStopRequest(sx_id=self.sandbox_id, generation=generation)
            resp = await client._stub.SxSandboxSessionWaitStop(req, metadata=await auth_metadata(client), retry=retry)
            self._apply_metadata(resp.sandbox)
            outcome = resp.WhichOneof("outcome")
            if outcome == "stopped":
                return resp.stopped, None
            if outcome == "wait_stop":
                return None, resp.wait_stop
            raise ServiceError(f"SxSandboxSessionWaitStop returned unexpected outcome {outcome!r}")

        return await self._long_poll(
            timeout=timeout,
            make_timeout_error=make_timeout_error,
            call=attempt,
        )

    async def _acquire_live_session(self, *, deadline: float | None = None) -> SandboxImplV2:
        """Return the current live session, discovering via `WaitStart` on cold attach."""
        self.ensure_attached()
        self._check_not_terminated()
        if self._session_expired:
            raise SandboxPaused(_PAUSED_MESSAGE)
        if self._current_session is None:
            async with self._first_lookup_lock:
                self.ensure_attached()
                self._check_not_terminated()
                if self._session_expired:
                    raise SandboxPaused(_PAUSED_MESSAGE)
                if self._current_session is None:
                    remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                    access = await self._wait_start(self._discovered_generation, timeout=remaining)
                    await self._adopt_access(access)
        assert self._current_session is not None
        return self._current_session

    async def _session_for_work(self, *, session_bound: bool = False) -> SandboxImplV2:
        """Return the session to send work to, resuming implicitly if stopped when allowed."""
        try:
            return await self._acquire_live_session()
        except SandboxPaused:
            if session_bound or self._disable_implicit_resume:
                raise
            return await self._implicit_resume(self._current_session)

    async def _implicit_resume(self, stopped: SandboxImplV2 | None, *, deadline: float | None = None) -> SandboxImplV2:
        """Return a session that replaces `stopped`, resuming unless a concurrent operation already has."""
        async with self._implicit_resume_lock:
            self.ensure_attached()
            self._check_not_terminated()
            session = self._current_session
            if session is None or session is stopped or self._session_expired:
                after_gen = self._session_generation if self._session_generation > 0 else self._discovered_generation
                await self._resume(after_generation=after_gen, deadline=deadline)
                session = self._current_session
            assert session is not None
            return session

    async def _session_operation(
        self,
        op: Callable[[SandboxImplV2], Awaitable[_T]],
        *,
        session_bound: bool = False,
        can_retry: Callable[[Exception], bool] = _can_report_paused,
        deadline: float | None = None,
    ) -> _T:
        """Run `op` on the session. Each time the session has stopped accepting work, run it on a resumed session.

        Another caller can pause a session that was just resumed, so the operation may resume more than once.

        With implicit resume disabled, or for session-bound work, a stopped session is reported instead.
        """
        resumes_left = _MAX_RESUMES_PER_OPERATION

        async def try_resume(stopped: SandboxImplV2 | None) -> None:
            nonlocal resumes_left
            resumes_left -= 1
            try:
                await self._implicit_resume(stopped, deadline=deadline)
            except SandboxPaused:
                if resumes_left <= 0:
                    raise

        while True:
            try:
                session = await self._acquire_live_session(deadline=deadline)
            except SandboxPaused:
                if resumes_left <= 0 or session_bound or self._disable_implicit_resume:
                    raise
                await try_resume(self._current_session)
                continue
            try:
                return await op(session)
            except Exception as exc:
                if not can_retry(exc) or resumes_left <= 0:
                    raise
                try:
                    await self._check_session_after_error(session, exc)
                except SandboxPaused:
                    if session_bound or self._disable_implicit_resume:
                        raise
                    await try_resume(session)
                    continue
                raise exc

    async def _check_session_after_error(self, session: SandboxImplV2, exc: Exception) -> None:
        """Record conclusive expiry on the session that handled the request."""
        if _session_stopping(exc) and session is self._current_session:
            self._session_expired = True
        if not self._terminated and session is self._current_session:
            await self._probe_session_liveness(self._session_generation)
        self._check_not_terminated()
        # A session that has been replaced never accepts work again.
        if session is not self._current_session or self._session_expired:
            raise SandboxPaused(_PAUSED_MESSAGE) from exc

    async def _look_up(self) -> None:
        """Fetch metadata via `SxSandboxGet`. May expire a superseded session, never switches sessions."""
        current = self._current_session
        client = await self._get_client()
        req = api_pb2.SxSandboxGetRequest(sx_id=self.sandbox_id)
        status = await client._stub.SxSandboxGet(req, metadata=await auth_metadata(client))
        if status.sandbox.HasField("terminated_at") or self._current_session is current:
            self._apply_metadata(status.sandbox)

    def _apply_metadata(self, info: api_pb2.SxSandboxInfo, *, resume: bool = False) -> None:
        """Apply monotonic Sandbox metadata. Termination is terminal; newer generations expire an unresumed handle."""
        terminal = info.HasField("terminated_at")
        if self._terminated and not terminal:
            return
        if (
            self._session_generation > 0
            and info.generation > 0
            and info.generation < self._session_generation
            and not terminal
        ):
            return
        self._metadata = info
        if terminal:
            self.result = _TERMINATED_RESULT
            self._session_expired = True
            return
        if self._session_generation > 0:
            if not resume and info.generation > self._session_generation:
                self._session_expired = True
        elif info.generation > 0:
            if self._discovered_generation == 0:
                self._discovered_generation = info.generation
            elif not resume and info.generation > self._discovered_generation:
                self._session_expired = True

    # Operations

    async def close(self) -> None:
        self._closed = True
        if self._current_session is not None:
            await self._current_session.close()

    async def wait(self, raise_on_termination: bool) -> None:
        await self.poll()
        while not self._terminated:
            await asyncio.sleep(_WAIT_POLL_INTERVAL)
            await self.poll()
        if raise_on_termination:
            raise SandboxTerminatedError()

    async def poll(self) -> None:
        if self._metadata is None:
            await self._ensure_metadata()
        elif not self._terminated:
            await self._look_up()

    async def terminate(self) -> None:
        client = await self._get_client()
        req = api_pb2.SxSandboxTerminateRequest(sx_id=self.sandbox_id)
        resp = await client._stub.SxSandboxTerminate(req, metadata=await auth_metadata(client))
        self._apply_metadata(resp.sandbox)

    async def pause(self, *, wait: bool) -> None:
        self._check_not_terminated()
        client = await self._get_client()
        req = api_pb2.SxSandboxPauseRequest(sx_id=self.sandbox_id)
        current = self._current_session
        resp = await client._stub.SxSandboxPause(req, metadata=await auth_metadata(client), retry=_PAUSE_RETRY)
        if self._current_session is current or resp.sandbox.HasField("terminated_at"):
            self._apply_metadata(resp.sandbox)
            if self._current_session is current:
                self._session_expired = True
        if not wait:
            return
        outcome = resp.WhichOneof("outcome")
        if outcome == "stopped":
            if resp.stopped.HasField("error") and resp.stopped.error:
                raise RemoteError(resp.stopped.error)
            return
        if outcome == "wait_stop":
            stopped = await self._wait_stop(resp.wait_stop.generation)
            if stopped.HasField("error") and stopped.error:
                raise RemoteError(stopped.error)
            return
        raise ServiceError(f"SxSandboxPause returned unexpected outcome {outcome!r}")

    async def resume(self) -> None:
        """Start a session from the latest saved state, unless one is already running."""
        after_gen = self._session_generation if (self._session_expired and self._session_generation > 0) else 0
        await self._resume(after_generation=after_gen)

    async def _resume(self, *, after_generation: int, deadline: float | None = None) -> None:
        self._check_not_terminated()
        client = await self._get_client()
        default_deadline = (
            None if _RESUME_RETRY.total_timeout is None else time.monotonic() + _RESUME_RETRY.total_timeout
        )
        if deadline is not None and default_deadline is not None:
            effective_deadline: float | None = min(deadline, default_deadline)
        else:
            effective_deadline = deadline if deadline is not None else default_deadline
        while True:
            req = api_pb2.SxSandboxResumeRequest(sx_id=self.sandbox_id, after_generation=after_generation)
            retry = _RESUME_RETRY
            if effective_deadline is not None:
                remaining = max(0.0, effective_deadline - time.monotonic())
                retry = dataclasses.replace(_RESUME_RETRY, total_timeout=remaining)
            try:
                resp = await client._stub.SxSandboxResume(req, metadata=await auth_metadata(client), retry=retry)
            except ConflictError:
                # A terminated Sandbox can't be resumed. Preserve the original error if the status lookup itself fails.
                with suppress(Exception):
                    await self._look_up()
                self._check_not_terminated()
                raise
            self._apply_metadata(resp.sandbox, resume=True)
            self._check_not_terminated()
            outcome = resp.WhichOneof("outcome")
            if outcome == "access":
                await self._adopt_access(resp.access)
                return
            if outcome == "wait_start":
                remaining_wait = None if effective_deadline is None else max(0.0, effective_deadline - time.monotonic())
                access = await self._wait_start(
                    resp.wait_start.generation, timeout=remaining_wait, raise_on_stopped_error=True
                )
                await self._adopt_access(access)
                return
            if outcome == "wait_resume":
                if effective_deadline is not None and time.monotonic() >= effective_deadline:
                    raise TimeoutError(f"Timed out waiting to resume persistent Sandbox {self.sandbox_id}.")
                delay = _poll_sleep_secs(resp.wait_resume, effective_deadline, default=_DEFAULT_WAIT_RESUME_DELAY)
                if delay > 0:
                    await asyncio.sleep(delay)
                continue
            raise ServiceError(f"SxSandboxResume returned unexpected outcome {outcome!r}")

    def ensure_attached(self) -> None:
        if self._closed:
            raise ClientClosed("Unable to perform operation on a detached sandbox")

    def _check_not_terminated(self) -> None:
        if self._terminated:
            raise SandboxTerminatedError(f"Persistent Sandbox {self.sandbox_id} has been terminated.")

    async def status(self) -> SandboxStatus:
        raise NotImplementedError("Status isn't supported for persistent Sandboxes yet.")

    async def tunnels(self, timeout: int) -> dict[int, Tunnel]:
        client = await self._get_client()
        req = api_pb2.SxSandboxTunnelsListRequest(sx_id=self.sandbox_id)
        resp = await client._stub.SxSandboxTunnelsList(req, metadata=await auth_metadata(client))
        return tunnels_from_protos(resp.tunnels)

    async def get_task_id(
        self, raise_if_task_complete: bool = False, timeout: float | None = None, retry_transient: bool = False
    ) -> str:
        return await self._session_operation(
            lambda session: session.get_task_id(
                raise_if_task_complete=raise_if_task_complete, timeout=timeout, retry_transient=retry_transient
            )
        )

    async def log_filters(self) -> LogsFilters:
        return LogsFilters(sandbox_id=self.sandbox_id)

    async def get_exit_snapshot(self, timeout: float | None) -> _Image:
        # Wait for termination to identify the final generation whose snapshot to request.
        poll_helper = ExitSnapshotPoll(self.sandbox_id, timeout)
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            await self.poll()
            if self._terminated:
                break
            delay = _WAIT_POLL_INTERVAL
            if deadline is not None:
                delay = min(delay, deadline - time.monotonic())
                if delay <= 0:
                    raise poll_helper.timeout_error()
            await asyncio.sleep(delay)
        generation = self._metadata.generation if self._metadata is not None else 0
        if generation <= 0:
            raise InvalidError(
                f"Persistent Sandbox {self.sandbox_id} has no exit snapshot: it was terminated without a session."
            )
        remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
        stopped = await self._wait_stop(generation, timeout=remaining, timeout_error=poll_helper.timeout_error)
        if stopped.HasField("exit_snapshot_image_id") and stopped.exit_snapshot_image_id:
            client = await self._get_client()
            return _Image._new_hydrated(stopped.exit_snapshot_image_id, client, None)
        if stopped.HasField("error") and stopped.error:
            raise SnapshotCreationError(stopped.error)
        raise SnapshotCreationError(f"Persistent Sandbox {self.sandbox_id} has no exit snapshot.")

    async def snapshot_memory(self) -> _SandboxSnapshot:
        raise NotImplementedError("Memory snapshots aren't supported for persistent Sandboxes.")

    async def get_command_router_client(self, task_id: str) -> ExecCommandRouterClient:
        # The task ID belongs to the current session, so this can't be retried on a replacement.
        session = await self._session_for_work()
        gen = self._session_generation
        router = await session.get_command_router_client(task_id)
        return _PersistentCommandRouterClient(
            router,
            self._make_check_session_alive(gen),
            is_handle_closed=lambda: self._closed,
        )

    async def get_tags(self) -> dict[str, str]:
        # A persistent Sandbox's tags are set when it's created, so reading them never resumes it.
        client = await self._get_client()
        req = api_pb2.SxSandboxGetRequest(sx_id=self.sandbox_id)
        resp = await client._stub.SxSandboxGet(req, metadata=await auth_metadata(client))
        return tags_from_protos(resp.sandbox.tags)

    async def set_tags(self, tags: dict[str, str]) -> None:
        raise NotImplementedError(
            "The tags of a persistent Sandbox can't be changed; pass them to `Sandbox.create` instead."
        )

    async def set_name(self, name: str) -> None:
        raise InvalidError("The name of a persistent Sandbox can't be changed.")

    async def create_connect_token(
        self, req: api_pb2.SandboxCreateConnectTokenRequest
    ) -> api_pb2.SandboxCreateConnectTokenResponse:
        # Connect tokens are addressed by the persistent Sandbox, not a session, so they keep working across
        # sessions and are created without resuming it.
        persistent_req = api_pb2.SxSandboxCreateConnectTokenRequest(
            sx_id=self.sandbox_id, user_metadata=req.user_metadata
        )
        if req.HasField("port"):
            persistent_req.port = req.port
        client = await self._get_client()
        resp = await client._stub.SxSandboxCreateConnectToken(persistent_req, metadata=await auth_metadata(client))
        return api_pb2.SandboxCreateConnectTokenResponse(url=resp.url, token=resp.token)

    async def wait_until_ready(self, timeout: int) -> None:
        deadline = time.monotonic() + float(timeout)

        async def wait_ready(_session: SandboxImplV2) -> None:
            while True:
                remaining = max(0.0, deadline - time.monotonic())
                access = await self._wait_start(self._session_generation, wait_until_ready=True, timeout=remaining)
                if await self._adopt_access(access):
                    return

        await self._session_operation(wait_ready, deadline=deadline)

    async def set_network_access(self, network_access: api_pb2.NetworkAccess) -> None:
        raise NotImplementedError("Updating network access isn't supported for persistent Sandboxes yet.")

    async def set_outbound_policy(self, outbound_policy: _OutboundPolicy) -> None:
        raise NotImplementedError("Setting the outbound policy isn't supported for persistent Sandboxes yet.")

    async def update_experimental_outbound_policy(self, outbound_policy: _ExperimentalOutboundPolicy) -> None:
        raise NotImplementedError("Updating the outbound policy isn't supported for persistent Sandboxes yet.")

    async def snapshot_filesystem(self, timeout: int, *, ttl: int | None, container_id: str = "") -> _Image:
        return await self._session_operation(
            lambda session: session.snapshot_filesystem(timeout, ttl=ttl, container_id=container_id),
            session_bound=bool(container_id),
        )

    async def mount_image(
        self,
        path: PurePosixPath | str,
        image_id: str,
        *,
        encryption_key: bytes | None,
        container_id: str = "",
    ) -> None:
        raise NotImplementedError("Mounting images isn't supported for persistent Sandboxes yet.")

    async def unmount_image(self, path: PurePosixPath | str, *, container_id: str = "") -> None:
        raise NotImplementedError("Mounting images isn't supported for persistent Sandboxes yet.")

    async def snapshot_directory(
        self,
        path: PurePosixPath | str,
        *,
        timeout: int,
        ttl: int | None,
        encryption_key: bytes | None,
        container_id: str = "",
    ) -> _Image:
        return await self._session_operation(
            lambda session: session.snapshot_directory(
                path, timeout=timeout, ttl=ttl, encryption_key=encryption_key, container_id=container_id
            ),
            session_bound=bool(container_id),
        )

    async def reload_volumes(self, *, timeout: int, container_id: str = "") -> None:
        return await self._session_operation(
            lambda session: session.reload_volumes(timeout=timeout, container_id=container_id),
            session_bound=bool(container_id),
        )

    async def start_exec(self, request: sr_pb2.TaskExecStartRequest) -> ExecCommandRouterClient:
        # A sidecar container doesn't carry over to a replacement session.
        session_bound = bool(request.container_id)
        router_opened = False

        async def run_start(session: SandboxImplV2) -> ExecCommandRouterClient:
            nonlocal router_opened
            router_opened = False
            gen = self._session_generation
            request.task_id, router = await command_router(session, raise_if_task_complete=True)
            router_opened = True
            await router.exec_start(request)
            return _PersistentCommandRouterClient(
                router,
                self._make_check_session_alive(gen),
                is_handle_closed=lambda: self._closed,
            )

        def can_retry(exc: Exception) -> bool:
            # The session said that it never started this request, so another session can safely run it.
            not_started = _has_shutting_down_marker(exc) or request_not_started(getattr(exc, "_grpc_details", None))
            resource_missing = isinstance(exc, NotFoundError)  # Can also be a missing Secret on a running session.
            connection_never_opened = isinstance(exc, ROUTER_CONNECT_ERRORS)
            transport_error = _is_transport_error(exc)
            router_setup_failed = not router_opened and (isinstance(exc, ConflictError) or transport_error)
            if not_started or resource_missing or connection_never_opened or router_setup_failed:
                return True
            if transport_error:
                exc.add_note("The exec may already have started on this session.")
            return False

        return await self._session_operation(run_start, session_bound=session_bound, can_retry=can_retry)

    # Sidecar containers

    async def create_sidecar(
        self,
        *args: str,
        name: str,
        image_id: str,
        secret_ids: Sequence[str],
        secret_sources: Sequence[api_pb2.SecretSource],
        workdir: str | None,
        volume_mounts: Sequence[api_pb2.VolumeMount],
        cloud_bucket_mounts: Sequence[tuple[str, _CloudBucketMount]],
        network_access: api_pb2.NetworkAccess,
        include_oidc_identity_token: bool,
        proxy_id: str | None,
        pty_info: api_pb2.PTYInfo | None,
        memory_reserve_consume_mib: int | None,
    ) -> tuple[str, str]:
        return await self._session_operation(
            lambda session: session.create_sidecar(
                *args,
                name=name,
                image_id=image_id,
                secret_ids=secret_ids,
                secret_sources=secret_sources,
                workdir=workdir,
                volume_mounts=volume_mounts,
                cloud_bucket_mounts=cloud_bucket_mounts,
                network_access=network_access,
                include_oidc_identity_token=include_oidc_identity_token,
                proxy_id=proxy_id,
                pty_info=pty_info,
                memory_reserve_consume_mib=memory_reserve_consume_mib,
            )
        )

    async def get_sidecar(self, name: str, include_terminated: bool) -> sr_pb2.TaskContainerInfo:
        return await self._session_operation(lambda session: session.get_sidecar(name, include_terminated))

    async def list_sidecars(self, include_terminated: bool) -> list[sr_pb2.TaskContainerInfo]:
        return await self._session_operation(lambda session: session.list_sidecars(include_terminated))

    async def wait_sidecar(self, container_id: str, timeout: float) -> api_pb2.GenericResult | None:
        # Sidecar containers don't carry over to a replacement session.
        return await (await self._session_for_work()).wait_sidecar(container_id, timeout)

    async def terminate_sidecar(self, container_id: str) -> None:
        await (await self._session_for_work()).terminate_sidecar(container_id)
