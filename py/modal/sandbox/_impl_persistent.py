# Copyright Modal Labs 2026
"""Persistent Sandbox lifecycle and session operations."""

import asyncio
import copy
import dataclasses
import time
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, NoReturn, TypeVar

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
from .._utils.grpc_utils import Retry, is_closed_connection_error
from ..client import _Client
from ..cloud_bucket_mount import _CloudBucketMount, cloud_bucket_mounts_to_proto
from ..config import config
from ..exception import (
    ClientClosed,
    ConflictError,
    ConnectionError,
    InvalidError,
    NotFoundError,
    SandboxPaused,
    SandboxTerminatedError,
    ServiceError,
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
        # The session this handle sends work to. It may reject work at any time, since it can expire
        # without this handle knowing. After termination, this is the last session.
        self._current_session: SandboxImplV2 | None = None
        # Set once this handle knows that the current session has expired. Only a new current session clears it.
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
        await impl._apply_metadata(resp.sandbox)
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

    async def _session_for_work(self, *, session_bound: bool = False) -> SandboxImplV2:
        """Return the session to send work to, going by metadata that may be out of date.

        The returned session may still reject the work. Session-bound work addresses a task, process or
        sidecar container of the current session, so it never resumes.
        """
        self.ensure_attached()
        await self._ensure_metadata()
        self._check_not_terminated()
        session = self._current_session
        if session is None or self._session_expired:
            if session_bound or self._disable_implicit_resume:
                raise SandboxPaused(_PAUSED_MESSAGE)
            return await self._implicit_resume(session)
        return session

    async def _implicit_resume(self, stopped: SandboxImplV2 | None) -> SandboxImplV2:
        """Return a session that replaces `stopped`, resuming unless a concurrent operation already has."""
        async with self._implicit_resume_lock:
            self.ensure_attached()
            self._check_not_terminated()
            session = self._current_session
            if session is None or session is stopped or self._session_expired:
                await self.resume()
                session = self._current_session
            assert session is not None
            return session

    async def _session_operation(
        self, op: Callable[[SandboxImplV2], Awaitable[_T]], *, session_bound: bool = False
    ) -> _T:
        """Run `op` on the session. Each time the session has stopped accepting work, run it on a resumed session.

        Another caller can pause a session that was just resumed, so the operation may resume more than once.

        With implicit resume disabled, or for session-bound work, a stopped session is reported instead.
        """
        session = await self._session_for_work(session_bound=session_bound)
        for resumes_left in reversed(range(_MAX_RESUMES_PER_OPERATION + 1)):
            try:
                return await op(session)
            except Exception as exc:
                if not resumes_left or not _can_report_paused(exc):
                    raise
                session = await self._session_after_error(session, exc, session_bound=session_bound)
        raise AssertionError("unreachable")

    async def _session_after_error(
        self, session: SandboxImplV2, exc: Exception, *, session_bound: bool = False
    ) -> SandboxImplV2:
        """Return a resumed session to retry on if `session` has stopped. Otherwise raise `exc`."""
        try:
            await self._check_session_after_error(session, exc)
        except SandboxPaused:
            if session_bound or self._disable_implicit_resume:
                raise
            return await self._implicit_resume(session)
        raise exc

    async def _check_session_after_error(self, session: SandboxImplV2, exc: Exception) -> None:
        """Record conclusive expiry on the session that handled the request."""
        if _session_stopping(exc) and session is self._current_session:
            self._session_expired = True
        if not self._terminated and session is self._current_session:
            # Preserve the original error if the status lookup itself fails.
            with suppress(Exception):
                await self._look_up()
        self._check_not_terminated()
        # A session that has been replaced never accepts work again.
        if session is not self._current_session or self._session_expired:
            raise SandboxPaused(_PAUSED_MESSAGE) from exc

    async def _look_up(self) -> None:
        """Discover the first session or mark the current session expired. Never switch sessions."""
        current = self._current_session
        client = await self._get_client()
        req = api_pb2.SxSandboxGetRequest(sx_id=self.sandbox_id)
        status = await client._stub.SxSandboxGet(req, metadata=await auth_metadata(client))
        if status.sandbox.HasField("terminated_at") or self._current_session is current:
            await self._apply_metadata(status.sandbox)

    async def _apply_metadata(self, info: api_pb2.SxSandboxInfo, *, resume: bool = False) -> None:
        """Assign on discovery or resume. Termination identifies the immutable session for exit reads."""
        terminal = info.HasField("terminated_at")
        if self._terminated and not terminal:
            return
        previous = self._current_session
        assign = self._metadata is None or resume or terminal
        self._metadata = info
        if terminal:
            self.result = _TERMINATED_RESULT
        session_id = info.current_sandbox_id
        if previous and (previous.sandbox_id != session_id or info.current_session_expired or terminal):
            self._session_expired = True
        if not assign or (previous and previous.sandbox_id == session_id):
            return
        session = SandboxImplV2(self.client, session_id) if session_id else None
        self._current_session = session
        self._session_expired = info.current_session_expired or terminal
        if previous:
            await previous.close()
        if self._closed and session:
            await session.close()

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
        await self._apply_metadata(resp.sandbox)

    async def pause(self, drain_timeout: int | None, *, wait: bool) -> None:
        self._check_not_terminated()
        if drain_timeout is not None and not 0 < drain_timeout <= PERSISTENT_SANDBOX_MAX_DRAIN_TIMEOUT:
            raise InvalidError(f"`drain_timeout` must be between 1 and {PERSISTENT_SANDBOX_MAX_DRAIN_TIMEOUT} seconds.")
        client = await self._get_client()
        req = api_pb2.SxSandboxPauseRequest(sx_id=self.sandbox_id, drain_timeout_secs=drain_timeout)
        current = self._current_session
        resp = await client._stub.SxSandboxPause(req, metadata=await auth_metadata(client), retry=_PAUSE_RETRY)
        if self._current_session is current or resp.sandbox.HasField("terminated_at"):
            await self._apply_metadata(resp.sandbox)
        if wait and resp.HasField("sandbox_id"):
            # Another handle may have resumed the Sandbox since this pause was accepted.
            stopped_session = SandboxImplV2(client, resp.sandbox_id)
            await stopped_session.wait(raise_on_termination=False)

    async def resume(self) -> None:
        """Start a session from the latest saved state, unless one is already running."""
        self._check_not_terminated()
        client = await self._get_client()
        req = api_pb2.SxSandboxResumeRequest(sx_id=self.sandbox_id)
        try:
            resp = await client._stub.SxSandboxResume(req, metadata=await auth_metadata(client), retry=_RESUME_RETRY)
        except ConflictError:
            # A terminated Sandbox can't be resumed. Preserve the original error if the status lookup itself fails.
            with suppress(Exception):
                await self._look_up()
            self._check_not_terminated()
            raise
        await self._apply_metadata(resp.sandbox, resume=True)
        self._check_not_terminated()
        if not self._current_session or self._session_expired:
            raise SandboxPaused(_PAUSED_MESSAGE)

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
        # Wait for termination to identify the session whose snapshot to request.
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            await self.poll()
            if self._terminated:
                break
            delay = _WAIT_POLL_INTERVAL
            if deadline is not None:
                delay = min(delay, deadline - time.monotonic())
                if delay <= 0:
                    raise ExitSnapshotPoll(self.sandbox_id, timeout).timeout_error()
            await asyncio.sleep(delay)
        if not self._current_session:
            raise InvalidError(
                f"Persistent Sandbox {self.sandbox_id} has no exit snapshot: it was terminated without a session."
            )
        remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
        return await self._current_session.get_exit_snapshot(remaining)

    async def snapshot_memory(self) -> _SandboxSnapshot:
        raise NotImplementedError("Memory snapshots aren't supported for persistent Sandboxes.")

    async def get_command_router_client(self, task_id: str) -> TaskCommandRouterClient:
        # The task ID belongs to the current session, so this can't be retried on a replacement.
        return await (await self._session_for_work()).get_command_router_client(task_id)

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
        return await self._session_operation(lambda session: session.wait_until_ready(timeout))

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

    async def start_exec(self, request: sr_pb2.TaskExecStartRequest) -> TaskCommandRouterClient:
        # A sidecar container doesn't carry over to a replacement session.
        session_bound = bool(request.container_id)
        session = await self._session_for_work(session_bound=session_bound)
        for resumes_left in reversed(range(_MAX_RESUMES_PER_OPERATION + 1)):
            router = None
            try:
                request.task_id, router = await command_router(session, raise_if_task_complete=True)
                await router.exec_start(request)
                return router
            except Exception as exc:
                # The session said that it never started this request, so another session can safely run it.
                not_started = _has_shutting_down_marker(exc) or request_not_started(getattr(exc, "_grpc_details", None))
                resource_missing = isinstance(exc, NotFoundError)  # Can also be a missing Secret on a running session.
                connection_never_opened = isinstance(exc, ROUTER_CONNECT_ERRORS)
                transport_error = _is_transport_error(exc)
                router_setup_failed = router is None and (isinstance(exc, ConflictError) or transport_error)

                if not_started or resource_missing or connection_never_opened or router_setup_failed:
                    if not resumes_left:
                        raise
                    session = await self._session_after_error(session, exc, session_bound=session_bound)
                    continue
                if transport_error:
                    exc.add_note("The exec may already have started on this session.")
                raise
        raise AssertionError("unreachable")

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
