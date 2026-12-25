# Copyright Modal Labs 2022
import asyncio
import os
import platform
import sys
import urllib.parse
import warnings
from collections.abc import AsyncGenerator, Callable, Collection, Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar, Coroutine, TypeVar

import grpclib.client
from google.protobuf import empty_pb2
from google.protobuf.message import Message
from synchronicity.async_wrap import asynccontextmanager

from modal._utils.async_utils import synchronizer
from modal_proto import api_pb2, modal_api_grpc
from modal_version import __version__

from . import config as config_module
from ._traceback import print_server_warnings
from ._utils import async_utils
from ._utils.async_utils import TaskContext, synchronize_api
from ._utils.auth_token_manager import (
    _AuthTokenManager,
    auth_token_fetcher,
    environment_auth_token_fetcher,
)
from ._utils.grpc_utils import ConnectionManager, MetadataProvider
from .config import _agent_environment, _check_config, _check_single_credential_type, _is_remote, config, logger
from .exception import AuthError, ClientClosed, InternalAPIWarning, InvalidError

HEARTBEAT_INTERVAL: float = config.get("heartbeat_interval")
HEARTBEAT_TIMEOUT: float = HEARTBEAT_INTERVAL + 0.1


@dataclass(frozen=True, slots=True)
class _OAuthCredentials:
    refresh_token: str = field(repr=False)
    client_id: str
    jwt_key: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class _OIDCCredentials:
    """An OIDC identity token file, and the trust that exchanges its token for a Modal access token."""

    token_file: str
    trust_id: str


def _get_metadata(
    client_type: int,
    credentials: tuple[str, str] | None,
    version: str,
    oauth_credentials: _OAuthCredentials | None = None,
    access_token: str | None = None,
) -> dict[str, str]:
    # This implements a simplified version of platform.platform() that's still machine-readable
    uname: platform.uname_result = platform.uname()
    if uname.system == "Darwin":
        system, release = "macOS", platform.mac_ver()[0]
    else:
        system, release = uname.system, uname.release
    platform_str = "-".join(s.replace("-", "_") for s in (system, release, uname.machine))

    # sys.version_info is structured unlike sys.version or platform.python_version()
    python_version = "%d.%d.%d" % (sys.version_info.major, sys.version_info.minor, sys.version_info.micro)

    metadata: dict[str, str] = {
        "x-modal-client-version": version,
        "x-modal-client-type": str(client_type),
        "x-modal-python-version": python_version,
        "x-modal-node": urllib.parse.quote(platform.node()),
        "x-modal-platform": urllib.parse.quote(platform_str),
    }
    if credentials and client_type == api_pb2.CLIENT_TYPE_CLIENT:
        token_id, token_secret = credentials
        metadata.update(
            {
                "x-modal-token-id": token_id,
                "x-modal-token-secret": token_secret,
            }
        )
    if oauth_credentials and client_type == api_pb2.CLIENT_TYPE_CLIENT:
        metadata.update(
            {
                "x-modal-refresh-token": oauth_credentials.refresh_token,
                "x-modal-oauth-client-id": oauth_credentials.client_id,
            }
        )
    if access_token and client_type == api_pb2.CLIENT_TYPE_CLIENT:
        metadata["x-modal-access-token"] = access_token
    if agent_env := _agent_environment():
        metadata["x-modal-agent-harness"] = urllib.parse.quote(agent_env)

    override_headers = config.get("override_headers")
    if override_headers:
        metadata.update(override_headers)

    return metadata


def _warn_internal_api(name: str) -> None:
    """Warn that user code is accessing Modal's internal gRPC API."""
    msg = (
        f"`modal.{name}` provides direct access to Modal's internal gRPC API, which is not a supported interface."
        " It may change or be removed at any time, without notice or a deprecation period."
        " Please use the methods on Modal objects instead."
    )
    # Attributing the warning to the accessor gives it a fixed location, so it shows once per process
    warnings.warn(msg, InternalAPIWarning, stacklevel=2)


T = TypeVar("T")
ReturnType = TypeVar("ReturnType")
_Value = str | bytes
_MetadataLike = Mapping[str, _Value] | Collection[tuple[str, _Value]]
RequestType = TypeVar("RequestType", bound=Message)
ResponseType = TypeVar("ResponseType", bound=Message)


class _Client:
    _client_from_env: ClassVar["_Client | None"] = None
    _client_from_env_lock: ClassVar[asyncio.Lock | None] = None
    _control_plane_stub: modal_api_grpc.ModalClientModal | None
    _auth_token_manager: _AuthTokenManager | None
    _environment_auth_token_managers: dict[str, _AuthTokenManager]
    _snapshotted: bool
    _connection_manager: ConnectionManager | None
    _cancellation_context_event_loop: asyncio.AbstractEventLoop | None
    client_type: "api_pb2.ClientType.ValueType"
    server_url: str

    def __init__(
        self,
        server_url: str,
        client_type: "api_pb2.ClientType.ValueType",
        credentials: tuple[str, str] | None,
        version: str = __version__,
        *,
        oauth_credentials: _OAuthCredentials | None = None,
        access_token: str | None = None,
        oidc_credentials: _OIDCCredentials | None = None,
    ):
        """mdmd:hidden
        The Modal client object is not intended to be instantiated directly by users.
        """
        self.server_url = server_url
        self.client_type = client_type
        self._credentials = credentials
        self._oauth_credentials = oauth_credentials
        self._access_token = access_token
        self._oidc_credentials = oidc_credentials
        self.version = version
        # Closed: terminal state after `close()`; resources are released and any use raises ClientClosed.
        self._closed = False
        # Opened: `_open()` has created stubs, connections and the token manager.
        self._opened = False
        self._control_plane_stub = None
        self._stubs: dict[str, modal_api_grpc.ModalClientModal] = {}
        self._auth_token_manager = None
        self._environment_auth_token_managers = {}
        self._oidc_token_manager: _AuthTokenManager | None = None
        self._connection_manager: ConnectionManager | None = None
        self._cancellation_context: TaskContext | None = None
        self._cancellation_context_event_loop: asyncio.AbstractEventLoop | None = None
        # Snapshotted: set by `_prep_for_snapshot()` before a memory snapshot. Connections are dropped,
        # but the client stays usable: RPCs are forwarded to a fresh `from_env()` client after restore.
        self._snapshotted = False
        self._owner_pid = None
        self._shutdown_unregister: Callable[[], None] | None = None

    def is_closed(self) -> bool:
        """Check if the client is closed.

        Returns:
            True if the client is closed, False otherwise.
        """
        return self._closed

    @property
    def _is_localhost(self) -> bool:
        """Returns True if the server URL points to localhost."""
        hostname = urllib.parse.urlparse(self.server_url).hostname
        return hostname in {"localhost", "127.0.0.1", "::1", "172.21.0.1"}

    @property
    def _stub(self) -> modal_api_grpc.ModalClientModal:
        """Retrieve the cached gRPC stub for the control plane."""
        if self._closed:
            raise ClientClosed(id(self))
        assert self._control_plane_stub
        return self._control_plane_stub

    async def _get_stub(self, server_url: str) -> modal_api_grpc.ModalClientModal:
        """Get a gRPC stub for a specific server URL.

        Stubs are cached per server URL, since constructing one is O(n) in the number of RPCs in ModalClient.
        """
        if self._closed:
            raise ClientClosed(id(self))
        stub = self._stubs.get(server_url)
        if stub is None:
            stub = await modal_api_grpc.ModalClientModal._create(self, server_url)
            self._stubs[server_url] = stub
        return stub

    @property
    def stub(self) -> modal_api_grpc.ModalClientModal:
        """mdmd:hidden
        Low-level gRPC stub for Modal's control plane API.

        **This is not a supported interface.** Modal's gRPC API is internal and may change or be
        removed at any time, without notice or a deprecation period. Use the methods on Modal
        SDK objects instead.
        """
        _warn_internal_api("Client.stub")
        return self._stub

    async def get_stub(self, server_url: str) -> modal_api_grpc.ModalClientModal:
        """mdmd:hidden
        Get a gRPC stub for a specific server URL.

        **This is not a supported interface.** Modal's gRPC API is internal and may change or be
        removed at any time, without notice or a deprecation period. Use the methods on Modal
        SDK objects instead.
        """
        _warn_internal_api("Client.get_stub")
        return await self._get_stub(server_url)

    async def _open(self):
        assert self._control_plane_stub is None
        metadata = _get_metadata(
            self.client_type,
            self._credentials,
            self.version,
            self._oauth_credentials,
            self._access_token,
        )
        self._cancellation_context = TaskContext(grace=0.5)  # allow running rpcs to finish in 0.5s when closing client
        self._cancellation_context_event_loop = asyncio.get_running_loop()
        await self._cancellation_context.__aenter__()
        metadata_provider: MetadataProvider | None = None
        if self._oidc_credentials:
            from ._utils.oidc_token_fetcher import OIDCMetadataProvider, oidc_token_fetcher

            token_manager = _AuthTokenManager(
                oidc_token_fetcher(self._oidc_credentials.token_file, self._oidc_credentials.trust_id, self.server_url)
            )
            self._oidc_token_manager = token_manager
            metadata_provider = OIDCMetadataProvider(token_manager)
        elif self._oauth_credentials:
            from ._utils.oauth import OAuthAssertionProvider

            metadata_provider = OAuthAssertionProvider(
                self._oauth_credentials.client_id,
                self._oauth_credentials.jwt_key,
            )
        self._connection_manager = ConnectionManager(
            client=self,
            metadata=metadata,
            metadata_provider=metadata_provider,
        )
        self._control_plane_stub = await self._get_stub(self.server_url)
        self._auth_token_manager = _AuthTokenManager(auth_token_fetcher(self._stub))
        self._owner_pid = os.getpid()
        self._opened = True
        if self._shutdown_unregister is None:
            self._shutdown_unregister = async_utils.on_shutdown(self.close)

    def _environment_auth_token_manager(self, environment_name: str) -> _AuthTokenManager:
        if self._closed:
            raise ClientClosed(id(self))
        assert self._auth_token_manager, "Client is not open"
        managers = self._environment_auth_token_managers
        if environment_name not in managers:
            managers[environment_name] = _AuthTokenManager(environment_auth_token_fetcher(self._stub, environment_name))
        return managers[environment_name]

    async def _prep_for_snapshot(self):
        if self._closed:
            raise ClientClosed(id(self))
        if self._auth_token_manager:
            await self._auth_token_manager.reset()
        managers, self._environment_auth_token_managers = self._environment_auth_token_managers, {}
        for manager in managers.values():
            await manager.reset()
        if self._oidc_token_manager:
            await self._oidc_token_manager.reset()
        await self._release_connections()
        self._snapshotted = True

    async def _release_connections(self):
        if self._cancellation_context is not None:
            await self._cancellation_context.__aexit__(None, None, None)
            self._cancellation_context = None
        if self._connection_manager:
            self._connection_manager.close()
        self._connection_manager = None
        self._cancellation_context_event_loop = None
        if self._client_from_env is self:
            self._set_env_client(None)

    async def close(self) -> None:
        """Close this client and release its connections and background tasks.

        Calling this method more than once is safe. The client cannot be used for requests after closing.
        Clients can also be used as context managers to close them automatically on exit.
        """
        logger.debug(f"Client ({id(self)}): closing")
        self._closed = True
        self._snapshotted = False
        self._opened = False
        if self._shutdown_unregister is not None:
            self._shutdown_unregister()
            self._shutdown_unregister = None
        if self._auth_token_manager:
            await self._auth_token_manager.close()
        for manager in self._environment_auth_token_managers.values():
            await manager.close()
        self._environment_auth_token_managers.clear()
        if self._oidc_token_manager:
            await self._oidc_token_manager.close()
        await self._release_connections()
        self._stubs.clear()
        self._control_plane_stub = None
        self._auth_token_manager = None
        self._oidc_token_manager = None

    async def hello(self):
        """Connect to server and retrieve version information; raise appropriate error for various failures.

        Examples:
            ```python
            client = modal.Client.from_env()
            client.hello()
            ```
        """
        logger.debug(f"Client ({id(self)}): Starting")
        resp = await self._stub.ClientHello(empty_pb2.Empty())
        print_server_warnings(resp.server_warnings)

    async def __aenter__(self):
        if self._closed:
            raise ClientClosed(id(self))
        if not self._opened:
            await self._open()
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.close()

    @classmethod
    @asynccontextmanager
    async def anonymous(cls, server_url: str) -> AsyncGenerator["_Client", None]:
        """mdmd:hidden
        Create a connection with no credentials; to be used for token creation.
        """
        logger.debug("Client: Starting client without authentication")
        client = cls(server_url, api_pb2.CLIENT_TYPE_CLIENT, credentials=None)
        try:
            await client._open()
            yield client
        finally:
            await client.close()

    @classmethod
    async def from_env(cls, _override_config=None) -> "_Client":
        """mdmd:hidden
        Singleton that is instantiated from the Modal config and reused on subsequent calls.
        """
        _check_config()

        if _override_config:
            # Only used for testing
            c = _override_config
        else:
            c = config

        credentials: tuple[str, str] | None
        oauth_credentials: _OAuthCredentials | None

        if cls._client_from_env_lock is None:
            cls._client_from_env_lock = asyncio.Lock()

        async with cls._client_from_env_lock:
            if cls._client_from_env:
                return cls._client_from_env

            token_id = c["token_id"]
            token_secret = c["token_secret"]
            oauth_refresh_token = c.get("oauth_refresh_token")
            oauth_client_id = c.get("oauth_client_id")
            oauth_jwt_key = c.get("oauth_jwt_key")
            access_token = c.get("access_token")
            oidc_token_file = c.get("oidc_token_file")
            oidc_trust_id = c.get("oidc_trust_id")
            oidc_credentials = None
            if _is_remote():
                ignored_credential_settings = [
                    name
                    for name, value in (
                        ("MODAL_TOKEN_ID", token_id),
                        ("MODAL_TOKEN_SECRET", token_secret),
                        ("MODAL_ACCESS_TOKEN", access_token),
                        ("MODAL_OIDC_TOKEN_FILE", oidc_token_file),
                        ("MODAL_OIDC_TRUST_ID", oidc_trust_id),
                        ("MODAL_OAUTH_REFRESH_TOKEN", oauth_refresh_token),
                        ("MODAL_OAUTH_CLIENT_ID", oauth_client_id),
                        ("MODAL_OAUTH_JWT_KEY", oauth_jwt_key),
                    )
                    if value
                ]
                if ignored_credential_settings:
                    warnings.warn(
                        "The following credential settings are ignored inside containers: "
                        + ", ".join(ignored_credential_settings)
                    )
                client_type = api_pb2.CLIENT_TYPE_CONTAINER
                credentials = None
                oauth_credentials = None
                access_token = None
                oidc_token_file = None
                oidc_trust_id = None
            else:
                has_token_config = bool(token_id or token_secret)
                has_oauth_config = bool(oauth_refresh_token or oauth_client_id or oauth_jwt_key)
                has_access_token = bool(access_token)
                has_oidc_config = bool(oidc_token_file or oidc_trust_id)
                _check_single_credential_type(
                    has_access_token=has_access_token,
                    has_token_config=has_token_config,
                    has_oauth_config=has_oauth_config,
                    has_oidc_config=has_oidc_config,
                )
                if has_access_token:
                    client_type = api_pb2.CLIENT_TYPE_CLIENT
                    credentials = None
                    oauth_credentials = None
                elif has_oidc_config:
                    if not oidc_token_file or not oidc_trust_id:
                        raise InvalidError("OIDC token file and trust ID must both be configured.")
                    client_type = api_pb2.CLIENT_TYPE_CLIENT
                    credentials = None
                    oauth_credentials = None
                    oidc_credentials = _OIDCCredentials(oidc_token_file, oidc_trust_id)
                elif has_oauth_config:
                    if not oauth_refresh_token or not oauth_client_id or not oauth_jwt_key:
                        raise InvalidError("OAuth refresh token, client ID, and JWT key must be configured.")
                    client_type = api_pb2.CLIENT_TYPE_CLIENT
                    credentials = None
                    oauth_credentials = _OAuthCredentials(
                        refresh_token=oauth_refresh_token,
                        client_id=oauth_client_id,
                        jwt_key=oauth_jwt_key,
                    )
                elif token_id and token_secret:
                    client_type = api_pb2.CLIENT_TYPE_CLIENT
                    credentials = (token_id, token_secret)
                    oauth_credentials = None
                else:
                    profile = config_module._profile
                    if os.environ.get("MODAL_PROFILE") and profile not in config_module._user_config:
                        raise AuthError(
                            f"Modal profile '{profile}' was not found in {config_module.user_config_path}. "
                            "Run `modal profile list` to see available profiles, or "
                            f"`modal token new --profile {profile}` to configure it."
                        )

                    raise AuthError(
                        "Token missing. Could not authenticate client."
                        " If you have token credentials, see modal.com/docs/sdk/py/latest/config for setup help."
                        " If you are a new user, register an account at modal.com, then run `modal token new`."
                    )

            server_url = c["server_url"]
            client = _Client(
                server_url,
                client_type,
                credentials,
                oauth_credentials=oauth_credentials,
                access_token=access_token,
                oidc_credentials=oidc_credentials,
            )
            await client._open()
            cls._client_from_env = client
            return client

    @classmethod
    async def from_credentials(cls, token_id: str, token_secret: str) -> "_Client":
        """
        Constructor based on token credentials; useful for managing Modal on behalf of third-party users.

        Also useful when it's necessary to explicitly manage the lifecycle of the client
        (e.g. when running Modal in a forked subprocess) — see
        [troubleshooting](/docs/guide/troubleshooting#connection-issues-in-forked-processes).

        Args:
            token_id: API token ID.
            token_secret: API token secret.

        Returns:
            An authenticated `Client` with its connection opened.

        Examples:
            ```python notest
            client = modal.Client.from_credentials("my_token_id", "my_token_secret")

            modal.Sandbox.create("echo", "hi", client=client, app=app)
            ```
        """
        _check_config()
        server_url = config["server_url"]
        client_type = api_pb2.CLIENT_TYPE_CLIENT
        credentials = (token_id, token_secret)
        client = _Client(server_url, client_type, credentials)
        await client._open()
        return client

    @classmethod
    async def from_access_token(cls, access_token: str) -> "_Client":
        """
        Constructor based on a short-lived access token, obtained by exchanging an
        OIDC identity token with Modal.

        The client never renews the token. Once it expires, exchange a new identity
        token and construct a new client.

        Args:
            access_token: Access token returned by Modal's token endpoint.

        Returns:
            An authenticated `Client` with its connection opened.

        Examples:
            ```python notest
            client = modal.Client.from_access_token(access_token)

            modal.Sandbox.create("echo", "hi", client=client, app=app)
            ```
        """
        _check_config()
        if not access_token:
            raise AuthError("Access token must be provided.")

        server_url = config["server_url"]
        client = _Client(
            server_url,
            api_pb2.CLIENT_TYPE_CLIENT,
            None,
            access_token=access_token,
        )
        await client._open()
        return client

    @classmethod
    async def from_oauth_credentials(
        cls,
        refresh_token: str,
        *,
        oauth_client_id: str,
        oauth_jwt_key: str,
    ) -> "_Client":
        """
        Constructor based on OAuth credentials; useful for managing Modal on behalf of third-party users.

        Args:
            refresh_token: OAuth refresh token returned by Modal's token endpoint.
            oauth_client_id: Modal-issued OAuth client ID, with an `oc-` prefix.
            oauth_jwt_key: Unencrypted RSA private key encoded as PEM, with literal or escaped newlines.
                Requires `modal[oauth]`.

        Returns:
            An authenticated `Client` with its connection opened.

        Examples:
            ```python notest
            client = modal.Client.from_oauth_credentials(
                refresh_token,
                oauth_client_id=oauth_client_id,
                oauth_jwt_key=oauth_jwt_key,
            )

            modal.Sandbox.create("echo", "hi", client=client, app=app)
            ```
        """
        _check_config()
        if not refresh_token or not oauth_client_id or not oauth_jwt_key:
            raise AuthError("OAuth refresh token, client ID, and JWT key must be provided.")

        server_url = config["server_url"]
        client_type = api_pb2.CLIENT_TYPE_CLIENT
        oauth_credentials = _OAuthCredentials(
            refresh_token=refresh_token,
            client_id=oauth_client_id,
            jwt_key=oauth_jwt_key,
        )
        client = _Client(
            server_url,
            client_type,
            None,
            oauth_credentials=oauth_credentials,
        )
        await client._open()
        return client

    @classmethod
    async def verify(cls, server_url: str, credentials: tuple[str, str]) -> None:
        """mdmd:hidden
        Check whether can the client can connect to this server with these credentials; raise if not.
        """
        async with cls(server_url, api_pb2.CLIENT_TYPE_CLIENT, credentials) as client:
            await client.hello()  # Will call ClientHello RPC and possibly raise AuthError or ConnectionError

    @classmethod
    def _set_env_client(cls, client: "_Client | None"):
        """mdmd:hidden"""
        cls._client_from_env = client

    async def get_input_plane_metadata(self, input_plane_region: str) -> list[tuple[str, str]]:
        """Get the metadata for the input plane.

        Args:
            input_plane_region: The region of the input plane.

        Returns:
            The metadata for the input plane as a list of header/value tuples.
        """
        if self._closed:
            raise ClientClosed()
        assert self._auth_token_manager, "Client must have an instance of auth token manager."
        token = await self._auth_token_manager.get_token()
        if not input_plane_region:
            return [("x-modal-auth-token", token)]
        return [
            ("x-modal-input-plane-region", input_plane_region),
            ("x-modal-auth-token", token),
        ]

    async def _call_safely(self, coro: Coroutine[Any, Any, T], readable_method: str) -> T:
        """Runs coroutine wrapped in a task that's part of the client's task context

        * Raises ClientClosed in case the client is closed while the coroutine is executed
        * Logs warning if call is made outside of the event loop that the client is running in,
          and execute without the cancellation context in that case
        """

        if self.is_closed():
            coro.close()  # prevent "was never awaited"
            raise ClientClosed(id(self))

        current_event_loop = asyncio.get_running_loop()
        if self._cancellation_context is not None and current_event_loop == self._cancellation_context_event_loop:
            # make request cancellable if we are in the same event loop as the rpc context
            # this should usually be the case!
            try:
                request_task = self._cancellation_context.create_task(coro)
                request_task.set_name(readable_method)
                return await request_task
            except asyncio.CancelledError:
                caller = asyncio.current_task()
                if self.is_closed() and not (caller and caller.cancelling()):
                    raise ClientClosed(id(self)) from None
                # The caller itself was cancelled (e.g. by event loop shutdown, which also closes the client),
                # so the cancellation must propagate: an exception here is reported as unhandled at shutdown.
                raise
        else:
            # this should be rare - mostly used in tests where rpc requests sometimes are triggered
            # outside of a client context/synchronicity loop
            logger.warning(f"RPC request to {readable_method} made outside of task context")
            return await coro

    async def _reset_on_pid_change(self):
        # Best-effort recovery after os.fork(). The client singleton may be inherited
        # from the parent with stale gRPC state. For reliable post-fork usage, create
        # a fresh client via Client.from_credentials() instead of relying on this.
        if self._owner_pid and self._owner_pid != os.getpid():
            # not calling .close() since that would also interact with stale resources
            # just reset the internal state
            self._connection_manager = None
            self._control_plane_stub = None
            self._stubs = {}
            self._environment_auth_token_managers = {}
            self._owner_pid = None
            self._shutdown_unregister = None

            self._set_env_client(None)
            # TODO(elias): reset _cancellation_context in case ?
            await self._open()

    async def _get_channel(self, server_url: str) -> grpclib.client.Channel:
        # Get a valid grpclib channel, reusing existing channels if possible.
        # This prevents usage of stale channels across forks of processes.
        if self._closed:
            raise ClientClosed(id(self))
        if self._snapshotted:
            client = await self.from_env()
            return await client._get_channel(server_url)
        await self._reset_on_pid_change()
        assert self._connection_manager  # invariant: ._open() should always have been called before this
        return await self._connection_manager.get_or_create_channel(server_url)

    @synchronizer.nowrap
    async def _call_unary(
        self,
        grpclib_method: grpclib.client.UnaryUnaryMethod[RequestType, ResponseType],
        request: RequestType,
        *,
        timeout: float | None = None,
        metadata: _MetadataLike | None = None,
    ) -> ResponseType:
        coro = grpclib_method(request, timeout=timeout, metadata=metadata)
        return await self._call_safely(coro, grpclib_method.name)

    @synchronizer.nowrap
    async def _call_stream(
        self,
        grpclib_method: grpclib.client.UnaryStreamMethod[RequestType, ResponseType],
        request: RequestType,
        *,
        metadata: _MetadataLike | None,
    ) -> AsyncGenerator[ResponseType, None]:
        stream_context = grpclib_method.open(metadata=metadata)
        stream = await self._call_safely(stream_context.__aenter__(), f"{grpclib_method.name}.open")
        try:
            await self._call_safely(stream.send_message(request, end=True), f"{grpclib_method.name}.send_message")
            while 1:
                try:
                    yield await self._call_safely(stream.__anext__(), f"{grpclib_method.name}.recv")
                except StopAsyncIteration:
                    break
        except BaseException as exc:
            did_handle_exception = await stream_context.__aexit__(type(exc), exc, exc.__traceback__)
            if not did_handle_exception:
                raise
        else:
            await stream_context.__aexit__(None, None, None)


Client = synchronize_api(_Client)
