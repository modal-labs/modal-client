# Copyright Modal Labs 2022
import contextlib
import os
from typing import TYPE_CHECKING, ClassVar

# Note: importing aiohttp seems to take about 100ms, and it's not really necessarily,
# unless we need to work with blobs. So that's why we import it lazily instead.

if TYPE_CHECKING:
    from aiohttp import ClientSession
    from aiohttp.web import Application

from .async_utils import on_shutdown


def _http_client_with_tls(timeout: float | None, *, unbounded: bool = False) -> "ClientSession":
    """Create an HTTP session using the SDK's TLS trust settings."""
    from aiohttp import ClientSession, ClientTimeout, TCPConnector

    from .proxy_support import get_proxy_url
    from .ssl_utils import create_client_ssl_context

    ssl_context = create_client_ssl_context()

    # Blob and Volume transfers rely on the limit of 100 to bound their open sockets; 0 means no limit.
    limit = 0 if unbounded else 100
    connector: TCPConnector
    proxy_url = get_proxy_url(None, use_ssl=True)
    if proxy_url:
        try:
            from aiohttp_socks import ProxyConnector
        except ImportError:
            raise ImportError(
                f"A proxy is configured ({proxy_url}) but the 'aiohttp-socks' package "
                "is not installed. Install it with: pip install 'modal[api-proxy-support]'"
            ) from None
        from .proxy_support import _normalize_proxy_url

        normalized_url, rdns = _normalize_proxy_url(proxy_url)
        connector = ProxyConnector.from_url(normalized_url, rdns=rdns, ssl=ssl_context, limit=limit)
    else:
        connector = TCPConnector(ssl=ssl_context, limit=limit)

    return ClientSession(connector=connector, timeout=ClientTimeout(total=timeout))


_inherited_sessions: list["ClientSession"] = []


class _UnboundedSession:
    _client_session: "ClientSession"
    _client_session_active: bool = False
    _shutdown_unregister: "ClassVar[staticmethod[[], None] | None]" = None


class ClientSessionRegistry:
    _client_session: "ClientSession"
    _client_session_active: bool = False
    _shutdown_unregister: "ClassVar[staticmethod[[], None] | None]" = None

    @staticmethod
    def get_session(*, unbounded: bool = False):
        """The shared session, or with `unbounded` a separate one without a connection limit, for requests that
        hold their connection while they wait and would otherwise keep other requests from getting one."""
        slot = _UnboundedSession if unbounded else ClientSessionRegistry
        if not slot._client_session_active:
            session = _http_client_with_tls(timeout=None, unbounded=unbounded)
            slot._client_session = session
            slot._client_session_active = True

            async def _close_owned():
                if slot._client_session_active and slot._client_session is session:
                    await ClientSessionRegistry.close_session(unbounded=unbounded)

            slot._shutdown_unregister = staticmethod(on_shutdown(_close_owned))
        return slot._client_session

    @staticmethod
    async def close_session(*, unbounded: bool = False):
        slot = _UnboundedSession if unbounded else ClientSessionRegistry
        if slot._shutdown_unregister is not None:
            slot._shutdown_unregister()
            slot._shutdown_unregister = None
        if slot._client_session_active:
            session = slot._client_session
            del slot._client_session
            slot._client_session_active = False
            await session.close()


def _after_fork_in_child() -> None:
    for slot in (ClientSessionRegistry, _UnboundedSession):
        if slot._client_session_active:
            # Destroying an inherited session closes pooled transports on the parent's shared epoll fd.
            _inherited_sessions.append(slot._client_session)
            del slot._client_session
            slot._client_session_active = False
        slot._shutdown_unregister = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


@contextlib.asynccontextmanager
async def run_temporary_http_server(app: "Application"):
    # Allocates a random port, runs a server in a context manager
    # This is used in various tests
    import socket

    from aiohttp.web_runner import AppRunner, SockSite

    # Loopback only: these servers are for local consumers and must not be reachable from the network.
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    host = f"http://127.0.0.1:{port}"

    runner = AppRunner(app)
    await runner.setup()
    site = SockSite(runner, sock=sock)
    await site.start()
    try:
        yield host
    finally:
        await runner.cleanup()
