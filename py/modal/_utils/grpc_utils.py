# Copyright Modal Labs 2022
import asyncio
import contextlib
import os
import platform
import socket
import ssl as ssl_module
import threading
import time
import typing
import urllib.parse
import uuid
import warnings
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from random import uniform
from typing import Any, Optional, TypeVar, Union

import grpclib.client
import grpclib.config
import grpclib.events
from google.protobuf.message import Message
from google.protobuf.symbol_database import SymbolDatabase
from grpclib import GRPCError, Status
from grpclib.config import Configuration
from grpclib.encoding.base import CodecBase, StatusDetailsCodecBase
from grpclib.exceptions import StreamTerminatedError
from grpclib.protocol import Connection, H2Protocol
from h2.exceptions import ProtocolError as H2ProtocolError

from modal.exception import (
    ClientClosed,
    ConnectionError,
    NotFoundError,
    TimeoutError as ModalTimeoutError,
)
from modal_proto import api_pb2
from modal_version import __version__

from .._traceback import print_server_warning, suppress_tb_frame
from ..config import config
from .async_utils import TaskContext, retry
from .logger import logger
from .ssl_utils import extra_ca_paths, load_extra_ca_certs

RequestType = TypeVar("RequestType", bound=Message)
ResponseType = TypeVar("ResponseType", bound=Message)
MetadataProvider = Callable[[], Awaitable[Mapping[str, str]]]

if typing.TYPE_CHECKING:
    import modal._grpc_client
    import modal.client

# Monkey patch grpclib to send a user-agent header.
# USER_AGENT is defined in grpclib.metadata and then imported and used by grpclib.client.
# It needs to be monkey-patched in the latter module (despite type check error) to take effect.
grpclib.client.USER_AGENT = "modal-client/{version} ({sys}; {py}/{py_ver})".format(  # pyright: ignore[reportPrivateImportUsage]
    version=__version__,
    sys=platform.system(),
    py=platform.python_implementation(),
    py_ver=platform.python_version(),
).lower()


class Subchannel:
    protocol: H2Protocol
    created_at: float
    requests: int

    def __init__(self, protocol: H2Protocol) -> None:
        self.protocol = protocol
        self.created_at = time.time()
        self.requests = 0

    def connected(self):
        if hasattr(self.protocol.handler, "connection_lost"):
            # AbstractHandler doesn't have connection_lost, but Handler does
            return not self.protocol.handler.connection_lost  # type: ignore
        return True


# Every name that `ssl.SSLObject.version()` reports for a protocol older than TLS 1.3.
# Any other name is a newer protocol.
_TLS_VERSIONS_BELOW_1_3 = frozenset({"SSLv2", "SSLv3", "TLSv1", "TLSv1.1", "TLSv1.2"})


# Key exchange groups weaker than the ones Modal recommends, under each name OpenSSL uses for them.
# Any other group passes without a warning, so a group the server adds later needs no client change.
_WEAK_KEY_EXCHANGE_GROUPS = frozenset({"x25519", "secp256r1", "prime256v1", "p-256"})


def _negotiated_key_exchange_group(ssl_object: Any) -> Optional[str]:
    """Return the connection's key exchange group, or None when Python can't report it."""
    # `group()` exists from Python 3.15, and raises when the linked TLS library can't report the group.
    get_group = getattr(ssl_object, "group", None)
    if get_group is None:
        return None
    try:
        group = get_group()
    except Exception:
        # A failure to read the group must not break a connection that is otherwise working.
        return None
    return group if isinstance(group, str) else None


def _warn_if_tls_outdated(protocol: H2Protocol) -> None:
    """Warn when a connection negotiated weaker TLS parameters than Modal recommends.

    At most one warning is issued per connection: a protocol older than TLS 1.3 is reported
    on its own, so the key exchange group is only checked for TLS 1.3 or newer.
    """
    # grpclib has no public accessor for the transport, and deletes the attribute
    # when the connection closes, which can happen right after the handshake.
    transport = getattr(protocol.connection, "_transport", None)
    if transport is None:
        return
    ssl_object = transport.get_extra_info("ssl_object")
    if ssl_object is None:
        return
    # The messages don't name the server, so Python's default warning filter shows each once per process.
    version = ssl_object.version()
    if version in _TLS_VERSIONS_BELOW_1_3:
        warnings.warn(
            f"The connection to Modal is using {version}. Modal recommends TLS 1.3 or newer."
            " Connections fall back to an older TLS version when Python is linked against an OpenSSL build"
            " without TLS 1.3 support, or when a network proxy that inspects TLS traffic doesn't support TLS 1.3."
        )
        return
    # Python older than 3.15 can't report the group, so those connections are never checked.
    group = _negotiated_key_exchange_group(ssl_object)
    if group is None or group.lower() not in _WEAK_KEY_EXCHANGE_GROUPS:
        return
    warnings.warn(
        f"The connection to Modal negotiated the {group} key exchange group. Modal recommends the"
        " X25519MLKEM768 hybrid post-quantum group, which is available when Python is linked against OpenSSL 3.5"
        " or newer. Connections fall back to a weaker group when the OpenSSL configuration disables"
        " X25519MLKEM768, or when a network proxy that inspects TLS traffic doesn't support it."
    )


class ModalChannel(grpclib.client.Channel):
    """Channel subclass with proxy support and graceful close guard.

    Proxy support: routes connections through HTTP/SOCKS proxies by reading
    standard env vars (HTTP_PROXY, HTTPS_PROXY, ALL_PROXY, NO_PROXY).
    Disabled when ``MODAL_DISABLE_API_PROXY=1`` is set.

    Close guard: when ``closed_error_message`` is provided, raises
    ``ClientClosed`` on new connection attempts after ``close()``.
    """

    _ssl_context_cache: OrderedDict[tuple[str | None, str | None, str | None], ssl_module.SSLContext] = OrderedDict()
    _ssl_context_cache_lock = threading.Lock()

    def _get_client_ssl_context(self) -> ssl_module.SSLContext:
        paths = extra_ca_paths()
        with self._ssl_context_cache_lock:
            if (context := self._ssl_context_cache.get(paths)) is not None:
                self._ssl_context_cache.move_to_end(paths)
                return context

        context = self._get_default_ssl_context()
        load_extra_ca_certs(context, *paths)

        with self._ssl_context_cache_lock:
            context = self._ssl_context_cache.setdefault(paths, context)
            self._ssl_context_cache.move_to_end(paths)
            if len(self._ssl_context_cache) > 16:
                self._ssl_context_cache.popitem(last=False)
            return context

    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        *,
        loop: Optional[asyncio.AbstractEventLoop] = None,
        path: Optional[str] = None,
        codec: Optional[CodecBase] = None,
        status_details_codec: Optional[StatusDetailsCodecBase] = None,
        ssl: Union[None, bool, "ssl_module.SSLContext", "ssl_module.DefaultVerifyPaths"] = None,
        config: Optional[Configuration] = None,
        closed_error_message: Optional[str] = None,
    ):
        self.__use_unix_socket = path is not None
        if not self.__use_unix_socket:
            host = host if host is not None else "127.0.0.1"
            port = port if port is not None else 50051

        ssl_context: ssl_module.SSLContext | None
        if ssl is True:
            ssl_context = self._get_client_ssl_context()
        elif isinstance(ssl, ssl_module.DefaultVerifyPaths):
            ssl_context = self._get_default_ssl_context(verify_paths=ssl)
        elif ssl is False:
            ssl_context = None
        else:
            ssl_context = ssl

        super().__init__(
            host,
            port,
            loop=loop,
            path=path,
            codec=codec,
            status_details_codec=status_details_codec,
            ssl=ssl_context,
            config=config,
        )
        self.__target_host = host
        self.__target_port = port
        self.__ssl_context = ssl_context
        self._permanently_closed = False
        self._closed_error_message = closed_error_message

    async def __connect__(self):
        if self._permanently_closed and self._closed_error_message is not None:
            raise ClientClosed(self._closed_error_message)
        return await super().__connect__()

    async def _create_connection(self) -> H2Protocol:
        target = self._path if self.__use_unix_socket else f"{self.__target_host}:{self.__target_port}"
        tls = self.__ssl_context is not None
        started_at = time.monotonic()
        # Logged before awaiting: a reconnect is invisible until it resolves, which
        # can be long after the RPC waiting on it appears to hang.
        logger.debug(f"Starting connection attempt to {target} (TLS={tls})")
        try:
            protocol = await self._open_connection()
        except (asyncio.CancelledError, Exception) as exc:
            outcome = "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed"
            elapsed = time.monotonic() - started_at
            logger.debug(f"Connection attempt to {target} {outcome} after {elapsed:.3f}s: {exc!r}")
            raise
        elapsed = time.monotonic() - started_at
        logger.debug(f"Connection to {target} established after {elapsed:.3f}s")
        if tls:
            _warn_if_tls_outdated(protocol)
        return protocol

    async def _open_connection(self) -> H2Protocol:
        if self.__use_unix_socket:
            return await super()._create_connection()

        from .proxy_support import create_proxied_connection, get_proxy_url

        assert self.__target_host is not None
        assert self.__target_port is not None

        ssl_context = self.__ssl_context
        proxy_url = get_proxy_url(self.__target_host, use_ssl=ssl_context is not None)
        if proxy_url is None:
            return await super()._create_connection()

        protocol = await create_proxied_connection(
            self._protocol_factory,
            self.__target_host,
            self.__target_port,
            proxy_url=proxy_url,
            ssl_context=ssl_context,
        )
        return protocol

    @property
    def _connected(self) -> bool:
        return (
            self._protocol is not None
            # the H2Protocol handler does have connection_lost
            and not self._protocol.handler.connection_lost  # type: ignore
            and not self._protocol.connection.is_closing()
        )

    def release_connection(self):
        """Release the connection while leaving the channel reusable."""
        return super().close()

    def close(self):
        """Close the channel permanently."""
        self._permanently_closed = True
        return super().close()


RETRYABLE_GRPC_STATUS_CODES = [
    Status.DEADLINE_EXCEEDED,
    Status.UNAVAILABLE,
    Status.CANCELLED,
    Status.INTERNAL,
    Status.UNKNOWN,
]


def is_closed_connection_error(exc: BaseException) -> bool:
    """Whether `exc` is an AttributeError from a grpclib call on a connection that already closed.

    This works around a grpclib bug: a call on a closed connection should fail with `StreamTerminatedError`.
    https://github.com/vmagamedov/grpclib/issues/185 fixed some of these code paths in grpclib 0.4.8, but the
    ones below remain in grpclib 0.4.9.

    A connection can close mid-call, e.g. after an unacknowledged keepalive ping or a network drop. The call then
    fails with an AttributeError instead of `StreamTerminatedError`, from one of two places:

    - grpclib's `Connection.close()` deletes the connection's `_transport`, which grpclib still reads afterwards,
      e.g. in `get_peer()` when a stream is opened, or in `flush()` when response data is acknowledged.
    - asyncio's SSL transport drops its protocol once closed, so a TLS connection's `write()` reads
      `_write_appdata` on `None`.

    Either can happen before or after the server received the request, as with `StreamTerminatedError`, so the call
    is retried the same way.
    """
    if not isinstance(exc, AttributeError):
        return False
    if exc.name == "_transport":
        return isinstance(exc.obj, Connection)
    return exc.name == "_write_appdata"


SERVER_RETRY_WARNING_TIME_INTERVAL = 30.0
DEFAULT_MAX_RETRIES = 5
GRPC_KEEPALIVE_TIME_SECS = 30.0
GRPC_KEEPALIVE_TIMEOUT_SECS = 10.0
GRPC_WINDOW_SIZE = 64 * 1024 * 1024  # 64 MiB


@dataclass
class RetryWarningMessage:
    message: str
    warning_interval: int
    errors_to_warn_for: list[Status]


class ConnectionManager:
    """ConnectionManager is a helper class for sharing connections to the Modal server.

    It can create, cache, and close channels to the Modal server. This is useful since
    multiple ModalClientModal stubs may target the same server URL, in which case they
    should share the same connection.
    """

    def __init__(
        self,
        client: "modal.client._Client",
        metadata: dict[str, str] = {},
        metadata_provider: MetadataProvider | None = None,
    ):
        self._client = client
        # This metadata is injected into all requests on all channels created by this manager.
        self._metadata = metadata
        self._metadata_provider = metadata_provider
        self._channels: dict[str, asyncio.Future[grpclib.client.Channel]] = {}

    async def get_or_create_channel(self, server_url: str) -> grpclib.client.Channel:
        fut = self._channels.get(server_url)
        if fut is None or (fut.done() and (fut.cancelled() or fut.exception() is not None)):
            # Cache the attempt rather than the channel, so callers racing to connect share one.
            fut = asyncio.ensure_future(
                create_channel_with_fallbacks(
                    server_url,
                    self._metadata,
                    metadata_provider=self._metadata_provider,
                )
            )
            self._channels[server_url] = fut
        # Shielded so one caller giving up doesn't cancel the connection for the others.
        return await asyncio.shield(fut)

    def close(self):
        for fut in self._channels.values():
            if fut.done() and not fut.cancelled() and fut.exception() is None:
                fut.result().close()
            else:
                fut.cancel()
        self._channels.clear()


@cache
def _sym_db() -> SymbolDatabase:
    from google.protobuf.symbol_database import Default

    return Default()


class CustomProtoStatusDetailsCodec(StatusDetailsCodecBase):
    """grpclib compatible details codec.

    The server can encode the details using `google.rpc.Status` using grpclib's default codec and this custom codec
    can decode it into a `api_pb2.RPCStatus`.
    """

    def encode(
        self,
        status: Status,
        message: str | None,
        details: Sequence[Message] | None,
    ) -> bytes:
        details_proto = api_pb2.RPCStatus(code=status.value, message=message or "")
        if details is not None:
            for detail in details:
                detail_container = details_proto.details.add()
                if detail.DESCRIPTOR.full_name.startswith("modal."):
                    detail_container.Pack(detail, type_url_prefix="type.modal.com/")
                else:
                    detail_container.Pack(detail)
        return details_proto.SerializeToString()

    def decode(
        self,
        status: Status,
        message: str | None,
        data: bytes,
    ) -> Any:
        sym_db = _sym_db()
        details_proto = api_pb2.RPCStatus.FromString(data)

        details = []
        for detail_container in details_proto.details:
            # If we do not know how to decode an emssage, we'll ignore it.
            with contextlib.suppress(Exception):
                msg_type = sym_db.GetSymbol(detail_container.TypeName())
                detail = msg_type()
                detail_container.Unpack(detail)
                details.append(detail)
        return details


custom_detail_codec = CustomProtoStatusDetailsCodec()


def create_channel_config(*, sustained_keepalive: bool = False) -> grpclib.config.Configuration:
    """Shared grpclib channel settings for Modal client connections.

    HTTP/2 keepalive probes keep idle transports warm through stateful
    middleboxes and surface dead connections before retries reuse them.

    A probe goes out every `_keepalive_time` while the connection keeps sending
    requests. `sustained_keepalive` also keeps probing a connection that only
    awaits responses, for as long as it is open.
    """
    ping_throttle_overrides: dict[str, Any] = {
        # Default 300s floor between probes, applied regardless of data
        # despite the name, so it has to stay under `_keepalive_time`.
        "_http2_min_sent_ping_interval_without_data": GRPC_KEEPALIVE_TIME_SECS / 2,
    }
    if sustained_keepalive:
        # Default 2: probing stops after two probes with no request sent in
        # between. Requests reset the count, acks don't. 0 = no cap.
        ping_throttle_overrides["_http2_max_pings_without_data"] = 0

    return grpclib.config.Configuration(
        _keepalive_time=GRPC_KEEPALIVE_TIME_SECS,
        _keepalive_timeout=GRPC_KEEPALIVE_TIMEOUT_SECS,
        _keepalive_permit_without_calls=True,
        http2_connection_window_size=GRPC_WINDOW_SIZE,
        http2_stream_window_size=GRPC_WINDOW_SIZE,
        **ping_throttle_overrides,
    )


# Header the server uses to attach a non-fatal message to any response, one entry per
# percent-encoded warning. It rides in the trailing metadata, which grpclib also
# surfaces for trailers-only responses, i.e. failed requests.
SERVER_WARNING_HEADER = "x-modal-warning"


def _issue_server_warnings(metadata: Any) -> None:
    """Issue the warnings in a response's metadata, which `print_server_warning` deduplicates."""
    for key, encoded_message in metadata.items():
        if key != SERVER_WARNING_HEADER:
            continue
        print_server_warning(urllib.parse.unquote(encoded_message))


def listen_for_server_warnings(channel: grpclib.client.Channel) -> None:
    """Surface warnings the server attaches to any response on this channel."""

    async def recv_trailing_metadata(event: grpclib.events.RecvTrailingMetadata) -> None:
        _issue_server_warnings(event.metadata)

    grpclib.events.listen(channel, grpclib.events.RecvTrailingMetadata, recv_trailing_metadata)


def create_channel(
    server_url: str,
    metadata: dict[str, str] = {},
    metadata_provider: MetadataProvider | None = None,
) -> grpclib.client.Channel:
    """Creates a grpclib.Channel to be used by a GRPC stub.

    The given metadata dict is injected into all outgoing requests on this channel.
    """
    o = urllib.parse.urlparse(server_url)

    channel: grpclib.client.Channel
    config = create_channel_config()

    if o.scheme == "unix":
        channel = grpclib.client.Channel(path=o.path, config=config, status_details_codec=custom_detail_codec)
    elif o.scheme in ("http", "https"):
        target = o.netloc
        parts = target.split(":")
        assert 1 <= len(parts) <= 2, "Invalid target location: " + target
        ssl = o.scheme.endswith("s")
        host = parts[0]
        port = int(parts[1]) if len(parts) == 2 else 443 if ssl else 80
        channel = ModalChannel(host, port, ssl=ssl, config=config, status_details_codec=custom_detail_codec)
    else:
        raise Exception(f"Unknown scheme: {o.scheme}")

    target = o.path if o.scheme == "unix" else o.netloc
    logger.debug(f"Connecting to {target} using scheme {o.scheme}")

    # Inject metadata for the client.
    async def send_request(event: grpclib.events.SendRequest) -> None:
        for k, v in metadata.items():
            event.metadata[k] = v
        if metadata_provider is not None:
            provided_metadata = await metadata_provider()
            for k, v in provided_metadata.items():
                event.metadata[k] = v

        if o.hostname is not None:
            # GRPC actually injects a :authority pseudo-header containing the hostname.
            # But this gets stripped out by the C/C++ extension server-side and is hard to fix.
            # So let's just add a separate header we can parse easily.
            event.metadata["x-modal-host"] = o.hostname

        idempotency_key = typing.cast(Optional[str], event.metadata.get("x-idempotency-key"))
        if idempotency_key is None:
            logger.debug(f"Sending request to {event.method_name}")
        else:
            logger.debug(f"Sending request to {event.method_name} ({idempotency_key[:8]})")

    grpclib.events.listen(channel, grpclib.events.SendRequest, send_request)
    listen_for_server_warnings(channel)

    return channel


# With 18 attempts, the max delays between calls is: 0.1 + 0.2 + 0.4 + 0.8 + 1.6 + 3.2 + 5*11 ~ 62
@retry(n_attempts=18, base_delay=0.1, attempt_timeout=10.0, max_delay=5.0, total_timeout=63.0)
async def create_channel_with_fallbacks(
    server_url: str,
    metadata: dict[str, str] = {},
    stagger_delay: float = 3.0,
    metadata_provider: MetadataProvider | None = None,
) -> grpclib.client.Channel:
    """Create a connected channel, supporting comma-separated fallback URLs.

    `server_url` may be a single URL or a comma-separated list of URLs. The connection attempts
    are raced against each other and the first one to connect wins, which lets the client fail
    over to a secondary endpoint when the primary is unreachable (e.g. a DNS outage on the
    primary's domain).

    Attempts are staggered so earlier URLs (e.g. the primary) get a head start and are preferred
    when reachable: the candidate at index `i` waits up to `i * stagger_delay` seconds before
    starting. That wait is cut short as soon as the previous candidate *fails*, so a fast failure
    falls over to the next URL immediately instead of waiting out the full stagger. Losing attempts
    are cancelled and their channels closed.
    """
    urls = [url.strip() for url in server_url.split(",")]

    # Set when a candidate's connection attempt fails, letting the next candidate start immediately
    # instead of waiting out its stagger delay.
    failed = [asyncio.Event() for _ in urls]

    async def connect(index: int, url: str) -> grpclib.client.Channel:
        if index > 0:
            # Stagger the start so earlier URLs are preferred, but start early if the previous
            # candidate has already failed.
            try:
                await asyncio.wait_for(failed[index - 1].wait(), timeout=index * stagger_delay)
            except TimeoutError:
                pass
        channel = create_channel(url, metadata, metadata_provider)
        try:
            await channel.__connect__()
        except BaseException:
            # Close the channel of a losing/cancelled attempt so its socket doesn't leak.
            channel.close()
            failed[index].set()
            raise
        return channel

    first_exc: Exception | None = None
    tls_exc: ssl_module.SSLCertVerificationError | None = None
    async with TaskContext() as tc:
        tasks = [tc.create_task(connect(i, url)) for i, url in enumerate(urls)]
        for attempt in asyncio.as_completed(tasks):
            try:
                return await attempt
            except Exception as exc:
                if first_exc is None:
                    first_exc = exc
                if tls_exc is None and isinstance(exc, ssl_module.SSLCertVerificationError):
                    tls_exc = exc

    if tls_exc is not None:
        reason = getattr(tls_exc, "verify_message", None) or str(tls_exc)
        raise ConnectionError(
            f"Could not connect to the Modal server. TLS certificate verification failed: {reason}. "
            "If you're behind a TLS-intercepting proxy, set MODAL_EXTRA_CA_CERT_FILE to a PEM file containing "
            "your proxy's CA certificate."
        ) from tls_exc
    raise ConnectionError("Could not connect to the Modal server.") from first_exc


if typing.TYPE_CHECKING:
    import modal.client


async def unary_stream(
    method: "modal._grpc_client.UnaryStreamWrapper[RequestType, ResponseType]",
    request: RequestType,
    metadata: Any | None = None,
) -> AsyncIterator[ResponseType]:
    # TODO: remove this, since we have a method now
    async for item in method.unary_stream(request, metadata):
        yield item


@dataclass(frozen=True)
class Retry:
    base_delay: float = 0.1
    max_delay: float = 3
    delay_factor: float = 2
    max_retries: int | None = DEFAULT_MAX_RETRIES
    additional_status_codes: list = field(default_factory=list)
    attempt_timeout: float | None = None  # timeout for each attempt
    total_timeout: float | None = None  # timeout for the entire function call
    attempt_timeout_floor: float = 2.0  # always have at least this much timeout (only for total_timeout)
    warning_message: RetryWarningMessage | None = None
    jitter: bool = True


class RetryTimeoutError(ModalTimeoutError):
    """Raised by `_retry_transient_errors` when `Retry.total_timeout` is spent before an attempt succeeds.

    Internal: callers with a user-supplied timeout should convert this into a plain `modal.exception.TimeoutError`
    with a message referring to that timeout. `final_exception` is the failure of the last attempt (server errors
    already converted to their `modal.exception` type), which the caller can inspect to decide how to report the
    timeout.
    """

    final_exception: Exception

    def __init__(self, final_exception: Exception):
        super().__init__(
            "The operation timed out after repeated failures "
            f"(last error: {type(final_exception).__name__}: {final_exception}). "
            "Please try again, and contact Modal support if the problem persists."
        )
        self.final_exception = final_exception


async def retry_transient_errors(
    fn: "grpclib.client.UnaryUnaryMethod[RequestType, ResponseType]",
    req: RequestType,
    max_retries: int | None = DEFAULT_MAX_RETRIES,
) -> ResponseType:
    """Minimum API version of _retry_transient_errors that works with grpclib.client.UnaryUnaryMethod.

    Used by modal server.
    """
    return await _retry_transient_errors(fn, req, retry=Retry(max_retries=max_retries))


def is_class_function_lookup_error(exc: NotFoundError) -> bool:
    """Whether a function lookup failed because the requested name identifies a class."""
    return any(
        isinstance(detail, api_pb2.FunctionLookupError)
        and detail.reason == api_pb2.FunctionLookupError.REASON_CLASS_NAME_USED
        for detail in (getattr(exc, "_grpc_details", None) or [])
    )


def get_server_retry_policy(exc: Exception) -> api_pb2.RPCRetryPolicy | None:
    """Get server retry policy."""
    if not isinstance(exc, GRPCError) or not exc.details:
        return None

    # Server should not set multiple retry instructions, but if there is more than one, pick the first one
    for entry in exc.details:
        if isinstance(entry, api_pb2.RPCRetryPolicy):
            return entry
    return None


def process_exception_before_retry(
    exc: Exception,
    final_attempt: bool,
    fn_name: str,
    n_retries: int,
    delay: float,
    idempotency_key: str,
    rpc_elapsed: float,
    total_deadline_reached: bool = False,
):
    """Process exception before retry, used by `_retry_transient_errors`."""
    with suppress_tb_frame():
        if final_attempt:
            reason = "total deadline consumed" if total_deadline_reached else "max retries reached"
            logger.debug(
                f"Final attempt failed ({reason}) with {repr(exc)} {n_retries=} {delay=} {rpc_elapsed=:0.2f}s "
                f"for {fn_name} ({idempotency_key[:8]})"
            )
            if total_deadline_reached:
                import modal._grpc_client

                if isinstance(exc, GRPCError):
                    exc = modal._grpc_client.grpc_error_to_modal_exception(exc)
                raise RetryTimeoutError(exc) from exc
            if isinstance(exc, OSError):
                raise ConnectionError(str(exc))
            elif isinstance(exc, asyncio.TimeoutError):
                raise ConnectionError(str(exc))
            elif isinstance(exc, H2ProtocolError):
                raise ConnectionError(str(exc))
            else:
                raise exc

        if isinstance(exc, AttributeError) and not is_closed_connection_error(exc):
            # Only grpclib's closed-connection AttributeError is retryable; see `is_closed_connection_error`.
            raise exc

    logger.debug(
        f"Retryable failure {repr(exc)} {n_retries=} {delay=} {rpc_elapsed=:0.2f}s "
        f"for {fn_name} ({idempotency_key[:8]})"
    )


async def _retry_transient_errors(
    fn: typing.Union[
        "modal._grpc_client.UnaryUnaryWrapper[RequestType, ResponseType]",
        "grpclib.client.UnaryUnaryMethod[RequestType, ResponseType]",
    ],
    req: RequestType,
    retry: Retry,
    metadata: list[tuple[str, str]] | None = None,
) -> ResponseType:
    """Retry on transient gRPC failures with back-off until max_retries is reached.
    If max_retries is None, retry forever."""
    import modal._grpc_client

    if isinstance(fn, modal._grpc_client.UnaryUnaryWrapper):
        fn_callable = fn.direct
    elif isinstance(fn, grpclib.client.UnaryUnaryMethod):
        fn_callable = fn  # type: ignore
    else:
        raise ValueError("Only modal._grpc_client.UnaryUnaryWrapper and grpclib.client.UnaryUnaryMethod are supported")

    delay = retry.base_delay
    n_retries = 0
    n_throttled_retries = 0

    status_codes = [*RETRYABLE_GRPC_STATUS_CODES, *retry.additional_status_codes]

    idempotency_key = str(uuid.uuid4())

    t0 = time.time()
    last_server_retry_warning_time = None

    if retry.total_timeout is not None:
        total_deadline = t0 + retry.total_timeout
    else:
        total_deadline = None

    metadata = (metadata or []) + [("x-modal-timestamp", str(time.time()))]

    while True:
        attempt_metadata = [
            ("x-idempotency-key", idempotency_key),
            ("x-retry-attempt", str(n_retries)),
            ("x-throttle-retry-attempt", str(n_throttled_retries)),
            *metadata,
        ]
        if n_retries > 0:
            attempt_metadata.append(("x-retry-delay", str(time.time() - t0)))
        if n_throttled_retries > 0:
            attempt_metadata.append(("x-throttle-retry-delay", str(time.time() - t0)))

        timeouts = []
        if retry.attempt_timeout is not None:
            timeouts.append(retry.attempt_timeout)
        if total_deadline is not None:
            timeouts.append(max(total_deadline - time.time(), retry.attempt_timeout_floor))
        if timeouts:
            timeout = min(timeouts)  # In case the function provided both types of timeouts
        else:
            timeout = None

        attempt_started_at = time.monotonic()
        try:
            with suppress_tb_frame():
                return await fn_callable(req, metadata=attempt_metadata, timeout=timeout)
        except (TimeoutError, StreamTerminatedError, GRPCError, OSError, AttributeError, H2ProtocolError) as exc:
            # AttributeError is caught only for grpclib's closed-connection error; see `is_closed_connection_error`.

            # Server side instruction for retries
            max_throttle_wait: int | None = config.get("max_throttle_wait")
            if (
                max_throttle_wait != 0
                and isinstance(exc, GRPCError)
                and (server_retry_policy := get_server_retry_policy(exc))
            ):
                server_delay = max(server_retry_policy.retry_after_secs, 0.1)

                now = time.time()

                # We check if the timeout will be reached **after** the sleep, so we can raise an error early
                # without needing to actually sleep.
                total_timeout_will_be_reached = (
                    retry.total_timeout is not None and (now + server_delay - t0) >= retry.total_timeout
                )
                max_throttle_will_be_reached = (
                    max_throttle_wait is not None and (now + server_delay - t0) >= max_throttle_wait
                )
                final_attempt = total_timeout_will_be_reached or max_throttle_will_be_reached

                elapsed_time = time.monotonic() - attempt_started_at
                with suppress_tb_frame():
                    process_exception_before_retry(
                        exc,
                        final_attempt,
                        fn.name,
                        n_retries,
                        server_delay,
                        idempotency_key,
                        elapsed_time,
                        total_deadline_reached=total_timeout_will_be_reached,
                    )

                if last_server_retry_warning_time is None or (
                    now - last_server_retry_warning_time >= SERVER_RETRY_WARNING_TIME_INTERVAL
                ):
                    last_server_retry_warning_time = now
                    logger.warning(
                        f"Warning: Received {exc.status}{os.linesep}{exc.message}{os.linesep}"
                        f"for {fn.name} ({idempotency_key[:8]}). Retrying..."
                    )

                logger.debug(
                    f"Server-side retry triggered with {repr(exc)} {n_throttled_retries=} {server_delay=} "
                    f"{elapsed_time=} for {fn.name} ({idempotency_key[:8]})."
                )

                n_throttled_retries += 1
                await asyncio.sleep(server_delay)
                continue

            # Client handles retry
            if isinstance(exc, GRPCError) and exc.status not in status_codes:
                raise exc
            max_retries_reached = retry.max_retries is not None and n_retries >= retry.max_retries
            sleep_s = uniform(0, delay) if retry.jitter else delay
            total_deadline_reached = total_deadline is not None and (
                time.time() >= total_deadline
                or (not max_retries_reached and time.time() + sleep_s + retry.attempt_timeout_floor >= total_deadline)
            )
            final_attempt = max_retries_reached or total_deadline_reached

            with suppress_tb_frame():
                process_exception_before_retry(
                    exc,
                    final_attempt,
                    fn.name,
                    n_retries,
                    sleep_s,
                    idempotency_key,
                    time.monotonic() - attempt_started_at,
                    total_deadline_reached=total_deadline_reached,
                )

            n_retries += 1

            if (
                retry.warning_message
                and n_retries % retry.warning_message.warning_interval == 0
                and isinstance(exc, GRPCError)
                and exc.status in retry.warning_message.errors_to_warn_for
            ):
                logger.warning(retry.warning_message.message)

            await asyncio.sleep(sleep_s)
            delay = min(delay * retry.delay_factor, retry.max_delay)


def find_free_port() -> int:
    """
    Find a free TCP port, useful for testing.

    WARN: if a returned free port is not bound immediately by the caller, that same port
    may be returned in subsequent calls to this function, potentially creating port collisions.
    """
    with contextlib.closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(("", 0))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return s.getsockname()[1]


def get_proto_oneof(message: Message, oneof_group: str) -> Message | None:
    oneof_field = message.WhichOneof(oneof_group)
    if oneof_field is None:
        return None

    return getattr(message, oneof_field)
