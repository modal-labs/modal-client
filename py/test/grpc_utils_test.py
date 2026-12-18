# Copyright Modal Labs 2022
import asyncio
import builtins
import datetime
import ipaddress
import pytest
import socket
import ssl
import threading
import time
import urllib.parse
import warnings
from collections import OrderedDict
from contextlib import closing, nullcontext
from unittest import mock

import grpclib.client
import grpclib.config
import grpclib.protocol
import h2.config
import h2.connection
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from google.protobuf.any_pb2 import Any
from grpclib import GRPCError, Status
from grpclib.health.service import Health
from grpclib.health.v1.health_grpc import HealthStub
from grpclib.health.v1.health_pb2 import HealthCheckRequest, HealthCheckResponse
from grpclib.server import Server

import modal
import modal._utils.grpc_utils as grpc_utils
from modal import __version__
from modal._utils.async_utils import synchronize_api
from modal._utils.grpc_utils import (
    DEFAULT_MAX_RETRIES,
    ConnectionManager,
    CustomProtoStatusDetailsCodec,
    ModalChannel,
    Retry,
    RetryTimeoutError,
    create_channel,
    create_channel_config,
    create_channel_with_fallbacks,
    get_server_retry_policy,
)
from modal._utils.ssl_utils import SANDBOX_EGRESS_CA_CERT_FILE_ENV
from modal.exception import ClientClosed, ConnectionError, InvalidError, ServiceError, TimeoutError
from modal_proto import api_grpc, api_pb2, task_command_router_pb2

from .supports.skip import skip_windows_unix_socket
from .supports.tls import make_tls_server_context


@pytest.fixture
def isolated_grpc_ssl_context_cache(monkeypatch):
    monkeypatch.setattr(ModalChannel, "_ssl_context_cache", OrderedDict())


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_grpc_ssl_context_cache")
@pytest.mark.parametrize(
    ("ca_env", "trust_source"),
    [
        (None, "bundled"),
        ("MODAL_EXTRA_CA_CERT_FILE", "override"),
        ("MODAL_EXTRA_CA_CERT_DIR", "override"),
        (SANDBOX_EGRESS_CA_CERT_FILE_ENV, "override"),
        ("MODAL_EXTRA_CA_CERT_FILE", "bundled"),
        ("MODAL_EXTRA_CA_CERT_DIR", "bundled"),
        ("MODAL_EXTRA_CA_CERT_FILE", "both"),
        ("MODAL_EXTRA_CA_CERT_FILE", "untrusted"),
        ("SSL_CERT_FILE", "untrusted"),
        ("SSL_CERT_DIR", "untrusted"),
    ],
)
async def test_https_channel_ca_trust(tmp_path, monkeypatch, ca_env, trust_source):
    context = make_tls_server_context(tmp_path, monkeypatch, ca_env, trust_source)
    context.set_alpn_protocols(["h2"])
    server = Server([Health()])
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        await server.start(sock=sock, ssl=context)
        server_url = f"https://127.0.0.1:{port}"
        channel = create_channel(server_url)
        try:
            with pytest.raises(ssl.SSLCertVerificationError) if trust_source == "untrusted" else nullcontext():
                response = await HealthStub(channel).Check(HealthCheckRequest(), timeout=5)
                assert response.status == HealthCheckResponse.SERVING
            if trust_source == "untrusted":
                monkeypatch.setattr(modal._utils.async_utils, "RETRY_N_ATTEMPTS_OVERRIDE", 1)
                with pytest.raises(
                    ConnectionError, match="TLS certificate verification failed: .*MODAL_EXTRA_CA_CERT_FILE"
                ) as exc:
                    await create_channel_with_fallbacks(server_url)
                assert isinstance(exc.value.__cause__, ssl.SSLCertVerificationError)
                assert exc.value.__cause__.verify_message in str(exc.value)
        finally:
            channel.close()
            server.close()
            await server.wait_closed()


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_grpc_ssl_context_cache")
async def test_https_channel_reuses_ca_trust_for_same_paths(tmp_path, monkeypatch):
    context = make_tls_server_context(tmp_path, monkeypatch, "MODAL_EXTRA_CA_CERT_FILE", "override")
    context.set_alpn_protocols(["h2"])
    server = Server([Health()])
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        await server.start(sock=sock, ssl=context)
        try:
            server_url = f"https://127.0.0.1:{port}"
            with closing(create_channel(server_url)) as channel:
                response = await HealthStub(channel).Check(HealthCheckRequest(), timeout=5)
                assert response.status == HealthCheckResponse.SERVING

            (tmp_path / "server" / "ca.pem").unlink()
            with closing(create_channel(server_url)) as channel:
                response = await HealthStub(channel).Check(HealthCheckRequest(), timeout=5)
                assert response.status == HealthCheckResponse.SERVING

            monkeypatch.delenv("MODAL_EXTRA_CA_CERT_FILE")
            with closing(create_channel(server_url)) as channel, pytest.raises(ssl.SSLCertVerificationError):
                await HealthStub(channel).Check(HealthCheckRequest(), timeout=5)
        finally:
            server.close()
            await server.wait_closed()


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_grpc_ssl_context_cache")
async def test_https_channel_ca_trust_cache_allows_concurrent_loads(monkeypatch):
    barrier = threading.Barrier(2, timeout=5)

    def load_extra_ca_certs(*args):
        barrier.wait()

    load_certs = mock.Mock(side_effect=load_extra_ca_certs)
    monkeypatch.setattr("modal._utils.grpc_utils.load_extra_ca_certs", load_certs)

    async def create_https_channel():
        create_channel("https://localhost").close()

    await asyncio.gather(*(asyncio.to_thread(asyncio.run, create_https_channel()) for _ in range(2)))
    await create_https_channel()
    assert load_certs.call_count == 2


@pytest.mark.asyncio
async def test_http_channel(servicer, credentials):
    token_id, token_secret = credentials
    metadata = {
        "x-modal-client-type": str(api_pb2.CLIENT_TYPE_CLIENT),
        "x-modal-python-version": "3.12.1",
        "x-modal-client-version": __version__,
        "x-modal-token-id": token_id,
        "x-modal-token-secret": token_secret,
    }
    assert servicer.client_addr.startswith("http://")
    channel = create_channel(servicer.client_addr)
    client_stub = api_grpc.ModalClientStub(channel)

    req = api_pb2.BlobCreateRequest()
    resp = await client_stub.BlobCreate(req, metadata=metadata)
    assert len(resp.blob_ids) > 0

    # The endpoint hostname is injected as a header on every request.
    host = urllib.parse.urlparse(servicer.client_addr).hostname
    assert servicer.blob_create_metadata.get("x-modal-host") == host

    channel.close()


def test_retry_timeout_error_message():
    service_exc = RetryTimeoutError(ServiceError("server unavailable"))
    assert "last error: ServiceError: server unavailable" in str(service_exc)
    assert "contact Modal support" in str(service_exc)
    assert isinstance(service_exc.final_exception, ServiceError)

    other_exc = RetryTimeoutError(ConnectionError("connection closed"))
    assert "last error: ConnectionError: connection closed" in str(other_exc)

    timeout_exc = RetryTimeoutError(builtins.TimeoutError("deadline exceeded"))
    assert "last error: TimeoutError: deadline exceeded" in str(timeout_exc)
    assert isinstance(timeout_exc.final_exception, asyncio.TimeoutError)


@skip_windows_unix_socket
@pytest.mark.asyncio
async def test_unix_channel(servicer):
    metadata = {
        "x-modal-client-type": str(api_pb2.CLIENT_TYPE_CONTAINER),
        "x-modal-python-version": "3.12.1",
        "x-modal-client-version": __version__,
    }
    assert servicer.container_addr.startswith("unix://")
    channel = create_channel(servicer.container_addr)
    client_stub = api_grpc.ModalClientStub(channel)

    req = api_pb2.BlobCreateRequest()
    resp = await client_stub.BlobCreate(req, metadata=metadata)
    assert len(resp.blob_ids) > 0

    channel.close()


@pytest.mark.asyncio
async def test_http_broken_channel():
    # A single connection attempt to a broken URL raises immediately (retries and failover live in
    # create_channel_with_fallbacks).
    ch = create_channel("https://xyz.invalid")
    with pytest.raises(OSError):
        await ch.__connect__()


@pytest.mark.asyncio
async def test_retry_transient_errors(servicer, client):
    client_stub = client._stub

    @synchronize_api
    async def wrapped_blob_create(req, **kwargs):
        return await client_stub.BlobCreate(req, **kwargs)

    # Use the BlobCreate request for retries
    req = api_pb2.BlobCreateRequest()

    def wrap_grpc_error(status):
        return [GRPCError(s, "foobar") for s in status]

    servicer.fail_blob_create = wrap_grpc_error([Status.UNAVAILABLE] * DEFAULT_MAX_RETRIES)
    await wrapped_blob_create.aio(req)
    assert servicer.blob_create_metadata.get("x-idempotency-key")
    assert servicer.blob_create_metadata.get("x-retry-attempt") == str(DEFAULT_MAX_RETRIES)

    # One failure more than the retry budget -> should fail
    servicer.fail_blob_create = wrap_grpc_error([Status.UNAVAILABLE] * (DEFAULT_MAX_RETRIES + 1))
    with pytest.raises(GRPCError):
        await wrapped_blob_create.aio(req)
    assert servicer.blob_create_metadata.get("x-idempotency-key")
    assert servicer.blob_create_metadata.get("x-retry-attempt") == str(DEFAULT_MAX_RETRIES)

    # Fail more times than the budget, but set max_retries to infinity
    servicer.fail_blob_create = wrap_grpc_error([Status.UNAVAILABLE] * (DEFAULT_MAX_RETRIES + 2))
    assert await wrapped_blob_create.aio(req, retry=Retry(max_retries=None, base_delay=0))
    assert servicer.blob_create_metadata.get("x-idempotency-key")
    assert servicer.blob_create_metadata.get("x-retry-attempt") == str(DEFAULT_MAX_RETRIES + 2)

    # Not a transient error.
    servicer.fail_blob_create = wrap_grpc_error([Status.PERMISSION_DENIED])
    with pytest.raises(GRPCError):
        assert await wrapped_blob_create.aio(req, retry=Retry(max_retries=None, base_delay=0))
    assert servicer.blob_create_metadata.get("x-idempotency-key")
    assert servicer.blob_create_metadata.get("x-retry-attempt") == "0"

    # Make sure to respect total_timeout. Once the budget can't fit another attempt, any retryable error is
    # reported as a timeout, chained to the underlying failure.
    t0 = time.time()
    servicer.fail_blob_create = wrap_grpc_error([Status.UNAVAILABLE] * 99)
    with pytest.raises(RetryTimeoutError) as exc_info:
        assert await wrapped_blob_create.aio(req, retry=Retry(max_retries=None, total_timeout=3))
    total_time = time.time() - t0
    assert total_time <= 3.1
    assert isinstance(exc_info.value, TimeoutError)
    assert isinstance(exc_info.value.__cause__, GRPCError)
    assert isinstance(exc_info.value.final_exception, ServiceError)
    assert exc_info.value.final_exception._grpc_status == Status.UNAVAILABLE
    assert "contact Modal support" in str(exc_info.value)

    # A retryable error with budget left keeps its own type when retries run out.
    servicer.fail_blob_create = wrap_grpc_error([Status.UNAVAILABLE] * 2)
    with pytest.raises(GRPCError):
        await wrapped_blob_create.aio(req, retry=Retry(max_retries=1, base_delay=0, total_timeout=30))

    # Check input_plane_region included
    servicer.fail_blob_create = []  # Reset to no failures
    await wrapped_blob_create.aio(req, metadata=[("x-modal-input-plane-region", "us-east")])
    assert servicer.blob_create_metadata.get("x-modal-input-plane-region") == "us-east"

    # Check input_plane_region not included
    servicer.fail_blob_create = wrap_grpc_error([Status.UNAVAILABLE] * 3)
    await wrapped_blob_create.aio(req)
    assert servicer.blob_create_metadata.get("x-idempotency-key")
    assert servicer.blob_create_metadata.get("x-retry-attempt") == "3"
    assert servicer.blob_create_metadata.get("x-modal-input-plane-region") is None

    # Check all metadata is included
    servicer.fail_blob_create = wrap_grpc_error([Status.UNAVAILABLE] * 3)
    await wrapped_blob_create.aio(req, metadata=[("x-modal-input-plane-region", "us-east")])
    assert servicer.blob_create_metadata.get("x-idempotency-key")
    assert servicer.blob_create_metadata.get("x-retry-attempt") == "3"
    assert servicer.blob_create_metadata.get("x-modal-input-plane-region") == "us-east"


def _closed_connection_transport_error() -> AttributeError:
    """The error grpclib raises when it opens a stream on a connection that already closed."""
    connection = grpclib.protocol.Connection(
        h2.connection.H2Connection(h2.config.H2Configuration(client_side=True)),
        mock.Mock(),
        config=grpclib.config.Configuration(),
    )
    connection.close()
    try:
        connection.get_peer()
    except AttributeError as exc:
        return exc
    raise AssertionError("get_peer() didn't fail on a closed connection")


def _closed_connection_write_error() -> AttributeError:
    """The error asyncio's closed SSL transport raises when grpclib writes to it."""
    try:
        None._write_appdata  # type: ignore[attr-defined]
    except AttributeError as exc:
        return exc
    raise AssertionError("unreachable")


@pytest.mark.asyncio
@pytest.mark.parametrize("make_error", [_closed_connection_transport_error, _closed_connection_write_error])
async def test_retry_transient_errors_retries_closed_connection(servicer, client, monkeypatch, make_error):
    original_call = grpclib.client.UnaryUnaryMethod.__call__
    failures = 2

    async def call(self, *args, **kwargs):
        nonlocal failures
        if self.name.endswith("/BlobCreate") and failures:
            failures -= 1
            raise make_error()
        return await original_call(self, *args, **kwargs)

    monkeypatch.setattr(grpclib.client.UnaryUnaryMethod, "__call__", call)

    @synchronize_api
    async def blob_create():
        return await client._stub.BlobCreate(api_pb2.BlobCreateRequest(), retry=Retry(base_delay=0))

    await blob_create.aio()
    assert servicer.blob_create_metadata.get("x-retry-attempt") == "2"


@pytest.mark.asyncio
async def test_retry_total_timeout_drop_raises_timeout_error(servicer, client):
    async def wedged(servicer, stream):
        await stream.recv_message()
        await asyncio.sleep(30)

    req = api_pb2.BlobCreateRequest()
    with servicer.intercept() as ctx:
        ctx.set_responder("BlobCreate", wedged)

        # An attempt dropped on the client side because total_timeout elapsed is final and identifiable.
        with pytest.raises(RetryTimeoutError, match="contact Modal support"):
            await client.stub.BlobCreate(req, retry=Retry(total_timeout=0.5, attempt_timeout_floor=0.0))
        assert len(ctx.get_requests("BlobCreate")) == 1

        # A per-attempt drop with budget left is still a plain transient failure that gets retried.
        with pytest.raises((ConnectionError, ServiceError)):
            await client.stub.BlobCreate(req, retry=Retry(attempt_timeout=0.05, max_retries=1, base_delay=0))
        assert len(ctx.get_requests("BlobCreate")) == 3


@pytest.mark.asyncio
async def test_retry_max_retries_reached_before_total_timeout_keeps_original_error(servicer, client):
    async def unavailable(servicer, stream):
        await stream.recv_message()
        raise GRPCError(Status.UNAVAILABLE, "nope")

    req = api_pb2.BlobCreateRequest()
    with servicer.intercept() as ctx:
        ctx.set_responder("BlobCreate", unavailable)

        # The retry count, not the clock, ends the operation: the failure is reported as-is even though the
        # remaining budget couldn't have fit another attempt anyway.
        with pytest.raises(ServiceError, match="nope") as exc_info:
            await client.stub.BlobCreate(
                req, retry=Retry(max_retries=0, total_timeout=30.0, attempt_timeout=1.0, attempt_timeout_floor=60.0)
            )
        assert not isinstance(exc_info.value, RetryTimeoutError)
        assert len(ctx.get_requests("BlobCreate")) == 1


@pytest.mark.asyncio
async def test_retry_last_attempt_failing_after_total_timeout_raises_timeout_error(servicer, client):
    async def slow_unavailable(servicer, stream):
        await stream.recv_message()
        await asyncio.sleep(0.3)
        raise GRPCError(Status.UNAVAILABLE, "nope")

    req = api_pb2.BlobCreateRequest()
    with servicer.intercept() as ctx:
        ctx.set_responder("BlobCreate", slow_unavailable)

        # No retries are permitted, but the deadline has passed by the time the attempt fails.
        with pytest.raises(RetryTimeoutError) as exc_info:
            await client.stub.BlobCreate(req, retry=Retry(max_retries=0, total_timeout=0.1))
        assert isinstance(exc_info.value.final_exception, ServiceError)
        assert len(ctx.get_requests("BlobCreate")) == 1


@pytest.mark.asyncio
async def test_retry_transient_errors_jitter(servicer, client, monkeypatch):
    @synchronize_api
    async def wrapped_blob_create(req, **kwargs):
        return await client._stub.BlobCreate(req, **kwargs)

    req = api_pb2.BlobCreateRequest()
    sample = mock.Mock(return_value=0.0)
    monkeypatch.setattr(grpc_utils, "uniform", sample)

    # Only the sampled sleeps fit within the deadline.
    servicer.fail_blob_create = [GRPCError(Status.UNAVAILABLE)] * 3
    await wrapped_blob_create.aio(req, retry=Retry(base_delay=10, max_delay=30, total_timeout=5))
    assert servicer.blob_create_metadata.get("x-retry-attempt") == "3"
    assert sample.call_args_list == [mock.call(0, 10), mock.call(0, 20), mock.call(0, 30)]

    sample.reset_mock()
    servicer.fail_blob_create = [GRPCError(Status.UNAVAILABLE)]
    with pytest.raises(RetryTimeoutError):
        await wrapped_blob_create.aio(req, retry=Retry(base_delay=10, max_delay=30, total_timeout=5, jitter=False))
    sample.assert_not_called()


@pytest.mark.asyncio
async def test_retry_timeout_error(servicer, client):
    client_stub = client._stub

    @synchronize_api
    async def wrapped_blob_create(req, **kwargs):
        return await client_stub.BlobCreate(req, **kwargs)

    # Use the BlobCreate request for retries
    req = api_pb2.BlobCreateRequest()
    with pytest.raises(InvalidError, match="Retry must be None when timeout is set"):
        await wrapped_blob_create.aio(req, timeout=4.0)


def test_CustomProtoStatusDetailsCodec_round_trip():
    blob_msg = api_pb2.BlobCreateResponse(blob_id="abc")
    sandbox_msg = task_command_router_pb2.TaskExecPollResponse(code=31)
    msgs = [blob_msg, sandbox_msg]

    codec = CustomProtoStatusDetailsCodec()
    encoded_msg = codec.encode(Status.CANCELLED, "this-is-a-message", msgs)
    assert isinstance(encoded_msg, bytes)

    decoded_status = api_pb2.RPCStatus.FromString(encoded_msg)
    assert decoded_status.message == "this-is-a-message"
    assert decoded_status.code == Status.CANCELLED.value
    for detail in decoded_status.details:
        assert detail.type_url.startswith("type.modal.com/")

    decoded_msg = codec.decode(Status.CANCELLED, None, encoded_msg)
    assert len(decoded_msg) == 2
    assert decoded_msg == msgs


def test_CustomProtoStatusDetailsCodec_type_url_scoping():
    from google.protobuf.duration_pb2 import Duration

    modal_msg = api_pb2.RPCRetryPolicy(retry_after_secs=1.0)
    non_modal_msg = Duration(seconds=5)

    codec = CustomProtoStatusDetailsCodec()
    encoded = codec.encode(Status.INTERNAL, "test", [modal_msg, non_modal_msg])
    decoded_status = api_pb2.RPCStatus.FromString(encoded)

    assert decoded_status.details[0].type_url == "type.modal.com/modal.client.RPCRetryPolicy"
    assert decoded_status.details[1].type_url == "type.googleapis.com/google.protobuf.Duration"


def test_CustomProtoStatusDetailsCodec_unknown():
    encoded_details = [
        Any(type_url="abc", value=b"bad"),
    ]
    encoded_msg = api_pb2.RPCStatus(details=encoded_details).SerializeToString()
    codec = CustomProtoStatusDetailsCodec()

    decoded_msg = codec.decode(Status.INTERNAL, None, encoded_msg)
    assert not decoded_msg


def test_CustomProtoStatusDetailsCodec_google_common_proto_compat():
    """Check that rpc's encoded with the default GRPC codec works with the
    CustomProtoStatusDetailsCodec decoder."""

    # ProtoStatusDetailsCodec requires `googleapis-common-protos` to be installed,
    # which installs `google.rpc`.
    pytest.importorskip("google.rpc")

    from grpclib.encoding.proto import ProtoStatusDetailsCodec

    blob_msg = api_pb2.BlobCreateResponse(blob_id="abc")
    sandbox_msg = task_command_router_pb2.TaskExecPollResponse(code=31)
    msgs = [blob_msg, sandbox_msg]

    grpclib_codec = ProtoStatusDetailsCodec()
    message = grpclib_codec.encode(Status.INTERNAL, "my-message", details=msgs)
    codec = CustomProtoStatusDetailsCodec()

    decoded_msg = codec.decode(Status.INTERNAL, None, message)
    assert len(decoded_msg) == 2
    assert decoded_msg == msgs


@pytest.mark.asyncio
@pytest.mark.flaky(max_runs=3)
async def test_codec_with_channel(servicer, client):
    """Check codec works with channel."""

    details = [api_pb2.BlobCreateResponse(blob_id="abc")]

    async def raise_error(servicer, stream):
        raise GRPCError(Status.INTERNAL, "Blob create failed", details=details)

    req = api_pb2.BlobCreateRequest()

    with servicer.intercept() as ctx:
        ctx.set_responder("BlobCreate", raise_error)
        with pytest.raises(GRPCError) as excinfo:
            await client._stub.BlobCreate.direct(req, timeout=2.0)
    assert excinfo.value.details == details


@pytest.mark.asyncio
async def test_flash_container_register_deregister(servicer, client):
    client_stub = client._stub

    @synchronize_api
    async def wrapped_flash_container_register(req, **kwargs):
        return await client_stub.FlashContainerRegister(req, **kwargs)

    @synchronize_api
    async def wrapped_flash_container_deregister(req, **kwargs):
        return await client_stub.FlashContainerDeregister(req, **kwargs)

    # Test invalid request
    register_req = api_pb2.FlashContainerRegisterRequest(service_name="test", host="localhost", port=8000)
    with pytest.raises(InvalidError, match="Retry must be None when timeout is set"):
        await wrapped_flash_container_register.aio(register_req, timeout=4.0)

    # Test working request
    await wrapped_flash_container_register.aio(register_req)
    assert servicer.flash_container_registrations == {"test": "http://localhost:8000"}

    # Test working request
    deregister_req = api_pb2.FlashContainerDeregisterRequest(service_name="test")
    await wrapped_flash_container_deregister.aio(deregister_req, timeout=4.0, retry=None)
    assert servicer.flash_container_registrations == {}


@pytest.mark.parametrize(
    "exception, expected_instruction",
    [
        (ValueError(), None),
        (GRPCError(Status.UNAVAILABLE, "my-message"), None),
        (GRPCError(Status.UNAVAILABLE, "my-message", details=[api_pb2.FlashContainerListResponse()]), None),
        (
            GRPCError(
                Status.UNAVAILABLE,
                "my-message",
                details=[
                    api_pb2.RPCRetryPolicy(
                        retry_after_secs=2,
                    )
                ],
            ),
            api_pb2.RPCRetryPolicy(retry_after_secs=2),
        ),
    ],
)
def test_get_server_retry_policy(exception, expected_instruction):
    assert get_server_retry_policy(exception) == expected_instruction


def test_channel_config():
    config = create_channel_config()

    assert config._keepalive_time == 30.0
    assert config._keepalive_timeout == 10.0
    assert config._keepalive_permit_without_calls is True
    assert config.http2_connection_window_size == 64 * 1024 * 1024
    assert config.http2_stream_window_size == 64 * 1024 * 1024


def _keepalive_probes_sent(config, num_probe_intervals: int, monkeypatch, sending_requests: bool = False) -> int:
    """Count the probes grpclib sends on a connection that either only awaits a response or keeps sending requests.

    Replays its probe schedule against `_is_need_send_ping`, one tick per probe
    interval.
    """
    now = config._keepalive_time
    monkeypatch.setattr(grpclib.protocol.time, "monotonic", lambda: now)

    connection = grpclib.protocol.Connection(mock.MagicMock(), mock.MagicMock(), config=config)
    probes = 0
    for _ in range(num_probe_intervals):
        if sending_requests:
            connection.headers_send_process()
        if connection._is_need_send_ping():
            connection.last_ping_sent = now
            connection.ping_count_in_sequence += 1
            probes += 1
        now += config._keepalive_time
    return probes


def test_channel_config_keepalive_probing_stops_without_data(monkeypatch):
    assert _keepalive_probes_sent(create_channel_config(), 20, monkeypatch) == 2


def test_channel_config_keepalive_probes_while_sending_requests(monkeypatch):
    assert _keepalive_probes_sent(create_channel_config(), 20, monkeypatch, sending_requests=True) == 20


def test_channel_config_sustained_keepalive_probes_for_connection_lifetime(monkeypatch):
    config = create_channel_config(sustained_keepalive=True)

    assert _keepalive_probes_sent(config, 20, monkeypatch) == 20
    assert config._http2_min_sent_ping_interval_without_data < config._keepalive_time


@synchronize_api
async def test_retry_transient_errors_grpc_retry(servicer, client, caplog, monkeypatch):
    monkeypatch.setattr(modal._utils.grpc_utils, "SERVER_RETRY_WARNING_TIME_INTERVAL", 0.3)
    req = api_pb2.BlobCreateRequest()
    servicer.fail_blob_create = [GRPCError(Status.RESOURCE_EXHAUSTED, "foobar")] + [
        GRPCError(Status.RESOURCE_EXHAUSTED, "foobar-message", details=[api_pb2.RPCRetryPolicy(retry_after_secs=0.1)])
    ] * 10

    with pytest.raises(GRPCError):
        await client._stub.BlobCreate(req)

    assert servicer.blob_create_metadata.get("x-idempotency-key")
    assert servicer.blob_create_metadata.get("x-throttle-retry-attempt") == "10"

    # With an interval of 0.3 sec and retrying for a 1.0 sec, warning message is shown at time 0.0, 0.3, 0.6, 0.9
    message_count = caplog.text.count("Retrying...")
    # Test can be flaky so we assert that there are 3 or 4 messages
    assert message_count in (3, 4)


@synchronize_api
async def test_retry_transient_errors_grpc_retry_total_timeout(servicer, client, monkeypatch):
    """No retries when MODAL_MAX_THROTTLE_WAIT is lower than retry_after_secs."""

    monkeypatch.setenv("MODAL_MAX_THROTTLE_WAIT", "1")
    req = api_pb2.BlobCreateRequest()
    servicer.fail_blob_create = [
        GRPCError(Status.RESOURCE_EXHAUSTED, "foobar"),
        GRPCError(
            Status.RESOURCE_EXHAUSTED,
            "foobar-message",
            details=[api_pb2.RPCRetryPolicy(retry_after_secs=2)],
        ),
    ]

    with pytest.raises(GRPCError):
        await client._stub.BlobCreate(req)

    assert servicer.blob_create_metadata.get("x-throttle-retry-attempt") == "0"


@synchronize_api
async def test_retry_transient_errors_grpc_no_retries(servicer, client, monkeypatch):
    """No retries when MODAL_MAX_THROTTLE_WAIT is 0."""

    monkeypatch.setenv("MODAL_MAX_THROTTLE_WAIT", "0")
    req = api_pb2.BlobCreateRequest()
    servicer.fail_blob_create = [
        GRPCError(Status.RESOURCE_EXHAUSTED, "foobar"),
        GRPCError(
            Status.RESOURCE_EXHAUSTED,
            "foobar-message",
            details=[api_pb2.RPCRetryPolicy(retry_after_secs=0.1)],
        ),
    ]

    with pytest.raises(GRPCError):
        await client._stub.BlobCreate(req)

    assert servicer.blob_create_metadata.get("x-throttle-retry-attempt") == "0"


@skip_windows_unix_socket
@pytest.mark.asyncio
async def test_ModalChannel(servicer):
    error_msg = "Sandbox detached"
    metadata = {
        "x-modal-client-type": str(api_pb2.CLIENT_TYPE_CONTAINER),
        "x-modal-python-version": "3.12.1",
        "x-modal-client-version": __version__,
    }
    assert servicer.container_addr.startswith("unix://")
    o = urllib.parse.urlparse(servicer.container_addr)
    channel = ModalChannel(path=o.path, closed_error_message=error_msg)

    client_stub = api_grpc.ModalClientStub(channel)
    req = api_pb2.BlobCreateRequest()
    resp = await client_stub.BlobCreate(req, metadata=metadata)
    assert len(resp.blob_ids) > 0

    channel.close()

    with pytest.raises(ClientClosed, match=error_msg):
        await client_stub.BlobCreate(req, metadata=metadata)


@pytest.mark.asyncio
async def test_modal_channel_connected_checks_transport():
    channel = ModalChannel()
    assert not channel._connected

    channel._protocol = mock.Mock()  # type: ignore
    channel._protocol.handler.connection_lost = False  # type: ignore
    channel._protocol.connection.is_closing.return_value = False  # type: ignore
    assert channel._connected

    channel._protocol.connection.is_closing.return_value = True
    assert not channel._connected


@pytest.mark.asyncio
async def test_create_channel_with_fallbacks_single_url(servicer):
    # With a single URL, the channel is created and connected normally.
    channel = await create_channel_with_fallbacks(servicer.client_addr)
    try:
        assert channel is not None
    finally:
        channel.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("connection_type", ["tcp", "tls", "proxy", "unix"])
async def test_modal_channel_logs_connection_attempts(connection_type, monkeypatch, caplog):
    caplog.set_level("DEBUG", logger="modal-utils")
    use_tls = connection_type in ("tls", "proxy")
    target = "/tmp/router.sock" if connection_type == "unix" else "worker.example:443"
    channel = (
        ModalChannel(path=target) if connection_type == "unix" else ModalChannel("worker.example", 443, ssl=use_tls)
    )
    protocol = mock.Mock()
    protocol.handler.connection_lost = False
    protocol.connection.is_closing.return_value = False
    protocol.connection._transport.get_extra_info.return_value = None
    started = asyncio.Event()
    finish = asyncio.Event()
    error = ConnectionResetError()

    async def create_connection(*args, **kwargs):
        started.set()
        await finish.wait()
        if protocol.handler.connection_lost:
            raise error
        return protocol

    from modal._utils import proxy_support

    proxy_url = "http://username:password@proxy.example:8080" if connection_type == "proxy" else None
    monkeypatch.setattr(proxy_support, "get_proxy_url", lambda *args, **kwargs: proxy_url)
    monkeypatch.setattr(proxy_support, "create_proxied_connection", create_connection)
    monkeypatch.setattr(grpclib.client.Channel, "_create_connection", create_connection)
    monkeypatch.setattr(
        modal._utils.grpc_utils, "time", mock.Mock(monotonic=mock.Mock(side_effect=[10, 12.5, 20, 30.25]))
    )

    connect = asyncio.create_task(channel.__connect__())
    try:
        await started.wait()
        start_message = f"Starting connection attempt to {target} (TLS={use_tls})"
        assert caplog.messages == [start_message]

        finish.set()
        assert await connect is protocol
        # A reused connection doesn't log a new attempt.
        assert await channel.__connect__() is protocol
        assert caplog.messages == [start_message, f"Connection to {target} established after 2.500s"]

        protocol.handler.connection_lost = True
        with pytest.raises(ConnectionResetError) as exc:
            await channel.__connect__()
        assert exc.value is error
        assert caplog.messages[-2:] == [
            start_message,
            f"Connection attempt to {target} failed after 10.250s: ConnectionResetError()",
        ]
        assert all(record.levelname == "DEBUG" for record in caplog.records)
        assert "password" not in caplog.text
    finally:
        finish.set()
        await connect
        channel.close()


@pytest.mark.asyncio
async def test_modal_channel_logs_cancelled_connection(monkeypatch, caplog):
    caplog.set_level("DEBUG", logger="modal-utils")
    channel = ModalChannel("worker.example", 443)
    started = asyncio.Event()

    async def create_connection(*args, **kwargs):
        started.set()
        await asyncio.Future()

    from modal._utils import proxy_support

    monkeypatch.setattr(proxy_support, "get_proxy_url", lambda *args, **kwargs: None)
    monkeypatch.setattr(grpclib.client.Channel, "_create_connection", create_connection)
    connect = asyncio.create_task(channel.__connect__())
    await started.wait()
    connect.cancel()
    with pytest.raises(asyncio.CancelledError):
        await connect
    assert caplog.messages[0] == "Starting connection attempt to worker.example:443 (TLS=False)"
    assert caplog.messages[1].startswith("Connection attempt to worker.example:443 cancelled after ")
    assert caplog.messages[1].endswith(": CancelledError()")
    channel.close()


@pytest.mark.asyncio
async def test_create_channel_with_fallbacks_falls_back(servicer, monkeypatch):
    # Keep each candidate's connect budget short so the unreachable URL loses the race quickly.
    monkeypatch.setattr(modal._utils.async_utils, "RETRY_N_ATTEMPTS_OVERRIDE", 1)
    # The primary URL is unresolvable; the working servicer address should win the race.
    # stagger_delay=0 starts both attempts immediately to keep the test fast.
    channel = await create_channel_with_fallbacks(f"https://xyz.invalid,{servicer.client_addr}", stagger_delay=0)
    try:
        assert channel is not None
    finally:
        channel.close()


@pytest.mark.asyncio
async def test_create_channel_with_fallbacks_fast_failover(servicer, monkeypatch):
    # A failing primary should fall over immediately, without waiting out the full stagger delay.
    monkeypatch.setattr(modal._utils.async_utils, "RETRY_N_ATTEMPTS_OVERRIDE", 1)

    # Make the primary's connect fail instantly and deterministically. Relying on a real
    # connection-refused (a closed port) or DNS failure (a bogus hostname) makes the timing
    # OS/resolver/load-dependent, which is what made this test flaky. The fallback keeps its real
    # channel, so the race still exercises a genuine successful connection.
    primary_url = "https://primary.invalid"
    real_create_channel = modal._utils.grpc_utils.create_channel

    def fake_create_channel(url, *args, **kwargs):
        channel = real_create_channel(url, *args, **kwargs)
        if url == primary_url:

            async def fail_connect():
                raise OSError("connection refused")

            monkeypatch.setattr(channel, "__connect__", fail_connect)
        return channel

    monkeypatch.setattr(modal._utils.grpc_utils, "create_channel", fake_create_channel)

    t0 = time.monotonic()
    channel = await create_channel_with_fallbacks(f"{primary_url},{servicer.client_addr}", stagger_delay=1.0)
    elapsed = time.monotonic() - t0
    try:
        assert channel is not None
        assert elapsed < 0.5
    finally:
        channel.close()


@pytest.mark.asyncio
async def test_create_channel_with_fallbacks_all_unreachable(monkeypatch):
    from modal.exception import ConnectionError as ModalConnectionError

    monkeypatch.setattr(modal._utils.async_utils, "RETRY_N_ATTEMPTS_OVERRIDE", 1)
    with pytest.raises(ModalConnectionError, match=r"^Could not connect to the Modal server\.$"):
        await create_channel_with_fallbacks("https://xyz.invalid,https://abc.invalid", stagger_delay=0)


@pytest.mark.asyncio
async def test_connection_manager_concurrent_callers_share_one_channel(servicer):
    manager = ConnectionManager(client=mock.Mock(), metadata={})
    connects = 0

    original = modal._utils.grpc_utils.create_channel_with_fallbacks

    async def counting_create(*args, **kwargs):
        nonlocal connects
        connects += 1
        return await original(*args, **kwargs)

    with mock.patch.object(modal._utils.grpc_utils, "create_channel_with_fallbacks", counting_create):
        channels = await asyncio.gather(*[manager.get_or_create_channel(servicer.client_addr) for _ in range(8)])

    try:
        assert connects == 1
        assert len({id(channel) for channel in channels}) == 1
    finally:
        manager.close()

    # Every channel handed out is reachable by close(), so none are left connected.
    assert all(channel._protocol is None for channel in channels)


@pytest.mark.asyncio
async def test_connection_manager_failed_connect_is_not_reused(servicer):
    manager = ConnectionManager(client=mock.Mock(), metadata={})
    calls = 0

    original = modal._utils.grpc_utils.create_channel_with_fallbacks

    async def fail_once(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ConnectionError("Could not connect to the Modal server.")
        return await original(*args, **kwargs)

    with mock.patch.object(modal._utils.grpc_utils, "create_channel_with_fallbacks", fail_once):
        with pytest.raises(ConnectionError):
            await manager.get_or_create_channel(servicer.client_addr)
        channel = await manager.get_or_create_channel(servicer.client_addr)

    try:
        assert calls == 2
        assert channel is not None
    finally:
        manager.close()


@pytest.fixture
def localhost_tls_contexts(tmp_path):
    """Server and client TLS contexts for a self-signed certificate valid for 127.0.0.1."""
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "127.0.0.1")])
    now = datetime.datetime.now(datetime.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    cert_path = tmp_path / "cert.pem"
    key_path = tmp_path / "key.pem"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_context.load_cert_chain(cert_path, key_path)
    client_context = ssl.create_default_context(cafile=str(cert_path))
    return server_context, client_context


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ["server_max_version", "expected_warnings"],
    [(ssl.TLSVersion.TLSv1_2, 1), (ssl.TLSVersion.TLSv1_3, 0)],
)
async def test_modal_channel_warns_when_tls_is_below_1_3(
    server_max_version, expected_warnings, localhost_tls_contexts, monkeypatch
):
    monkeypatch.setattr("modal._utils.proxy_support.get_proxy_url", lambda *args, **kwargs: None)
    server_context, client_context = localhost_tls_contexts
    server_context.maximum_version = server_max_version

    async def handle(reader, writer):
        await reader.read()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0, ssl=server_context)
    port = server.sockets[0].getsockname()[1]
    channel = ModalChannel("127.0.0.1", port, ssl=client_context)
    with warnings.catch_warnings(record=True) as caught:
        # Python's default filter, which shows a warning once per location.
        warnings.simplefilter("default")
        try:
            await channel.__connect__()
            # A reconnect doesn't repeat the warning.
            channel.release_connection()
            await channel.__connect__()
        finally:
            channel.close()
            server.close()
            await server.wait_closed()

    # Whether a TLS 1.3 connection warns about its key exchange group depends on the Python build running the test.
    messages = [
        str(w.message)
        for w in caught
        if issubclass(w.category, UserWarning) and "key exchange group" not in str(w.message)
    ]
    assert len(messages) == expected_warnings
    for message in messages:
        assert "The connection to Modal is using TLSv1.2. Modal recommends TLS 1.3 or newer." in message


@pytest.mark.asyncio
async def test_modal_channel_does_not_warn_for_tls_newer_than_1_3(monkeypatch):
    monkeypatch.setattr("modal._utils.proxy_support.get_proxy_url", lambda *args, **kwargs: None)
    protocol = mock.Mock()
    ssl_object = protocol.connection._transport.get_extra_info.return_value
    ssl_object.version.return_value = "TLSv1.4"
    ssl_object.group.return_value = "X25519MLKEM768"

    async def create_connection(*args, **kwargs):
        return protocol

    monkeypatch.setattr(grpclib.client.Channel, "_create_connection", create_connection)
    channel = ModalChannel("worker.example", 443, ssl=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            assert await channel.__connect__() is protocol
        finally:
            channel.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ["tls_version", "group", "expected_warning"],
    [
        ("TLSv1.3", "X25519MLKEM768", None),
        ("TLSv1.3", "secp384r1", None),
        # A group the client doesn't know about passes without a warning.
        ("TLSv1.3", "SecP384r1MLKEM1024", None),
        ("TLSv1.3", "x25519", "negotiated the x25519 key exchange group"),
        ("TLSv1.3", "X25519", "negotiated the X25519 key exchange group"),
        ("TLSv1.3", "secp256r1", "negotiated the secp256r1 key exchange group"),
        ("TLSv1.3", "prime256v1", "negotiated the prime256v1 key exchange group"),
        ("TLSv1.3", "P-256", "negotiated the P-256 key exchange group"),
        # Python older than 3.15 can't report the group.
        ("TLSv1.3", None, None),
        # A group that can't be read is unknown, and doesn't fail the connection.
        ("TLSv1.3", RuntimeError("unexpected"), None),
        # An older protocol is reported on its own.
        ("TLSv1.2", "x25519", "is using TLSv1.2"),
    ],
)
async def test_modal_channel_warns_when_key_exchange_group_is_weak(tls_version, group, expected_warning, monkeypatch):
    monkeypatch.setattr("modal._utils.proxy_support.get_proxy_url", lambda *args, **kwargs: None)
    if group is None:
        ssl_object = mock.Mock(spec=["version"])
    else:
        ssl_object = mock.Mock(spec=["version", "group"])
        ssl_object.group.side_effect = [group]
    ssl_object.version.return_value = tls_version
    protocol = mock.Mock()
    protocol.connection._transport.get_extra_info.return_value = ssl_object

    async def create_connection(*args, **kwargs):
        return protocol

    monkeypatch.setattr(grpclib.client.Channel, "_create_connection", create_connection)
    channel = ModalChannel("worker.example", 443, ssl=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            await channel.__connect__()
        finally:
            channel.close()

    messages = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    if expected_warning is None:
        assert messages == []
    else:
        assert len(messages) == 1
        assert expected_warning in messages[0]
