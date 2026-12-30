# Copyright Modal Labs 2022
import asyncio
import contextlib
import enum
import hashlib
import inspect
import json
import os
import pytest
import re
import time
import typing
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from unittest import mock

from google.protobuf.timestamp_pb2 import Timestamp
from grpclib import GRPCError, Status

import modal
import modal.experimental
import modal.sandbox._common
import modal.sandbox._impl_v1
from modal import (
    App,
    Image,
    Proxy,
    Sandbox,
    SandboxSnapshot,
    Secret,
    Volume,
)
from modal._serialization import deserialize, serialize
from modal._utils.async_utils import synchronize_api, synchronizer
from modal._utils.grpc_utils import DEFAULT_MAX_RETRIES
from modal.exception import (
    AlreadyExistsError,
    ConflictError,
    DeprecationError,
    InvalidError,
    NotFoundError,
    TimeoutError,
    UnimplementedError,
)
from modal.sandbox import SidecarContainer
from modal.sandbox._common import SandboxCreateArgs, SandboxVersion, _get_sandbox_version
from modal.sandbox._impl_v1 import SandboxImplV1
from modal.sandbox._impl_v2 import SandboxImplV2
from modal.sandbox._task_command_router_client import _is_v2_task_id
from modal.stream_type import StreamType
from modal.types import (
    SandboxState,
    SandboxStats,
    SandboxTerminationReason,
    StatsPercentile,
    StatsPercentileDistribution,
)
from modal_proto import api_pb2, task_command_router_pb2 as sr_pb2

from .supports.skip import skip_windows

# Covers the outbound network APIs that `outbound_policy` and `Sandbox.set_outbound_policy` replace.
ignore_deprecated_network_apis = pytest.mark.filterwarnings(
    "ignore:.*(`outbound_(cidr|domain)_allowlist`|`_experimental_outbound_policy`"
    "|`Sandbox._experimental_(set_outbound_network_policy|update_outbound_policy)`) is deprecated"
    ":modal.exception.DeprecationError"
)

skip_non_subprocess = skip_windows("Needs subprocess support")


@pytest.fixture
def app(client):
    app = App()
    with app.run(client=client):
        yield app


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"port": "8080"}, "expects an integer"),
        ({"port": 0}, "expects `port` in \\[1, 65535\\]"),
        ({"port": 65536}, "expects `port` in \\[1, 65535\\]"),
        ({"port": 8080, "interval_ms": "100"}, "expects an integer"),
        ({"port": 8080, "interval_ms": 0}, "expects `interval_ms` > 0"),
    ],
)
def test_probe_tcp_bad_values_raise_invalid_error(kwargs, match):
    with pytest.raises(InvalidError, match=match):
        modal.Probe.with_tcp(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("args", "kwargs", "match"),
    [
        ((), {}, "requires at least one argument"),
        (("echo", 1), {}, "expects all arguments to be strings"),
        (("echo",), {"interval_ms": "100"}, "expects an integer"),
        (("echo",), {"interval_ms": 0}, "expects `interval_ms` > 0"),
    ],
)
def test_probe_exec_bad_values(args, kwargs, match):
    with pytest.raises(InvalidError, match=match):
        modal.Probe.with_exec(*args, **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "Probe must be created with"),
        (
            {"tcp_port": 8080, "exec_argv": ("echo", "ok")},
            "Probe must be created with",
        ),
    ],
)
def test_probe_rejects_invalid_raw_configuration(kwargs, match):
    with pytest.raises(InvalidError, match=match):
        modal.Probe(**kwargs)


def _create_v2_sandbox(*args, **kwargs):
    with mock.patch.dict(os.environ, {"MODAL_SANDBOX_V2": "1"}):
        return Sandbox.create(*args, **kwargs)


def _create_v1_sandbox(*args, **kwargs):
    with mock.patch.dict(os.environ, {"MODAL_SANDBOX_V2": "0"}):
        return Sandbox.create(*args, **kwargs)


_CONNECT_TOKEN_VERSIONS = [
    pytest.param(
        _create_v1_sandbox,
        "SandboxCreateConnectToken",
        "SandboxCreateConnectTokenV2",
        "https://sandbox.modal.host/connect",
        "token",
        id="v1",
    ),
    pytest.param(
        _create_v2_sandbox,
        "SandboxCreateConnectTokenV2",
        "SandboxCreateConnectToken",
        "https://sandbox.modal.host/connect/v2",
        "v2token",
        id="v2",
    ),
]


@pytest.mark.parametrize("sandbox_create", [_create_v1_sandbox, _create_v2_sandbox], ids=["v1", "v2"])
@pytest.mark.parametrize("port", ["8080", 0, 65536, -1, 8080.0])
def test_create_connect_token_bad_port_raises(app, servicer, sandbox_create, port):
    sb = sandbox_create("sleep", "infinity", app=app)
    with pytest.raises(InvalidError, match="port must be between 1 and 65535"):
        sb.create_connect_token(port=port)
    sb.terminate()


@pytest.mark.parametrize("sandbox_create, rpc, other_rpc, expected_url, token_prefix", _CONNECT_TOKEN_VERSIONS)
@pytest.mark.parametrize("port", [1, 8080, 9000, 65535])
def test_create_connect_token_sends_port(
    app, servicer, sandbox_create, rpc, other_rpc, expected_url, token_prefix, port
):
    sb = sandbox_create("sleep", "infinity", app=app)
    with servicer.intercept() as ctx:
        creds = sb.create_connect_token(port=port)
        req = ctx.pop_request(rpc)

    assert req.sandbox_id == sb.object_id
    assert req.port == port
    assert creds.url == expected_url
    assert creds.token == f"{token_prefix}-{port}"
    # The request must not be sent to the other version's RPC.
    assert ctx.get_requests(other_rpc) == []
    sb.terminate()


@pytest.mark.parametrize("sandbox_create, rpc, other_rpc, expected_url, token_prefix", _CONNECT_TOKEN_VERSIONS)
def test_create_connect_token_defaults_to_8080(
    app, servicer, sandbox_create, rpc, other_rpc, expected_url, token_prefix
):
    sb = sandbox_create("sleep", "infinity", app=app)
    with servicer.intercept() as ctx:
        creds = sb.create_connect_token()
        req = ctx.pop_request(rpc)

    assert req.port == 8080
    assert creds.token == f"{token_prefix}-8080"
    sb.terminate()


@pytest.mark.parametrize(
    "sandbox_create, rpc",
    [
        pytest.param(_create_v1_sandbox, "SandboxCreateConnectToken", id="v1"),
        pytest.param(_create_v2_sandbox, "SandboxCreateConnectTokenV2", id="v2"),
    ],
)
def test_create_connect_token_serializes_dict_metadata(app, servicer, sandbox_create, rpc):
    sb = sandbox_create("sleep", "infinity", app=app)
    with servicer.intercept() as ctx:
        sb.create_connect_token(user_metadata={"team": "infra", "attempt": 3})
        req = ctx.pop_request(rpc)

    assert json.loads(req.user_metadata) == {"team": "infra", "attempt": 3}
    sb.terminate()


@skip_non_subprocess
def test_sandbox(app, servicer, sandbox_subprocess):
    sb = Sandbox.create("bash", "-c", "echo bye >&2 && sleep 1 && echo hi && exit 42", timeout=600, app=app)

    assert sb.poll() is None

    t0 = time.time()
    sb.wait()
    # Test that we actually waited for the sandbox to finish.
    assert time.time() - t0 > 0.3

    assert sb.stdout.read() == "hi\n"
    assert sb.stderr.read() == "bye\n"
    # read a second time
    assert sb.stdout.read() == ""
    assert sb.stderr.read() == ""

    assert sb.returncode == 42
    assert sb.poll() == 42


def test_sandbox_duplicate_volumes(client, servicer):
    """Test that duplicate volumes are detected in sandboxes."""
    app = App()
    vol_a = Volume.from_name("test-vol", create_if_missing=True)
    vol_b = Volume.from_name("test-vol", create_if_missing=True)

    # These are different Python objects but represent the same volume
    assert vol_a is not vol_b

    # Should raise an error when creating sandbox with duplicate volumes
    with pytest.raises(InvalidError, match="same.*[Vv]olume.*multiple"):
        with app.run(client=client):
            Sandbox.create(
                "bash",
                "-c",
                "echo hi",
                timeout=600,
                volumes={"/a": vol_a, "/b": vol_b},
                app=app,
            )


def test_sandbox_mount_layer(app, servicer, tmpdir):
    tmpdir.join("a.py").write(b"foo")

    sb = Sandbox.create("echo", "hi", image=Image.debian_slim().add_local_dir(Path(tmpdir), remote_path="/m"), app=app)
    sb.wait()

    sha = hashlib.sha256(b"foo").hexdigest()
    assert servicer.files_sha2data[sha]["data"] == b"foo"


def test_sandbox_image(app, servicer, tmpdir):
    tmpdir.join("a.py").write(b"foo")

    sb = Sandbox.create("echo", "hi", image=Image.debian_slim().pip_install("foo", "bar", "potato"), app=app)
    sb.wait()

    idx = max(servicer.images.keys())
    last_image = servicer.images[idx]

    assert all(c in last_image.dockerfile_commands[-1] for c in ["foo", "bar", "potato"])


def _secret_sources(sources) -> list[str | dict[str, str]]:
    """Each source as its Secret id or its inline env dict, in the order they are applied."""
    return [
        source.secret_id if source.WhichOneof("source") == "secret_id" else dict(source.env.contents)
        for source in sources
    ]


def test_sandbox_secret(app, servicer, tmpdir):
    sb = Sandbox.create("echo", "$FOO", secrets=[Secret.from_dict({"FOO": "BAR"})], app=app)
    sb.wait()

    assert len(servicer.sandbox_defs[0].secret_ids) == 0
    req = servicer.sandbox_create_v2_requests[0]
    assert _secret_sources(req.secret_sources) == [{"FOO": "BAR"}]
    assert not req.HasField("ephemeral_secrets")


@pytest.mark.parametrize("sandbox_version", [SandboxVersion.V1, SandboxVersion.V2], ids=["v1", "v2"])
def test_sandbox_create_hydrates_app_id(app, monkeypatch, sandbox_version):
    if sandbox_version == SandboxVersion.V1:
        monkeypatch.setenv("MODAL_SANDBOX_V2", "0")
        sb = Sandbox.create("echo", "hello", app=app)
    else:
        sb = _create_v2_sandbox("echo", "hello", app=app)

    assert synchronizer._translate_in(sb)._impl.app_id == app.app_id


@pytest.mark.parametrize("sandbox_id", ["sb-nGEijt9WbBMlGrsPH9FOaC", "sb-01ARZ3NDEKTSV4RRFFQ69G5FAV"])
@pytest.mark.parametrize("app_id", ["ap-cached", ""])
def test_sandbox_get_app_id_from_metadata(client, servicer, sandbox_id, app_id):
    wait_rpc = "SandboxWaitV2" if _get_sandbox_version(sandbox_id) == SandboxVersion.V2 else "SandboxWait"

    async def wait_handler(self, stream):
        await stream.recv_message()
        await stream.send_message(api_pb2.SandboxWaitResponse(metadata=api_pb2.SandboxHandleMetadata(app_id=app_id)))

    with servicer.intercept() as ctx:
        ctx.set_responder(wait_rpc, wait_handler)
        sb = Sandbox.from_id(sandbox_id, client=client)
        assert ctx.calls == []
        sb.poll()

    with servicer.intercept() as ctx:
        if not app_id:
            ctx.add_response(
                wait_rpc,
                api_pb2.SandboxWaitResponse(metadata=api_pb2.SandboxHandleMetadata(app_id="ap-refreshed")),
            )
        assert sb._get_app_id() == (app_id or "ap-refreshed")

    assert [rpc for rpc, _ in ctx.calls] == ([] if app_id else [wait_rpc])


@pytest.mark.parametrize("sandbox_version", [SandboxVersion.V1, SandboxVersion.V2], ids=["v1", "v2"])
def test_sandbox_initialize_from_other_preserves_app_id_and_impl(app, monkeypatch, sandbox_version):
    if sandbox_version == SandboxVersion.V1:
        monkeypatch.setenv("MODAL_SANDBOX_V2", "0")
        source = Sandbox.create("echo", "hello", app=app)
    else:
        source = _create_v2_sandbox("echo", "hello", app=app)

    source_impl = synchronizer._translate_in(source)
    target_impl = type(source_impl).__new__(type(source_impl))  # type: ignore
    target_impl._init("Sandbox initialized from another Sandbox")
    target_impl._initialize_from_other(source_impl)

    assert target_impl._impl.app_id == source_impl._impl.app_id == app.app_id
    expected_impl = SandboxImplV2 if sandbox_version == SandboxVersion.V2 else SandboxImplV1
    assert type(target_impl._impl) is type(source_impl._impl) is expected_impl


@skip_non_subprocess
def test_sandbox_from_id(app, client, servicer, sandbox_subprocess):
    sb = Sandbox.create("bash", "-c", "echo foo && exit 42", timeout=600, app=app)
    sb.wait()

    sb2 = Sandbox.from_id(sb.object_id, client=client)
    assert sb2.returncode is None
    sb2.poll()
    assert sb2.stdout.read() == "foo\n"
    assert sb2.returncode == 42


@pytest.mark.parametrize(
    ("sandbox_id", "expected_version"),
    [
        ("sb-nGEijt9WbBMlGrsPH9FOaC", SandboxVersion.V1),
        ("sb-01ARZ3NDEKTSV4RRFFQ69G5FAV", SandboxVersion.V2),
        # IDs that match neither known shape are assumed to be V2, so that
        # future ID formats route to the newer backend instead of erroring.
        ("sb-123", SandboxVersion.V2),
        ("sb-nGEijt9WbBMlGrsPH9FOa_", SandboxVersion.V2),
        ("sb-81ARZ3NDEKTSV4RRFFQ69G5FAV", SandboxVersion.V2),
        ("sb-01arz3ndektsv4rrffq69g5fav", SandboxVersion.V2),
        ("sb-01ARZ3NDEKTSV4RRFFQ69G5FAVXY", SandboxVersion.V2),
        ("fu-01ARZ3NDEKTSV4RRFFQ69G5FAV", SandboxVersion.V2),
    ],
)
def test_get_sandbox_version(sandbox_id, expected_version):
    assert _get_sandbox_version(sandbox_id) == expected_version


@pytest.mark.parametrize(
    ("task_id", "expected"),
    [
        ("ta-01ARZ3NDEKTSV4RRFFQ69G5FAV", True),  # trailing "V" = V2 sandbox task
        ("ta-01ARZ3NDEKTSV4RRFFQ69G5FAS", False),  # trailing "S" = V1 sandbox task
        ("sb-01ARZ3NDEKTSV4RRFFQ69G5FAV", False),
    ],
)
def test_is_v2_task_id(task_id, expected):
    assert _is_v2_task_id(task_id) == expected


@pytest.mark.parametrize(
    "sandbox_id,wait_rpc",
    [
        ("sb-nGEijt9WbBMlGrsPH9FOaC", "SandboxWait"),
        ("sb-01ARZ3NDEKTSV4RRFFQ69G5FAV", "SandboxWaitV2"),
    ],
)
@pytest.mark.parametrize("exitcode", [None, 0, 42])
def test_sandbox_from_id_poll_one_rpc(client, servicer, sandbox_id, wait_rpc, exitcode):
    client.get_input_plane_metadata("us-east")
    result = (
        api_pb2.GenericResult(status=api_pb2.GenericResult.GENERIC_STATUS_SUCCESS, exitcode=exitcode or 0)
        if exitcode is not None
        else None
    )
    with servicer.intercept() as ctx:
        ctx.add_response(wait_rpc, api_pb2.SandboxWaitResponse(result=result))
        sb = Sandbox.from_id(sandbox_id, client=client)
        assert sb.returncode is None
        assert ctx.calls == []
        assert sb.poll() == exitcode
        assert sb.returncode == exitcode
    assert [rpc for rpc, _ in ctx.calls] == [wait_rpc]


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_client", [False, True])
@pytest.mark.parametrize("sandbox_version", [SandboxVersion.V1, SandboxVersion.V2])
async def test_sandbox_from_id_is_not_async(client, servicer, monkeypatch, explicit_client, sandbox_version):
    from_env = mock.AsyncMock(return_value=synchronizer._translate_in(client))
    monkeypatch.setattr("modal.client._Client.from_env", from_env)
    if sandbox_version == SandboxVersion.V2:
        await client.get_input_plane_metadata.aio("us-east")
    sandbox_id = (
        "sb-nGEijt9WbBMlGrsPH9FOaC" if sandbox_version == SandboxVersion.V1 else "sb-01ARZ3NDEKTSV4RRFFQ69G5FAV"
    )
    kwargs = {"client": client} if explicit_client else {}
    with (
        mock.patch.object(synchronizer, "_run_function_sync") as run_sync,
        mock.patch.object(synchronizer, "_run_function_async") as run_async,
    ):
        with pytest.warns(DeprecationError, match=r"Please use Sandbox\.from_id\("):
            deprecated = await Sandbox.from_id.aio(sandbox_id, **kwargs)
        sandbox = Sandbox.from_id(sandbox_id, **kwargs)
        assert isinstance(deprecated, Sandbox)
        assert isinstance(sandbox, Sandbox)
        assert sandbox.object_id == sandbox_id
        assert sandbox.returncode is None
        run_sync.assert_not_called()
        run_async.assert_not_called()
        from_env.assert_not_called()
    with servicer.intercept() as ctx:
        assert await sandbox.poll.aio() == 0
    assert [rpc for rpc, _ in ctx.calls] == ["SandboxWait" if sandbox_version == SandboxVersion.V1 else "SandboxWaitV2"]
    assert from_env.await_count == (0 if explicit_client else 1)


@pytest.mark.parametrize("descriptor", ["stdout", "stderr"])
@pytest.mark.parametrize("output", ["", "output\n"])
def test_sandbox_from_id_reads_before_client_resolution(client, servicer, monkeypatch, descriptor, output):
    from_env = mock.AsyncMock(return_value=synchronizer._translate_in(client))
    monkeypatch.setattr("modal.client._Client.from_env", from_env)
    with servicer.intercept() as ctx:
        ctx.add_response(
            "SandboxGetLogs",
            api_pb2.TaskLogsBatch(items=[api_pb2.TaskLogs(data=output)], eof=True),
        )
        sandbox = Sandbox.from_id("sb-nGEijt9WbBMlGrsPH9FOaC")
        reader = getattr(sandbox, descriptor)
        from_env.assert_not_called()
        assert ctx.calls == []
        assert reader.read() == output
    from_env.assert_awaited_once()


@pytest.mark.parametrize("running_loop", [False, True], ids=["sync-thread", "asyncio-run"])
@pytest.mark.parametrize("sandbox_version", [SandboxVersion.V1, SandboxVersion.V2], ids=["v1", "v2"])
def test_sandbox_from_id_stdio_constructed_off_loop(client, servicer, running_loop, sandbox_version):
    sandbox_id = (
        "sb-nGEijt9WbBMlGrsPH9FOaC" if sandbox_version == SandboxVersion.V1 else "sb-01ARZ3NDEKTSV4RRFFQ69G5FAV"
    )

    def construct():
        sandbox = Sandbox.from_id(sandbox_id, client=client)
        return sandbox.stdout, sandbox.stdin

    async def construct_in_loop():
        assert asyncio.get_running_loop() != synchronizer._get_loop(start=False)
        return construct()

    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        with ThreadPoolExecutor(max_workers=1) as executor:
            reader, writer = asyncio.run(construct_in_loop()) if running_loop else executor.submit(construct).result()
        assert ctx.calls == []
        assert tcr_ctx.calls == []
        if sandbox_version == SandboxVersion.V1:
            ctx.add_response(
                "SandboxGetLogs", api_pb2.TaskLogsBatch(items=[api_pb2.TaskLogs(data="output\n")], eof=True)
            )
        else:
            tcr_ctx.add_response(
                "SandboxStdioReadV2", sr_pb2.SandboxStdioReadV2Response(data=b"output\n", starting_offset=0)
            )
            tcr_ctx.add_response("SandboxStdinWriteV2", sr_pb2.SandboxStdinWriteV2Response())
        assert reader.read() == "output\n"
        writer.write(b"input")
        writer.write_eof()
        writer.drain()
        if sandbox_version == SandboxVersion.V1:
            (request,) = ctx.get_requests("SandboxStdinWrite")
            assert request.input == b"input"
        else:
            (request,) = tcr_ctx.get_requests("SandboxStdinWriteV2")
            assert request.data == b"input"
        assert request.eof


@pytest.mark.parametrize("data", [b"", b"input", "input"])
def test_sandbox_from_id_buffers_stdin_before_client_resolution(client, servicer, monkeypatch, data):
    from_env = mock.AsyncMock(return_value=synchronizer._translate_in(client))
    monkeypatch.setattr("modal.client._Client.from_env", from_env)
    with servicer.intercept() as ctx:
        sandbox = Sandbox.from_id("sb-nGEijt9WbBMlGrsPH9FOaC")
        writer = sandbox.stdin
        writer.write(data)
        writer.write_eof()
        from_env.assert_not_called()
        assert ctx.calls == []
        writer.drain()
        (request,) = ctx.get_requests("SandboxStdinWrite")
        assert request.input == (data.encode() if isinstance(data, str) else data)
        assert request.eof
    from_env.assert_awaited_once()


def test_sandbox_from_id_retries_client_resolution(client, servicer, monkeypatch):
    from_env = mock.AsyncMock(
        side_effect=[modal.exception.AuthError("no credentials"), synchronizer._translate_in(client)]
    )
    monkeypatch.setattr("modal.client._Client.from_env", from_env)
    sandbox = Sandbox.from_id("sb-nGEijt9WbBMlGrsPH9FOaC")
    with pytest.raises(modal.exception.AuthError, match="no credentials"):
        sandbox.poll()
    assert sandbox.returncode is None
    assert sandbox.poll() == 0


@pytest.mark.parametrize(
    "sandbox_id,wait_rpc",
    [
        ("sb-nGEijt9WbBMlGrsPH9FOaC", "SandboxWait"),
        ("sb-01ARZ3NDEKTSV4RRFFQ69G5FAV", "SandboxWaitV2"),
    ],
)
def test_sandbox_from_id_defers_not_found(client, servicer, sandbox_id, wait_rpc):
    async def missing(self, stream):
        await stream.recv_message()
        raise GRPCError(Status.NOT_FOUND, "unknown sandbox")

    with servicer.intercept() as ctx:
        ctx.set_responder(wait_rpc, missing)
        sb = Sandbox.from_id(sandbox_id, client=client)
        assert ctx.calls == []
        with pytest.raises(modal.exception.NotFoundError, match="unknown sandbox"):
            sb.poll()


@pytest.mark.parametrize(
    ("sandbox_id", "method"),
    [
        ("sb-nGEijt9WbBMlGrsPH9FOaC", "SandboxWait"),
        ("sb-01ARZ3NDEKTSV4RRFFQ69G5FAV", "SandboxWaitV2"),
    ],
    ids=["v1", "v2"],
)
def test_sandbox_from_id_preserves_exit_code_without_metadata_result(client, servicer, sandbox_id, method):
    result = api_pb2.GenericResult(status=api_pb2.GenericResult.GENERIC_STATUS_FAILURE, exitcode=42)
    with servicer.intercept() as ctx:
        ctx.add_response(
            method,
            api_pb2.SandboxWaitResponse(result=result, metadata=api_pb2.SandboxHandleMetadata(app_id="ap-from-id")),
        )
        sandbox = Sandbox.from_id(sandbox_id, client=client)
        assert sandbox.returncode is None
        assert sandbox.poll() == 42

    assert sandbox.returncode == 42


@pytest.mark.parametrize("sandbox_id", ["sb-nGEijt9WbBMlGrsPH9FOaC", "sb-01ARZ3NDEKTSV4RRFFQ69G5FAV"])
@pytest.mark.parametrize("operation", ["poll", "wait"])
@pytest.mark.parametrize("app_id", ["", "ap-refreshed"])
@pytest.mark.parametrize("terminated", [False, True])
def test_sandbox_wait_response_uses_top_level_result(client, servicer, sandbox_id, operation, app_id, terminated):
    method = "SandboxWaitV2" if _get_sandbox_version(sandbox_id) == SandboxVersion.V2 else "SandboxWait"
    sandbox = Sandbox.from_id(sandbox_id, client=client)
    calls = 0

    async def wait_handler(self, stream):
        nonlocal calls
        await stream.recv_message()
        assert sandbox.returncode is None
        calls += 1
        metadata = api_pb2.SandboxHandleMetadata(
            app_id="ap-cached" if calls == 1 else app_id,
            result=api_pb2.GenericResult(status=api_pb2.GenericResult.GENERIC_STATUS_FAILURE, exitcode=99),
        )
        result = api_pb2.GenericResult()
        if calls > 1:
            result.status = (
                api_pb2.GenericResult.GENERIC_STATUS_TERMINATED
                if terminated
                else api_pb2.GenericResult.GENERIC_STATUS_SUCCESS
            )
        await stream.send_message(api_pb2.SandboxWaitResponse(metadata=metadata, result=result))

    with servicer.intercept() as ctx:
        ctx.set_responder(method, wait_handler)
        if operation == "poll":
            assert sandbox.poll() is None
            assert sandbox._get_app_id() == "ap-cached"
            assert sandbox.poll() == (137 if terminated else 0)
        elif terminated:
            with pytest.raises(modal.exception.SandboxTerminatedError):
                sandbox.wait()
        else:
            sandbox.wait()
        assert sandbox._get_app_id() == (app_id or "ap-cached")
        assert sandbox.returncode == (137 if terminated else 0)
        assert calls == 2


def test_sandbox_from_id_routes_v1(client, servicer):
    sandbox_id = "sb-nGEijt9WbBMlGrsPH9FOaC"
    servicer.sandbox_app_id = "ap-from-id-v1"

    with servicer.intercept() as ctx:
        sb = Sandbox.from_id(sandbox_id, client=client)
        assert sb.returncode is None
        assert ctx.calls == []
        assert sb.poll() == 0

    assert sb.returncode == 0
    assert synchronizer._translate_in(sb)._impl.app_id == "ap-from-id-v1"
    (wait_req,) = ctx.get_requests("SandboxWait")
    assert wait_req.sandbox_id == sandbox_id
    assert ctx.get_requests("SandboxWaitV2") == []


def test_sandbox_from_id_routes_v2(client, servicer):
    sandbox_id = "sb-01ARZ3NDEKTSV4RRFFQ69G5FAV"
    servicer.sandbox_app_id = "ap-from-id-v2"

    with servicer.intercept() as ctx:
        sb = Sandbox.from_id(sandbox_id, client=client)
        exit_code = sb.terminate(wait=True)

    assert exit_code == 137
    assert synchronizer._translate_in(sb)._impl.app_id == "ap-from-id-v2"
    assert ctx.get_requests("SandboxWait") == []

    wait_reqs = ctx.get_requests("SandboxWaitV2")
    assert [req.sandbox_id for req in wait_reqs] == [sandbox_id]

    (terminate_req,) = ctx.get_requests("SandboxTerminateV2")
    assert terminate_req.sandbox_id == sandbox_id


@pytest.mark.parametrize(
    "sandbox_id,impl_cls",
    [
        ("sb-nGEijt9WbBMlGrsPH9FOaC", SandboxImplV1),
        ("sb-01ARZ3NDEKTSV4RRFFQ69G5FAV", SandboxImplV2),
        ("sb-01ARZ3NDEKTSV4RRFFQ69G5FAVXY", SandboxImplV2),
    ],
)
def test_sandbox_from_id_selects_impl(client, servicer, sandbox_id, impl_cls):
    sb = Sandbox.from_id(sandbox_id, client=client)
    assert type(synchronizer._translate_in(sb)._impl) is impl_cls


@pytest.mark.parametrize("sandbox_v2", [False, True], ids=["v1", "v2"])
def test_sandbox_create_selects_impl(app, servicer, monkeypatch, sandbox_v2):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1" if sandbox_v2 else "0")
    sb = Sandbox.create(app=app)
    impl = synchronizer._translate_in(sb)._impl
    assert type(impl) is (SandboxImplV2 if sandbox_v2 else SandboxImplV1)
    assert impl.sandbox_id == sb.object_id


@pytest.mark.parametrize("sandbox_version", [SandboxVersion.V1, SandboxVersion.V2], ids=["v1", "v2"])
def test_sandbox_from_name_hydrates_app_id(app, client, servicer, sandbox_version, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1" if sandbox_version == SandboxVersion.V2 else "0")
    servicer.sandbox_app_id = "ap-from-name"

    with servicer.intercept() as ctx:
        if sandbox_version == SandboxVersion.V1:
            sb = Sandbox.from_name("my-app", "my-sandbox", client=client)
            method_name = "SandboxGetFromName"
            app_id = "ap-from-name"
        else:
            created = Sandbox.create("bash", "-c", "sleep 100", app=app, name="my-sandbox")
            created._experimental_set_name("my-sandbox")
            sb = Sandbox.from_name("my-app", "my-sandbox", client=client)
            assert sb.object_id == created.object_id
            method_name = "SandboxGetByName"
            app_id = app.app_id

    assert synchronizer._translate_in(sb)._impl.app_id == app_id
    (request,) = ctx.get_requests(method_name)
    assert request.app_name == "my-app"
    if sandbox_version == SandboxVersion.V1:
        assert request.sandbox_name == "my-sandbox"
    else:
        assert request.name == "my-sandbox"


@pytest.mark.parametrize("sandbox_id", ["", "fu-123", "unknown-123"])
def test_sandbox_from_id_rejects_unknown_prefix(sandbox_id):
    with pytest.raises(InvalidError, match="does not start with any"):
        Sandbox.from_id(sandbox_id)


def test_sandbox_from_id_preserves_handle_repr():
    sandbox_id = "sb-01ARZ3NDEKTSV4RRFFQ69G5FAV"
    sb = Sandbox.from_id(sandbox_id)
    assert repr(sb) == f"modal.Sandbox.from_id({sandbox_id!r})"


@pytest.mark.parametrize("constructor", ["from_id", "create"])
def test_sandbox_constructs_filesystem(app, client, constructor):
    if constructor == "from_id":
        sb = Sandbox.from_id("sb-01ARZ3NDEKTSV4RRFFQ69G5FAV", client=client)
    else:
        sb = Sandbox.create(app=app)
    assert sb.filesystem is sb.filesystem


@pytest.mark.parametrize("explicit_client", [False, True])
def test_sandbox_hydrate_resolves_client_without_rpc(client, servicer, monkeypatch, explicit_client):
    from_env = mock.AsyncMock(return_value=synchronizer._translate_in(client))
    monkeypatch.setattr("modal.client._Client.from_env", from_env)
    sandbox_id = "sb-01ARZ3NDEKTSV4RRFFQ69G5FAV"
    sb = Sandbox.from_id(sandbox_id, client=client if explicit_client else None)
    with servicer.intercept() as ctx:
        assert sb.hydrate().object_id == sandbox_id
        assert ctx.calls == []
    assert from_env.await_count == (0 if explicit_client else 1)


@pytest.mark.parametrize("sandbox_id", ["sb-nGEijt9WbBMlGrsPH9FOaC", "sb-01ARZ3NDEKTSV4RRFFQ69G5FAV"])
@pytest.mark.parametrize("explicit_client", [False, True])
def test_sandbox_from_id_hydration_state(client, servicer, monkeypatch, sandbox_id, explicit_client):
    from_env = mock.AsyncMock(return_value=synchronizer._translate_in(client))
    monkeypatch.setattr("modal.client._Client.from_env", from_env)
    with servicer.intercept() as ctx:
        sb = Sandbox.from_id(sandbox_id, client=client if explicit_client else None)
        assert sb.object_id == sandbox_id
        assert sb._is_hydrated == explicit_client
        if explicit_client:
            assert sb.client is client
        else:
            with pytest.raises(AttributeError, match="client of unhydrated"):
                _ = sb.client
        from_env.assert_not_called()
        assert ctx.calls == []
        assert sb.poll() == 0
        assert sb._is_hydrated
        assert sb.client is client


@pytest.mark.parametrize("sandbox_id", ["sb-nGEijt9WbBMlGrsPH9FOaC", "sb-01ARZ3NDEKTSV4RRFFQ69G5FAV"])
@pytest.mark.parametrize("explicit_client", [False, True])
def test_sandbox_snapshot_rehydrates_client(
    client, container_client, servicer, monkeypatch, sandbox_id, explicit_client
):
    sb = Sandbox.from_id(sandbox_id, client=client)
    monkeypatch.setattr(synchronizer._translate_in(client), "_snapshotted", True)
    from_env = mock.AsyncMock(return_value=synchronizer._translate_in(container_client))
    monkeypatch.setattr("modal.client._Client.from_env", from_env)
    with servicer.intercept() as ctx:
        sb.hydrate(container_client if explicit_client else None)
        assert sb.client is container_client
        sb.hydrate()
        assert sb.client is container_client
        assert ctx.calls == []
    assert from_env.await_count == (0 if explicit_client else 1)


def test_sandbox_from_id_routes_unrecognized_id_to_v2(client, servicer):
    # An ID that matches neither known shape (e.g. a format introduced after
    # this client version) routes to the V2 backend instead of erroring.
    sandbox_id = "sb-01ARZ3NDEKTSV4RRFFQ69G5FAVXY"

    with servicer.intercept() as ctx:
        sb = Sandbox.from_id(sandbox_id, client=client)
        assert ctx.calls == []
        sb.poll()

    assert sb.returncode == 0
    assert ctx.get_requests("SandboxWait") == []
    (wait_req,) = ctx.get_requests("SandboxWaitV2")
    assert wait_req.sandbox_id == sandbox_id


# Two distinct valid V2 (ULID) Sandbox IDs, used to exercise name reservations
# across separate sandboxes.
_V2_SANDBOX_ID = "sb-01ARZ3NDEKTSV4RRFFQ69G5FAV"
_V2_SANDBOX_ID_2 = "sb-01ARZ3NDEKTSV4RRFFQ69G5FBV"


def test_experimental_set_name_rejects_v1(app, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "0")
    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)

    with servicer.intercept() as ctx:
        with pytest.raises(InvalidError, match="only supported for V2 sandboxes"):
            sb._experimental_set_name("my-sandbox")

    assert ctx.get_requests("SandboxSetName") == []


_INVALID_SANDBOX_NAMES = [
    "bad name",  # contains a space
    "a" * 65,  # too long
    "ap-" + "a" * 22,  # collides with the App ID format
    "bad/name",  # disallowed character
]


@pytest.mark.parametrize("name", _INVALID_SANDBOX_NAMES)
def test_sandbox_create_v2_rejects_invalid_name(app, servicer, name):
    with servicer.intercept() as ctx:
        with pytest.raises(InvalidError, match="Invalid Sandbox name"):
            _create_v2_sandbox("sleep", "120", app=app, name=name)

    assert ctx.get_requests("SandboxCreate") == []
    assert ctx.get_requests("SandboxCreateV2") == []


@pytest.mark.parametrize("name", _INVALID_SANDBOX_NAMES)
def test_experimental_set_name_rejects_invalid_name(app, servicer, name):
    sb = _create_v2_sandbox("bash", "-c", "sleep 100", app=app)

    with servicer.intercept() as ctx:
        with pytest.raises(InvalidError, match="Invalid Sandbox name"):
            sb._experimental_set_name(name)

    # Validation happens client-side, so no RPC should be sent.
    assert ctx.get_requests("SandboxSetName") == []


def test_experimental_set_name_twice_conflicts(client, servicer):
    sb = Sandbox.from_id(_V2_SANDBOX_ID, client=client)
    sb._experimental_set_name("first")

    with pytest.raises(ConflictError, match="already has a name"):
        sb._experimental_set_name("second")


def test_experimental_set_name_duplicate_conflicts(client, servicer):
    first = Sandbox.from_id(_V2_SANDBOX_ID, client=client)
    first._experimental_set_name("shared")

    second = Sandbox.from_id(_V2_SANDBOX_ID_2, client=client)
    with pytest.raises(AlreadyExistsError, match="already in use"):
        second._experimental_set_name("shared")


def test_experimental_set_name_then_from_name_roundtrip(client, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1")
    sb = Sandbox.from_id(_V2_SANDBOX_ID, client=client)
    sb._experimental_set_name("round-trip")

    resolved = Sandbox.from_name("my-app", "round-trip", client=client)
    assert resolved.object_id == sb.object_id


def test_sandbox_terminate(app, servicer):
    sb = Sandbox.create("bash", "-c", "sleep 10000", app=app)
    sb.terminate()

    assert sb.returncode != 0


@skip_non_subprocess
@pytest.mark.asyncio
async def test_sandbox_stdin_async(app, servicer, sandbox_subprocess):
    sb = await Sandbox.create.aio("bash", "-c", "while read line; do echo $line; done && exit 13", app=app)

    sb.stdin.write(b"foo\n")
    sb.stdin.write(b"bar\n")

    sb.stdin.write_eof()

    await sb.stdin.drain.aio()

    await sb.wait.aio()

    assert await sb.stdout.read.aio() == "foo\nbar\n"
    assert sb.returncode == 13


@skip_non_subprocess
def test_sandbox_stdin(app, servicer, sandbox_subprocess):
    sb = Sandbox.create("bash", "-c", "while read line; do echo $line; done && exit 13", app=app)

    sb.stdin.write(b"foo\n")
    sb.stdin.write(b"bar\n")

    sb.stdin.write_eof()

    sb.stdin.drain()

    sb.wait()

    assert sb.stdout.read() == "foo\nbar\n"
    assert sb.returncode == 13


@skip_non_subprocess
def test_sandbox_stdin_write_str(app, servicer, sandbox_subprocess):
    sb = Sandbox.create("bash", "-c", "while read line; do echo $line; done && exit 13", app=app)

    sb.stdin.write("foo\n")
    sb.stdin.write("bar\n")

    sb.stdin.write_eof()

    sb.stdin.drain()

    sb.wait()

    assert sb.stdout.read() == "foo\nbar\n"
    assert sb.returncode == 13


@skip_non_subprocess
def test_sandbox_stdin_write_after_terminate(app, servicer, sandbox_subprocess):
    sb = Sandbox.create("bash", "-c", "echo foo", app=app)
    sb.wait()
    with pytest.raises(ValueError):
        sb.stdin.write(b"foo")
        sb.stdin.drain()


@skip_non_subprocess
def test_sandbox_stdin_write_after_eof(app, servicer, sandbox_subprocess):
    sb = Sandbox.create(app=app)
    sb.stdin.write_eof()
    with pytest.raises(ValueError):
        sb.stdin.write(b"foo")
    sb.terminate()


@skip_non_subprocess
def test_sandbox_stdout(app, servicer, sandbox_subprocess):
    """Test that reads from sandboxes are fully line-buffered, i.e.,
    that we don't read partial lines or multiple lines at once."""

    # normal sequence of reads
    sb = Sandbox.create("bash", "-c", "for i in $(seq 1 3); do echo foo $i; done", app=app)
    out = []
    for line in sb.stdout:
        out.append(line)
    assert out == ["foo 1\n", "foo 2\n", "foo 3\n"]

    # multiple newlines
    sb = Sandbox.create("bash", "-c", "echo 'foo 1\nfoo 2\nfoo 3'", app=app)
    out = []
    for line in sb.stdout:
        out.append(line)
    assert out == ["foo 1\n", "foo 2\n", "foo 3\n"]

    # partial lines
    sb = Sandbox.create("sleep", "infinity", app=app)
    cp = sb.exec("bash", "-c", "while read line; do echo $line; done")

    cp.stdin.write(b"foo 1\n")
    cp.stdin.write(b"foo 2")
    cp.stdin.write(b"foo 3\n")
    cp.stdin.write_eof()
    cp.stdin.drain()

    assert cp.stdout.read() == "foo 1\nfoo 2foo 3\n"


@skip_non_subprocess
def test_sandbox_stdout_read_resumes_after_failure(app, servicer, sandbox_subprocess):
    """A read() retried after a stream failure resumes from the last delivered
    byte instead of returning empty or replaying output from the start."""
    sb = Sandbox.create("bash", "-c", "echo hello && echo world", app=app)
    sb.wait()

    async def flaky_stdio_read(router_self, stream):
        request = await stream.recv_message()
        await stream.send_message(sr_pb2.SandboxStdioReadV2Response(data=b"hello\n", starting_offset=request.offset))
        raise GRPCError(Status.INVALID_ARGUMENT, "injected stream failure")

    with servicer.task_command_router.intercept() as tcr_ctx:
        tcr_ctx.set_responder("SandboxStdioReadV2", flaky_stdio_read)
        with pytest.raises(InvalidError, match="injected stream failure"):
            sb.stdout.read()

    assert sb.stdout.read() == "world\n"


@skip_non_subprocess
def test_sandbox_stdout_next(app, servicer, sandbox_subprocess):
    """Test that we can iterate on a StreamReader directly, without a call to __aiter__()."""

    # normal sequence of reads
    sb = Sandbox.create("bash", "-c", "for i in $(seq 1 3); do echo foo $i; done", app=app)
    line = next(sb.stdout)
    assert line == "foo 1\n"
    line = next(sb.stdout)
    assert line == "foo 2\n"
    line = next(sb.stdout)
    assert line == "foo 3\n"


@skip_non_subprocess
@pytest.mark.asyncio
async def test_sandbox_async_for(app, servicer, sandbox_subprocess):
    sb = await Sandbox.create.aio("bash", "-c", "echo hello && echo world && echo bye >&2", app=app)

    out = ""

    async for message in sb.stdout:
        out += message
    assert out == "hello\nworld\n"

    # test streaming stdout a second time
    out2 = ""
    async for message in sb.stdout:
        out2 += message
    assert out2 == ""

    err = ""
    async for message in sb.stderr:
        err += message

    assert err == "bye\n"

    # test reading after receiving EOF
    assert await sb.stdout.read.aio() == ""
    assert await sb.stderr.read.aio() == ""


@skip_non_subprocess
def test_sandbox_exec_stdout_bytes_mode(app, servicer):
    """Test that the stream reader works in bytes mode."""

    sb = Sandbox.create(app=app)

    p = sb.exec("echo", "foo", text=False)
    assert p.stdout.read() == b"foo\n"

    p = sb.exec("echo", "foo", text=False)
    for line in p.stdout:
        assert line == b"foo\n"


@skip_non_subprocess
def test_app_sandbox(client, servicer, sandbox_subprocess):
    image = Image.debian_slim().pip_install("xyz").add_local_file(__file__, remote_path="/xyz")
    secret = Secret.from_dict({"FOO": "bar"})

    with pytest.raises(InvalidError, match="require an App"):
        Sandbox.create("bash", "-c", "echo bye >&2 && echo hi", image=image, secrets=[secret])

    app = App()
    with app.run(client=client):
        # Create sandbox
        sb = Sandbox.create("bash", "-c", "echo bye >&2 && echo hi", image=image, secrets=[secret], app=app)
        sb.wait()
        assert sb.stderr.read() == "bye\n"
        assert sb.stdout.read() == "hi\n"


@pytest.mark.asyncio
async def test_container_process_recovery_with_expired_router_access(app, client, servicer):
    sandbox = await Sandbox.create.aio(app=app)
    resumed = Sandbox.from_id(sandbox.object_id, client=client)
    try:
        with servicer.intercept() as ctx, servicer.task_command_router.intercept() as router:
            ctx.add_response(
                "SandboxGetCommandRouterAccess", GRPCError(Status.FAILED_PRECONDITION, "sandbox has already finished")
            )
            with pytest.raises(NotFoundError, match="not found in this Sandbox or has expired"):
                await resumed.processes.get.aio(f"ex-{uuid.uuid4()}")
            assert len(ctx.get_requests("SandboxGetCommandRouterAccess")) == 1
            assert not router.get_requests("TaskExecStdinStatus")
    finally:
        await resumed.detach.aio()
        await sandbox.detach.aio()


@skip_non_subprocess
def test_container_process_recovery(app, client, servicer):
    sandbox = Sandbox.create(app=app)
    process = sandbox.exec("bash", "-c", "printf started:; cat; exit 7")
    process.stdin.write("first ")
    process.stdin.drain()

    resumed = Sandbox.from_id(sandbox.object_id, client=client)
    assert re.fullmatch(r"ex-[0-9a-f]{32}", process.object_id)
    router = servicer.task_command_router
    with router.intercept() as ctx:
        recovered = resumed.processes.get(process.object_id, text=False)
        assert recovered.object_id == process.object_id
        recovered.stdin.write("second")
        recovered.stdin.write_eof()
        recovered.stdin.drain()
        assert not ctx.get_requests("TaskExecStart")
        (status,) = ctx.get_requests("TaskExecStdinStatus")
        (write,) = ctx.get_requests("TaskExecStdinWrite")
        assert write.offset == len(b"first ")
    assert recovered.stdout.read() == b"started:first second"
    assert recovered.wait() == 7

    closed = sandbox.processes.get(process.object_id)
    with pytest.raises(ValueError, match=r"^Stdin is closed\. Cannot write to it\.$"):
        closed.stdin.write("ignored")
    with router.intercept() as ctx:
        closed.stdin.drain()
        (eof,) = ctx.get_requests("TaskExecStdinWrite")
        assert eof.offset == len(b"first second")
        assert eof.data == b""
        assert eof.eof
    assert closed.wait() == 7

    with pytest.raises(InvalidError, match=r"^Expected an object ID starting with 'ex-'\.$"):
        sandbox.processes.get("my-process")
    with pytest.raises(TypeError):
        sandbox.processes.get(process_id=process.object_id)  # type: ignore[call-overload]
    with pytest.raises(InvalidError, match="^Invalid container process object ID$"):
        sandbox.processes.get("ex-")
    with pytest.raises(NotFoundError, match="not found in this Sandbox or has expired"):
        sandbox.processes.get(f"ex-{uuid.uuid4()}")
    other = Sandbox.from_id(sandbox.object_id, client=client)
    with servicer.intercept() as ctx:
        ctx.add_response("SandboxGetTaskIdV2", api_pb2.SandboxGetTaskIdResponse(task_id="ta-other"))
        with pytest.raises(NotFoundError, match="not found in this Sandbox or has expired"):
            other.processes.get(process.object_id)
    del router._task_state(status.task_id).procs[process.object_id.removeprefix("ex-")]
    with pytest.raises(NotFoundError, match="not found in this Sandbox or has expired"):
        sandbox.processes.get(process.object_id)
    other.detach()
    resumed.detach()
    processes = sandbox.processes
    sandbox.detach()
    with pytest.raises(modal.exception.ClientClosed):
        processes.get(process.object_id)


@skip_non_subprocess
def test_seek_recovered_exec_output(app, client, servicer):
    sandbox = Sandbox.create(app=app)
    process = sandbox.exec("true")

    async def read_output(_servicer, stream):
        request = await stream.recv_message()
        chunks = (b"prefix", "😀".encode())
        offset = request.offset
        for chunk in chunks:
            if offset < len(chunk):
                await stream.send_message(sr_pb2.TaskExecStdioReadResponse(data=chunk[offset:]))
            offset = max(0, offset - len(chunk))

    with servicer.task_command_router.intercept() as ctx:
        ctx.set_responder("TaskExecStdioRead", read_output)
        reader = iter(process.stdout)
        assert next(reader) == "prefix"
        offset = process.stdout.tell()
        reader.close()
        resumed = Sandbox.from_id(sandbox.object_id, client=client)
        recovered = resumed.processes.get(process.object_id)
        recovered.stdout.seek(offset)
        assert recovered.stdout.read() == "😀"
        assert recovered.stdout.tell() == 10
        assert [req.offset for req in ctx.get_requests("TaskExecStdioRead")] == [0, 6]
        resumed.detach()


@skip_non_subprocess
def test_sandbox_exec(app, servicer):
    sb = Sandbox.create("sleep", "infinity", app=app)

    cp = sb.exec("bash", "-c", "while read line; do echo $line; done")
    # Accept either wrapper repr or impl repr depending on backend
    s = str(cp)
    assert s.startswith("ContainerProcess(object_id=")

    cp.stdin.write(b"foo\n")
    cp.stdin.write(b"bar\n")
    cp.stdin.write_eof()
    cp.stdin.drain()

    assert cp.stdout.read() == "foo\nbar\n"


@skip_non_subprocess
def test_sandbox_exec_wait(app, servicer):
    sb = Sandbox.create("sleep", "infinity", app=app)

    cp = sb.exec("bash", "-c", "sleep 0.5 && exit 42")

    assert cp.poll() is None

    t0 = time.time()
    assert cp.wait() == 42
    assert time.time() - t0 > 0.2

    assert cp.poll() == 42


@skip_non_subprocess
def test_sandbox_exec_server_warning(app, servicer):
    modal._traceback._server_warning_registry.clear()
    servicer.task_command_router.exec_poll_warnings = ["the command router has something to say"]
    sb = Sandbox.create("sleep", "infinity", app=app)
    cp = sb.exec("true")

    with pytest.warns(modal.exception.ServerWarning, match="something to say"):
        cp.poll()
    cp.wait()


@skip_non_subprocess
def test_sandbox_exec_wait_timeout(app, servicer):
    sb = Sandbox.create("sleep", "infinity", app=app)

    cp = sb.exec("sleep", "999", timeout=1)
    t0 = time.monotonic()
    assert cp.wait() == -1
    assert 0.8 < time.monotonic() - t0 <= 1.2


@skip_non_subprocess
def test_sandbox_exec_poll_timeout(app, servicer):
    sb = Sandbox.create("sleep", "infinity", app=app)

    cp = sb.exec("sleep", "999", timeout=1)
    assert not cp.poll()
    time.sleep(1.2)
    assert cp.poll() == -1


@skip_non_subprocess
def test_sandbox_exec_output_timeout(app, servicer):
    sb = Sandbox.create("sleep", "infinity", app=app)

    t1 = time.monotonic()
    cp = sb.exec("sh", "-c", "echo hi; sleep 999", timeout=1)
    assert cp.stdout.read() == "hi\n"
    assert 1 < time.monotonic() - t1 < 2.0
    assert cp.wait() == -1


@skip_non_subprocess
def test_sandbox_exec_output_double_read(app, servicer):
    sb = Sandbox.create("sleep", "infinity", app=app)

    cp = sb.exec("sh", "-c", "echo hi")
    assert cp.stdout.read() == "hi\n"
    assert cp.stdout.read() == ""
    assert cp.wait() == 0


def test_sandbox_create_and_exec_with_bad_args(app, servicer):
    too_big = 130_000
    single_arg_size = too_big // 10
    too_big_args = ["a" * single_arg_size for _ in range(10)]
    with pytest.raises(InvalidError):
        Sandbox.create(*too_big_args, app=app)

    sb = Sandbox.create("sleep", "infinity", app=app)
    with pytest.raises(InvalidError):
        sb.exec("echo", 1)  # type: ignore

    with pytest.raises(InvalidError):
        sb.exec(*too_big_args)


def test_sandbox_drive_letter_workdir(app, servicer):
    workdir = r"C:\work"
    sb = Sandbox.create(app=app, workdir=workdir)
    assert servicer.sandbox_defs[0].workdir == workdir
    with pytest.raises(InvalidError, match="workdir must be an absolute path"):
        sb.exec("echo", "hi", workdir="C:relative")


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (r"C:\modal\vol", "C:/modal/vol" if os.name == "nt" else r"C:\modal\vol"),
        ("C:/data", "C:/data"),
        ("V:\\", "V:/" if os.name == "nt" else "V:\\"),
        ("W:", "W:"),
        (r"\data\child", "/data/child" if os.name == "nt" else r"\data\child"),
        ("/extra", "/extra"),
        ("/root", "/root"),
        ("/tmp", "/tmp"),
    ],
)
def test_sandbox_mount_paths_deferred_to_server(app, servicer, path, expected):
    volume = Volume.from_name("my-volume", create_if_missing=True)
    bucket = modal.CloudBucketMount(bucket_name="my-bucket")
    Sandbox.create(app=app, volumes={path: volume, "S:": bucket})
    definition = servicer.sandbox_defs[0]
    assert [mount.mount_path for mount in definition.volume_mounts] == [expected]
    assert [mount.mount_path for mount in definition.cloud_bucket_mounts] == ["S:"]


@pytest.mark.parametrize(("path", "expected"), [("/data/", "/data"), ("/data//x", "/data/x"), ("/./data", "/data")])
def test_sandbox_mount_paths_collapse_redundant_separators(app, servicer, path, expected):
    volume = Volume.from_name("my-volume", create_if_missing=True)
    Sandbox.create(app=app, volumes={path: volume})
    definition = servicer.sandbox_defs[0]
    assert [mount.mount_path for mount in definition.volume_mounts] == [expected]


@skip_non_subprocess
def test_sandbox_on_app_lookup(client, servicer, sandbox_subprocess):
    app = App.lookup("my-app", create_if_missing=True, client=client)
    sb = Sandbox.create("echo", "hi", app=app)
    sb.wait()
    assert sb.stdout.read() == "hi\n"
    assert servicer.sandbox_app_id == app.app_id


def test_sandbox_list_env(app, client, servicer):
    sb = Sandbox.create("bash", "-c", "sleep 10000", app=app)
    with pytest.warns(DeprecationError, match="without an `app_id`"):
        assert len(list(Sandbox.list(client=client))) == 1
    sb.terminate()
    sb.wait(raise_on_termination=False)
    with pytest.warns(DeprecationError, match="without an `app_id`"):
        assert not list(Sandbox.list(client=client))


def test_sandbox_list_app(client, servicer):
    image = Image.debian_slim().pip_install("xyz").add_local_file(__file__, "/xyz")
    secret = Secret.from_dict({"FOO": "bar"})

    app = App()

    with app.run(client=client):
        # Create sandbox
        sb = Sandbox.create("bash", "-c", "sleep 10000", image=image, secrets=[secret], app=app)
        (listed_sandbox,) = list(Sandbox.list(app_id=app.app_id, client=client))
        assert synchronizer._translate_in(listed_sandbox)._impl.app_id == app.app_id
        sb.terminate()
        sb.wait(raise_on_termination=False)
        assert not list(Sandbox.list(app_id=app.app_id, client=client))


def test_sandbox_list_tags(app, client, servicer):
    sb = Sandbox.create("bash", "-c", "sleep 10000", app=app)
    assert sb.get_tags() == {}
    sb.set_tags({"foo": "bar", "baz": "qux"})
    assert sb.get_tags() == {"foo": "bar", "baz": "qux"}

    with pytest.warns(DeprecationError, match="without an `app_id`"):
        assert len(list(Sandbox.list(tags={"foo": "bar"}, client=client))) == 1
        assert not list(Sandbox.list(tags={"foo": "notbar"}, client=client))
    sb.terminate()
    sb.wait(raise_on_termination=False)
    with pytest.warns(DeprecationError, match="without an `app_id`"):
        assert not list(Sandbox.list(tags={"baz": "qux"}, client=client))


@pytest.mark.parametrize("app_id", [None, ""])
def test_sandbox_experimental_list_environment_scoped(app_id, client, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1")
    # Without an app_id (None or ""), the V2 list scans the current
    # environment and emits a soft deprecation warning steering callers toward
    # app_id. pytest.warns records the warning (the suite otherwise treats
    # DeprecationError as an error) and lets the call proceed, so we can also
    # assert it returns results.
    app = App()
    with app.run(client=client):
        sb = Sandbox.create("bash", "-c", "sleep 10000", app=app)
        with pytest.warns(DeprecationError, match="without an `app_id`"):
            listed = [s.object_id for s in Sandbox.list(app_id=app_id, client=client)]
        assert sb.object_id in listed


def test_sandbox_experimental_list_app(client, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1")
    image = Image.debian_slim().pip_install("xyz").add_local_file(__file__, "/xyz")
    secret = Secret.from_dict({"FOO": "bar"})

    app = App()

    with app.run(client=client):
        sb = Sandbox.create("bash", "-c", "sleep 10000", image=image, secrets=[secret], app=app)
        (listed_sandbox,) = list(Sandbox.list(app_id=app.app_id, client=client))
        assert synchronizer._translate_in(listed_sandbox)._impl.app_id == app.app_id
        sb.terminate()
        sb.wait(raise_on_termination=False)
        assert not list(Sandbox.list(app_id=app.app_id, client=client))


def test_sandbox_experimental_list_tags(client, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1")
    app = App()
    with app.run(client=client):
        sb = _create_v2_sandbox("bash", "-c", "sleep 10000", app=app)
        sb.set_tags({"env": "prod", "team": "infra"})

        def experimental_list(tags):
            return [s.object_id for s in Sandbox.list(app_id=app.app_id, tags=tags, client=client)]

        assert experimental_list({"env": "prod"}) == [sb.object_id]
        assert experimental_list({"env": "prod", "team": "infra"}) == [sb.object_id]
        assert experimental_list({"env": "staging"}) == []


def test_sandbox_experimental_list_routes_mirrored_v1_sandbox_to_v1(client, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1")
    # V1 sandboxes are mirrored into the V2 store during the V1->V2 migration,
    # so SandboxListV2 can return V1 sandboxes; their handles must route to the
    # V1 RPCs based on the ID shape.
    v1_sandbox_id = "sb-nGEijt9WbBMlGrsPH9FOaC"
    servicer.sandbox_app_id = "ap-list-mirrored"
    servicer.sandbox_tags[v1_sandbox_id] = {}

    with servicer.intercept() as ctx:
        (sb,) = list(Sandbox.list(app_id="ap-list-mirrored", client=client))
        sb.terminate()

    assert sb.object_id == v1_sandbox_id
    (terminate_req,) = ctx.get_requests("SandboxTerminate")
    assert terminate_req.sandbox_id == v1_sandbox_id
    assert ctx.get_requests("SandboxTerminateV2") == []


def test_sandbox_experimental_from_name_routes_mirrored_v1_sandbox_to_v1(client, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1")
    # Same as above: the V2 backend may resolve a mirrored V1 sandbox by name.
    v1_sandbox_id = "sb-nGEijt9WbBMlGrsPH9FOaC"
    servicer.sandbox_names[v1_sandbox_id] = "mirrored-v1"

    with servicer.intercept() as ctx:
        sb = Sandbox.from_name("my-app", "mirrored-v1", client=client)
        sb.terminate()

    assert sb.object_id == v1_sandbox_id
    (terminate_req,) = ctx.get_requests("SandboxTerminate")
    assert terminate_req.sandbox_id == v1_sandbox_id
    assert ctx.get_requests("SandboxTerminateV2") == []


def test_sandbox_create_env_flag_routes_to_v2(app, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1")

    with servicer.intercept() as ctx:
        sb = Sandbox.create("echo", "hi", app=app)

    assert _get_sandbox_version(sb.object_id) == SandboxVersion.V2
    assert ctx.get_requests("SandboxCreate") == []
    (req,) = ctx.get_requests("SandboxCreateV2")
    assert list(req.definition.entrypoint_args) == ["echo", "hi"]


def test_sandbox_create_env_flag_false_stays_v1(app, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "false")

    with servicer.intercept() as ctx:
        sb = Sandbox.create("echo", "hi", app=app)

    assert _get_sandbox_version(sb.object_id) == SandboxVersion.V1
    assert ctx.get_requests("SandboxCreateV2") == []
    assert len(ctx.get_requests("SandboxCreate")) == 1


def test_sandbox_create_env_flag_gpu_stays_v1(app, servicer, monkeypatch):
    # GPUs have no V2 equivalent, so the call stays on V1 even with the flag set.
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1")

    with servicer.intercept() as ctx:
        sb = Sandbox.create("echo", "hi", app=app, gpu="A10G")

    assert _get_sandbox_version(sb.object_id) == SandboxVersion.V1
    assert ctx.get_requests("SandboxCreateV2") == []
    assert len(ctx.get_requests("SandboxCreate")) == 1


def test_sandbox_create_env_flag_placement_uses_v2(app, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1")

    with servicer.intercept() as ctx:
        sb_cloud = Sandbox.create("echo", "hi", app=app, cloud="aws")
        sb_region = Sandbox.create("echo", "hi", app=app, region="us-east-1")

    assert _get_sandbox_version(sb_cloud.object_id) == SandboxVersion.V2
    assert _get_sandbox_version(sb_region.object_id) == SandboxVersion.V2
    assert ctx.get_requests("SandboxCreate") == []
    cloud_req, region_req = ctx.get_requests("SandboxCreateV2")
    assert cloud_req.definition.cloud_provider_str == "aws"
    assert region_req.definition.scheduler_placement.regions == ["us-east-1"]


def test_sandbox_from_name_env_flag_resolves_v2(client, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1")
    servicer.sandbox_names[_V2_SANDBOX_ID] = "my-sandbox"

    with servicer.intercept() as ctx:
        sb = Sandbox.from_name("my-app", "my-sandbox", client=client)

    assert sb.object_id == _V2_SANDBOX_ID
    assert len(ctx.get_requests("SandboxGetByName")) == 1
    assert ctx.get_requests("SandboxGetFromName") == []


def test_sandbox_from_name_env_flag_falls_back_to_v1(client, servicer, monkeypatch):
    # A name unknown to the V2 backend falls back to the V1 lookup rather than raising.
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1")

    with servicer.intercept() as ctx:
        sb = Sandbox.from_name("my-app", "not-on-v2", client=client)

    assert sb.object_id == "sb-nGEijt9WbBMlGrsPH9FOaC"
    assert len(ctx.get_requests("SandboxGetByName")) == 1
    assert len(ctx.get_requests("SandboxGetFromName")) == 1


def test_sandbox_from_name_raises_for_an_unknown_kind_of_sandbox(client, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1")

    with servicer.intercept() as ctx:
        ctx.add_response("SandboxGetByName", api_pb2.SandboxGetByNameResponse(sandbox=api_pb2.SandboxEntry()))
        with pytest.raises(modal.exception.ExecutionError, match="Upgrade the Modal client"):
            Sandbox.from_name("my-app", "my-sandbox", client=client)

    assert ctx.get_requests("SandboxGetFromName") == []


def test_sandbox_from_name_include_terminated(client, servicer, monkeypatch):
    # Even when V2 routing is off, a terminated lookup goes through the V2 RPC.
    monkeypatch.setenv("MODAL_SANDBOX_V2", "0")
    servicer.sandbox_names[_V2_SANDBOX_ID] = "my-sandbox"

    with servicer.intercept() as ctx:
        Sandbox.from_name("my-app", "my-sandbox", client=client)
        Sandbox.from_name("my-app", "my-sandbox", include_terminated=True, client=client)

    (default_req,) = ctx.get_requests("SandboxGetFromName")
    assert not default_req.include_terminated
    (terminated_req,) = ctx.get_requests("SandboxGetByName")
    assert terminated_req.include_terminated

    # A terminated lookup never falls back to the default lookup.
    with servicer.intercept() as ctx:
        with pytest.raises(modal.exception.NotFoundError):
            Sandbox.from_name("my-app", "no-such-sandbox", include_terminated=True, client=client)

    assert len(ctx.get_requests("SandboxGetByName")) == 1
    assert ctx.get_requests("SandboxGetFromName") == []


def test_sandbox_list_env_flag_app_routes_to_list_page(client, servicer, monkeypatch):
    app = App()
    with app.run(client=client):
        sb = Sandbox.create("bash", "-c", "sleep 10000", app=app)
        monkeypatch.setenv("MODAL_SANDBOX_V2", "1")
        with servicer.intercept() as ctx:
            listed = [s.object_id for s in Sandbox.list(app_id=app.app_id, client=client)]

    assert sb.object_id in listed
    (request,) = ctx.get_requests("SandboxListPage")
    assert request.app_id == app.app_id
    assert request.page_token == ""
    assert ctx.get_requests("SandboxListV2") == []
    assert ctx.get_requests("SandboxList") == []


def test_sandbox_list_env_flag_env_wide_warns_and_routes_to_v2(client, servicer, monkeypatch):
    app = App()
    with app.run(client=client):
        sb = Sandbox.create("bash", "-c", "sleep 10000", app=app)
        monkeypatch.setenv("MODAL_SANDBOX_V2", "1")
        with servicer.intercept() as ctx:
            with pytest.warns(DeprecationError, match="without an `app_id`") as record:
                listed = [s.object_id for s in Sandbox.list(client=client)]

    assert sb.object_id in listed
    assert len(ctx.get_requests("SandboxListV2")) >= 1
    assert ctx.get_requests("SandboxList") == []
    assert ctx.get_requests("SandboxListPage") == []
    assert "modal.Sandbox.list" in str(record[0].message)


def test_sandbox_list_env_flag_false_stays_v1(client, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "false")
    app = App()
    with app.run(client=client):
        sb = Sandbox.create("bash", "-c", "sleep 10000", app=app)
        with servicer.intercept() as ctx:
            listed = [s.object_id for s in Sandbox.list(app_id=app.app_id, client=client)]

    assert sb.object_id in listed
    assert len(ctx.get_requests("SandboxList")) >= 1
    assert ctx.get_requests("SandboxListV2") == []
    assert ctx.get_requests("SandboxListPage") == []


def test_sandbox_create_with_tags(app, client, servicer):
    tags = {"env": "prod", "team": "core"}
    with servicer.intercept() as ctx:
        sb = Sandbox.create("bash", "-c", "sleep 10000", app=app, tags=tags)

    request: api_pb2.SandboxCreateV2Request = ctx.pop_request("SandboxCreateV2")
    assert {tag.tag_name: tag.tag_value for tag in request.tags} == tags

    assert sb.get_tags() == tags
    sb.terminate()


def test_sandbox_stats(app, client, servicer):
    sb = Sandbox.create("bash", "-c", "sleep 10000", app=app)
    # No usage yet is distinguishable from a free Sandbox.
    empty = sb._experimental_stats()
    assert empty.cost is None
    assert empty.cost_by_resource == {}
    assert empty.duration == timedelta(0)
    assert empty.percentile_stats == {}

    def distribution(unit: str, *values: float) -> api_pb2.StatsPercentileDistribution:
        return api_pb2.StatsPercentileDistribution(
            unit=unit,
            percentiles=[
                api_pb2.StatsPercentile(percentile_basis_points=bps, value=value)
                for bps, value in zip((5000, 9000, 9900), values)
            ],
        )

    since = datetime(2026, 1, 1, 12, tzinfo=UTC)
    until = since + timedelta(hours=1)
    response = api_pb2.SandboxGetStatsResponse(
        cost="0.12500000",
        cost_by_resource={"CPU": "0.10000000", "Memory": "0.02500000"},
        num_datapoints=360,
        percentile_stats={
            "CPU Usage (cores)": distribution("cores", 0.5, 1.0, 1.25),
            "Memory Usage (GiB)": distribution("GiB", 1.5, 1.75, 2.0),
        },
        duration_hours=0.5,
        billed_cpu_core_seconds=1800.0,
        billed_memory_gib_seconds=3600.0,
    )
    response.since.FromDatetime(since)
    response.until.FromDatetime(until)
    servicer.sandbox_get_stats[sb.object_id] = response
    with servicer.intercept() as ctx:
        stats = sb._experimental_stats()
    request = ctx.pop_request("SandboxGetStats")
    assert request.sandbox_id == sb.object_id
    assert not request.HasField("since") and not request.HasField("until")
    assert stats == SandboxStats(
        since=since,
        until=until,
        duration=timedelta(minutes=30),
        percentile_stats={
            "CPU Usage (cores)": StatsPercentileDistribution(
                unit="cores",
                percentiles=[
                    StatsPercentile(percentile=50.0, value=0.5),
                    StatsPercentile(percentile=90.0, value=1.0),
                    StatsPercentile(percentile=99.0, value=1.25),
                ],
            ),
            "Memory Usage (GiB)": StatsPercentileDistribution(
                unit="GiB",
                percentiles=[
                    StatsPercentile(percentile=50.0, value=1.5),
                    StatsPercentile(percentile=90.0, value=1.75),
                    StatsPercentile(percentile=99.0, value=2.0),
                ],
            ),
        },
        cost=Decimal("0.125"),
        cost_by_resource={"CPU": Decimal("0.1"), "Memory": Decimal("0.025")},
        billed_cpu_core_seconds=1800.0,
        billed_memory_gib_seconds=3600.0,
    )
    sb.terminate()


def test_sandbox_stats_time_range(app, client, servicer):
    sb = Sandbox.create("bash", "-c", "sleep 10000", app=app)
    since = datetime(2026, 1, 1, 12, tzinfo=UTC)
    until = datetime(2026, 1, 1, 9, tzinfo=timezone(timedelta(hours=-5)))  # 14:00 UTC
    with servicer.intercept() as ctx:
        sb._experimental_stats(since=since.astimezone().replace(tzinfo=None), until=until)
    request = ctx.pop_request("SandboxGetStats")
    assert request.since.ToDatetime(tzinfo=UTC) == since
    assert request.until.ToDatetime(tzinfo=UTC) == datetime(2026, 1, 1, 14, tzinfo=UTC)

    with servicer.intercept() as ctx:
        with pytest.raises(InvalidError, match="`since` must be before `until`"):
            sb._experimental_stats(since=until, until=since)
    assert ctx.get_requests("SandboxGetStats") == []
    sb.terminate()


def test_sandbox_stats_after_detach(app, client, servicer):
    sb = Sandbox.create("bash", "-c", "sleep 10000", app=app)
    servicer.sandbox_get_stats[sb.object_id] = api_pb2.SandboxGetStatsResponse(cost="0.25000000")
    sb.terminate()
    sb.detach()
    assert sb._experimental_stats().cost == Decimal("0.25")


@pytest.mark.parametrize("sandbox_v2", [False, True], ids=["v1", "v2"])
def test_sandbox_status(app, servicer, monkeypatch, sandbox_v2):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1" if sandbox_v2 else "0")
    sb = Sandbox.create("sleep", "infinity", app=app)

    status = sb.status()
    assert status.state == SandboxState.READY
    assert status.state.value == "ready"
    assert status.state_name == "ready"
    assert status.is_running
    assert status.termination_reason is None
    assert status.termination_reason_name is None
    assert status.terminated_with_error is None
    assert status.since == datetime(2023, 11, 14, 22, 13, 20, tzinfo=UTC)

    sb.terminate()
    status = sb.status()
    assert status.state == SandboxState.TERMINATED
    assert status.state_name == "terminated"
    assert not status.is_running
    assert status.termination_reason == SandboxTerminationReason.USER_TERMINATED
    assert status.termination_reason.value == "user_terminated"
    assert status.termination_reason_name == "user_terminated"
    assert status.terminated_with_error is False

    # A terminal status never changes, so it isn't requested again.
    with servicer.intercept() as ctx:
        assert sb.status() == status
    assert ctx.get_requests("SandboxGetStatus") == []


def test_sandbox_status_after_detach(app, servicer):
    sb = Sandbox.create("sleep", "infinity", app=app)
    sb.detach()
    assert sb.status().state == SandboxState.READY


def test_sandbox_status_terminated_with_error(app, servicer):
    sb = Sandbox.create("sleep", "infinity", app=app)
    finished = Timestamp(seconds=1_700_000_100)
    status_proto = api_pb2.SandboxStatus(
        state=api_pb2.SandboxStatus.STATE_TERMINATED,
        state_str="terminated",
        termination_reason=api_pb2.SandboxStatus.TERMINATION_REASON_FAILED,
        termination_reason_str="failed",
        exit_code=3,
        message="boom",
        since=finished,
        terminated_with_error=True,
    )
    with servicer.intercept() as ctx:
        ctx.add_response("SandboxGetStatus", api_pb2.SandboxGetStatusResponse(status=status_proto))
        status = sb.status()

    assert status.termination_reason == SandboxTerminationReason.FAILED
    assert status.exit_code == 3
    assert status.message == "boom"
    assert status.since == datetime(2023, 11, 14, 22, 15, tzinfo=UTC)
    assert status.deadline is None
    assert status.terminated_with_error is True


def test_sandbox_status_terminating(app, servicer):
    sb = Sandbox.create("sleep", "infinity", app=app)
    status_proto = api_pb2.SandboxStatus(
        state=api_pb2.SandboxStatus.STATE_TERMINATING,
        state_str="terminating",
        since=Timestamp(seconds=1_700_000_000),
        deadline=Timestamp(seconds=1_700_000_030),
        is_running=True,
    )
    with servicer.intercept() as ctx:
        ctx.add_response("SandboxGetStatus", api_pb2.SandboxGetStatusResponse(status=status_proto))
        status = sb.status()

    assert status.state == SandboxState.TERMINATING
    # The reason a Sandbox is terminating may not be reported yet.
    assert status.termination_reason == SandboxTerminationReason.UNKNOWN
    assert status.termination_reason_name == "unknown"
    assert status.deadline == datetime(2023, 11, 14, 22, 13, 50, tzinfo=UTC)
    assert status.exit_code is None
    assert status.terminated_with_error is None


def test_sandbox_status_terminated_for_unknown_reason(app, servicer):
    sb = Sandbox.create("sleep", "infinity", app=app)
    status_proto = api_pb2.SandboxStatus(
        state=api_pb2.SandboxStatus.STATE_TERMINATED,
        state_str="terminated",
        termination_reason=api_pb2.SandboxStatus.TERMINATION_REASON_UNSPECIFIED,
        since=Timestamp(seconds=1_700_000_000),
        terminated_with_error=True,
    )
    with servicer.intercept() as ctx:
        ctx.add_response("SandboxGetStatus", api_pb2.SandboxGetStatusResponse(status=status_proto))
        status = sb.status()

    assert status.termination_reason == SandboxTerminationReason.UNKNOWN
    assert status.termination_reason_name == "unknown"
    assert "termination_reason='unknown'" in repr(status)


# Enum values a later version of the API may add, which this client doesn't know.
_NEWER_STATE = api_pb2.SandboxStatus.State.ValueType(1000)
_NEWER_REASON = api_pb2.SandboxStatus.TerminationReason.ValueType(1000)


@pytest.mark.parametrize(
    "state_fallbacks, reason_fallbacks, expected_state, expected_reason, expected_reason_name",
    [
        (
            [_NEWER_STATE + 1, api_pb2.SandboxStatus.STATE_TERMINATED],
            [api_pb2.SandboxStatus.TERMINATION_REASON_PREEMPTED],
            SandboxState.TERMINATED,
            SandboxTerminationReason.PREEMPTED,
            "evicted",
        ),
        (
            [api_pb2.SandboxStatus.STATE_TERMINATED],
            [],
            SandboxState.TERMINATED,
            SandboxTerminationReason.UNKNOWN,
            "evicted",
        ),
        # A termination reason is only reported for a state known to be terminating or terminated.
        ([], [], SandboxState.UNKNOWN, None, None),
    ],
    ids=["known-fallbacks", "no-known-reason-fallback", "no-known-state-fallback"],
)
def test_sandbox_status_values_newer_than_client(
    app, servicer, state_fallbacks, reason_fallbacks, expected_state, expected_reason, expected_reason_name
):
    sb = Sandbox.create("sleep", "infinity", app=app)
    status_proto = api_pb2.SandboxStatus(
        state=_NEWER_STATE,
        state_str="hibernated",
        state_fallbacks=state_fallbacks,
        termination_reason=_NEWER_REASON,
        termination_reason_str="evicted",
        termination_reason_fallbacks=reason_fallbacks,
        since=Timestamp(seconds=1_700_000_000),
        terminated_with_error=True,
    )
    with servicer.intercept() as ctx:
        ctx.add_response("SandboxGetStatus", api_pb2.SandboxGetStatusResponse(status=status_proto))
        status = sb.status()

    assert status.state == expected_state
    assert status.termination_reason == expected_reason
    # The names hold the values as reported, so they can be displayed even if they're unknown.
    assert status.state_name == "hibernated"
    assert status.termination_reason_name == expected_reason_name
    assert "state='hibernated'" in repr(status)
    assert f"termination_reason={expected_reason_name!r}" in repr(status)
    assert status.terminated_with_error is True


def test_experimental_sandbox_stats(client, servicer):
    app = App()
    with app.run(client=client):
        sb = _create_v2_sandbox("bash", "-c", "sleep 10000", app=app)
        servicer.sandbox_get_stats[sb.object_id] = api_pb2.SandboxGetStatsResponse(
            cost="0.50000000", cost_by_resource={"H100": "0.50000000"}
        )
        stats = sb._experimental_stats()
        assert stats.cost == Decimal("0.5")
        assert stats.cost_by_resource == {"H100": Decimal("0.5")}
        sb.terminate()


def test_experimental_sandbox_get_set_tags(client, servicer):
    app = App()
    with app.run(client=client):
        sb = _create_v2_sandbox("bash", "-c", "sleep 10000", app=app)
        assert sb.get_tags() == {}

        sb.set_tags({"env": "prod", "team": "infra"})
        assert sb.get_tags() == {"env": "prod", "team": "infra"}

        # Setting tags replaces the whole set: "team" is dropped.
        sb.set_tags({"env": "staging"})
        assert sb.get_tags() == {"env": "staging"}

        # An empty dict clears all tags.
        sb.set_tags({})
        assert sb.get_tags() == {}


def test_sandbox_set_tags_after_termination(app, client, servicer):
    sb = _create_v1_sandbox("bash", "-c", "sleep 10000", app=app)
    sb.set_tags({"env": "prod"})
    sb.terminate()

    with pytest.raises(ConflictError):
        sb.set_tags({"env": "staging"})
    assert sb.get_tags() == {"env": "prod"}


def test_experimental_sandbox_set_tags_after_termination(client, servicer):
    app = App()
    with app.run(client=client):
        sb = _create_v2_sandbox("bash", "-c", "sleep 10000", app=app)
        sb.set_tags({"env": "prod"})
        sb.terminate()

        with pytest.raises(ConflictError):
            sb.set_tags({"env": "staging"})
        assert sb.get_tags() == {"env": "prod"}


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"outbound_cidr_allowlist": ["10.0.0.0/8"]}, "`outbound_cidr_allowlist` is deprecated .* future release"),
        ({"outbound_domain_allowlist": ["example.com"]}, "`outbound_domain_allowlist` is deprecated .* future release"),
        (
            {"_experimental_outbound_policy": modal.experimental.OutboundPolicy()},
            "`_experimental_outbound_policy` is deprecated .* modal 1.8.0",
        ),
    ],
)
def test_sandbox_create_warns_about_network_parameters_outbound_policy_replaces(app, servicer, kwargs, message):
    with pytest.warns(DeprecationError, match=message):
        sb = Sandbox.create("echo", "test", app=app, **kwargs)
    sb.terminate()


@ignore_deprecated_network_apis
def test_sandbox_network_access(app, servicer):
    with pytest.raises(InvalidError):
        Sandbox.create("echo", "test", block_network=True, outbound_cidr_allowlist=["10.0.0.0/8"], app=app)

    # Test that blocking works
    sb = Sandbox.create("echo", "test", block_network=True, app=app)
    assert (
        servicer.sandbox_defs[0].network_access.network_access_type == api_pb2.NetworkAccess.NetworkAccessType.BLOCKED
    )
    assert len(servicer.sandbox_defs[0].network_access.allowed_cidrs) == 0
    sb.terminate()

    # Test that allowlisting works via outbound_cidr_allowlist
    sb = Sandbox.create("echo", "test", block_network=False, outbound_cidr_allowlist=["10.0.0.0/8"], app=app)
    assert (
        servicer.sandbox_defs[1].network_access.network_access_type == api_pb2.NetworkAccess.NetworkAccessType.ALLOWLIST
    )
    assert len(servicer.sandbox_defs[1].network_access.allowed_cidrs) == 1
    assert servicer.sandbox_defs[1].network_access.allowed_cidrs[0] == "10.0.0.0/8"
    sb.terminate()

    # Test that no rules means allow all
    sb = Sandbox.create("echo", "test", block_network=False, app=app)
    assert servicer.sandbox_defs[2].network_access.network_access_type == api_pb2.NetworkAccess.NetworkAccessType.OPEN
    assert len(servicer.sandbox_defs[2].network_access.allowed_cidrs) == 0
    sb.terminate()

    # Test backward compat: deprecated cidr_allowlist still works with a warning
    with pytest.warns(DeprecationError):
        sb = Sandbox.create("echo", "test", block_network=False, cidr_allowlist=["10.0.0.0/8"], app=app)
    assert (
        servicer.sandbox_defs[3].network_access.network_access_type == api_pb2.NetworkAccess.NetworkAccessType.ALLOWLIST
    )
    assert servicer.sandbox_defs[3].network_access.allowed_cidrs[0] == "10.0.0.0/8"
    sb.terminate()

    # Test that passing both raises an error
    with pytest.raises(InvalidError, match="Cannot specify both"):
        Sandbox.create("echo", "test", cidr_allowlist=["10.0.0.0/8"], outbound_cidr_allowlist=["10.0.0.0/8"], app=app)


@ignore_deprecated_network_apis
def test_sandbox_outbound_domain_allowlist(app, servicer):
    # Cannot combine with block_network
    with pytest.raises(InvalidError, match="`outbound_domain_allowlist` cannot be used when `block_network`"):
        Sandbox.create("echo", "test", block_network=True, outbound_domain_allowlist=["example.com"], app=app)

    # Domain allowlist maps to an ALLOWLIST with allowed_domains set.
    sb = Sandbox.create("echo", "test", outbound_domain_allowlist=["example.com", "*.modal.com"], app=app)
    net = servicer.sandbox_defs[0].network_access
    assert net.network_access_type == api_pb2.NetworkAccess.NetworkAccessType.ALLOWLIST
    assert list(net.allowed_domains) == ["example.com", "*.modal.com"]
    assert len(net.allowed_cidrs) == 0
    sb.terminate()

    # A CIDR allowlist combined with domains becomes the additional IP allowlist.
    sb = Sandbox.create(
        "echo", "test", outbound_domain_allowlist=["example.com"], outbound_cidr_allowlist=["8.8.8.8/32"], app=app
    )
    net = servicer.sandbox_defs[1].network_access
    assert net.network_access_type == api_pb2.NetworkAccess.NetworkAccessType.ALLOWLIST
    assert list(net.allowed_domains) == ["example.com"]
    assert list(net.allowed_cidrs) == ["8.8.8.8/32"]
    sb.terminate()


@ignore_deprecated_network_apis
def test_sandbox__experimental_set_outbound_network_policy(app, servicer):
    sb = Sandbox.create("echo", "test", outbound_domain_allowlist=[], app=app)

    # Allowlist mode
    with (
        servicer.task_command_router.intercept() as tcr_ctx,
        pytest.warns(DeprecationError, match="`Sandbox._experimental_set_outbound_network_policy` is deprecated"),
    ):
        sb._experimental_set_outbound_network_policy(
            outbound_domain_allowlist=["example.com"], outbound_cidr_allowlist=["8.8.8.8/32"]
        )
        (req,) = tcr_ctx.get_requests("TaskSetNetworkAccess")

    net = req.network_access
    assert net.network_access_type == api_pb2.NetworkAccess.NetworkAccessType.ALLOWLIST
    assert list(net.allowed_domains) == ["example.com"]
    assert list(net.allowed_cidrs) == ["8.8.8.8/32"]

    # No arguments sends OPEN type (server may reject this currently).
    with servicer.task_command_router.intercept() as tcr_ctx:
        sb._experimental_set_outbound_network_policy()
        (req,) = tcr_ctx.get_requests("TaskSetNetworkAccess")
    assert req.network_access.network_access_type == api_pb2.NetworkAccess.NetworkAccessType.OPEN

    sb.terminate()


@ignore_deprecated_network_apis
def test_sandbox__experimental_set_outbound_network_policy_v2(app, servicer):
    sb = _create_v2_sandbox("sleep", "infinity", app=app)

    # Allowlist mode
    with servicer.intercept() as ctx:
        with servicer.task_command_router.intercept() as tcr_ctx:
            sb._experimental_set_outbound_network_policy(
                outbound_domain_allowlist=["example.com"], outbound_cidr_allowlist=["8.8.8.8/32"]
            )

    # Router access came back with the create, so no lookup is needed.
    assert ctx.get_requests("SandboxGetCommandRouterAccess") == []

    (req,) = tcr_ctx.get_requests("TaskSetNetworkAccess")
    assert req.task_id == "ta-v2-123"
    net = req.network_access
    assert net.network_access_type == api_pb2.NetworkAccess.NetworkAccessType.ALLOWLIST
    assert list(net.allowed_domains) == ["example.com"]
    assert list(net.allowed_cidrs) == ["8.8.8.8/32"]

    # No arguments sends OPEN type
    with servicer.task_command_router.intercept() as tcr_ctx:
        sb._experimental_set_outbound_network_policy()
        (req,) = tcr_ctx.get_requests("TaskSetNetworkAccess")
    assert req.network_access.network_access_type == api_pb2.NetworkAccess.NetworkAccessType.OPEN

    sb.terminate()


@skip_non_subprocess
def test_sandbox_inbound_cidr_allowlist(app, servicer):
    # Cannot combine with block_network
    with pytest.raises(InvalidError, match="`inbound_cidr_allowlist` cannot be used when `block_network` is enabled"):
        Sandbox.create("echo", "test", block_network=True, inbound_cidr_allowlist=["10.0.0.0/8"], app=app)

    # Single CIDR is set on the proto
    sb = Sandbox.create("echo", "test", inbound_cidr_allowlist=["10.0.0.0/8"], app=app)
    assert list(servicer.sandbox_defs[0].inbound_cidr_allowlist) == ["10.0.0.0/8"]
    sb.terminate()

    # Multiple CIDRs
    sb = Sandbox.create("echo", "test", inbound_cidr_allowlist=["10.0.0.0/8", "192.168.0.0/16"], app=app)
    assert list(servicer.sandbox_defs[1].inbound_cidr_allowlist) == ["10.0.0.0/8", "192.168.0.0/16"]
    sb.terminate()

    # No restriction when omitted
    sb = Sandbox.create("echo", "test", app=app)
    assert list(servicer.sandbox_defs[2].inbound_cidr_allowlist) == []
    sb.terminate()


def test_sandbox_block_network_with_ports(app, servicer):
    """Test that specifying open ports when block_network is enabled raises an error."""

    # Test with encrypted_ports
    with pytest.raises(InvalidError, match="Cannot specify open ports when `block_network` is enabled"):
        Sandbox.create("echo", "test", block_network=True, encrypted_ports=[8080], app=app)

    # Test with h2_ports
    with pytest.raises(InvalidError, match="Cannot specify open ports when `block_network` is enabled"):
        Sandbox.create("echo", "test", block_network=True, h2_ports=[8080], app=app)

    # Test with _experimental_h3_ports
    with pytest.raises(InvalidError, match="Cannot specify open ports when `block_network` is enabled"):
        Sandbox.create("echo", "test", block_network=True, _experimental_h3_ports=[8080], app=app)

    # Test with unencrypted_ports
    with pytest.raises(InvalidError, match="Cannot specify open ports when `block_network` is enabled"):
        Sandbox.create("echo", "test", block_network=True, unencrypted_ports=[8080], app=app)

    # Test with multiple port types
    with pytest.raises(InvalidError, match="Cannot specify open ports when `block_network` is enabled"):
        Sandbox.create(
            "echo",
            "test",
            block_network=True,
            encrypted_ports=[8080],
            h2_ports=[9090],
            unencrypted_ports=[3000],
            app=app,
        )

    # Test that it works fine when block_network is False
    sb = Sandbox.create(
        "echo", "test", block_network=False, encrypted_ports=[8080], h2_ports=[9090], unencrypted_ports=[3000], app=app
    )
    sb.terminate()


@pytest.mark.parametrize(
    "port_kind, expected_spec",
    [
        ("encrypted_ports", api_pb2.PortSpec(port=8080, unencrypted=False)),
        ("unencrypted_ports", api_pb2.PortSpec(port=8080, unencrypted=True)),
        ("h2_ports", api_pb2.PortSpec(port=8080, unencrypted=False, tunnel_type=api_pb2.TUNNEL_TYPE_H2)),
        ("_experimental_h3_ports", api_pb2.PortSpec(port=8080, unencrypted=False, tunnel_type=api_pb2.TUNNEL_TYPE_H3)),
    ],
)
@skip_non_subprocess
def test_sandbox_open_port_kinds_become_port_specs(app, servicer, port_kind, expected_spec):
    port_kwargs: dict[str, typing.Any] = {port_kind: [8080]}
    sb = Sandbox.create("echo", "test", app=app, **port_kwargs)
    assert list(servicer.sandbox_defs[0].open_ports.ports) == [expected_spec]
    sb.terminate()


@skip_non_subprocess
def test_sandbox_no_entrypoint(app, servicer):
    sb = Sandbox.create(app=app)

    p = sb.exec("echo", "hi")
    p.wait()
    assert p.returncode == 0
    assert p.stdout.read() == "hi\n"

    sb.terminate()


def test_sandbox_gpu_list(app, servicer):
    Sandbox.create(app=app, gpu=["h100:2", "a100-80gb:2"])

    definition = servicer.sandbox_defs[0]
    assert definition.resources.gpu_config == api_pb2.GPUConfig(gpu_type="H100", count=2)
    assert list(definition.ranked_gpus) == [
        api_pb2.GPUConfig(gpu_type="H100", count=2),
        api_pb2.GPUConfig(gpu_type="A100-80GB", count=2),
    ]


@pytest.mark.parametrize("gpu, ranked", [("t4", []), (["t4"], [api_pb2.GPUConfig(gpu_type="T4", count=1)])])
def test_sandbox_single_gpu(app, servicer, gpu, ranked):
    Sandbox.create(app=app, gpu=gpu)

    definition = servicer.sandbox_defs[0]
    assert definition.resources.gpu_config == api_pb2.GPUConfig(gpu_type="T4", count=1)
    assert list(definition.ranked_gpus) == ranked


def test_sandbox_empty_gpu_list_is_rejected(app, servicer):
    with pytest.raises(InvalidError, match="at least one GPU type"):
        Sandbox.create(app=app, gpu=[])


@pytest.mark.parametrize("gpu", [["t4", None], ("t4", "a10g"), 1])
def test_sandbox_non_string_gpu_is_rejected(app, servicer, gpu):
    with pytest.raises(InvalidError, match="must be a string or a list of strings"):
        Sandbox.create(app=app, gpu=gpu)


def test_sandbox_invalid_gpu_in_list_is_rejected(app, servicer):
    with pytest.raises(InvalidError, match="Invalid GPU count: x"):
        Sandbox.create(app=app, gpu=["t4", "a10g:x"])


@skip_non_subprocess
def test_sandbox_exec_with_streamtype_stdout_and_text_true_prints_to_stdout(app, servicer, capsys):
    sb = Sandbox.create("sleep", "infinity", app=app)

    cp = sb.exec("bash", "-c", "echo hi", stdout=StreamType.STDOUT)
    cp.wait()

    assert capsys.readouterr().out == "hi\n"


@skip_non_subprocess
def test_sandbox_exec_with_streamtype_stderr_and_text_true_prints_to_stdout(app, servicer, capsys):
    sb = Sandbox.create("sleep", "infinity", app=app)

    cp = sb.exec("bash", "-c", "echo hi >&2", stderr=StreamType.STDOUT)
    cp.wait()

    assert capsys.readouterr().out == "hi\n"


@skip_non_subprocess
def test_sandbox_exec_with_streamtype_stdout_and_text_true_and_bufsize_1_prints_to_stdout(app, servicer, capsys):
    sb = Sandbox.create("sleep", "infinity", app=app)

    cp = sb.exec("bash", "-c", "echo hi && echo bye", stdout=StreamType.STDOUT, bufsize=1)
    cp.wait()

    assert capsys.readouterr().out == "hi\nbye\n"


@skip_non_subprocess
def test_sandbox_exec_with_streamtype_stdout_and_text_false_prints_to_stdout(app, servicer, capsysbinary):
    sb = Sandbox.create("sleep", "infinity", app=app)

    cp = sb.exec(
        "bash",
        "-c",
        "printf '\\x01\\x02\\x03\\n\\x04\\x05\\x06\\n'",
        stdout=StreamType.STDOUT,
        text=False,
    )
    cp.wait()

    assert capsysbinary.readouterr().out == b"\x01\x02\x03\n\x04\x05\x06\n"


@skip_non_subprocess
def test_sandbox_exec_with_streamtype_stdout_read_from_stdout_raises_error(app, servicer, capsys):
    sb = Sandbox.create("sleep", "infinity", app=app)

    cp = sb.exec("bash", "-c", "echo hi", stdout=StreamType.STDOUT)

    with pytest.raises(InvalidError):
        cp.stdout.read()


def test_sandbox_snapshot(app, client, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "0")
    sb = Sandbox.create(app=app, _experimental_enable_snapshot=True)
    sandbox_snapshot = sb._experimental_snapshot()
    snapshot_id = sandbox_snapshot.object_id
    assert snapshot_id == "sn-123"
    sb.terminate()

    with servicer.intercept() as ctx:
        sandbox_snapshot = SandboxSnapshot.from_id(snapshot_id, client=client)
        assert sandbox_snapshot.object_id == snapshot_id  # snapshot id is immediately available
        assert len(ctx.calls) == 0

        ctx.add_response("SandboxSnapshotGet", api_pb2.SandboxSnapshotGetResponse(snapshot_id="sn-123"))
        sandbox_snapshot.hydrate()
        assert sandbox_snapshot.client == client

    sb = Sandbox._experimental_from_snapshot(sandbox_snapshot, client=client)
    sb.terminate()


def test_sandbox_snapshot_v2(app, servicer):
    """V2 sandboxes take memory snapshots through the task command router."""
    sb = _create_v2_sandbox("sleep", "infinity", app=app)
    with servicer.task_command_router.intercept() as tcr_ctx:
        snapshot = sb._experimental_snapshot()

    assert snapshot.object_id == "sn-01BX5ZZKBKACTAV9WEVGEMMVRY"
    (req,) = tcr_ctx.get_requests("TaskSnapshotMemory")
    assert req.task_id == "ta-v2-123"
    # Validate that the client generates a fresh UUID idempotency key.
    uuid.UUID(req.idempotency_key)

    sb.terminate()


def test_sandbox_from_snapshot_v2(app, client, servicer):
    sb = _create_v2_sandbox("sleep", "infinity", app=app, encrypted_ports=[8080])
    snapshot = sb._experimental_snapshot()
    assert snapshot.object_id == "sn-01BX5ZZKBKACTAV9WEVGEMMVRY"

    with servicer.intercept() as ctx:
        restored = Sandbox._experimental_from_snapshot(snapshot, client=client)

    assert ctx.get_requests("SandboxRestore") == []
    (v2_req,) = ctx.get_requests("SandboxRestoreV2")
    assert v2_req.snapshot_id == "sn-01BX5ZZKBKACTAV9WEVGEMMVRY"
    assert v2_req.sandbox_name_override_type == api_pb2.SandboxRestoreRequest.SANDBOX_NAME_OVERRIDE_TYPE_UNSPECIFIED

    assert restored.object_id == "sb-01ARZ3NDEKTSV4RRFFQ69G5FAV"
    (wait_req,) = ctx.get_requests("SandboxWaitV2")
    assert wait_req.sandbox_id == "sb-01ARZ3NDEKTSV4RRFFQ69G5FAV"

    with servicer.intercept() as ctx:
        tunnels = restored.tunnels()
    assert 8080 in tunnels
    assert len(ctx.get_requests("SandboxGetTunnelsV2")) == 1


def test_sandbox_from_snapshot_v2_auto_detects_version(app, client, servicer):
    """A snapshot taken from a V2 sandbox remembers its version and restores as V2 without a flag."""
    sb = _create_v2_sandbox("sleep", "infinity", app=app)
    snapshot = sb._experimental_snapshot()

    with servicer.intercept() as ctx:
        Sandbox._experimental_from_snapshot(snapshot, client=client)

    # The remembered version routes to V2 without a SandboxSnapshotGet round-trip.
    assert ctx.get_requests("SandboxRestore") == []
    assert ctx.get_requests("SandboxSnapshotGet") == []
    (v2_req,) = ctx.get_requests("SandboxRestoreV2")
    assert v2_req.snapshot_id == "sn-01BX5ZZKBKACTAV9WEVGEMMVRY"


def test_sandbox_from_snapshot_v2_auto_detects_from_id(app, client, servicer):
    """A snapshot loaded via from_id learns its version by hydrating, then restores as V2."""
    snapshot = SandboxSnapshot.from_id("sn-01BX5ZZKBKACTAV9WEVGEMMVRY", client=client)

    with servicer.intercept() as ctx:
        ctx.add_response(
            "SandboxSnapshotGet",
            api_pb2.SandboxSnapshotGetResponse(
                snapshot_id="sn-01BX5ZZKBKACTAV9WEVGEMMVRY",
                handle_metadata=api_pb2.SandboxSnapshotHandleMetadata(is_v2=True),
            ),
        )
        Sandbox._experimental_from_snapshot(snapshot, client=client)

    assert ctx.get_requests("SandboxRestore") == []
    assert len(ctx.get_requests("SandboxSnapshotGet")) == 1
    (v2_req,) = ctx.get_requests("SandboxRestoreV2")
    assert v2_req.snapshot_id == "sn-01BX5ZZKBKACTAV9WEVGEMMVRY"


def test_sandbox_snapshot_fs(app, servicer):
    sb = Sandbox.create(app=app)
    with servicer.task_command_router.intercept() as tcr_ctx:
        image = sb.snapshot_filesystem()
        assert image.object_id == "im-snapshot-fs-123"

        # Default ttl is 30 days, sent as a positive ttl_seconds.
        captured_requests = tcr_ctx.get_requests("TaskSnapshotFilesystem")
        assert len(captured_requests) == 1
        assert captured_requests[0].HasField("ttl_seconds")
        assert captured_requests[0].ttl_seconds == 30 * 24 * 3600
        snapshot_id = captured_requests[0].snapshot_id
        assert snapshot_id, "snapshot_id must be non-empty"
        uuid.UUID(snapshot_id)  # Raises ValueError if not a valid UUID

        # Each call generates a unique snapshot_id.
        sb.snapshot_filesystem()
        captured_requests = tcr_ctx.get_requests("TaskSnapshotFilesystem")
        assert captured_requests[-1].snapshot_id != snapshot_id

        # Explicit ttl is forwarded as-is.
        sb.snapshot_filesystem(ttl=3600)
        captured_requests = tcr_ctx.get_requests("TaskSnapshotFilesystem")
        assert captured_requests[-1].ttl_seconds == 3600

        # ttl=None opts out of expiry; the wire carries -1 as the sentinel.
        sb.snapshot_filesystem(ttl=None)
        captured_requests = tcr_ctx.get_requests("TaskSnapshotFilesystem")
        assert captured_requests[-1].ttl_seconds == -1

        # 0 / negative ttl is rejected client-side.
        with pytest.raises(InvalidError, match="must be positive"):
            sb.snapshot_filesystem(ttl=0)
        with pytest.raises(InvalidError, match="must be positive"):
            sb.snapshot_filesystem(ttl=-5)

    sb.terminate()


def test_sidecar_snapshot_fs(app, servicer):
    sb = Sandbox.create(app=app)
    sidecar = SidecarContainer(sb, "sb-test-ctr-SIDECAR123", "worker")

    with servicer.task_command_router.intercept() as tcr_ctx:
        image = sidecar.snapshot_filesystem(timeout=17, ttl=None)

    assert image.object_id == "im-snapshot-fs-123"
    (req,) = tcr_ctx.get_requests("TaskSnapshotFilesystem")
    assert req.container_id == sidecar.object_id
    assert req.ttl_seconds == -1
    uuid.UUID(req.snapshot_id)

    sb.terminate()


@pytest.mark.parametrize("legacy_env_var", [False, True])
def test_sandbox_snapshot_fs_v2(app, servicer, monkeypatch, legacy_env_var):
    if legacy_env_var:
        monkeypatch.setenv("MODAL_USE_LEGACY_FILESYSTEM_SNAPSHOT", "1")

    sb = _create_v2_sandbox("sleep", "infinity", app=app)
    with servicer.intercept() as ctx:
        with servicer.task_command_router.intercept() as tcr_ctx:
            image = sb.snapshot_filesystem()

    assert image.object_id == "im-snapshot-fs-123"
    # Router access came back with the create, so no lookup is needed.
    assert ctx.get_requests("SandboxGetCommandRouterAccess") == []

    (req,) = tcr_ctx.get_requests("TaskSnapshotFilesystem")
    assert req.task_id == "ta-v2-123"
    assert req.HasField("ttl_seconds")
    assert req.ttl_seconds == 30 * 24 * 3600
    # Validate that the client generates a fresh UUID idempotency key.
    uuid.UUID(req.snapshot_id)

    sb.terminate()


def test_sandbox_reload_volumes(app, servicer):
    """V1 sandboxes route reload_volumes() through the command router."""
    sb = Sandbox.create("sleep", "infinity", app=app)
    with servicer.task_command_router.intercept() as tcr_ctx:
        sb.reload_volumes()
        sb.reload_volumes(timeout=17)

    reqs = tcr_ctx.get_requests("TaskReloadVolumes")
    assert len(reqs) == 2
    assert all(req.task_id for req in reqs)

    sb.terminate()


def test_sandbox_reload_volumes_v2(app, servicer):
    """V2 sandboxes route reload_volumes() through the command router."""
    sb = _create_v2_sandbox("sleep", "infinity", app=app)
    with servicer.task_command_router.intercept() as tcr_ctx:
        sb.reload_volumes()

    (req,) = tcr_ctx.get_requests("TaskReloadVolumes")
    assert req.task_id == "ta-v2-123"

    sb.terminate()


def test_sandbox_v2_uses_command_router_access_from_create(app, servicer):
    """V2 create returns router access, so reaching the worker costs no extra RPC."""
    sb = _create_v2_sandbox("sleep", "infinity", app=app)

    with servicer.intercept() as ctx:
        with servicer.task_command_router.intercept() as tcr_ctx:
            sb.reload_volumes()

    # The call reached the worker...
    (req,) = tcr_ctx.get_requests("TaskReloadVolumes")
    assert req.task_id == "ta-v2-123"
    # ...without asking the control plane where the worker is.
    assert ctx.get_requests("SandboxGetCommandRouterAccess") == []

    sb.terminate()


def test_sandbox_v2_sends_sandbox_token_from_create(app, servicer):
    servicer.sandbox_create_v2_omits_router_access = True
    sb = _create_v2_sandbox("sleep", "infinity", app=app)

    sb.reload_volumes()
    sb.poll()
    sb.status()
    sb.terminate()

    assert servicer.sandbox_token_metadata == {
        "SandboxGetCommandRouterAccess": "sandbox-token-sb-v2-123",
        "SandboxWaitV2": "sandbox-token-sb-v2-123",
        "SandboxGetStatus": "sandbox-token-sb-v2-123",
        "SandboxTerminateV2": "sandbox-token-sb-v2-123",
    }


def test_sandbox_v2_fetches_command_router_access_when_create_omits_it(app, servicer):
    """A scheduler that could not mint a token omits the field, so we ask for it."""
    servicer.sandbox_create_v2_omits_router_access = True
    sb = _create_v2_sandbox("sleep", "infinity", app=app)

    with servicer.intercept() as ctx:
        with servicer.task_command_router.intercept() as tcr_ctx:
            sb.reload_volumes()

    assert len(tcr_ctx.get_requests("TaskReloadVolumes")) == 1
    (access_req,) = ctx.get_requests("SandboxGetCommandRouterAccess")
    assert access_req.sandbox_id == "sb-v2-123"

    sb.terminate()


def test_sandbox_v2_uses_command_router_access_from_restore(app, client, servicer):
    """V2 restore returns router access, so reaching the worker costs no extra RPC."""
    sb = _create_v2_sandbox("sleep", "infinity", app=app)
    snapshot = sb._experimental_snapshot()
    restored = Sandbox._experimental_from_snapshot(snapshot, client=client)

    with servicer.intercept() as ctx:
        with servicer.task_command_router.intercept() as tcr_ctx:
            restored.reload_volumes()

    (req,) = tcr_ctx.get_requests("TaskReloadVolumes")
    assert req.task_id == "ta-restored-v2-123"
    assert ctx.get_requests("SandboxGetCommandRouterAccess") == []


def test_sandbox_v2_fetches_command_router_access_when_reattached(client, servicer):
    """A sandbox from from_id() has no create response to seed from, so it asks."""
    sandbox_id = "sb-01ARZ3NDEKTSV4RRFFQ69G5FAV"
    sb = Sandbox.from_id(sandbox_id, client=client)

    with servicer.intercept() as ctx:
        with servicer.task_command_router.intercept() as tcr_ctx:
            sb.reload_volumes()

    assert len(tcr_ctx.get_requests("TaskReloadVolumes")) == 1
    (access_req,) = ctx.get_requests("SandboxGetCommandRouterAccess")
    assert access_req.sandbox_id == sandbox_id

    sb.terminate()


@pytest.mark.parametrize("create", [_create_v1_sandbox, _create_v2_sandbox], ids=["v1", "v2"])
def test_sandbox_reload_volumes_timeout_validation(app, servicer, create):
    """A non-positive `timeout` is rejected for all sandboxes."""
    sb = create("sleep", "infinity", app=app)
    with pytest.raises(InvalidError, match="must be positive"):
        sb.reload_volumes(timeout=0)
    with pytest.raises(InvalidError, match="must be positive"):
        sb.reload_volumes(timeout=-5)

    sb.terminate()


def test_sandbox_snapshot_fs_legacy_env_var(app, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "0")
    monkeypatch.setenv("MODAL_USE_LEGACY_FILESYSTEM_SNAPSHOT", "1")

    sb = Sandbox.create(app=app)

    with servicer.task_command_router.intercept() as tcr_ctx:
        with servicer.intercept() as ctx:
            image = sb.snapshot_filesystem(timeout=17)

    assert image.object_id == "im-123"
    (snapshot_req,) = ctx.get_requests("SandboxSnapshotFs")
    assert snapshot_req.sandbox_id == sb.object_id
    assert snapshot_req.timeout == 17
    assert tcr_ctx.get_requests("TaskSnapshotFilesystem") == []

    sb.terminate()


def test_sandbox_experimental_get_exit_snapshot_success(app, servicer):
    sb = Sandbox.create(app=app)

    with servicer.intercept() as ctx:
        ctx.add_response(
            "SandboxGetExitSnapshotV2",
            api_pb2.SandboxGetExitSnapshotResponse(
                success=api_pb2.SandboxGetExitSnapshotResponse.Success(image_id="im-exit-snapshot-123")
            ),
        )
        image = sb._experimental_get_exit_snapshot(timeout=0)

    assert image.object_id == "im-exit-snapshot-123"
    (req,) = ctx.get_requests("SandboxGetExitSnapshotV2")
    assert req.sandbox_id == sb.object_id
    assert req.timeout == 0

    sb.terminate()


def test_sandbox_experimental_get_exit_snapshot_allowed_after_detached(app, servicer):
    sb = Sandbox.create(app=app)
    sb.terminate()
    sb.detach()

    with servicer.intercept() as ctx:
        ctx.add_response(
            "SandboxGetExitSnapshotV2",
            api_pb2.SandboxGetExitSnapshotResponse(
                success=api_pb2.SandboxGetExitSnapshotResponse.Success(image_id="im-exit-snapshot-123")
            ),
        )
        image = sb._experimental_get_exit_snapshot(timeout=0)

    assert image.object_id == "im-exit-snapshot-123"
    (req,) = ctx.get_requests("SandboxGetExitSnapshotV2")
    assert req.sandbox_id == sb.object_id
    assert req.timeout == 0


def test_sandbox_experimental_get_exit_snapshot_waits_indefinitely(app, servicer):
    sb = Sandbox.create(app=app)

    with servicer.intercept() as ctx:
        ctx.add_response(
            "SandboxGetExitSnapshotV2",
            api_pb2.SandboxGetExitSnapshotResponse(pending=api_pb2.SandboxGetExitSnapshotResponse.Pending()),
        )
        ctx.add_response(
            "SandboxGetExitSnapshotV2",
            api_pb2.SandboxGetExitSnapshotResponse(
                success=api_pb2.SandboxGetExitSnapshotResponse.Success(image_id="im-exit-snapshot-123")
            ),
        )
        image = sb._experimental_get_exit_snapshot()

    assert image.object_id == "im-exit-snapshot-123"
    requests = ctx.get_requests("SandboxGetExitSnapshotV2")
    assert len(requests) == 2
    assert [req.timeout for req in requests] == [10, 10]

    sb.terminate()


def test_sandbox_experimental_get_exit_snapshot_applies_no_default_deadline(app, servicer):
    sb = Sandbox.create(app=app)

    pending_polls = 20
    with servicer.intercept() as ctx:
        for _ in range(pending_polls):
            ctx.add_response(
                "SandboxGetExitSnapshotV2",
                api_pb2.SandboxGetExitSnapshotResponse(pending=api_pb2.SandboxGetExitSnapshotResponse.Pending()),
            )
        ctx.add_response(
            "SandboxGetExitSnapshotV2",
            api_pb2.SandboxGetExitSnapshotResponse(
                success=api_pb2.SandboxGetExitSnapshotResponse.Success(image_id="im-exit-snapshot-123")
            ),
        )
        image = sb._experimental_get_exit_snapshot()

    assert image.object_id == "im-exit-snapshot-123"
    requests = ctx.get_requests("SandboxGetExitSnapshotV2")
    assert len(requests) == pending_polls + 1
    assert all(req.timeout == 10 for req in requests)

    sb.terminate()


@pytest.mark.parametrize("transient_status", [Status.UNAVAILABLE, Status.INTERNAL])
def test_sandbox_experimental_get_exit_snapshot_absorbs_transient_poll_failures(
    app, servicer, monkeypatch, transient_status
):
    sb = Sandbox.create(app=app)

    calls = 0

    async def flaky(servicer, stream):
        nonlocal calls
        calls += 1
        await stream.recv_message()
        if calls <= 2:
            raise GRPCError(transient_status, "server hiccup")
        await stream.send_message(
            api_pb2.SandboxGetExitSnapshotResponse(
                success=api_pb2.SandboxGetExitSnapshotResponse.Success(image_id="im-exit-snapshot-123")
            )
        )

    with servicer.intercept() as ctx:
        ctx.set_responder("SandboxGetExitSnapshotV2", flaky)
        image = sb._experimental_get_exit_snapshot()

    assert image.object_id == "im-exit-snapshot-123"
    assert len(ctx.get_requests("SandboxGetExitSnapshotV2")) == 3

    sb.terminate()


def test_sandbox_experimental_get_exit_snapshot_raises_after_repeated_poll_failures(app, servicer, monkeypatch):
    sb = Sandbox.create(app=app)
    monkeypatch.setattr(modal.sandbox._common, "_EXIT_SNAPSHOT_LONG_POLL_TIMEOUT", 0.05)
    monkeypatch.setattr(modal.sandbox._common, "_EXIT_SNAPSHOT_POLL_DEADLINE_MARGIN", 0.05)

    async def wedged(servicer, stream):
        await stream.recv_message()
        await asyncio.sleep(30)

    with servicer.intercept() as ctx:
        ctx.set_responder("SandboxGetExitSnapshotV2", wedged)
        started = time.monotonic()
        # Depending on whether the client or the mock server enforces the deadline first, the final
        # attempt surfaces as a client timeout (ConnectionError) or DEADLINE_EXCEEDED (ServiceError).
        with pytest.raises((modal.exception.ConnectionError, modal.exception.ServiceError)):
            sb._experimental_get_exit_snapshot()
        elapsed = time.monotonic() - started

    assert elapsed < 5
    assert len(ctx.get_requests("SandboxGetExitSnapshotV2")) == DEFAULT_MAX_RETRIES + 1

    sb.terminate()


def test_sandbox_experimental_get_exit_snapshot_expired_poll_deadline_maps_to_timeout(app, servicer, monkeypatch):
    sb = Sandbox.create(app=app)
    monkeypatch.setattr(modal.sandbox._common, "_EXIT_SNAPSHOT_LONG_POLL_TIMEOUT", 0.05)
    monkeypatch.setattr(modal.sandbox._common, "_EXIT_SNAPSHOT_POLL_DEADLINE_MARGIN", 0.05)

    async def wedged(servicer, stream):
        await stream.recv_message()
        await asyncio.sleep(30)

    with servicer.intercept() as ctx:
        ctx.set_responder("SandboxGetExitSnapshotV2", wedged)
        with pytest.raises(TimeoutError, match="timed out"):
            sb._experimental_get_exit_snapshot(timeout=0.05)

    sb.terminate()


def test_sandbox_experimental_get_exit_snapshot_rate_limit_without_policy_raises(app, servicer):
    sb = Sandbox.create(app=app)

    async def limited(servicer, stream):
        await stream.recv_message()
        raise GRPCError(Status.RESOURCE_EXHAUSTED, "rate limit exceeded")

    with servicer.intercept() as ctx:
        ctx.set_responder("SandboxGetExitSnapshotV2", limited)
        with pytest.raises(modal.exception.ResourceExhaustedError):
            sb._experimental_get_exit_snapshot()

    assert len(ctx.get_requests("SandboxGetExitSnapshotV2")) == 1

    sb.terminate()


def test_sandbox_experimental_get_exit_snapshot_repeats_long_polls(app, servicer):
    sb = Sandbox.create(app=app)

    with servicer.intercept() as ctx:
        for _ in range(3):
            ctx.add_response(
                "SandboxGetExitSnapshotV2",
                api_pb2.SandboxGetExitSnapshotResponse(pending=api_pb2.SandboxGetExitSnapshotResponse.Pending()),
            )
        ctx.add_response(
            "SandboxGetExitSnapshotV2",
            api_pb2.SandboxGetExitSnapshotResponse(
                success=api_pb2.SandboxGetExitSnapshotResponse.Success(image_id="im-exit-snapshot-123")
            ),
        )
        image = sb._experimental_get_exit_snapshot(timeout=30)

    assert image.object_id == "im-exit-snapshot-123"
    requests = ctx.get_requests("SandboxGetExitSnapshotV2")
    assert len(requests) == 4
    assert all(9 < req.timeout <= 10 for req in requests)

    sb.terminate()


def test_sandbox_experimental_get_exit_snapshot_immediate_check(app, servicer):
    sb = Sandbox.create(app=app)

    with servicer.intercept() as ctx:
        ctx.add_response(
            "SandboxGetExitSnapshotV2",
            api_pb2.SandboxGetExitSnapshotResponse(pending=api_pb2.SandboxGetExitSnapshotResponse.Pending()),
        )
        with pytest.raises(TimeoutError, match="timed out"):
            sb._experimental_get_exit_snapshot(timeout=0)

    (req,) = ctx.get_requests("SandboxGetExitSnapshotV2")
    assert req.timeout == 0

    sb.terminate()


def test_sandbox_experimental_get_exit_snapshot_aggregate_timeout(app, servicer):
    sb = Sandbox.create(app=app)

    async def responder(servicer, stream):
        req = await stream.recv_message()
        await asyncio.sleep(req.timeout)
        await stream.send_message(
            api_pb2.SandboxGetExitSnapshotResponse(pending=api_pb2.SandboxGetExitSnapshotResponse.Pending())
        )

    with servicer.intercept() as ctx:
        ctx.set_responder("SandboxGetExitSnapshotV2", responder)
        with pytest.raises(TimeoutError, match="timed out"):
            sb._experimental_get_exit_snapshot(timeout=0.05)

    # Event loop timer granularity can wake a long poll marginally before the aggregate deadline,
    # so the budget may be split across several requests, each bounded by the remaining time.
    requests = ctx.get_requests("SandboxGetExitSnapshotV2")
    assert requests
    assert all(req.timeout > 0 for req in requests)
    assert all(req.timeout <= 0.05 or req.timeout == pytest.approx(0.05) for req in requests)

    sb.terminate()


def test_sandbox_experimental_get_exit_snapshot_rejects_negative_timeout(app, servicer):
    sb = Sandbox.create(app=app)

    with servicer.intercept() as ctx:
        with pytest.raises(InvalidError, match="timeout"):
            sb._experimental_get_exit_snapshot(timeout=-1)

    assert ctx.get_requests("SandboxGetExitSnapshotV2") == []

    sb.terminate()


@pytest.mark.parametrize(
    "error_code",
    [
        api_pb2.SandboxGetExitSnapshotResponse.ERROR_CODE_TIMEOUT,
        api_pb2.SandboxGetExitSnapshotResponse.ERROR_CODE_FILESYSTEM_INCONSISTENT,
    ],
)
def test_sandbox_experimental_get_exit_snapshot_not_found_errors(app, servicer, error_code):
    sb = Sandbox.create(app=app)

    with servicer.intercept() as ctx:
        ctx.add_response(
            "SandboxGetExitSnapshotV2",
            api_pb2.SandboxGetExitSnapshotResponse(
                error=api_pb2.SandboxGetExitSnapshotResponse.Error(
                    error_code=error_code,
                    message="no exit snapshot",
                )
            ),
        )
        with pytest.raises(modal.exception.SnapshotCreationError, match="no exit snapshot"):
            sb._experimental_get_exit_snapshot(timeout=0)

    sb.terminate()


def test_sandbox_experimental_get_exit_snapshot_not_enabled_raises_invalid(app, servicer):
    sb = Sandbox.create(app=app)

    async def responder(servicer, stream):
        await stream.recv_message()
        raise GRPCError(Status.INVALID_ARGUMENT, "Exit snapshot is not enabled for this sandbox")

    with servicer.intercept() as ctx:
        ctx.set_responder("SandboxGetExitSnapshotV2", responder)
        with pytest.raises(InvalidError, match="not enabled"):
            sb._experimental_get_exit_snapshot(timeout=0)

    sb.terminate()


def test_sandbox_experimental_get_exit_snapshot_internal_error(app, servicer):
    sb = Sandbox.create(app=app)

    with servicer.intercept() as ctx:
        ctx.add_response(
            "SandboxGetExitSnapshotV2",
            api_pb2.SandboxGetExitSnapshotResponse(
                error=api_pb2.SandboxGetExitSnapshotResponse.Error(
                    error_code=api_pb2.SandboxGetExitSnapshotResponse.ERROR_CODE_INTERNAL,
                    message="malformed snapshot result",
                )
            ),
        )
        with pytest.raises(modal.exception.InternalError, match="malformed snapshot result"):
            sb._experimental_get_exit_snapshot(timeout=0)

    sb.terminate()


_EXIT_SNAPSHOT_V2_SANDBOX_ID = "sb-01ARZ3NDEKTSV4RRFFQ69G5FAV"


def test_sandbox_experimental_get_exit_snapshot_success_v2(client, servicer):
    sb = Sandbox.from_id(_EXIT_SNAPSHOT_V2_SANDBOX_ID, client=client)

    with servicer.intercept() as ctx:
        ctx.add_response(
            "SandboxGetExitSnapshotV2",
            api_pb2.SandboxGetExitSnapshotResponse(
                success=api_pb2.SandboxGetExitSnapshotResponse.Success(image_id="im-exit-snapshot-123")
            ),
        )
        image = sb._experimental_get_exit_snapshot(timeout=0)

    assert image.object_id == "im-exit-snapshot-123"
    (req,) = ctx.get_requests("SandboxGetExitSnapshotV2")
    assert req.sandbox_id == sb.object_id
    assert req.timeout == 0
    assert ctx.get_requests("SandboxGetExitSnapshot") == []

    sb.terminate()


@pytest.mark.timeout(5)
def test_sandbox_stdout_held_across_detach_fails_without_waiting_for_task_v2(client, servicer):
    """A stream taken before `detach` fails on use, even while the Sandbox has no task yet."""
    servicer.sandbox_task_ids[_EXIT_SNAPSHOT_V2_SANDBOX_ID] = ""
    sb = Sandbox.from_id(_EXIT_SNAPSHOT_V2_SANDBOX_ID, client=client)
    stdout = sb.stdout
    sb.detach()

    with servicer.intercept() as ctx:
        with pytest.raises(modal.exception.ClientClosed):
            stdout.read()
    assert ctx.get_requests("SandboxGetTaskIdV2") == []


def test_sandbox_experimental_get_exit_snapshot_allowed_after_detached_v2(client, servicer):
    sb = Sandbox.from_id(_EXIT_SNAPSHOT_V2_SANDBOX_ID, client=client)
    sb.terminate()
    sb.detach()

    with servicer.intercept() as ctx:
        ctx.add_response(
            "SandboxGetExitSnapshotV2",
            api_pb2.SandboxGetExitSnapshotResponse(
                success=api_pb2.SandboxGetExitSnapshotResponse.Success(image_id="im-exit-snapshot-123")
            ),
        )
        image = sb._experimental_get_exit_snapshot(timeout=0)

    assert image.object_id == "im-exit-snapshot-123"
    (req,) = ctx.get_requests("SandboxGetExitSnapshotV2")
    assert req.sandbox_id == sb.object_id
    assert req.timeout == 0
    assert ctx.get_requests("SandboxGetExitSnapshot") == []


def test_sandbox_experimental_get_exit_snapshot_waits_indefinitely_v2(client, servicer):
    sb = Sandbox.from_id(_EXIT_SNAPSHOT_V2_SANDBOX_ID, client=client)

    with servicer.intercept() as ctx:
        ctx.add_response(
            "SandboxGetExitSnapshotV2",
            api_pb2.SandboxGetExitSnapshotResponse(pending=api_pb2.SandboxGetExitSnapshotResponse.Pending()),
        )
        ctx.add_response(
            "SandboxGetExitSnapshotV2",
            api_pb2.SandboxGetExitSnapshotResponse(
                success=api_pb2.SandboxGetExitSnapshotResponse.Success(image_id="im-exit-snapshot-123")
            ),
        )
        image = sb._experimental_get_exit_snapshot()

    assert image.object_id == "im-exit-snapshot-123"
    requests = ctx.get_requests("SandboxGetExitSnapshotV2")
    assert len(requests) == 2
    assert [req.timeout for req in requests] == [10, 10]

    sb.terminate()


def test_sandbox_experimental_get_exit_snapshot_applies_no_default_deadline_v2(client, servicer):
    sb = Sandbox.from_id(_EXIT_SNAPSHOT_V2_SANDBOX_ID, client=client)

    pending_polls = 20
    with servicer.intercept() as ctx:
        for _ in range(pending_polls):
            ctx.add_response(
                "SandboxGetExitSnapshotV2",
                api_pb2.SandboxGetExitSnapshotResponse(pending=api_pb2.SandboxGetExitSnapshotResponse.Pending()),
            )
        ctx.add_response(
            "SandboxGetExitSnapshotV2",
            api_pb2.SandboxGetExitSnapshotResponse(
                success=api_pb2.SandboxGetExitSnapshotResponse.Success(image_id="im-exit-snapshot-123")
            ),
        )
        image = sb._experimental_get_exit_snapshot()

    assert image.object_id == "im-exit-snapshot-123"
    # Without a caller deadline every poll asks for the full long-poll hold; a budget would shrink
    # the later ones, and a finite default would eventually raise instead of returning the snapshot.
    requests = ctx.get_requests("SandboxGetExitSnapshotV2")
    assert len(requests) == pending_polls + 1
    assert all(req.timeout == 10 for req in requests)

    sb.terminate()


@pytest.mark.parametrize("transient_status", [Status.UNAVAILABLE, Status.INTERNAL])
def test_sandbox_experimental_get_exit_snapshot_absorbs_transient_poll_failures_v2(
    client, servicer, monkeypatch, transient_status
):
    sb = Sandbox.from_id(_EXIT_SNAPSHOT_V2_SANDBOX_ID, client=client)

    calls = 0

    async def flaky(servicer, stream):
        nonlocal calls
        calls += 1
        await stream.recv_message()
        if calls <= 2:
            raise GRPCError(transient_status, "server hiccup")
        await stream.send_message(
            api_pb2.SandboxGetExitSnapshotResponse(
                success=api_pb2.SandboxGetExitSnapshotResponse.Success(image_id="im-exit-snapshot-123")
            )
        )

    with servicer.intercept() as ctx:
        ctx.set_responder("SandboxGetExitSnapshotV2", flaky)
        image = sb._experimental_get_exit_snapshot()

    assert image.object_id == "im-exit-snapshot-123"
    # Transient failures below the consecutive limit are absorbed by re-polling.
    assert len(ctx.get_requests("SandboxGetExitSnapshotV2")) == 3

    sb.terminate()


def test_sandbox_experimental_get_exit_snapshot_raises_after_repeated_poll_failures_v2(client, servicer, monkeypatch):
    sb = Sandbox.from_id(_EXIT_SNAPSHOT_V2_SANDBOX_ID, client=client)
    # Shrink the hold and the slack so a wedged poll trips the network deadline quickly.
    monkeypatch.setattr(modal.sandbox._common, "_EXIT_SNAPSHOT_LONG_POLL_TIMEOUT", 0.05)
    monkeypatch.setattr(modal.sandbox._common, "_EXIT_SNAPSHOT_POLL_DEADLINE_MARGIN", 0.05)

    async def wedged(servicer, stream):
        await stream.recv_message()
        await asyncio.sleep(30)

    with servicer.intercept() as ctx:
        ctx.set_responder("SandboxGetExitSnapshotV2", wedged)
        started = time.monotonic()
        # Polls that never answer fail on their own network deadline instead of stalling the loop,
        # and the standard RPC retry gives up after its retry budget.
        # Depending on whether the client or the mock server enforces the deadline first, the final
        # attempt surfaces as a client timeout (ConnectionError) or DEADLINE_EXCEEDED (ServiceError).
        with pytest.raises((modal.exception.ConnectionError, modal.exception.ServiceError)):
            sb._experimental_get_exit_snapshot()
        elapsed = time.monotonic() - started

    assert elapsed < 5
    assert len(ctx.get_requests("SandboxGetExitSnapshotV2")) == DEFAULT_MAX_RETRIES + 1

    sb.terminate()


def test_sandbox_experimental_get_exit_snapshot_expired_poll_deadline_maps_to_timeout_v2(client, servicer, monkeypatch):
    sb = Sandbox.from_id(_EXIT_SNAPSHOT_V2_SANDBOX_ID, client=client)
    monkeypatch.setattr(modal.sandbox._common, "_EXIT_SNAPSHOT_LONG_POLL_TIMEOUT", 0.05)
    monkeypatch.setattr(modal.sandbox._common, "_EXIT_SNAPSHOT_POLL_DEADLINE_MARGIN", 0.05)

    async def wedged(servicer, stream):
        await stream.recv_message()
        await asyncio.sleep(30)

    with servicer.intercept() as ctx:
        ctx.set_responder("SandboxGetExitSnapshotV2", wedged)
        # Once the caller's own budget is gone, a blown poll deadline is a caller timeout.
        with pytest.raises(TimeoutError, match="timed out"):
            sb._experimental_get_exit_snapshot(timeout=0.05)

    sb.terminate()


def test_sandbox_experimental_get_exit_snapshot_rate_limit_without_policy_raises_v2(client, servicer):
    sb = Sandbox.from_id(_EXIT_SNAPSHOT_V2_SANDBOX_ID, client=client)

    async def limited(servicer, stream):
        await stream.recv_message()
        raise GRPCError(Status.RESOURCE_EXHAUSTED, "rate limit exceeded")

    with servicer.intercept() as ctx:
        ctx.set_responder("SandboxGetExitSnapshotV2", limited)
        with pytest.raises(modal.exception.ResourceExhaustedError):
            sb._experimental_get_exit_snapshot()

    assert len(ctx.get_requests("SandboxGetExitSnapshotV2")) == 1

    sb.terminate()


def test_sandbox_experimental_get_exit_snapshot_repeats_long_polls_v2(client, servicer):
    sb = Sandbox.from_id(_EXIT_SNAPSHOT_V2_SANDBOX_ID, client=client)

    with servicer.intercept() as ctx:
        for _ in range(3):
            ctx.add_response(
                "SandboxGetExitSnapshotV2",
                api_pb2.SandboxGetExitSnapshotResponse(pending=api_pb2.SandboxGetExitSnapshotResponse.Pending()),
            )
        ctx.add_response(
            "SandboxGetExitSnapshotV2",
            api_pb2.SandboxGetExitSnapshotResponse(
                success=api_pb2.SandboxGetExitSnapshotResponse.Success(image_id="im-exit-snapshot-123")
            ),
        )
        image = sb._experimental_get_exit_snapshot(timeout=30)

    assert image.object_id == "im-exit-snapshot-123"
    requests = ctx.get_requests("SandboxGetExitSnapshotV2")
    assert len(requests) == 4
    assert all(9 < req.timeout <= 10 for req in requests)

    sb.terminate()


def test_sandbox_experimental_get_exit_snapshot_immediate_check_v2(client, servicer):
    sb = Sandbox.from_id(_EXIT_SNAPSHOT_V2_SANDBOX_ID, client=client)

    with servicer.intercept() as ctx:
        ctx.add_response(
            "SandboxGetExitSnapshotV2",
            api_pb2.SandboxGetExitSnapshotResponse(pending=api_pb2.SandboxGetExitSnapshotResponse.Pending()),
        )
        with pytest.raises(TimeoutError, match="timed out"):
            sb._experimental_get_exit_snapshot(timeout=0)

    (req,) = ctx.get_requests("SandboxGetExitSnapshotV2")
    assert req.timeout == 0

    sb.terminate()


def test_sandbox_experimental_get_exit_snapshot_aggregate_timeout_v2(client, servicer):
    sb = Sandbox.from_id(_EXIT_SNAPSHOT_V2_SANDBOX_ID, client=client)

    async def responder(servicer, stream):
        req = await stream.recv_message()
        await asyncio.sleep(req.timeout)
        await stream.send_message(
            api_pb2.SandboxGetExitSnapshotResponse(pending=api_pb2.SandboxGetExitSnapshotResponse.Pending())
        )

    with servicer.intercept() as ctx:
        ctx.set_responder("SandboxGetExitSnapshotV2", responder)
        with pytest.raises(TimeoutError, match="timed out"):
            sb._experimental_get_exit_snapshot(timeout=0.05)

    # Event loop timer granularity can wake a long poll marginally before the aggregate deadline,
    # so the budget may be split across several requests, each bounded by the remaining time.
    requests = ctx.get_requests("SandboxGetExitSnapshotV2")
    assert requests
    assert all(req.timeout > 0 for req in requests)
    assert all(req.timeout <= 0.05 or req.timeout == pytest.approx(0.05) for req in requests)

    sb.terminate()


def test_sandbox_experimental_get_exit_snapshot_rejects_negative_timeout_v2(client, servicer):
    sb = Sandbox.from_id(_EXIT_SNAPSHOT_V2_SANDBOX_ID, client=client)

    with servicer.intercept() as ctx:
        with pytest.raises(InvalidError, match="timeout"):
            sb._experimental_get_exit_snapshot(timeout=-1)

    assert ctx.get_requests("SandboxGetExitSnapshotV2") == []
    assert ctx.get_requests("SandboxGetExitSnapshotV2") == []

    sb.terminate()


@pytest.mark.parametrize(
    "error_code",
    [
        api_pb2.SandboxGetExitSnapshotResponse.ERROR_CODE_TIMEOUT,
    ],
)
def test_sandbox_experimental_get_exit_snapshot_not_found_errors_v2(client, servicer, error_code):
    sb = Sandbox.from_id(_EXIT_SNAPSHOT_V2_SANDBOX_ID, client=client)

    with servicer.intercept() as ctx:
        ctx.add_response(
            "SandboxGetExitSnapshotV2",
            api_pb2.SandboxGetExitSnapshotResponse(
                error=api_pb2.SandboxGetExitSnapshotResponse.Error(
                    error_code=error_code,
                    message="no exit snapshot",
                )
            ),
        )
        with pytest.raises(modal.exception.SnapshotCreationError, match="no exit snapshot"):
            sb._experimental_get_exit_snapshot(timeout=0)

    sb.terminate()


def test_sandbox_experimental_get_exit_snapshot_not_enabled_raises_invalid_v2(client, servicer):
    sb = Sandbox.from_id(_EXIT_SNAPSHOT_V2_SANDBOX_ID, client=client)

    async def responder(servicer, stream):
        await stream.recv_message()
        raise GRPCError(Status.INVALID_ARGUMENT, "Exit snapshot is not enabled for this sandbox")

    with servicer.intercept() as ctx:
        ctx.set_responder("SandboxGetExitSnapshotV2", responder)
        with pytest.raises(InvalidError, match="not enabled"):
            sb._experimental_get_exit_snapshot(timeout=0)

    sb.terminate()


def test_sandbox_experimental_get_exit_snapshot_internal_error_v2(client, servicer):
    sb = Sandbox.from_id(_EXIT_SNAPSHOT_V2_SANDBOX_ID, client=client)

    with servicer.intercept() as ctx:
        ctx.add_response(
            "SandboxGetExitSnapshotV2",
            api_pb2.SandboxGetExitSnapshotResponse(
                error=api_pb2.SandboxGetExitSnapshotResponse.Error(
                    error_code=api_pb2.SandboxGetExitSnapshotResponse.ERROR_CODE_INTERNAL,
                    message="malformed snapshot result",
                )
            ),
        )
        with pytest.raises(modal.exception.InternalError, match="malformed snapshot result"):
            sb._experimental_get_exit_snapshot(timeout=0)

    sb.terminate()


def test_sandbox_cpu_request(app, servicer):
    _ = Sandbox.create(cpu=2.0, app=app)

    assert servicer.sandbox_defs[0].resources.milli_cpu == 2000
    assert servicer.sandbox_defs[0].resources.milli_cpu_max == 0


def test_sandbox_cpu_limit(app, servicer):
    _ = Sandbox.create(cpu=(2, 4), app=app)

    assert servicer.sandbox_defs[0].resources.milli_cpu == 2000
    assert servicer.sandbox_defs[0].resources.milli_cpu_max == 4000


def test_sandbox_proxy(app, servicer):
    _ = Sandbox.create(proxy=Proxy.from_name("my-proxy"), app=app)

    assert servicer.sandbox_defs[0].proxy_id == "pr-123"


def test_sandbox_list_sets_correct_returncode_for_running(client, servicer):
    with servicer.intercept() as ctx:
        # test generic status
        ctx.add_response(
            "SandboxListV2",
            api_pb2.SandboxListResponse(
                sandboxes=[
                    api_pb2.SandboxInfo(
                        id="sb-nGEijt9WbBMlGrsPH9FOaC",
                        metadata=api_pb2.SandboxHandleMetadata(app_id="ap-list-running"),
                        task_info=api_pb2.TaskInfo(
                            result=api_pb2.GenericResult(status=api_pb2.GenericResult.GENERIC_STATUS_UNSPECIFIED)
                        ),
                    )
                ]
            ),
        )
        ctx.add_response(
            "SandboxListV2", api_pb2.SandboxListResponse(sandboxes=[])
        )  # list will loop for older sandboxes until no more arrive
        with pytest.warns(DeprecationError, match="without an `app_id`"):
            (list_result,) = list(Sandbox.list(client=client))
    assert list_result.returncode is None
    assert synchronizer._translate_in(list_result)._impl.app_id == "ap-list-running"


def test_sandbox_list_sets_correct_returncode_for_stopped(client, servicer):
    with servicer.intercept() as ctx:
        # test generic status
        ctx.add_response(
            "SandboxListV2",
            api_pb2.SandboxListResponse(
                sandboxes=[
                    api_pb2.SandboxInfo(
                        id="sb-nGEijt9WbBMlGrsPH9FOaC",
                        metadata=api_pb2.SandboxHandleMetadata(app_id="ap-list-stopped"),
                        task_info=api_pb2.TaskInfo(
                            result=api_pb2.GenericResult(
                                status=api_pb2.GenericResult.GENERIC_STATUS_SUCCESS, exitcode=0
                            )
                        ),
                    )
                ]
            ),
        )
        ctx.add_response(
            "SandboxListV2", api_pb2.SandboxListResponse(sandboxes=[])
        )  # list will loop for older sandboxes until no more arrive
        with pytest.warns(DeprecationError, match="without an `app_id`"):
            (list_result,) = list(Sandbox.list(client=client))
    assert list_result.returncode == 0
    assert synchronizer._translate_in(list_result)._impl.app_id == "ap-list-stopped"


@pytest.mark.parametrize("read_only", [True, False])
def test_sandbox_volume(app, servicer, read_only):
    volume = Volume.from_name("my-volume", create_if_missing=True)

    if read_only:
        volume = volume.read_only()

    with servicer.intercept() as ctx:
        Sandbox.create(
            "bash",
            "-c",
            "echo bye >&2 && sleep 1 && echo hi && exit 42",
            timeout=600,
            app=app,
            volumes={"/mnt": volume},
        )
        req = ctx.pop_request("SandboxCreateV2")
        assert req.definition.volume_mounts[0].read_only == read_only


def test_sandbox_create_pty(app, servicer):
    with servicer.intercept() as ctx:
        Sandbox.create("echo", "hi", pty=True, app=app)
        req = ctx.pop_request("SandboxCreateV2")

        assert req.definition.pty_info is not None
        assert req.definition.pty_info.enabled is True
        assert req.definition.pty_info.pty_type == api_pb2.PTYInfo.PTY_TYPE_SHELL
        assert req.definition.pty_info.no_terminate_on_idle_stdin is True


def test_experimental_sandbox_create_resources_default(app, servicer):
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app)
        req = ctx.pop_request("SandboxCreateV2")

        assert req.definition.resources.memory_mb == 0
        assert req.definition.resources.milli_cpu == 0


def test_experimental_sandbox_create_memory_roundtrip(app, servicer):
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, cpu=2.0, memory=512)
        req = ctx.pop_request("SandboxCreateV2")

        assert req.definition.resources.memory_mb == 512
        assert req.definition.resources.memory_mb_max == 0
        assert req.definition.resources.milli_cpu == 2000


def test_experimental_sandbox_create_cpu_and_memory_limits(app, servicer):
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, cpu=(0.5, 2), memory=(1024, 2048))
        req = ctx.pop_request("SandboxCreateV2")

        assert req.definition.resources.milli_cpu == 500
        assert req.definition.resources.milli_cpu_max == 2000
        assert req.definition.resources.memory_mb == 1024
        assert req.definition.resources.memory_mb_max == 2048


def test_experimental_sandbox_create_custom_domain(app, servicer):
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, custom_domain="sandboxes.example.com")
        req = ctx.pop_request("SandboxCreateV2")

        assert req.definition.custom_domain == "sandboxes.example.com"


def test_experimental_sandbox_tunnels_encrypted_only_cached_from_create(app, servicer):
    with servicer.intercept() as ctx:
        sb = _create_v2_sandbox("echo", "hi", app=app, encrypted_ports=[8080])
        tunnels = sb.tunnels()

        assert len(ctx.get_requests("SandboxGetTunnelsV2")) == 0
        assert tunnels[8080].host == "sb-v2-123-8080.modal.host"
        assert tunnels[8080].port == 443


def test_experimental_sandbox_tunnels_fetches_unencrypted(app, servicer):
    with servicer.intercept() as ctx:
        sb = _create_v2_sandbox("echo", "hi", app=app, encrypted_ports=[8080], unencrypted_ports=[9000])
        tunnels = sb.tunnels()

        # Unencrypted tunnels are missing from the create response. tunnels() fetches all of them.
        assert len(ctx.get_requests("SandboxGetTunnelsV2")) == 1
        assert len(tunnels) == 2
        assert tunnels[8080].host == "sb-v2-123-8080.modal.host"
        assert tunnels[9000].unencrypted_host == "r1.modal.host"
        assert tunnels[9000].unencrypted_port == 39000


def test_experimental_sandbox_create_experimental_options(app, servicer):
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, experimental_options={"enable_docker": True})
        req = ctx.pop_request("SandboxCreateV2")
        assert req.definition.experimental_options_v2 == {"enable_docker": "True"}


def test_experimental_sandbox_create_no_experimental_options_by_default(app, servicer):
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app)
        req = ctx.pop_request("SandboxCreateV2")
        assert dict(req.definition.experimental_options_v2) == {}


@pytest.mark.parametrize("runtime,expected", [(None, ""), ("gvisor", "gvisor"), ("vm", "vm")])
def test_sandbox_create_runtime(app, servicer, monkeypatch, runtime, expected):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "0")
    with servicer.intercept() as ctx:
        Sandbox.create("echo", "hi", app=app, runtime=runtime)
        assert ctx.pop_request("SandboxCreate").definition.runtime == expected

        _create_v2_sandbox("echo", "hi", app=app, runtime=runtime)
        assert ctx.pop_request("SandboxCreateV2").definition.runtime == expected


def test_sandbox_create_env_flag_v2_passes_runtime(app, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1")

    with servicer.intercept() as ctx:
        Sandbox.create("echo", "hi", app=app, runtime="vm")

    (req,) = ctx.get_requests("SandboxCreateV2")
    assert req.definition.runtime == "vm"


def test_sandbox_create_runtime_overrides_function_runtime_config(app, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "0")
    monkeypatch.setenv("MODAL_FUNCTION_RUNTIME", "gvisor")

    with servicer.intercept() as ctx:
        Sandbox.create("echo", "hi", app=app, runtime="vm")
        assert ctx.pop_request("SandboxCreate").definition.runtime == "vm"

        Sandbox.create("echo", "hi", app=app)
        assert ctx.pop_request("SandboxCreate").definition.runtime == "gvisor"


def test_sandbox_create_invalid_runtime(app, servicer):
    with servicer.intercept() as ctx:
        with pytest.raises(InvalidError, match="runtime must be one of"):
            Sandbox.create("echo", "hi", app=app, runtime="runc")  # type: ignore
        with pytest.raises(InvalidError, match="runtime must be one of"):
            _create_v2_sandbox("echo", "hi", app=app, runtime="runc")  # type: ignore

    assert ctx.get_requests("SandboxCreate") == []
    assert ctx.get_requests("SandboxCreateV2") == []


@pytest.mark.parametrize("read_only", [True, False])
def test_experimental_sandbox_create_volume(app, servicer, read_only):
    volume = Volume.from_name("my-volume", create_if_missing=True)

    if read_only:
        volume = volume.with_mount_options(read_only=True)

    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, volumes={"/mnt": volume})
        req = ctx.pop_request("SandboxCreateV2")
        assert len(req.definition.volume_mounts) == 1
        assert req.definition.volume_mounts[0].mount_path == "/mnt"
        assert req.definition.volume_mounts[0].read_only == read_only


def test_experimental_sandbox_create_cloud_bucket_mount(app, servicer):
    cbm = modal.CloudBucketMount(bucket_name="my-bucket")
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, volumes={"/mnt": cbm})
        req = ctx.pop_request("SandboxCreateV2")
        assert len(req.definition.cloud_bucket_mounts) == 1
        assert req.definition.cloud_bucket_mounts[0].bucket_name == "my-bucket"
        assert req.definition.cloud_bucket_mounts[0].mount_path == "/mnt"
        assert req.definition.cloud_bucket_mounts[0].bucket_type == api_pb2.CloudBucketMount.BucketType.S3


def test_experimental_sandbox_create_cloud_bucket_mount_no_credentials(app, servicer):
    cbm = modal.CloudBucketMount(bucket_name="my-bucket")
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, volumes={"/mnt": cbm})
        req = ctx.pop_request("SandboxCreateV2")
        assert dict(req.cloud_bucket_mount_credentials) == {}
        assert req.definition.cloud_bucket_mounts[0].credentials_secret_id == ""


def test_experimental_sandbox_create_cloud_bucket_mount_credentials(app, servicer):
    secret = modal.Secret.from_dict({"AWS_ACCESS_KEY_ID": "abc", "AWS_SECRET_ACCESS_KEY": "xyz"})
    cbm = modal.CloudBucketMount(bucket_name="my-bucket", secret=secret)
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, volumes={"/mnt": cbm})
        req = ctx.pop_request("SandboxCreateV2")

    # Credentials are passed out-of-band, keyed by mount path, not via a secret id.
    assert len(req.definition.cloud_bucket_mounts) == 1
    mount = req.definition.cloud_bucket_mounts[0]
    assert mount.credentials_secret_id == ""

    assert len(req.cloud_bucket_mount_credentials) == 1
    assert dict(req.cloud_bucket_mount_credentials["/mnt"].contents) == {
        "AWS_ACCESS_KEY_ID": "abc",
        "AWS_SECRET_ACCESS_KEY": "xyz",
    }


def test_experimental_sandbox_create_cloud_bucket_mount_credentials_multiple(app, servicer):
    cbm1 = modal.CloudBucketMount(
        bucket_name="bucket-1",
        secret=modal.Secret.from_dict({"AWS_ACCESS_KEY_ID": "one"}),
    )
    cbm2 = modal.CloudBucketMount(bucket_name="bucket-2")
    cbm3 = modal.CloudBucketMount(
        bucket_name="bucket-3",
        secret=modal.Secret.from_dict({"AWS_ACCESS_KEY_ID": "three"}),
    )
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, volumes={"/mnt1": cbm1, "/mnt2": cbm2, "/mnt3": cbm3})
        req = ctx.pop_request("SandboxCreateV2")

    # Out-of-band credentials are keyed by mount path.
    creds = req.cloud_bucket_mount_credentials
    assert dict(creds["/mnt1"].contents) == {"AWS_ACCESS_KEY_ID": "one"}
    assert "/mnt2" not in creds
    assert dict(creds["/mnt3"].contents) == {"AWS_ACCESS_KEY_ID": "three"}

    assert len(creds) == 2


def test_experimental_sandbox_create_cloud_bucket_mount_credentials_from_name(app, servicer, client):
    Secret.objects.create("my-bucket-creds", {"AWS_ACCESS_KEY_ID": "abc"}, client=client)
    cbm = modal.CloudBucketMount(bucket_name="my-bucket", secret=modal.Secret.from_name("my-bucket-creds"))
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, volumes={"/mnt": cbm})
        req = ctx.pop_request("SandboxCreateV2")

    # `Secret.from_name` credentials are resolved server-side and referenced by id, rather than
    # being inlined out-of-band into `cloud_bucket_mount_credentials`.
    assert len(req.definition.cloud_bucket_mounts) == 1
    assert req.definition.cloud_bucket_mounts[0].credentials_secret_id != ""
    assert dict(req.cloud_bucket_mount_credentials) == {}


def test_experimental_sandbox_create_cloud_bucket_mount_credentials_from_dict_and_from_name(app, servicer, client):
    Secret.objects.create("my-bucket-creds", {"AWS_ACCESS_KEY_ID": "named"}, client=client)
    cbm_dict = modal.CloudBucketMount(
        bucket_name="bucket-dict",
        secret=modal.Secret.from_dict({"AWS_ACCESS_KEY_ID": "inline"}),
    )
    cbm_name = modal.CloudBucketMount(
        bucket_name="bucket-name",
        secret=modal.Secret.from_name("my-bucket-creds"),
    )
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, volumes={"/mnt-dict": cbm_dict, "/mnt-name": cbm_name})
        req = ctx.pop_request("SandboxCreateV2")

    mounts = {m.mount_path: m for m in req.definition.cloud_bucket_mounts}
    assert len(mounts) == 2

    # `from_dict` credentials are inlined out-of-band, keyed by mount path, with no secret id.
    assert mounts["/mnt-dict"].credentials_secret_id == ""
    assert dict(req.cloud_bucket_mount_credentials["/mnt-dict"].contents) == {"AWS_ACCESS_KEY_ID": "inline"}

    # `from_name` credentials are resolved server-side and referenced by id.
    assert mounts["/mnt-name"].credentials_secret_id != ""
    assert "/mnt-name" not in req.cloud_bucket_mount_credentials

    assert len(req.cloud_bucket_mount_credentials) == 1


def test_experimental_sandbox_create_proxy(app, servicer):
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, proxy=Proxy.from_name("my-proxy"))
        req = ctx.pop_request("SandboxCreateV2")
        assert req.definition.proxy_id == "pr-123"


def test_experimental_sandbox_create_with_tags(app, servicer):
    tags = {"env": "prod", "team": "infra"}
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, tags=tags)
        req = ctx.pop_request("SandboxCreateV2")
        assert {tag.tag_name: tag.tag_value for tag in req.tags} == tags


def test_experimental_sandbox_create_no_tags_by_default(app, servicer):
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app)
        req = ctx.pop_request("SandboxCreateV2")
        assert list(req.tags) == []


def test_experimental_sandbox_create_no_proxy_by_default(app, servicer):
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app)
        req = ctx.pop_request("SandboxCreateV2")
        assert req.definition.proxy_id == ""


def test_experimental_sandbox_create_no_oidc_identity_token_by_default(app, servicer):
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app)
        req = ctx.pop_request("SandboxCreateV2")
        assert req.definition.include_oidc_identity_token is False


def test_experimental_sandbox_create_include_oidc_identity_token(app, servicer):
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, include_oidc_identity_token=True)
        req = ctx.pop_request("SandboxCreateV2")
        assert req.definition.include_oidc_identity_token is True


@pytest.mark.parametrize(
    "create, method",
    [(_create_v1_sandbox, "SandboxCreate"), (_create_v2_sandbox, "SandboxCreateV2")],
    ids=["v1", "v2"],
)
def test_sandbox_create_requests_v2_oidc_subject(app, servicer, create, method):
    # Leave include_oidc_identity_token unset because a CloudBucketMount also gets an identity token.
    with servicer.intercept() as ctx:
        create("echo", "hi", app=app)
        req = ctx.pop_request(method)
    assert req.definition.oidc_subject_version == api_pb2.OIDC_SUBJECT_VERSION_V2


def test_experimental_sandbox_create_no_i6pn_by_default(app, servicer):
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app)
        req = ctx.pop_request("SandboxCreateV2")
        assert req.definition.i6pn_enabled is False


async def _create_sandbox_impl_v2(create_args, *, app):
    return await SandboxImplV2.create(create_args, app=app, client=None)


_create_v2_sandbox_impl = synchronize_api(_create_sandbox_impl_v2)


def test_sandbox_v2_create_i6pn(app, servicer):
    with servicer.intercept() as ctx:
        _create_v2_sandbox_impl(SandboxCreateArgs(args=("echo", "hi"), i6pn=True), app=app)
        req = ctx.pop_request("SandboxCreateV2")
        assert req.definition.i6pn_enabled is True


def test_sandbox_v2_create_i6pn_with_block_network_raises(app, servicer):
    with pytest.raises(InvalidError, match="`block_network` disables all networking, including i6pn"):
        _create_v2_sandbox_impl(
            SandboxCreateArgs(args=("echo", "hi"), i6pn=True, block_network=True),
            app=app,
        )


def test_experimental_sandbox_create_cloud_bucket_mount_oidc_auth_role_arn(app, servicer):
    cbm = modal.CloudBucketMount(bucket_name="my-bucket", oidc_auth_role_arn="arn:aws:iam::123456789012:role/r")
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, volumes={"/mnt": cbm})
        req = ctx.pop_request("SandboxCreateV2")
        assert len(req.definition.cloud_bucket_mounts) == 1
        assert req.definition.cloud_bucket_mounts[0].oidc_auth_role_arn == "arn:aws:iam::123456789012:role/r"


def test_experimental_sandbox_create_env_uses_secret_sources(app, servicer):
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, env={"FOO": "bar", "BAZ": "qux"})
        req = ctx.pop_request("SandboxCreateV2")

    assert _secret_sources(req.secret_sources) == [{"FOO": "bar", "BAZ": "qux"}]
    assert not req.HasField("ephemeral_secrets")
    assert ctx.get_requests("SecretGetOrCreate") == []
    assert list(req.definition.secret_ids) == []


def test_experimental_sandbox_create_env_drops_none_values(app, servicer):
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, env={"FOO": "bar", "SKIP": None})
        req = ctx.pop_request("SandboxCreateV2")

    assert _secret_sources(req.secret_sources) == [{"FOO": "bar"}]


def test_experimental_sandbox_create_secret_from_dict_is_inlined(app, servicer):
    secret = Secret.from_dict({"DB_PASSWORD": "hunter2"})
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, secrets=[secret])
        req = ctx.pop_request("SandboxCreateV2")

    # `Secret.from_dict` is resolvable locally, so its contents are inlined into the request
    # rather than being created server-side and referenced by id.
    assert _secret_sources(req.secret_sources) == [{"DB_PASSWORD": "hunter2"}]
    assert ctx.get_requests("SecretGetOrCreate") == []
    assert list(req.definition.secret_ids) == []


def test_experimental_sandbox_create_multiple_secrets_from_dict_keep_order(app, servicer):
    secrets = [Secret.from_dict({"FOO": "bar"}), Secret.from_dict({"BAZ": "qux"})]
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, secrets=secrets)
        req = ctx.pop_request("SandboxCreateV2")

    assert _secret_sources(req.secret_sources) == [{"FOO": "bar"}, {"BAZ": "qux"}]
    assert ctx.get_requests("SecretGetOrCreate") == []
    assert list(req.definition.secret_ids) == []


def test_experimental_sandbox_create_env_and_secrets_coexist(app, servicer):
    secret = Secret.from_dict({"DB_PASSWORD": "hunter2"})
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, env={"FOO": "bar"}, secrets=[secret])
        req = ctx.pop_request("SandboxCreateV2")

    # `env` is applied after all Secrets.
    assert _secret_sources(req.secret_sources) == [{"DB_PASSWORD": "hunter2"}, {"FOO": "bar"}]
    assert ctx.get_requests("SecretGetOrCreate") == []
    assert list(req.definition.secret_ids) == []


def test_experimental_sandbox_create_secret_from_dict_and_from_name(app, servicer, client):
    Secret.objects.create("my-secret", {"DB_PASSWORD": "hunter2"}, client=client)
    secrets = [Secret.from_dict({"FOO": "bar"}), Secret.from_name("my-secret")]
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, secrets=secrets)
        req = ctx.pop_request("SandboxCreateV2")

    # `from_dict` is inlined; `from_name` is resolved server-side and referenced by id.
    (secret_id,) = req.definition.secret_ids
    assert _secret_sources(req.secret_sources) == [{"FOO": "bar"}, secret_id]


def test_experimental_sandbox_create_secret_ordering_named_after_local(app, servicer, client):
    Secret.objects.create("my-secret", {"K": "named", "NAMED_ONLY": "yes"}, client=client)
    secrets = [Secret.from_dict({"K": "local", "LOCAL_ONLY": "yes"}), Secret.from_name("my-secret")]
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, secrets=secrets)
        req = ctx.pop_request("SandboxCreateV2")

    (secret_id,) = req.definition.secret_ids
    assert _secret_sources(req.secret_sources) == [{"K": "local", "LOCAL_ONLY": "yes"}, secret_id]


def test_experimental_sandbox_create_secret_ordering_local_after_named(app, servicer, client):
    Secret.objects.create("my-secret", {"K": "named"}, client=client)
    secrets = [Secret.from_name("my-secret"), Secret.from_dict({"K": "local"})]
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, secrets=secrets)
        req = ctx.pop_request("SandboxCreateV2")

    (secret_id,) = req.definition.secret_ids
    assert _secret_sources(req.secret_sources) == [secret_id, {"K": "local"}]


def test_experimental_sandbox_create_secret_ordering_interleaved(app, servicer, client):
    Secret.objects.create("my-secret", {"K": "named", "J": "named"}, client=client)
    secrets = [
        Secret.from_dict({"K": "first", "J": "first"}),
        Secret.from_name("my-secret"),
        Secret.from_dict({"K": "last"}),
    ]
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, secrets=secrets)
        req = ctx.pop_request("SandboxCreateV2")

    (secret_id,) = req.definition.secret_ids
    assert _secret_sources(req.secret_sources) == [{"K": "first", "J": "first"}, secret_id, {"K": "last"}]


def test_experimental_sandbox_create_env_overrides_named_secret(app, servicer, client):
    Secret.objects.create("my-secret", {"K": "named"}, client=client)
    secrets = [Secret.from_dict({"K": "local"}), Secret.from_name("my-secret")]
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, env={"K": "env"}, secrets=secrets)
        req = ctx.pop_request("SandboxCreateV2")

    # `env` is applied last, so it takes precedence over Secrets regardless of list order.
    (secret_id,) = req.definition.secret_ids
    assert _secret_sources(req.secret_sources) == [{"K": "local"}, secret_id, {"K": "env"}]


def test_experimental_sandbox_create_no_env_omits_secret_sources(app, servicer):
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app)
        req = ctx.pop_request("SandboxCreateV2")

    assert list(req.secret_sources) == []
    assert not req.HasField("ephemeral_secrets")


@pytest.mark.parametrize("bad_key", ["MY KEY", "1FOO", "FOO-BAR", "FOO$"])
def test_experimental_sandbox_create_env_rejects_invalid_key(app, servicer, bad_key):
    with servicer.intercept() as ctx:
        with pytest.raises(InvalidError, match="invalid for environment variables"):
            _create_v2_sandbox("echo", "hi", app=app, env={bad_key: "value"})
        assert ctx.get_requests("SandboxCreateV2") == []


def test_experimental_sandbox_create_env_rejects_empty_key(app, servicer):
    with pytest.raises(InvalidError, match="cannot be empty"):
        _create_v2_sandbox("echo", "hi", app=app, env={"": "value"})


@ignore_deprecated_network_apis
def test_experimental_sandbox_create_outbound_domain_allowlist(app, servicer):
    # Cannot combine with block_network.
    with pytest.raises(InvalidError, match="`outbound_domain_allowlist` cannot be used when `block_network`"):
        _create_v2_sandbox("echo", "hi", app=app, block_network=True, outbound_domain_allowlist=["example.com"])

    # Domain allowlist maps to an ALLOWLIST with allowed_domains set.
    with servicer.intercept() as ctx:
        _create_v2_sandbox("echo", "hi", app=app, outbound_domain_allowlist=["example.com", "*.modal.com"])
        req = ctx.pop_request("SandboxCreateV2")
    net = req.definition.network_access
    assert net.network_access_type == api_pb2.NetworkAccess.NetworkAccessType.ALLOWLIST
    assert list(net.allowed_domains) == ["example.com", "*.modal.com"]
    assert len(net.allowed_cidrs) == 0

    # Domains and CIDRs combine into a single ALLOWLIST.
    with servicer.intercept() as ctx:
        _create_v2_sandbox(
            "echo", "hi", app=app, outbound_domain_allowlist=["example.com"], outbound_cidr_allowlist=["8.8.8.8/32"]
        )
        req = ctx.pop_request("SandboxCreateV2")
    net = req.definition.network_access
    assert net.network_access_type == api_pb2.NetworkAccess.NetworkAccessType.ALLOWLIST
    assert list(net.allowed_domains) == ["example.com"]
    assert list(net.allowed_cidrs) == ["8.8.8.8/32"]


@skip_non_subprocess
def test_sandbox_exec_terminate(app, servicer):
    sb = Sandbox.create("sleep", "infinity", app=app)
    with servicer.task_command_router.intercept() as tcr_ctx:
        tcr_ctx.add_response("TaskExecTerminate", sr_pb2.TaskExecTerminateResponse())
        tcr_ctx.add_response("TaskExecWait", sr_pb2.TaskExecWaitResponse(signal=15))
        cp = sb.exec("true")
        cp.terminate()

        (started,) = tcr_ctx.get_requests("TaskExecStart")
        (terminated,) = tcr_ctx.get_requests("TaskExecTerminate")
        assert (terminated.task_id, terminated.exec_id) == (started.task_id, started.exec_id)
        assert not tcr_ctx.get_requests("TaskExecWait")
        assert cp.wait() == 143


@skip_non_subprocess
def test_sandbox_exec_terminate_recovered_process(app, client, servicer):
    sandbox = Sandbox.create(app=app)
    with servicer.task_command_router.intercept() as router:
        process = sandbox.exec("cat")
        (started,) = router.get_requests("TaskExecStart")
    resumed = Sandbox.from_id(sandbox.object_id, client=client)
    try:
        with servicer.task_command_router.intercept() as router:
            router.add_response("TaskExecTerminate", sr_pb2.TaskExecTerminateResponse())
            router.add_response("TaskExecWait", sr_pb2.TaskExecWaitResponse(signal=15))
            recovered = resumed.processes.get(process.object_id)
            recovered.terminate()
            (terminated,) = router.get_requests("TaskExecTerminate")
            assert (terminated.task_id, terminated.exec_id) == (started.task_id, started.exec_id)
            assert not router.get_requests("TaskExecStart")
            assert not router.get_requests("TaskExecWait")
            assert recovered.wait() == 143
    finally:
        resumed.detach()
        sandbox.detach()


@skip_non_subprocess
def test_sandbox_exec_terminate_unsupported_backend_preserves_details(app, servicer):
    sb = Sandbox.create("sleep", "infinity", app=app)
    details = [api_pb2.BlobCreateResponse(blob_id="abc")]
    with servicer.task_command_router.intercept() as tcr_ctx:
        tcr_ctx.add_response("TaskExecTerminate", GRPCError(Status.UNIMPLEMENTED, "unknown method", details))
        cp = sb.exec("true")
        with pytest.raises(UnimplementedError, match="^unknown method$") as exc:
            cp.terminate()
        with pytest.warns(DeprecationError, match="Modal will stop propagating"):
            assert exc.value.details == details


@skip_non_subprocess
def test_sandbox_exec_pty(app, servicer):
    sb = Sandbox.create("sleep", "infinity", app=app)
    with servicer.task_command_router.intercept() as tcr_ctx:
        cp = sb.exec("echo", "hello", pty=True)
        cp.wait()
    (captured_request,) = tcr_ctx.get_requests("TaskExecStart")
    pty_info = captured_request.pty_info

    assert pty_info is not None
    assert pty_info.enabled is True
    assert pty_info.pty_type == api_pb2.PTYInfo.PTY_TYPE_SHELL
    assert pty_info.no_terminate_on_idle_stdin is True


@skip_non_subprocess
def test_sandbox_exec_id(app, servicer):
    sb = Sandbox.create("sleep", "infinity", app=app)
    cp = sb._exec("true", exec_id="step-1")
    assert cp.object_id == "ex-step-1"
    assert servicer.task_command_router.last_exec_start_request.exec_id == "step-1"

    for exec_id in ("", "a/b", "a" * 65, "step-1\n"):
        with pytest.raises(InvalidError, match="^exec_id"):
            sb._exec("true", exec_id=exec_id)


@skip_non_subprocess
def test_sandbox_exec_env_routing(app, servicer):
    secret = Secret.from_dict({"KEEP": "secret", "SECRET_ONLY": "present"})
    sb = Sandbox.create("sleep", "infinity", app=app)
    with servicer.task_command_router.intercept() as tcr_ctx:
        cp = sb.exec(
            "bash",
            "-c",
            'printf "%s|%s|%s" "${KEEP:-missing}" "${PLAIN:-missing}" "${DROP:-missing}"',
            env={"KEEP": "value", "PLAIN": "plain", "DROP": None},
            secrets=[secret],
        )

        assert cp.stdout.read() == "value|plain|missing"
    (exec_start_request,) = tcr_ctx.get_requests("TaskExecStart")
    assert _secret_sources(exec_start_request.secret_sources) == [
        {"KEEP": "secret", "SECRET_ONLY": "present"},
        {"KEEP": "value", "PLAIN": "plain"},
    ]
    assert dict(exec_start_request.env) == {}
    assert list(exec_start_request.secret_ids) == []


@skip_non_subprocess
def test_sandbox_exec_env_routing_named_secret(app, servicer, client):
    # Named secrets are resolved server-side and passed by ID; their env vars are not inlined.
    Secret.objects.create("my-secret", {"SECRET_ONLY": "present"}, client=client)
    secret = Secret.from_name("my-secret")
    sb = Sandbox.create("sleep", "infinity", app=app)
    with servicer.task_command_router.intercept() as tcr_ctx:
        cp = sb.exec(
            "echo",
            "hello",
            env={"PLAIN": "plain"},
            secrets=[secret],
        )
    (exec_start_request,) = tcr_ctx.get_requests("TaskExecStart")
    assert _secret_sources(exec_start_request.secret_sources) == [secret.object_id, {"PLAIN": "plain"}]
    assert dict(exec_start_request.env) == {}
    assert list(exec_start_request.secret_ids) == []


@skip_non_subprocess
def test_sandbox_exec_secret_ordering_named_after_local(app, servicer, client):
    Secret.objects.create("my-secret", {"K": "named"}, client=client)
    secret = Secret.from_name("my-secret")
    sb = Sandbox.create("sleep", "infinity", app=app)
    with servicer.task_command_router.intercept() as tcr_ctx:
        sb.exec("echo", "hello", secrets=[Secret.from_dict({"K": "local", "LOCAL_ONLY": "yes"}), secret])
    (exec_start_request,) = tcr_ctx.get_requests("TaskExecStart")
    assert _secret_sources(exec_start_request.secret_sources) == [{"K": "local", "LOCAL_ONLY": "yes"}, secret.object_id]


@skip_non_subprocess
def test_sandbox_exec_leaves_await_readiness_unset(app, servicer):
    sb = Sandbox.create("sleep", "infinity", app=app)
    with servicer.task_command_router.intercept() as tcr_ctx:
        sb.exec("echo", "hello").wait()
    (req,) = tcr_ctx.get_requests("TaskExecStart")
    assert not req.HasField("await_readiness")


def test_mount_image(servicer, client, app):
    """Test mounting an image at a path in the sandbox."""
    sb = Sandbox.create(app=app)

    with servicer.task_command_router.intercept() as tcr_ctx:
        # Test mounting a prebuilt image
        prebuilt_image = Image.debian_slim().run_commands("echo prebuilt").build(app)
        sb.mount_image("/prebuilt", prebuilt_image)

        captured_requests = tcr_ctx.get_requests("TaskMountDirectory")
        assert len(captured_requests) == 1
        assert captured_requests[0].path == b"/prebuilt"
        assert captured_requests[0].image_id == prebuilt_image.object_id

        # Test mounting an image referenced by id
        image_from_id = Image.from_id(prebuilt_image.object_id, client=client)
        sb.mount_image("/from-id", image_from_id)

        captured_requests = tcr_ctx.get_requests("TaskMountDirectory")
        assert len(captured_requests) == 2
        assert captured_requests[1].path == b"/from-id"
        assert captured_requests[1].image_id == prebuilt_image.object_id

        # Test mounting a snapshot image from the current session
        snapshot_source = Sandbox.create(app=app)
        snapshot_image = snapshot_source.snapshot_filesystem()
        snapshot_source.terminate()

        sb.mount_image("/snapshot", snapshot_image)

        captured_requests = tcr_ctx.get_requests("TaskMountDirectory")
        assert len(captured_requests) == 3
        assert captured_requests[2].path == b"/snapshot"
        assert captured_requests[2].image_id == snapshot_image.object_id

        # Test validation: image created with non-copy add_local_file should raise
        image_with_mount_layer = prebuilt_image.add_local_file(Path(__file__), "/tmp/sandbox_test.py")
        sb_with_mount_layer = Sandbox.create(image=image_with_mount_layer, app=app)
        sb_with_mount_layer.terminate()

        with pytest.raises(InvalidError) as exc_info:
            sb.mount_image("/mount-layer", image_with_mount_layer)

        assert "add_local*" in str(exc_info.value)
        assert "copy=True" in str(exc_info.value)
        assert ".build()" in str(exc_info.value)
        assert len(tcr_ctx.get_requests("TaskMountDirectory")) == 3

        # Test validation: unbuilt images should raise with guidance
        unbuilt_image = Image.debian_slim()
        with pytest.raises(InvalidError) as exc_info:
            sb.mount_image("/unbuilt", unbuilt_image)
        assert "currently only supports Images that are either" in str(exc_info.value)
        assert len(tcr_ctx.get_requests("TaskMountDirectory")) == 3

        # Test validation: argument must be an Image instance
        with pytest.raises(TypeError, match="expects an Image"):
            sb.mount_image("/none", None)
        with pytest.raises(TypeError, match="expects an Image"):
            sb.mount_image("/bad-type", "not-an-image")  # type: ignore[arg-type]
        assert len(tcr_ctx.get_requests("TaskMountDirectory")) == 3

        # Test validation: non-absolute path should raise
        with pytest.raises(InvalidError, match="must be absolute"):
            sb.mount_image("relative/path", prebuilt_image)

    sb.terminate()


@pytest.mark.parametrize("path", [r"C:\data", "D:/data", "E:", "/data", PureWindowsPath(r"C:\data")])
def test_directory_paths_accept_drive_letters(servicer, client, app, path):
    sb = Sandbox.create(app=app)
    image = Image.debian_slim().build(app)
    with servicer.task_command_router.intercept() as tcr_ctx:
        sb.mount_image(path, image)
        sb.snapshot_directory(path)
        sb.unmount_image(path)
    for method in ["TaskMountDirectory", "TaskSnapshotDirectory", "TaskUnmountDirectory"]:
        assert [r.path for r in tcr_ctx.get_requests(method)] == [str(path).encode()]


@pytest.mark.parametrize("path", ["relative/path", "C:relative", ""])
def test_directory_paths_reject_relative(servicer, client, app, path):
    sb = Sandbox.create(app=app)
    with pytest.raises(InvalidError, match="must be absolute"):
        sb.mount_image(path, Image.debian_slim().build(app))
    with pytest.raises(InvalidError, match="must be absolute"):
        sb.snapshot_directory(path)
    with pytest.raises(InvalidError, match="must be absolute"):
        sb.unmount_image(path)


def test_mount_image_from_scratch_uses_empty_image_id(servicer, client, app):
    """Test mounting an explicit empty image via Image.from_scratch()."""
    sb = Sandbox.create(app=app)
    with servicer.task_command_router.intercept() as tcr_ctx:
        sb.mount_image("/empty", Image.from_scratch())

    captured_requests = tcr_ctx.get_requests("TaskMountDirectory")
    assert len(captured_requests) == 1
    assert captured_requests[0].path == b"/empty"
    assert captured_requests[0].image_id == ""

    sb.terminate()


def test_mount_image_customer_supplied_encryption_key(servicer, client, app):
    sb = Sandbox.create(app=app)
    csek = b"customer-supplied encryption key"
    image = Image.from_id("im-csek123", client=client)

    with servicer.task_command_router.intercept() as tcr_ctx:
        sb.mount_image("/csek", image, encryption_key=csek)
        captured_requests = tcr_ctx.get_requests("TaskMountDirectory")
        assert len(captured_requests) == 1
        assert captured_requests[0].customer_supplied_encryption_key == csek

        with pytest.raises(TypeError, match="positional"):
            sb.mount_image("/bad-csek", image, csek)  # type: ignore[misc]
        with pytest.raises(TypeError, match="encryption_key must be bytes"):
            sb.mount_image("/bad-csek", image, encryption_key="not-bytes")  # type: ignore[arg-type]
        with pytest.raises(InvalidError, match="encryption_key must not be empty"):
            sb.mount_image("/bad-csek", image, encryption_key=b"")
        with pytest.raises(InvalidError, match="encryption_key must be at least 16 bytes"):
            sb.mount_image("/bad-csek", image, encryption_key=b"1" * 15)
        with pytest.raises(InvalidError, match="encryption_key must be at most 512 bytes"):
            sb.mount_image("/bad-csek", image, encryption_key=b"1" * 513)
        with pytest.raises(InvalidError, match="Cannot specify both"):
            sb.mount_image("/bad-csek", image, encryption_key=csek, _experimental_encryption_key=csek)
        assert len(tcr_ctx.get_requests("TaskMountDirectory")) == 1
        with pytest.warns(DeprecationError, match="`_experimental_encryption_key` parameter is deprecated"):
            sb.mount_image("/csek-alias", image, encryption_key=None, _experimental_encryption_key=csek)
        assert tcr_ctx.get_requests("TaskMountDirectory")[-1].customer_supplied_encryption_key == csek

    sb.terminate()


def test_snapshot_directory(servicer, client, app):
    """Test snapshotting a directory to create a new image."""
    sb = Sandbox.create(app=app)

    with servicer.task_command_router.intercept() as tcr_ctx:
        # Create and snapshot a directory
        image = sb.snapshot_directory("/tmp")

        assert image.object_id == "im-snapshot-123"  # From mock

        # Verify snapshot_id is set
        captured_requests = tcr_ctx.get_requests("TaskSnapshotDirectory")
        assert len(captured_requests) == 1
        snapshot_id = captured_requests[0].snapshot_id
        assert snapshot_id, "snapshot_id must be non-empty"

        # Verify each call generates a unique snapshot_id
        sb.snapshot_directory("/var")
        captured_requests = tcr_ctx.get_requests("TaskSnapshotDirectory")
        assert len(captured_requests) == 2
        snapshot_id2 = captured_requests[1].snapshot_id
        assert snapshot_id2, "snapshot_id must be non-empty"
        assert snapshot_id != snapshot_id2, "Each snapshot call should generate a unique snapshot_id"

        # Test validation: non-absolute path should raise
        with pytest.raises(InvalidError, match="must be absolute"):
            sb.snapshot_directory("relative/path")

        # Default ttl is 30 days, sent as a positive ttl_seconds.
        assert captured_requests[0].HasField("ttl_seconds")
        assert captured_requests[0].ttl_seconds == 30 * 24 * 3600

        # Explicit ttl is forwarded as-is.
        sb.snapshot_directory("/tmp", ttl=3600)
        captured_requests = tcr_ctx.get_requests("TaskSnapshotDirectory")
        assert captured_requests[-1].HasField("ttl_seconds")
        assert captured_requests[-1].ttl_seconds == 3600

        # ttl=None opts out of expiry; the wire carries -1 as the sentinel.
        sb.snapshot_directory("/tmp", ttl=None)
        captured_requests = tcr_ctx.get_requests("TaskSnapshotDirectory")
        assert captured_requests[-1].HasField("ttl_seconds")
        assert captured_requests[-1].ttl_seconds == -1

        # 0 / negative ttl is rejected client-side.
        with pytest.raises(InvalidError, match="must be positive"):
            sb.snapshot_directory("/tmp", ttl=0)
        with pytest.raises(InvalidError, match="must be positive"):
            sb.snapshot_directory("/tmp", ttl=-5)

    sb.terminate()


def test_snapshot_directory_customer_supplied_encryption_key(servicer, client, app):
    sb = Sandbox.create(app=app)
    csek = b"customer-supplied encryption key"

    with servicer.task_command_router.intercept() as tcr_ctx:
        image = sb.snapshot_directory("/tmp", encryption_key=csek)
        captured_requests = tcr_ctx.get_requests("TaskSnapshotDirectory")
        assert len(captured_requests) == 1
        assert captured_requests[0].customer_supplied_encryption_key == csek

        with pytest.raises(TypeError, match="positional"):
            getattr(sb, "snapshot_directory")("/tmp", csek)
        assert len(tcr_ctx.get_requests("TaskSnapshotDirectory")) == 1

        sb.mount_image("/csek-snapshot", image, encryption_key=csek)
        mount_requests = tcr_ctx.get_requests("TaskMountDirectory")
        assert len(mount_requests) == 1
        assert mount_requests[0].customer_supplied_encryption_key == csek

        sb.mount_image("/csek-snapshot-without-key", image)
        mount_requests = tcr_ctx.get_requests("TaskMountDirectory")
        assert len(mount_requests) == 2
        assert not mount_requests[1].HasField("customer_supplied_encryption_key")

        with pytest.raises(TypeError, match="encryption_key must be bytes"):
            sb.snapshot_directory("/tmp", encryption_key="not-bytes")  # type: ignore[arg-type]
        with pytest.raises(InvalidError, match="encryption_key must not be empty"):
            sb.snapshot_directory("/tmp", encryption_key=b"")
        with pytest.raises(InvalidError, match="encryption_key must be at least 16 bytes"):
            sb.snapshot_directory("/tmp", encryption_key=b"1" * 15)
        with pytest.raises(InvalidError, match="encryption_key must be at most 512 bytes"):
            sb.snapshot_directory("/tmp", encryption_key=b"1" * 513)
        assert len(tcr_ctx.get_requests("TaskSnapshotDirectory")) == 1

    sb.terminate()


def test_sandbox_create_with_snapshot_directory_image(servicer, client, app):
    sb = Sandbox.create(app=app)
    image = sb.snapshot_directory("/tmp")
    sb.terminate()

    assert image._is_hydrated
    assert image.object_id == "im-snapshot-123"

    sb2 = Sandbox.create(image=image, app=app)
    sb2.terminate()

    assert servicer.sandbox_defs[-1].image_id == "im-snapshot-123"


def test_publish_sandbox_snapshot_images(servicer, client, app):
    sb = Sandbox.create(app=app)
    with servicer.task_command_router.intercept():
        filesystem_image = sb.snapshot_filesystem()
        directory_image = sb.snapshot_directory("/tmp")
    sb.terminate()

    snapshot_images = {
        "sandbox-filesystem-snapshot": filesystem_image,
        "sandbox-directory-snapshot": directory_image,
    }
    for name, image in snapshot_images.items():
        assert image._is_hydrated
        servicer.images[image.object_id] = api_pb2.Image()
        image.publish(name, client=client)
        assert servicer.image_tags[f"{name}:latest"] == image.object_id


def test_unmount_image(servicer, client, app):
    """Test unmounting an image from a path in the sandbox."""
    sb = Sandbox.create(app=app)

    with servicer.task_command_router.intercept() as tcr_ctx:
        sb.unmount_image("/mounted")

        captured_requests = tcr_ctx.get_requests("TaskUnmountDirectory")
        assert len(captured_requests) == 1
        assert captured_requests[0].path == b"/mounted"

        with pytest.raises(InvalidError, match="must be absolute"):
            sb.unmount_image("relative/path")

    sb.terminate()


def test_exec_on_terminate_sandbox_raises(servicer, client, app, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "0")
    sb = Sandbox.create(app=app)
    sb.terminate()

    sb = Sandbox.from_id(sb.object_id, client=client)

    with servicer.intercept() as ctx:
        ctx.add_response(
            "SandboxGetTaskId",
            api_pb2.SandboxGetTaskIdResponse(
                task_result=api_pb2.GenericResult(
                    status=api_pb2.GenericResult.GENERIC_STATUS_TERMINATED,
                    exception="Sandbox was cancelled by user",
                ),
            ),
        )
        with pytest.raises(ConflictError, match="Sandbox was cancelled by user"):
            sb.exec("echo", "hello")


def test_sandbox_create_v1_waits_for_task_id(servicer, app, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "false")

    with servicer.intercept() as ctx:
        sb = Sandbox.create(app=app)

    assert synchronizer._translate_in(sb)._impl._task_id == "ta-modalcontainerexec"
    assert len(ctx.get_requests("SandboxGetTaskId")) == 1


def test_sandbox_create_v1_scheduling_timeout(servicer, app, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "false")
    monkeypatch.setattr("modal.sandbox._impl_v1._SANDBOX_SCHEDULING_TIMEOUT", 0)

    async def never_scheduled(self, stream):
        await stream.recv_message()
        await stream.send_message(api_pb2.SandboxGetTaskIdResponse(task_id=""))

    with servicer.intercept() as ctx:
        ctx.set_responder("SandboxGetTaskId", never_scheduled)
        with pytest.raises(modal.exception.ResourceExhaustedError, match="Insufficient capacity"):
            Sandbox.create(app=app)

    assert len(ctx.get_requests("SandboxTerminate")) == 1


@pytest.mark.asyncio
async def test_sandbox_create_v1_cancelled_while_scheduling(servicer, app, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "false")

    async def never_scheduled(self, stream):
        await stream.recv_message()
        await stream.send_message(api_pb2.SandboxGetTaskIdResponse(task_id=""))

    with servicer.intercept() as ctx:
        ctx.set_responder("SandboxGetTaskId", never_scheduled)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(Sandbox.create.aio(app=app), timeout=1)

    assert len(ctx.get_requests("SandboxTerminate")) == 1


def test_sandbox_create_v1_task_id_lookup_error(servicer, app, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "false")

    async def lookup_fails(self, stream):
        await stream.recv_message()
        raise GRPCError(Status.INVALID_ARGUMENT, "lookup failed")

    with servicer.intercept() as ctx:
        ctx.set_responder("SandboxGetTaskId", lookup_fails)
        with pytest.raises(InvalidError, match="lookup failed"):
            Sandbox.create(app=app)

    assert len(ctx.get_requests("SandboxTerminate")) == 1


@pytest.mark.parametrize("transient_status", [Status.UNAVAILABLE, Status.INTERNAL])
def test_sandbox_create_v1_task_id_transient_error_then_scheduled(servicer, app, monkeypatch, transient_status):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "false")

    calls = 0

    async def transient_error_then_scheduled(self, stream):
        nonlocal calls
        calls += 1
        await stream.recv_message()
        # Outlast the stub's own retries so the error reaches the polling loop.
        if calls <= 4:
            raise GRPCError(transient_status, "server hiccup")
        await stream.send_message(api_pb2.SandboxGetTaskIdResponse(task_id="ta-123"))

    with servicer.intercept() as ctx:
        ctx.set_responder("SandboxGetTaskId", transient_error_then_scheduled)
        sb = Sandbox.create(app=app)

    assert synchronizer._translate_in(sb)._impl._task_id == "ta-123"
    assert len(ctx.get_requests("SandboxGetTaskId")) == 5
    assert ctx.get_requests("SandboxTerminate") == []


def test_sandbox_create_v1_task_id_unavailable_until_deadline(servicer, app, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "false")
    monkeypatch.setattr("modal.sandbox._impl_v1._SANDBOX_SCHEDULING_TIMEOUT", 0)

    async def always_unavailable(self, stream):
        await stream.recv_message()
        raise GRPCError(Status.UNAVAILABLE, "server hiccup")

    with servicer.intercept() as ctx:
        ctx.set_responder("SandboxGetTaskId", always_unavailable)
        with pytest.raises(modal.exception.ResourceExhaustedError, match="Insufficient capacity"):
            Sandbox.create(app=app)

    assert len(ctx.get_requests("SandboxTerminate")) == 1


def test_sandbox_create_v1_task_id_internal_until_deadline(servicer, app, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "false")
    monkeypatch.setattr("modal.sandbox._impl_v1._SANDBOX_SCHEDULING_TIMEOUT", 0)

    async def always_internal(self, stream):
        await stream.recv_message()
        raise GRPCError(Status.INTERNAL, "server bug")

    with servicer.intercept() as ctx:
        ctx.set_responder("SandboxGetTaskId", always_internal)
        with pytest.raises(modal.exception.InternalError, match="server bug"):
            Sandbox.create(app=app)

    assert len(ctx.get_requests("SandboxTerminate")) == 1


def test_sandbox_create_v1_task_id_internal_before_deadline(servicer, app, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "false")
    timeout = modal.sandbox._impl_v1._SANDBOX_SCHEDULING_TIMEOUT
    now = 0.0
    monkeypatch.setattr("modal.sandbox._common.time", SimpleNamespace(monotonic=lambda: now))

    calls = 0

    async def internal_then_unscheduled(self, stream):
        nonlocal calls, now
        calls += 1
        await stream.recv_message()
        if calls <= DEFAULT_MAX_RETRIES + 1:
            # The deadline has not passed, but too little time remains for another poll.
            now = timeout - modal.sandbox._common._TASK_ID_POLL_INTERVAL / 2
            raise GRPCError(Status.INTERNAL, "server bug")
        await stream.send_message(api_pb2.SandboxGetTaskIdResponse(task_id=""))

    with servicer.intercept() as ctx:
        ctx.set_responder("SandboxGetTaskId", internal_then_unscheduled)
        with pytest.raises(modal.exception.InternalError, match="server bug"):
            Sandbox.create(app=app)

    assert calls == DEFAULT_MAX_RETRIES + 1
    assert len(ctx.get_requests("SandboxTerminate")) == 1


def test_sandbox_create_v1_scheduling_timeout_terminate_fails(servicer, app, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "false")
    monkeypatch.setattr("modal.sandbox._impl_v1._SANDBOX_SCHEDULING_TIMEOUT", 0)

    async def never_scheduled(self, stream):
        await stream.recv_message()
        await stream.send_message(api_pb2.SandboxGetTaskIdResponse(task_id=""))

    async def terminate_fails(self, stream):
        await stream.recv_message()
        raise GRPCError(Status.INVALID_ARGUMENT, "terminate failed")

    with servicer.intercept() as ctx:
        ctx.set_responder("SandboxGetTaskId", never_scheduled)
        ctx.set_responder("SandboxTerminate", terminate_fails)
        with pytest.raises(modal.exception.ResourceExhaustedError, match="Insufficient capacity"):
            Sandbox.create(app=app)


def test_sandbox_create_v1_terminated_before_scheduled(servicer, app, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "false")

    with servicer.intercept() as ctx:
        ctx.add_response(
            "SandboxGetTaskId",
            api_pb2.SandboxGetTaskIdResponse(
                task_result=api_pb2.GenericResult(
                    status=api_pb2.GenericResult.GENERIC_STATUS_TERMINATED,
                    exception="Sandbox was cancelled by user",
                ),
            ),
        )
        with pytest.raises(ConflictError, match="Sandbox was cancelled by user"):
            Sandbox.create(app=app)

    assert ctx.get_requests("SandboxTerminate") == []


# Values are None for deprecated methods
# Since we also programmatically assert that we cover all public API
detach_error_funcs = {
    "get_tags": lambda sb: sb.get_tags(),
    "set_tags": lambda sb: sb.set_tags({"hello": "world"}),
    "_experimental_set_outbound_network_policy": lambda sb: sb._experimental_set_outbound_network_policy(
        outbound_domain_allowlist=[], outbound_cidr_allowlist=[]
    ),
    "_experimental_set_name": lambda sb: sb._experimental_set_name("my-name"),
    "snapshot_filesystem": lambda sb: sb.snapshot_filesystem(),
    "snapshot_directory": lambda sb: sb.snapshot_directory("/tmp"),
    "tunnels": lambda sb: sb.tunnels(),
    "create_connect_token": lambda sb: sb.create_connect_token(),
    "reload_volumes": lambda sb: sb.reload_volumes(),
    "terminate": lambda sb: sb.terminate(),
    "_experimental_update_outbound_policy": lambda sb: sb._experimental_update_outbound_policy(
        modal.experimental.OutboundPolicy()
    ),
    "set_outbound_policy": lambda sb: sb.set_outbound_policy(modal.OutboundPolicy(routes=[modal.OutboundRoute.any()])),
    "wait_until_ready": lambda sb: sb.wait_until_ready(),
    "poll": lambda sb: sb.poll(),
    "_experimental_pause": None,  # Only supported for persistent Sandboxes.
    "_experimental_resume": None,
    "exec": lambda sb: sb.exec("echo", "hello"),
    "processes": lambda sb: sb.processes,
    "mount_image": lambda sb: sb.mount_image("/mnt", modal._image._Image.from_scratch()),
    "unmount_image": lambda sb: sb.unmount_image("/mnt"),
    "_experimental_snapshot": lambda sb: sb._experimental_snapshot(),
    "_experimental_windows_generalize": lambda sb: sb._experimental_windows_generalize(),
    "_experimental_sidecars": lambda sb: sb._experimental_sidecars,
    "stdout": lambda sb: sb.stdout,
    "stderr": lambda sb: sb.stderr,
    "stdin": lambda sb: sb.stdin,
    "events": lambda sb: sb.events,
    "filesystem": lambda sb: sb.filesystem,
}
ALLOW_AFTER_DETACH = {
    "detach",
    "hydrate",
    "returncode",
    "status",
    "wait",
    "_experimental_get_exit_snapshot",
    "logs",
    "_experimental_stats",
}


def test_func_map_covers_all_public_methods_and_properties():
    attributes_to_raise_on_detached = {
        attr.name
        for attr in inspect.classify_class_attrs(modal.sandbox._sandbox._Sandbox)
        if attr.defining_class == modal.sandbox._sandbox._Sandbox
        and (
            not (attr.name.startswith("_") or attr.name in ALLOW_AFTER_DETACH)
            or (attr.name.startswith("_experimental") and attr.name not in ALLOW_AFTER_DETACH)
        )
        and attr.kind in ("method", "property")
        and not getattr(inspect.getattr_static(modal.sandbox._sandbox._Sandbox, attr.name), "_is_classmethod", False)
    }
    assert set(detach_error_funcs) == attributes_to_raise_on_detached


@pytest.mark.parametrize("name", detach_error_funcs)
def test_detach_errors(servicer, client, app, name):
    """Check that detached sandbox actually raise."""
    sb = Sandbox.create(app=app)
    sb.detach()

    func = detach_error_funcs[name]

    if func is not None:
        with pytest.raises(modal.exception.ClientClosed):
            func(sb)


def test_detach_twice(servicer, client, app):
    """Calling detach twice does **not** raise errors."""
    sb = Sandbox.create(app=app)
    sb.detach()
    sb.detach()


@skip_non_subprocess
def test_sidecar_handles_raise_after_detach(app, servicer):
    """Sidecar handles obtained before detach raise once the Sandbox is detached."""
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)
    sidecars = sb._experimental_sidecars
    container = sidecars.create("bash", "-c", "sleep 100", name="worker", image=image)
    sb.detach()

    for op in [
        lambda: sidecars.create("bash", name="other", image=image),
        lambda: sidecars.get(name="worker"),
        lambda: sidecars.list(),
        lambda: container.exec("echo", "hello"),
        lambda: container.poll(),
        lambda: container.wait(),
        lambda: container.terminate(),
        lambda: container.reload_volumes(),
        lambda: container.snapshot_filesystem(),
        lambda: container.snapshot_directory("/tmp"),
        lambda: container.mount_image("/mnt", image),
        lambda: container.unmount_image("/mnt"),
    ]:
        with pytest.raises(modal.exception.ClientClosed):
            op()


def test_sandbox_terminate_wait(app, servicer):
    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)

    with servicer.intercept() as ctx:
        exit_code = sb.terminate(wait=True)
        req = ctx.pop_request("SandboxWaitV2")

    assert req.sandbox_id == sb.object_id
    assert exit_code != 0


@skip_non_subprocess
def test_sandbox_container_terminate_wait(app, servicer):
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)

    container = sb._experimental_sidecars.create("bash", "-c", "sleep 100", name="worker", image=image)

    assert container.poll() is None

    exit_code = container.terminate(wait=True)
    assert exit_code == 137
    assert container.poll() == 137

    with pytest.raises(modal.exception.SandboxTerminatedError):
        container.wait()

    container.wait(raise_on_termination=False)
    assert container.poll() == 137
    terminated = sb._experimental_sidecars.list(include_terminated=True)
    assert all(isinstance(listed_container, SidecarContainer) for listed_container in terminated)
    assert any(
        listed_container.name == "worker"
        and listed_container.object_id == container.object_id
        and listed_container.poll() == 137
        for listed_container in terminated
    )


@skip_non_subprocess
def test_sidecar_directory_operations_target_container(app, servicer):
    image = Image.debian_slim().build(app)
    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)
    container = sb._experimental_sidecars.create("bash", "-c", "sleep 100", name="worker", image=image)

    unbuilt_image = Image.debian_slim()
    with pytest.raises(InvalidError, match="currently only supports Images that are either"):
        container.mount_image("/unbuilt", unbuilt_image)
    with pytest.raises(TypeError, match="expects an Image"):
        container.mount_image("/not-an-image", "not-an-image")  # type: ignore[arg-type]

    with servicer.task_command_router.intercept() as tcr_ctx:
        container.mount_image("/mounted", image)
        container.unmount_image("/mounted")
        snapshot = container.snapshot_directory("/workspace", ttl=None)

    mount_request = tcr_ctx.get_requests("TaskMountDirectory")[0]
    assert mount_request.path == b"/mounted"
    assert mount_request.container_id == container.object_id

    unmount_request = tcr_ctx.get_requests("TaskUnmountDirectory")[0]
    assert unmount_request.path == b"/mounted"
    assert unmount_request.container_id == container.object_id

    snapshot_request = tcr_ctx.get_requests("TaskSnapshotDirectory")[0]
    assert snapshot_request.path == b"/workspace"
    assert snapshot_request.container_id == container.object_id
    assert snapshot_request.snapshot_id
    assert snapshot_request.ttl_seconds == -1
    assert snapshot.object_id == "im-snapshot-123"

    sb.terminate()


@skip_non_subprocess
def test_sandbox_container_wait_after_natural_exit(app, servicer):
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)

    container = sb._experimental_sidecars.create("bash", "-c", "exit 42", name="oneshot", image=image)
    container.wait()
    container.wait()
    assert container.poll() == 42

    with pytest.raises((modal.exception.NotFoundError, GRPCError)):
        sb._experimental_sidecars.get(name="oneshot")
    assert sb._experimental_sidecars.get(name="oneshot", include_terminated=True).object_id == container.object_id

    replacement = sb._experimental_sidecars.create("bash", "-c", "sleep 100", name="oneshot", image=image)
    assert replacement.object_id != container.object_id
    terminated = sb._experimental_sidecars.list(include_terminated=True)
    assert all(isinstance(listed_container, SidecarContainer) for listed_container in terminated)
    assert any(
        listed_container.name == "oneshot"
        and listed_container.object_id == container.object_id
        and listed_container.poll() == 42
        for listed_container in terminated
    )
    assert any(
        listed_container.name == "oneshot"
        and listed_container.object_id == replacement.object_id
        and listed_container.poll() is None
        for listed_container in terminated
    )

    container.terminate(wait=True)
    assert container.poll() == 42
    assert sb._experimental_sidecars.get(name="oneshot").object_id == replacement.object_id
    assert sb._experimental_sidecars.get(name="oneshot", include_terminated=True).object_id == replacement.object_id


@skip_non_subprocess
def test_sandbox_container_get_and_list_forward_include_terminated(app, servicer):
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)
    with servicer.task_command_router.intercept() as tcr_ctx:
        container = sb._experimental_sidecars.create("bash", "-c", "exit 0", name="oneshot", image=image)
        container.wait()

        sb._experimental_sidecars.get(name="oneshot", include_terminated=True)
        containers = sb._experimental_sidecars.list(include_terminated=True)

    (get_request,) = tcr_ctx.get_requests("TaskContainerGet")
    assert get_request.include_terminated is True
    (list_request,) = tcr_ctx.get_requests("TaskContainerList")
    assert list_request.include_terminated is True
    assert all(isinstance(container, SidecarContainer) for container in containers)


class SidecarCreatePath(enum.Enum):
    COMMAND_ROUTER = "command_router"
    CONTROL_PLANE = "control_plane"


@pytest.fixture(params=list(SidecarCreatePath), ids=lambda path: path.value)
def sidecar_create_path(request, monkeypatch) -> SidecarCreatePath:
    """Run a sidecar create test over both create paths.

    Only V2 Sandboxes send the create to the Modal server, so selecting that path
    also switches the Sandbox under test to V2. The Sandbox connection path runs on
    a V1 Sandbox, which always creates sidecars that way.
    """
    if request.param is SidecarCreatePath.CONTROL_PLANE:
        monkeypatch.setenv("MODAL_SANDBOX_V2", "1")
    else:
        monkeypatch.setenv("MODAL_SANDBOX_V2", "0")
    return request.param


@contextlib.contextmanager
def _intercept_sidecar_create(servicer):
    """Intercept both create paths at once: the Modal server and the Sandbox connection."""
    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        yield SimpleNamespace(control_plane=ctx, command_router=tcr_ctx)


def _sidecar_create_request(ctx, path: SidecarCreatePath):
    """The sidecar create request that was sent, normalized across both paths.

    Both carry the same fields in different envelopes, so the Sandbox connection
    request is re-expressed as the Sandbox definition sent to the Modal server.
    Also asserts the other path was not used.
    """
    if path is SidecarCreatePath.CONTROL_PLANE:
        (req,) = ctx.control_plane.get_requests("SandboxContainerCreateV2")
        assert ctx.command_router.get_requests("TaskContainerCreate") == []
        assert not req.HasField("ephemeral_secrets")
        return SimpleNamespace(
            container_name=req.container_name,
            definition=req.definition,
            secret_sources=_secret_sources(req.secret_sources),
        )

    (req,) = ctx.command_router.get_requests("TaskContainerCreate")
    assert ctx.control_plane.get_requests("SandboxContainerCreateV2") == []
    assert list(req.secret_ids) == []
    assert dict(req.env) == {}
    return SimpleNamespace(
        container_name=req.container_name,
        definition=api_pb2.Sandbox(
            image_id=req.image_id,
            entrypoint_args=list(req.args),
            secret_ids=[source.secret_id for source in req.secret_sources if source.HasField("secret_id")],
            volume_mounts=req.volume_mounts,
            network_access=req.network_access,
            pty_info=req.pty_info if req.HasField("pty_info") else None,
        ),
        secret_sources=_secret_sources(req.secret_sources),
    )


@skip_non_subprocess
def test_sandbox_container_create_accepts_prebuilt_image(app, servicer, sidecar_create_path):
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)

    with _intercept_sidecar_create(servicer) as ctx:
        sb._experimental_sidecars.create("bash", "-c", "sleep 100", name="worker", image=image)

    container_create_request = _sidecar_create_request(ctx, sidecar_create_path)
    assert container_create_request.container_name == "worker"
    assert container_create_request.definition.image_id == image.object_id
    assert list(container_create_request.definition.entrypoint_args) == ["bash", "-c", "sleep 100"]
    assert list(container_create_request.definition.secret_ids) == []
    assert container_create_request.secret_sources == []


@skip_non_subprocess
def test_sandbox_container_create_forwards_secrets_and_env(app, servicer, client, sidecar_create_path):
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []
    Secret.objects.create("sidecar-secret", {"DB_PASSWORD": "hunter2"}, client=client)
    named_secret = Secret.from_name("sidecar-secret")
    dict_secret = Secret.from_dict({"API_KEY": "secret-value", "FROM_DICT": "yes"})

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)

    with _intercept_sidecar_create(servicer) as ctx:
        sb._experimental_sidecars.create(
            "bash",
            "-c",
            "sleep 100",
            name="worker",
            image=image,
            env={"API_KEY": "override", "PLAIN_ENV": "plain"},
            secrets=[dict_secret, named_secret],
        )

    container_create_request = _sidecar_create_request(ctx, sidecar_create_path)
    assert container_create_request.definition.image_id == image.object_id
    # `from_dict` secrets are inlined and `from_name` secrets are referenced by id, in list order;
    # `env` is applied last so it wins on key collisions.
    assert container_create_request.secret_sources == [
        {"API_KEY": "secret-value", "FROM_DICT": "yes"},
        named_secret.object_id,
        {"API_KEY": "override", "PLAIN_ENV": "plain"},
    ]
    assert list(container_create_request.definition.secret_ids) == [named_secret.object_id]
    (secret_request,) = ctx.control_plane.get_requests("SecretGetOrCreate")
    assert secret_request.deployment_name == "sidecar-secret"


@skip_non_subprocess
def test_sandbox_container_create_secret_ordering_named_after_local(app, servicer, client, sidecar_create_path):
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []
    Secret.objects.create("sidecar-secret", {"K": "named"}, client=client)
    named_secret = Secret.from_name("sidecar-secret")

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)

    with _intercept_sidecar_create(servicer) as ctx:
        sb._experimental_sidecars.create(
            "bash",
            "-c",
            "sleep 100",
            name="worker",
            image=image,
            secrets=[Secret.from_dict({"K": "local", "LOCAL_ONLY": "yes"}), named_secret],
        )

    container_create_request = _sidecar_create_request(ctx, sidecar_create_path)
    assert container_create_request.secret_sources == [{"K": "local", "LOCAL_ONLY": "yes"}, named_secret.object_id]
    assert list(container_create_request.definition.secret_ids) == [named_secret.object_id]


def test_sandbox_container_create_rejects_invalid_local_secret_key(app, servicer, sidecar_create_path):
    # Locally-resolvable Secrets are inlined without a server round-trip, so their keys are
    # checked client-side before either create path is taken.
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)

    with _intercept_sidecar_create(servicer) as ctx, pytest.raises(InvalidError, match="API-KEY"):
        sb._experimental_sidecars.create(
            "bash", "-c", "sleep 100", name="worker", image=image, secrets=[Secret.from_dict({"API-KEY": "value"})]
        )

    assert ctx.control_plane.get_requests("SandboxContainerCreateV2") == []
    assert ctx.command_router.get_requests("TaskContainerCreate") == []


@skip_non_subprocess
def test_sandbox_container_create_defaults_to_open_network_access(app, servicer, sidecar_create_path):
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)

    with _intercept_sidecar_create(servicer) as ctx:
        sb._experimental_sidecars.create("bash", "-c", "sleep 100", name="worker", image=image)

    container_create_request = _sidecar_create_request(ctx, sidecar_create_path)
    network_access = container_create_request.definition.network_access
    assert network_access.network_access_type == api_pb2.NetworkAccess.NetworkAccessType.OPEN
    assert container_create_request.secret_sources == []


@skip_non_subprocess
def test_sandbox_container_create_with_outbound_cidr_allowlist(app, servicer, sidecar_create_path):
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)

    with _intercept_sidecar_create(servicer) as ctx:
        sb._experimental_sidecars.create(
            "bash", "-c", "sleep 100", name="worker", image=image, outbound_cidr_allowlist=["10.0.0.0/8"]
        )

    container_create_request = _sidecar_create_request(ctx, sidecar_create_path)
    network_access = container_create_request.definition.network_access
    assert network_access.network_access_type == api_pb2.NetworkAccess.NetworkAccessType.ALLOWLIST
    assert list(network_access.allowed_cidrs) == ["10.0.0.0/8"]
    assert list(network_access.allowed_domains) == []


@skip_non_subprocess
def test_sandbox_container_create_with_outbound_domain_allowlist(app, servicer, sidecar_create_path):
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)

    with _intercept_sidecar_create(servicer) as ctx:
        sb._experimental_sidecars.create(
            "bash", "-c", "sleep 100", name="worker", image=image, outbound_domain_allowlist=["*.example.com"]
        )

    container_create_request = _sidecar_create_request(ctx, sidecar_create_path)
    network_access = container_create_request.definition.network_access
    assert network_access.network_access_type == api_pb2.NetworkAccess.NetworkAccessType.ALLOWLIST
    assert list(network_access.allowed_domains) == ["*.example.com"]
    assert list(network_access.allowed_cidrs) == []


@skip_non_subprocess
def test_sandbox_container_create_empty_cidr_allowlist_blocks_egress(app, servicer, sidecar_create_path):
    # An empty allowlist is the supported way to block external egress while
    # keeping connectivity to the main container; it must not become BLOCKED.
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)

    with _intercept_sidecar_create(servicer) as ctx:
        sb._experimental_sidecars.create(
            "bash", "-c", "sleep 100", name="worker", image=image, outbound_cidr_allowlist=[]
        )

    container_create_request = _sidecar_create_request(ctx, sidecar_create_path)
    network_access = container_create_request.definition.network_access
    assert network_access.network_access_type == api_pb2.NetworkAccess.NetworkAccessType.ALLOWLIST
    assert list(network_access.allowed_cidrs) == []
    assert list(network_access.allowed_domains) == []


@skip_non_subprocess
def test_sandbox_container_create_targets_the_sandbox(app, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1")
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)
    assert _get_sandbox_version(sb.object_id) == SandboxVersion.V2

    with _intercept_sidecar_create(servicer) as ctx:
        sb._experimental_sidecars.create("bash", "-c", "sleep 100", name="worker", image=image)

    (req,) = ctx.control_plane.get_requests("SandboxContainerCreateV2")
    assert req.sandbox_id == sb.object_id
    assert ctx.command_router.get_requests("TaskContainerCreate") == []


@skip_non_subprocess
def test_sandbox_container_create_v1_sandbox_uses_sandbox_connection(app, servicer, monkeypatch):
    # Only V2 Sandboxes create sidecars through the Modal server; a V1 Sandbox
    # always creates them over the Sandbox connection.
    monkeypatch.setenv("MODAL_SANDBOX_V2", "0")
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)
    assert _get_sandbox_version(sb.object_id) == SandboxVersion.V1

    with _intercept_sidecar_create(servicer) as ctx:
        sb._experimental_sidecars.create("bash", "-c", "sleep 100", name="worker", image=image)

    assert ctx.control_plane.get_requests("SandboxContainerCreateV2") == []
    (req,) = ctx.command_router.get_requests("TaskContainerCreate")
    assert req.container_name == "worker"


def test_sandbox_container_create_rejects_image_with_mount_layers(app):
    image = mock.Mock()
    image._mount_layers = [mock.Mock()]
    image._object_id = None
    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)

    with pytest.raises(InvalidError, match=r"only supports pre-built images"):
        sb._experimental_sidecars.create("bash", "-c", "sleep 100", name="worker", image=image)


def test_sandbox_container_create_rejects_unhydrated_image(app):
    image = Image.debian_slim()
    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)

    with pytest.raises(InvalidError, match=r"currently only supports Images that are either"):
        sb._experimental_sidecars.create("bash", "-c", "sleep 100", name="worker", image=image)


def test_sandbox_container_create_rejects_mounts_kwarg(app):
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)
    create = typing.cast(typing.Any, sb._experimental_sidecars.create)

    with pytest.raises(TypeError):
        create(name="worker", image=image, mounts=())


@skip_non_subprocess
def test_sandbox_container_rejects_non_dict_volumes(app, servicer):
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)

    with pytest.raises(InvalidError, match="should be a dict"):
        sb._experimental_sidecars.create(
            "bash",
            "-c",
            "sleep 100",
            name="worker",
            image=image,
            volumes=[],  # type: ignore[arg-type]
        )


@skip_non_subprocess
def test_sandbox_container_volume_mounts(app, servicer, sidecar_create_path):
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)

    read_only_volume = Volume.from_name("sidecar-ro-volume", create_if_missing=True).with_mount_options(read_only=True)
    writable_volume = Volume.from_name("sidecar-rw-volume", create_if_missing=True)

    with _intercept_sidecar_create(servicer) as ctx:
        sb._experimental_sidecars.create(
            "bash",
            "-c",
            "sleep 100",
            name="worker",
            image=image,
            volumes={"/mnt/ro": read_only_volume, "/mnt/rw": writable_volume},
        )

    req = _sidecar_create_request(ctx, sidecar_create_path)
    mounts_by_id = {mount.volume_id: mount for mount in req.definition.volume_mounts}
    assert len(mounts_by_id) == 2

    ro_mount = mounts_by_id[read_only_volume.object_id]
    assert ro_mount.mount_path == "/mnt/ro"
    assert ro_mount.read_only is True

    # Writable volumes are now supported in sidecars.
    rw_mount = mounts_by_id[writable_volume.object_id]
    assert rw_mount.mount_path == "/mnt/rw"
    assert rw_mount.read_only is False


@skip_non_subprocess
def test_sandbox_container_cloud_bucket_mounts(app, servicer, client, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1")

    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []

    Secret.objects.create("sidecar-bucket-creds", {"AWS_ACCESS_KEY_ID": "named"}, client=client)
    inline_credentials_mount = modal.CloudBucketMount(
        bucket_name="inline-bucket",
        secret=modal.Secret.from_dict({"AWS_ACCESS_KEY_ID": "inline"}),
    )
    named_credentials_mount = modal.CloudBucketMount(
        bucket_name="named-bucket",
        secret=modal.Secret.from_name("sidecar-bucket-creds"),
    )

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)

    with servicer.intercept() as ctx:
        sb._experimental_sidecars.create(
            "bash",
            "-c",
            "sleep 100",
            name="worker",
            image=image,
            volumes={"/mnt/inline": inline_credentials_mount, "/mnt/named": named_credentials_mount},
        )
        (req,) = ctx.get_requests("SandboxContainerCreateV2")

    mounts = {mount.mount_path: mount for mount in req.definition.cloud_bucket_mounts}
    assert len(mounts) == 2

    # `from_dict` credentials are inlined out-of-band, keyed by mount path, with no secret id.
    assert mounts["/mnt/inline"].bucket_name == "inline-bucket"
    assert mounts["/mnt/inline"].credentials_secret_id == ""
    assert dict(req.cloud_bucket_mount_credentials["/mnt/inline"].contents) == {"AWS_ACCESS_KEY_ID": "inline"}

    # `from_name` credentials are resolved server-side and referenced by id.
    assert mounts["/mnt/named"].bucket_name == "named-bucket"
    assert mounts["/mnt/named"].credentials_secret_id != ""
    assert "/mnt/named" not in req.cloud_bucket_mount_credentials


@skip_non_subprocess
def test_sandbox_container_cloud_bucket_mounts_require_a_v2_sandbox(app, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "0")
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)
    assert _get_sandbox_version(sb.object_id) == SandboxVersion.V1

    with pytest.raises(InvalidError, match="V1 Sandboxes"):
        sb._experimental_sidecars.create(
            "bash",
            "-c",
            "sleep 100",
            name="worker",
            image=image,
            volumes={"/mnt": modal.CloudBucketMount(bucket_name="my-bucket")},
        )


@skip_non_subprocess
def test_sandbox_container_create_forwards_include_oidc_identity_token(app, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1")
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)

    with servicer.intercept() as ctx:
        sb._experimental_sidecars.create(
            "bash", "-c", "sleep 100", name="with-token", image=image, include_oidc_identity_token=True
        )
        sb._experimental_sidecars.create("bash", "-c", "sleep 100", name="without-token", image=image)

    with_token_req, without_token_req = ctx.get_requests("SandboxContainerCreateV2")
    assert with_token_req.container_name == "with-token"
    assert with_token_req.definition.include_oidc_identity_token is True
    assert without_token_req.container_name == "without-token"
    assert without_token_req.definition.include_oidc_identity_token is False


@skip_non_subprocess
def test_sandbox_container_create_requests_v2_oidc_subject(app, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1")
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)

    with servicer.intercept() as ctx:
        # Leave include_oidc_identity_token unset because a CloudBucketMount also gets an identity token.
        sb._experimental_sidecars.create("bash", "-c", "sleep 100", name="worker", image=image)

    (req,) = ctx.get_requests("SandboxContainerCreateV2")
    assert req.definition.oidc_subject_version == api_pb2.OIDC_SUBJECT_VERSION_V2


@skip_non_subprocess
def test_sandbox_container_create_include_oidc_identity_token_requires_a_v2_sandbox(app, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "0")
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)
    assert _get_sandbox_version(sb.object_id) == SandboxVersion.V1

    with (
        _intercept_sidecar_create(servicer) as ctx,
        pytest.raises(InvalidError, match="GPU Sandboxes"),
    ):
        sb._experimental_sidecars.create(
            "bash", "-c", "sleep 100", name="with-token", image=image, include_oidc_identity_token=True
        )

    assert ctx.command_router.get_requests("TaskContainerCreate") == []
    assert ctx.control_plane.get_requests("SandboxContainerCreateV2") == []


@skip_non_subprocess
def test_sandbox_container_create_accepts_deserialized_dependencies(app, client, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1")
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []
    Secret.objects.create("my-secret", {"DB_PASSWORD": "hunter2"}, client=client)
    secret = deserialize(serialize(Secret.from_name("my-secret").hydrate(client)), client)
    volume = deserialize(serialize(Volume.from_name("my-vol", create_if_missing=True).hydrate(client)), client)

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)

    with servicer.intercept() as ctx:
        sb._experimental_sidecars.create(
            "bash", "-c", "sleep 100", name="worker", image=image, secrets=[secret], volumes={"/data": volume}
        )

    (req,) = ctx.get_requests("SandboxContainerCreateV2")
    assert list(req.definition.secret_ids) == [secret.object_id]
    assert [mount.volume_id for mount in req.definition.volume_mounts] == [volume.object_id]


@skip_non_subprocess
def test_sandbox_container_create_forwards_proxy(app, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1")
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)

    with servicer.intercept() as ctx:
        sb._experimental_sidecars.create(
            "bash", "-c", "sleep 100", name="proxied", image=image, proxy=Proxy.from_name("my-proxy")
        )
        sb._experimental_sidecars.create("bash", "-c", "sleep 100", name="direct", image=image)

    proxied_req, direct_req = ctx.get_requests("SandboxContainerCreateV2")
    assert proxied_req.container_name == "proxied"
    assert proxied_req.definition.proxy_id == "pr-123"
    assert direct_req.container_name == "direct"
    assert not direct_req.definition.HasField("proxy_id")


@skip_non_subprocess
def test_sandbox_container_create_proxy_requires_a_v2_sandbox(app, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "0")
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)
    assert _get_sandbox_version(sb.object_id) == SandboxVersion.V1

    with _intercept_sidecar_create(servicer) as ctx, pytest.raises(InvalidError, match="GPU Sandboxes"):
        sb._experimental_sidecars.create(
            "bash", "-c", "sleep 100", name="proxied", image=image, proxy=Proxy.from_name("my-proxy")
        )

    assert ctx.control_plane.get_requests("ProxyGet") == []
    assert ctx.command_router.get_requests("TaskContainerCreate") == []
    assert ctx.control_plane.get_requests("SandboxContainerCreateV2") == []


@skip_non_subprocess
def test_sandbox_container_pty(app, servicer, sidecar_create_path):
    image = mock.Mock()
    image.object_id = "im-test-1"
    image._mount_layers = []

    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)

    with _intercept_sidecar_create(servicer) as ctx:
        sb._experimental_sidecars.create(
            "bash",
            "-c",
            "sleep 100",
            name="test",
            image=image,
            pty=True,
        )

    req = _sidecar_create_request(ctx, sidecar_create_path)
    assert req.definition.HasField("pty_info")
    assert req.definition.pty_info.enabled


def test_sandbox_wait_allowed_after_detached(app, servicer):
    sb = Sandbox.create("bash", "-c", "sleep 100", app=app)
    sb.terminate()
    sb.detach()

    sb.wait(raise_on_termination=False)
    assert sb.returncode != 0


@pytest.mark.parametrize("sandbox_version", [SandboxVersion.V1, SandboxVersion.V2], ids=["v1", "v2"])
def test_sandbox_wait_retries_poll_the_server_never_answers(app, servicer, monkeypatch, sandbox_version):
    monkeypatch.setattr("modal.sandbox._common._WAIT_LONG_POLL_TIMEOUT", 0.1)
    monkeypatch.setattr("modal.sandbox._common._WAIT_POLL_DEADLINE_MARGIN", 0.2)
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1" if sandbox_version == SandboxVersion.V2 else "0")
    sb = _create_wait_until_ready_sandbox(app, sandbox_version)
    assert _get_sandbox_version(sb.object_id) == sandbox_version
    method = "SandboxWaitV2" if sandbox_version == SandboxVersion.V2 else "SandboxWait"
    calls = 0

    async def wait_handler(self, stream):
        nonlocal calls
        await stream.recv_message()
        calls += 1
        if calls == 1:
            await asyncio.sleep(10)
        result = api_pb2.GenericResult(status=api_pb2.GenericResult.GENERIC_STATUS_SUCCESS, exitcode=0)
        await stream.send_message(
            api_pb2.SandboxWaitResponse(result=result, metadata=api_pb2.SandboxHandleMetadata(result=result))
        )

    with servicer.intercept() as ctx:
        ctx.set_responder(method, wait_handler)
        t0 = time.monotonic()
        sb.wait()

    assert time.monotonic() - t0 < 5
    assert calls == 2
    assert sb.returncode == 0


def _create_wait_until_ready_sandbox(app, sandbox_version: SandboxVersion, *, with_readiness_probe: bool = True):
    if sandbox_version == SandboxVersion.V2:
        return _create_v2_sandbox("bash", "-c", "sleep 100", app=app)
    readiness_probe = modal.Probe.with_tcp(8080) if with_readiness_probe else None
    return Sandbox.create("bash", "-c", "sleep 100", app=app, readiness_probe=readiness_probe)


@pytest.mark.parametrize("sandbox_version", [SandboxVersion.V1, SandboxVersion.V2], ids=["v1", "v2"])
def test_sandbox_wait_until_ready(app, servicer, sandbox_version):
    sb = _create_wait_until_ready_sandbox(app, sandbox_version)

    with servicer.task_command_router.intercept() as tcr_ctx:
        tcr_ctx.add_response("SandboxWaitUntilReady", sr_pb2.SandboxWaitUntilReadyTcrResponse(ready_at=123.456))
        sb.wait_until_ready(timeout=5)
        req = tcr_ctx.pop_request("SandboxWaitUntilReady")

    assert req.task_id
    assert 0 < req.timeout <= 5

    sb.terminate()


@pytest.mark.parametrize("sandbox_version", [SandboxVersion.V1, SandboxVersion.V2], ids=["v1", "v2"])
def test_sandbox_wait_until_ready_times_out(app, servicer, sandbox_version):
    sb = _create_wait_until_ready_sandbox(app, sandbox_version)
    requests: list[sr_pb2.SandboxWaitUntilReadyTcrRequest] = []

    async def handle_wait_until_ready_request(servicer, stream):
        req: sr_pb2.SandboxWaitUntilReadyTcrRequest = await stream.recv_message()
        requests.append(req)
        # The worker signals that the sandbox did not become ready in time.
        raise GRPCError(Status.DEADLINE_EXCEEDED, "Timed out waiting for sandbox to become ready")

    try:
        with servicer.task_command_router.intercept() as tcr_ctx:
            tcr_ctx.set_responder("SandboxWaitUntilReady", handle_wait_until_ready_request)
            with pytest.raises(TimeoutError):
                sb.wait_until_ready(timeout=5)
            assert requests[0].task_id
            assert 0 < requests[0].timeout <= 5
    finally:
        sb.terminate()


@pytest.mark.parametrize("sandbox_version", [SandboxVersion.V1, SandboxVersion.V2], ids=["v1", "v2"])
def test_sandbox_wait_until_ready_no_probe_raises_invalid_error(app, servicer, sandbox_version):
    sb = _create_wait_until_ready_sandbox(app, sandbox_version, with_readiness_probe=False)

    async def handle_wait_until_ready_request(servicer, stream):
        await stream.recv_message()
        # The worker rejects waits on sandboxes created without a readiness probe.
        raise GRPCError(Status.FAILED_PRECONDITION, "Sandbox does not have a readiness probe configured")

    with servicer.task_command_router.intercept() as tcr_ctx:
        tcr_ctx.set_responder("SandboxWaitUntilReady", handle_wait_until_ready_request)
        with pytest.raises(InvalidError, match="readiness probe"):
            sb.wait_until_ready(timeout=5)

    sb.terminate()


def test_sandbox_create_reuses_hydrated_image(app, servicer):
    async def sandbox_create_no_subprocess(servicer_self, stream):
        request = await stream.recv_message()
        servicer_self.sandbox_defs.append(request.definition)
        await stream.send_message(
            api_pb2.SandboxCreateResponse(
                sandbox_id="sb-nGEijt9WbBMlGrsPH9FOaC",
                metadata=api_pb2.SandboxHandleMetadata(app_id=request.app_id),
            )
        )

    image = Image.debian_slim()

    with servicer.intercept() as ctx:
        ctx.set_responder("SandboxCreate", sandbox_create_no_subprocess)
        Sandbox.create("echo", "first", image=image, app=app)
        Sandbox.create("echo", "second", image=image, app=app)

        image_gets = ctx.get_requests("ImageGetOrCreate")
        assert len(image_gets) == 1, f"Expected 1 ImageGetOrCreate request, got {len(image_gets)}"


def test_sandbox_create_timing_log_caps_dependency_list():
    """The formatter caps the per-dep list at 10 entries (slowest first) and
    appends a `+N more` suffix for the remainder."""
    from modal.sandbox._common import _format_sandbox_create_timing_log

    deps = [(f"im-{i:03d}", float(i)) for i in range(15)]
    line = _format_sandbox_create_timing_log("sb-abc", 12.34, 0.5, deps)

    assert "+5 more" in line
    assert "im-014: 14.00s" in line
    assert "im-005: 5.00s" in line
    assert "im-004" not in line


def test_sandbox_create_logs_per_dependency_timing(app, servicer, caplog, monkeypatch):
    """V1 Sandbox.create emits a debug log with the sandbox id, total + RPC
    elapsed, and per-dependency object_id timings.
    """
    import logging

    monkeypatch.setenv("MODAL_SANDBOX_V2", "0")
    image = Image.debian_slim().add_local_python_source("modal", copy=True)
    secret = Secret.from_dict({"FOO": "bar"})

    with caplog.at_level(logging.DEBUG, logger="modal-client"):
        sb = Sandbox.create("echo", "hi", app=app, image=image, secrets=[secret])

    matching = [r for r in caplog.records if "created in" in r.message and "dependencies:" in r.message]
    assert matching, f"expected a sandbox-create debug log, got: {[r.message for r in caplog.records]}"
    msg = matching[-1].message
    assert sb.object_id in msg
    assert "create rpc:" in msg
    assert image.object_id in msg
    assert secret.object_id in msg

    sb.terminate()


def test_experimental_sandbox_create_logs_per_dependency_timing(app, servicer, client, caplog):
    """V2 _create_v2_sandbox emits the same per-dependency debug log."""
    import logging

    image = Image.debian_slim().add_local_python_source("modal", copy=True)
    # Use a named secret: `Secret.from_dict` is inlined as an ephemeral secret and never
    # resolved as a dependency, so it would not appear in the per-dependency timing log.
    Secret.objects.create("my-secret", {"FOO": "bar"}, client=client)
    secret = Secret.from_name("my-secret")

    with caplog.at_level(logging.DEBUG, logger="modal-client"):
        sb = _create_v2_sandbox("echo", "hi", app=app, image=image, secrets=[secret])

    matching = [r for r in caplog.records if "created in" in r.message and "dependencies:" in r.message]
    assert matching, f"expected a sandbox-create debug log, got: {[r.message for r in caplog.records]}"
    msg = matching[-1].message
    assert sb.object_id in msg
    assert "create rpc:" in msg
    assert image.object_id in msg
    assert secret.object_id in msg

    sb.terminate()


@ignore_deprecated_network_apis
def test_sandbox_create_outbound_policy_v1(app, servicer, client):
    Secret.objects.create("my-secret", {"API_KEY": "k"}, client=client)
    policy = (
        modal.experimental.OutboundPolicy()
        .with_header_replacement(
            domain="api.example.com",
            secret=Secret.from_name("my-secret"),
            headers={"Authorization": "Bearer $API_KEY"},
        )
        .with_header_replacement(domain="*.example.com", headers={"X-Static": "plain"})
    )

    Sandbox.create("echo", "hi", app=app, _experimental_outbound_policy=policy)

    replacements = servicer.sandbox_defs[0].experimental_outbound_policy.header_replacements
    assert len(replacements) == 2
    assert replacements[0].domain == "api.example.com"
    assert replacements[0].secret_id  # resolved to a server-side secret id
    assert dict(replacements[0].headers) == {"Authorization": "Bearer $API_KEY"}
    assert replacements[1].domain == "*.example.com"
    assert replacements[1].secret_id == ""
    assert dict(replacements[1].headers) == {"X-Static": "plain"}


@pytest.mark.parametrize("sandbox_v2", [False, True])
def test_sandbox_create_outbound_policy_rejects_block_network(app, monkeypatch, sandbox_v2):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1" if sandbox_v2 else "0")
    policy = modal.experimental.OutboundPolicy().with_header_replacement(domain="example.com", headers={"a": "b"})
    with pytest.raises(
        InvalidError, match="`_experimental_outbound_policy` cannot be used when `block_network` is enabled"
    ):
        Sandbox.create("echo", "hi", app=app, block_network=True, _experimental_outbound_policy=policy)


@pytest.mark.parametrize("sandbox_v2", [False, True])
def test_sandbox_create_outbound_policy_rejects_domain_allowlist(app, monkeypatch, sandbox_v2):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1" if sandbox_v2 else "0")
    policy = modal.experimental.OutboundPolicy().with_header_replacement(domain="example.com", headers={"a": "b"})
    with pytest.raises(
        InvalidError, match="`_experimental_outbound_policy` cannot be used with `outbound_domain_allowlist`"
    ):
        Sandbox.create(
            "echo", "hi", app=app, outbound_domain_allowlist=["example.com"], _experimental_outbound_policy=policy
        )


@ignore_deprecated_network_apis
def test_sandbox_create_outbound_policy_allows_cidr_only_allowlist(app, servicer):
    policy = modal.experimental.OutboundPolicy().with_header_replacement(domain="example.com", headers={"a": "b"})
    Sandbox.create("echo", "hi", app=app, outbound_cidr_allowlist=["10.0.0.0/8"], _experimental_outbound_policy=policy)
    assert servicer.sandbox_defs[0].HasField("experimental_outbound_policy")


@ignore_deprecated_network_apis
def test_sandbox_create_outbound_policy_v2(app, servicer, client, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1")
    Secret.objects.create("my-secret", {"API_KEY": "k"}, client=client)
    policy = modal.experimental.OutboundPolicy().with_header_replacement(
        domain="api.example.com",
        secret=Secret.from_name("my-secret"),
        headers={"Authorization": "Bearer $API_KEY"},
    )

    with servicer.intercept() as ctx:
        Sandbox.create("echo", "hi", app=app, _experimental_outbound_policy=policy)
        (req,) = ctx.get_requests("SandboxCreateV2")

    (replacement,) = req.definition.experimental_outbound_policy.header_replacements
    assert replacement.domain == "api.example.com"
    assert replacement.secret_id
    assert dict(replacement.headers) == {"Authorization": "Bearer $API_KEY"}


def test_sandbox_create_no_outbound_policy_unset(app, servicer):
    Sandbox.create("echo", "hi", app=app)
    assert not servicer.sandbox_defs[0].HasField("experimental_outbound_policy")
    assert not servicer.sandbox_defs[0].HasField("outbound_policy")


def _routed_outbound_policy(secret: Secret) -> modal.OutboundPolicy:
    return modal.OutboundPolicy(
        allow_tls_decryption=True,
        routes=[
            modal.OutboundRoute.https(
                domains=["*.mydomain.com", "mydomain.org"],
                header_replacements=[{"secret": secret, "headers": {"Authorization": "Bearer $API_TOKEN"}}],
            ),
            modal.OutboundRoute.tls(domains=["*.github.com"]),
            modal.OutboundRoute.ip(cidrs=["203.0.113.0/24"]),
            modal.OutboundRoute.any().block(),
        ],
    )


def _assert_routed_outbound_policy(definition: api_pb2.Sandbox, secret: Secret) -> None:
    P = api_pb2.OutboundPolicy
    assert not definition.HasField("experimental_outbound_policy")
    assert definition.network_access.network_access_type == api_pb2.NetworkAccess.NetworkAccessType.OPEN
    assert definition.outbound_policy == P(
        tls_decryption=P.TLSDecryption(allowed=True),
        routes=[
            P.Route(
                https=P.HTTPSRoute(
                    domains=["*.mydomain.com", "mydomain.org"],
                    header_replacements=[
                        P.HeaderReplacement(secret_id=secret.object_id, headers={"Authorization": "Bearer $API_TOKEN"})
                    ],
                )
            ),
            P.Route(tls=P.TLSRoute(domains=["*.github.com"])),
            P.Route(ip=P.IPRoute(cidrs=["203.0.113.0/24"])),
            P.Route(any=P.AnyRoute(redirect=P.Redirect(block=P.Redirect.Block()))),
        ],
    )


def test_sandbox_create_routed_outbound_policy_v1(app, servicer, client):
    Secret.objects.create("my-secret", {"API_TOKEN": "t"}, client=client)
    secret = Secret.from_name("my-secret")

    Sandbox.create("echo", "hi", app=app, outbound_policy=_routed_outbound_policy(secret))

    # The policy's secret is resolved as part of creating the Sandbox.
    assert secret.object_id.startswith("st-")
    _assert_routed_outbound_policy(servicer.sandbox_defs[0], secret)


def test_sandbox_create_routed_outbound_policy_v2(app, servicer, client, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1")
    Secret.objects.create("my-secret", {"API_TOKEN": "t"}, client=client)
    secret = Secret.from_name("my-secret")

    with servicer.intercept() as ctx:
        Sandbox.create("echo", "hi", app=app, outbound_policy=_routed_outbound_policy(secret))
        (req,) = ctx.get_requests("SandboxCreateV2")

    assert secret.object_id.startswith("st-")
    _assert_routed_outbound_policy(req.definition, secret)


def _local_secret_policy() -> modal.OutboundPolicy:
    secret = Secret.from_dict({"API_TOKEN": "local-token"})
    return modal.OutboundPolicy(
        allow_tls_decryption=True,
        routes=[
            modal.OutboundRoute.https(
                domains=["api.example.com"],
                header_replacements=[{"secret": secret, "headers": {"Authorization": "Bearer $API_TOKEN"}}],
            ),
            modal.OutboundRoute.any().block(),
        ],
    )


def test_sandbox_create_outbound_policy_sends_from_dict_secret_values(app, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1")

    with servicer.intercept() as ctx:
        Sandbox.create("echo", "hi", app=app, outbound_policy=_local_secret_policy())
        (req,) = ctx.get_requests("SandboxCreateV2")

    (replacement,) = req.definition.outbound_policy.routes[0].https.header_replacements
    assert replacement.secret_id == ""
    assert replacement.ephemeral_secret_ref == "0"
    assert dict(req.outbound_policy_ephemeral_secrets["0"].contents) == {"API_TOKEN": "local-token"}
    # The `Secret.from_dict` values aren't created as a server-side Secret.
    assert not ctx.get_requests("SecretGetOrCreate")


def test_sandbox_create_outbound_policy_local_secrets_need_v2(app, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "0")
    with pytest.raises(InvalidError, match="or when the `sandbox_v2` setting is turned off"):
        Sandbox.create("echo", "hi", app=app, outbound_policy=_local_secret_policy())


@pytest.mark.parametrize("sandbox_v2", [False, True])
def test_sandbox_set_outbound_policy_sends_from_dict_secret_values(app, servicer, monkeypatch, sandbox_v2):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1" if sandbox_v2 else "0")
    sb = Sandbox.create("sleep", "infinity", app=app)

    if not sandbox_v2:
        with pytest.raises(InvalidError, match="or when the `sandbox_v2` setting is turned off"):
            sb.set_outbound_policy(_local_secret_policy())
        return
    with servicer.intercept() as ctx:
        sb.set_outbound_policy(_local_secret_policy())
        (req,) = ctx.get_requests("SandboxSetOutboundPolicyV2")
    assert req.outbound_policy.routes[0].https.header_replacements[0].ephemeral_secret_ref == "0"
    assert dict(req.outbound_policy_ephemeral_secrets["0"].contents) == {"API_TOKEN": "local-token"}


@pytest.mark.parametrize("sandbox_v2", [False, True])
def test_sandbox_create_routed_outbound_policy_allows_proxy(app, servicer, monkeypatch, sandbox_v2):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1" if sandbox_v2 else "0")
    policy = modal.OutboundPolicy(routes=[modal.OutboundRoute.any()])
    Sandbox.create("echo", "hi", app=app, proxy=Proxy.from_name("my-proxy"), outbound_policy=policy)
    definition = servicer.sandbox_defs[0]
    assert definition.proxy_id == "pr-123"
    assert definition.HasField("outbound_policy")


@pytest.mark.parametrize("sandbox_v2", [False, True])
@pytest.mark.parametrize(
    "kwargs,error",
    [
        (
            {"block_network": True},
            "`outbound_policy` cannot be used when `block_network` is enabled; "
            "end the policy's routes with `OutboundRoute.any().block()` instead",
        ),
        (
            {"outbound_cidr_allowlist": ["10.0.0.0/8"]},
            "cannot be used with `outbound_cidr_allowlist`; use an `OutboundRoute.ip(cidrs=[...])` route",
        ),
        ({"outbound_cidr_allowlist": []}, "cannot be used with `outbound_cidr_allowlist`"),
        (
            {"outbound_domain_allowlist": ["example.com"]},
            "`outbound_policy` cannot be used with `outbound_domain_allowlist`; "
            "use an `OutboundRoute.tls(domains=[...])` route",
        ),
        (
            {
                "_experimental_outbound_policy": modal.experimental.OutboundPolicy().with_header_replacement(
                    domain="example.com", headers={"a": "b"}
                )
            },
            "`outbound_policy` cannot be used with `_experimental_outbound_policy`; "
            "use `OutboundRoute.https(domains=[...], header_replacements=[...])` routes",
        ),
    ],
)
def test_sandbox_create_routed_outbound_policy_rejects_conflicting_options(
    app, servicer, monkeypatch, sandbox_v2, kwargs, error
):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1" if sandbox_v2 else "0")
    policy = modal.OutboundPolicy(routes=[modal.OutboundRoute.any()])
    with pytest.raises(InvalidError, match=re.escape(error)):
        Sandbox.create("echo", "hi", app=app, outbound_policy=policy, **kwargs)
    assert not servicer.sandbox_defs


@pytest.mark.parametrize("sandbox_v2", [False, True])
def test_sandbox_create_routed_outbound_policy_validates(app, servicer, monkeypatch, sandbox_v2):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1" if sandbox_v2 else "0")
    policy = modal.OutboundPolicy(
        routes=[modal.OutboundRoute.https(domains=["example.com"]), modal.OutboundRoute.any()]
    )
    with pytest.raises(InvalidError, match="HTTPS routes require `allow_tls_decryption=True`"):
        Sandbox.create("echo", "hi", app=app, outbound_policy=policy)
    assert not servicer.sandbox_defs


@pytest.mark.parametrize("sandbox_v2", [False, True])
def test_sandbox_create_rejects_swapped_outbound_policy_classes(app, servicer, monkeypatch, sandbox_v2):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1" if sandbox_v2 else "0")
    with pytest.raises(
        InvalidError,
        match=re.escape("`outbound_policy` got a `modal.experimental.OutboundPolicy`, which is deprecated"),
    ):
        Sandbox.create("echo", "hi", app=app, outbound_policy=modal.experimental.OutboundPolicy())  # type: ignore[arg-type]
    with pytest.raises(
        InvalidError,
        match=re.escape("`_experimental_outbound_policy` got a `modal.OutboundPolicy`; pass it as `outbound_policy`"),
    ):
        Sandbox.create(
            "echo",
            "hi",
            app=app,
            _experimental_outbound_policy=modal.OutboundPolicy(routes=[modal.OutboundRoute.any()]),  # type: ignore[arg-type]
        )
    assert not servicer.sandbox_defs


@pytest.mark.parametrize("sandbox_v2", [False, True])
def test_sandbox_set_outbound_policy(app, servicer, client, monkeypatch, sandbox_v2):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1" if sandbox_v2 else "0")
    Secret.objects.create("my-secret", {"API_KEY": "k"}, client=client)
    sb = Sandbox.create("sleep", "infinity", app=app)
    secret = Secret.from_name("my-secret")
    policy = modal.OutboundPolicy(
        allow_tls_decryption=True,
        routes=[
            modal.OutboundRoute.https(
                domains=["api.example.com"],
                header_replacements=[{"secret": secret, "headers": {"Authorization": "Bearer $API_KEY"}}],
            ),
            modal.OutboundRoute.ip(cidrs=["203.0.113.0/24"]),
            modal.OutboundRoute.any().block(),
        ],
    )

    with servicer.intercept() as ctx:
        sb.set_outbound_policy(policy)

    rpc = "SandboxSetOutboundPolicyV2" if sandbox_v2 else "SandboxSetOutboundPolicy"
    assert len(ctx.get_requests(rpc)) == 1
    sent = servicer.sandbox_outbound_policies[sb.object_id]
    assert sent.tls_decryption.allowed
    https, ip, any_route = sent.routes
    assert list(https.https.domains) == ["api.example.com"]
    (replacement,) = https.https.header_replacements
    assert replacement.secret_id == secret.object_id
    assert dict(replacement.headers) == {"Authorization": "Bearer $API_KEY"}
    assert list(ip.ip.cidrs) == ["203.0.113.0/24"]
    assert any_route.any.redirect.HasField("block")


@pytest.mark.parametrize(
    "policy, error",
    [
        (
            modal.OutboundPolicy(
                routes=[modal.OutboundRoute.https(domains=["example.com"]), modal.OutboundRoute.any()],
            ),
            "HTTPS routes require `allow_tls_decryption=True`",
        ),
        (
            modal.experimental.OutboundPolicy(),
            "`outbound_policy` got a `modal.experimental.OutboundPolicy`, which is deprecated",
        ),
        ({"routes": []}, "`outbound_policy` must be a `modal.OutboundPolicy`, got dict"),
    ],
)
def test_sandbox_set_outbound_policy_validates(app, servicer, policy, error):
    sb = Sandbox.create("sleep", "infinity", app=app)

    with servicer.intercept() as ctx:
        with pytest.raises(InvalidError, match=re.escape(error)):
            sb.set_outbound_policy(policy)

    assert not ctx.get_requests("SandboxSetOutboundPolicy")
    assert not ctx.get_requests("SandboxSetOutboundPolicyV2")
    assert sb.object_id not in servicer.sandbox_outbound_policies


def _set_outbound_policy_responder(servicer, failures: list[Status]):
    """A `SandboxSetOutboundPolicyV2` responder that fails with each of `failures` in turn, then succeeds."""
    remaining = list(failures)

    async def respond(servicer, stream):
        request = await stream.recv_message()
        if remaining:
            raise GRPCError(remaining.pop(0), "failed")
        servicer.sandbox_outbound_policies[request.sandbox_id] = request.outbound_policy
        await stream.send_message(api_pb2.SandboxSetOutboundPolicyResponse())

    return respond


def test_sandbox_set_outbound_policy_waits_for_a_starting_sandbox(app, servicer, monkeypatch):
    monkeypatch.setattr(modal.sandbox._common, "_SET_OUTBOUND_POLICY_STARTING_INTERVAL", 0.0)
    sb = Sandbox.create("sleep", "infinity", app=app)

    # More UNAVAILABLE replies than the client's usual retries absorb.
    with servicer.intercept() as ctx:
        ctx.set_responder(
            "SandboxSetOutboundPolicyV2", _set_outbound_policy_responder(servicer, [Status.UNAVAILABLE] * 6)
        )
        sb.set_outbound_policy(modal.OutboundPolicy(routes=[modal.OutboundRoute.any().block()]))

    assert len(ctx.get_requests("SandboxSetOutboundPolicyV2")) == 7
    assert servicer.sandbox_outbound_policies[sb.object_id].routes[0].any.redirect.HasField("block")


def test_sandbox_set_outbound_policy_stops_waiting_for_a_starting_sandbox(app, servicer, monkeypatch):
    monkeypatch.setattr(modal.sandbox._common, "_SET_OUTBOUND_POLICY_STARTING_TIMEOUT", 0.0)
    sb = Sandbox.create("sleep", "infinity", app=app)

    with servicer.intercept() as ctx:
        ctx.set_responder(
            "SandboxSetOutboundPolicyV2", _set_outbound_policy_responder(servicer, [Status.UNAVAILABLE] * 6)
        )
        with pytest.raises(modal.exception.ServiceError, match="failed"):
            sb.set_outbound_policy(modal.OutboundPolicy(routes=[modal.OutboundRoute.any()]))

    # The client's usual retries, and no more.
    assert len(ctx.get_requests("SandboxSetOutboundPolicyV2")) == DEFAULT_MAX_RETRIES + 1


@pytest.mark.parametrize(
    "status, exception",
    [
        (Status.INTERNAL, modal.exception.InternalError),
        (Status.UNKNOWN, modal.exception.ServiceError),
        (Status.DEADLINE_EXCEEDED, modal.exception.ServiceError),
    ],
)
def test_sandbox_set_outbound_policy_surfaces_a_failure_on_a_running_sandbox(
    app, servicer, monkeypatch, status, exception
):
    monkeypatch.setattr(modal.sandbox._common, "_SET_OUTBOUND_POLICY_STARTING_INTERVAL", 0.0)
    sb = Sandbox.create("sleep", "infinity", app=app)

    with servicer.intercept() as ctx:
        ctx.set_responder("SandboxSetOutboundPolicyV2", _set_outbound_policy_responder(servicer, [status] * 10))
        with pytest.raises(exception, match="failed"):
            sb.set_outbound_policy(modal.OutboundPolicy(routes=[modal.OutboundRoute.any()]))

    # Only the client's usual retries: a failure on a running Sandbox isn't waited out.
    assert len(ctx.get_requests("SandboxSetOutboundPolicyV2")) == DEFAULT_MAX_RETRIES + 1


@pytest.mark.parametrize(
    "status, exception",
    [
        (Status.INVALID_ARGUMENT, InvalidError),
        (Status.FAILED_PRECONDITION, modal.exception.ConflictError),
        (Status.RESOURCE_EXHAUSTED, modal.exception.ResourceExhaustedError),
        (Status.NOT_FOUND, modal.exception.NotFoundError),
    ],
)
def test_sandbox_set_outbound_policy_surfaces_rejections(app, servicer, status, exception):
    sb = Sandbox.create("sleep", "infinity", app=app)

    async def rejected(servicer, stream):
        await stream.recv_message()
        raise GRPCError(status, "rejected")

    with servicer.intercept() as ctx:
        ctx.set_responder("SandboxSetOutboundPolicyV2", rejected)
        with pytest.raises(exception, match="rejected"):
            sb.set_outbound_policy(modal.OutboundPolicy(routes=[modal.OutboundRoute.any()]))

    assert len(ctx.get_requests("SandboxSetOutboundPolicyV2")) == 1


@ignore_deprecated_network_apis
def test_sandbox_update_outbound_policy_rejects_the_route_based_policy(app, servicer):
    sb = Sandbox.create("sleep", "infinity", app=app)

    with pytest.raises(
        InvalidError,
        match=re.escape("got a `modal.OutboundPolicy`; use `Sandbox.set_outbound_policy` instead"),
    ):
        sb._experimental_update_outbound_policy(
            modal.OutboundPolicy(routes=[modal.OutboundRoute.any()])  # type: ignore[arg-type]
        )


@ignore_deprecated_network_apis
def test_sandbox_update_outbound_policy(app, servicer, client):
    Secret.objects.create("my-secret", {"API_KEY": "k"}, client=client)
    sb = Sandbox.create("sleep", "infinity", app=app)
    secret = Secret.from_name("my-secret")
    policy = modal.experimental.OutboundPolicy().with_header_replacement(
        domain="api.example.com",
        secret=secret,
        headers={"Authorization": "Bearer $API_KEY"},
    )

    with (
        servicer.task_command_router.intercept() as tcr_ctx,
        pytest.warns(DeprecationError, match="`Sandbox._experimental_update_outbound_policy` .* modal 1.8.0"),
    ):
        sb._experimental_update_outbound_policy(policy)

    (req,) = tcr_ctx.get_requests("TaskSetOutboundPolicy")
    (replacement,) = req.experimental_outbound_policy.header_replacements
    assert replacement.domain == "api.example.com"
    assert replacement.secret_id == secret.object_id
    assert dict(replacement.headers) == {"Authorization": "Bearer $API_KEY"}
