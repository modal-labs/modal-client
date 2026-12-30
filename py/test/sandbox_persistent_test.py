# Copyright Modal Labs 2026
import asyncio
import io
import pickle
import pytest
import sys
from unittest import mock

from grpclib import GRPCError, Status

import modal
from modal import App, Image, Sandbox
from modal._serialization import deserialize, serialize
from modal._utils.async_utils import synchronize_api, synchronizer
from modal.exception import (
    ClientClosed,
    ConflictError,
    DeprecationError,
    InvalidError,
    NotFoundError,
    RemoteError,
    ResourceExhaustedError,
    SandboxPaused,
    SandboxTerminatedError,
    ServiceError,
)
from modal.experimental import OutboundPolicy
from modal.sandbox._impl_persistent import (
    PERSISTENT_SANDBOX_DRAIN_TIMEOUT,
    PERSISTENT_SANDBOX_SESSION_IDLE_TIMEOUT,
    PERSISTENT_SANDBOX_SESSION_TIMEOUT,
    SandboxImplPersistent,
)
from modal_proto import api_pb2, task_command_router_pb2 as sr_pb2

from .supports.skip import skip_windows

# Covers the outbound network APIs that `outbound_policy` and `Sandbox.set_outbound_policy` replace.
ignore_deprecated_network_apis = pytest.mark.filterwarnings(
    "ignore:.*(`outbound_(cidr|domain)_allowlist`|`_experimental_outbound_policy`"
    "|`Sandbox._experimental_(set_outbound_network_policy|update_outbound_policy)`) is deprecated"
    ":modal.exception.DeprecationError"
)


@pytest.fixture
def app(client):
    return App.lookup("persistent-app", create_if_missing=True, client=client)


def _impl(sb):
    return synchronizer._translate_in(sb)._impl


@pytest.fixture
def explicit_resume(monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_EXPLICIT_RESUME", "1")


def _create(app, client, **kwargs):
    kwargs.setdefault("timeout", None)
    return Sandbox.create(app=app, _experimental_persistent=True, client=client, **kwargs)


@pytest.mark.parametrize("running_loop", [False, True], ids=["sync-thread", "asyncio-run"])
def test_persistent_sandbox_from_id_stdio_constructed_off_loop(app, client, servicer, running_loop):
    sandbox_id = _create(app, client).object_id
    assert sandbox_id.startswith("sx-")

    def construct():
        sandbox = Sandbox.from_id(sandbox_id, client=client)
        return sandbox.stdout, sandbox.stdin

    async def construct_in_loop():
        assert asyncio.get_running_loop() != synchronizer._get_loop(start=False)
        return construct()

    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        reader, writer = asyncio.run(construct_in_loop()) if running_loop else construct()
        assert ctx.calls == []
        assert tcr_ctx.calls == []
        with pytest.raises(NotImplementedError):
            reader.read()
        with pytest.raises(NotImplementedError):
            writer.write(b"input")


@synchronize_api
async def _deserialize(data, client):
    return deserialize(data, client)


@pytest.mark.parametrize("terminated", [False, True])
@pytest.mark.parametrize("from_id", [False, True])
def test_persistent_sandbox_id_roundtrip(app, client, servicer, terminated, from_id):
    sb = _create(app, client)
    if terminated:
        sb.terminate()
    if from_id:
        sb = Sandbox.from_id(sb.object_id, client=client)

    class MetadataUnpickler(pickle.Unpickler):
        def persistent_load(self, pid):
            return pid

    data = serialize(sb)
    assert MetadataUnpickler(io.BytesIO(data)).load() == (sb.object_id, "o", None)
    with servicer.intercept() as ctx:
        restored = _deserialize(data, client)
        assert restored.object_id == sb.object_id
        assert not ctx.get_requests("SxSandboxGet")
        assert restored.poll() == sb.poll()
        assert len(ctx.get_requests("SxSandboxGet")) == (1 if terminated and not from_id else 2)
        assert not ctx.get_requests("SxSandboxResume")
        if terminated:
            with pytest.raises(SandboxTerminatedError, match="has been terminated"):
                restored._experimental_resume()


@pytest.mark.parametrize("has_result", [False, True])
def test_persistent_sandbox_ignores_serialized_metadata(app, client, servicer, has_result):
    sandbox = _create(app, client)

    class LegacyPickler(pickle.Pickler):
        def persistent_id(self, obj):
            if obj is sandbox:
                return (
                    sandbox.object_id,
                    "o",
                    api_pb2.SandboxHandleMetadata(
                        app_id="ap-stale",
                        result=api_pb2.GenericResult(
                            status=(
                                api_pb2.GenericResult.GENERIC_STATUS_TERMINATED
                                if has_result
                                else api_pb2.GenericResult.GENERIC_STATUS_UNSPECIFIED
                            )
                        ),
                    ),
                )
            return None

    buf = io.BytesIO()
    LegacyPickler(buf).dump(sandbox)
    with servicer.intercept() as ctx:
        restored = _deserialize(buf.getvalue(), client)
        assert restored.returncode is None
        assert not ctx.get_requests("SxSandboxGet")
        assert restored.poll() is None
        assert len(ctx.get_requests("SxSandboxGet")) == 1
        assert not ctx.get_requests("SxSandboxResume")


@pytest.mark.parametrize("terminated", [False, True])
@skip_windows("Needs subprocess support")
def test_deserialized_persistent_sandbox_adopts_lookup_session(app, client, servicer, terminated):
    sb = _create(app, client)
    if terminated:
        sb.terminate()
    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        restored = _deserialize(serialize(sb), client)
        assert not ctx.get_requests("SxSandboxGet")
        if terminated:
            with pytest.raises(SandboxTerminatedError, match="has been terminated"):
                restored.exec("echo", "hello")
        else:
            process = restored.exec("echo", "hello")
            assert process.stdout.read() == "hello\n"
            assert process.wait() == 0
            assert len(tcr_ctx.get_requests("TaskExecStart")) == 1
        assert len(ctx.get_requests("SxSandboxSessionWaitStart")) == 1
        assert not ctx.get_requests("SxSandboxGet")
        assert not ctx.get_requests("SxSandboxResume")


def test_deserialized_persistent_sandbox_unknown_id(app, client, servicer):
    sb = _create(app, client)
    restored = _deserialize(serialize(sb), client)
    servicer.persistent_sandbox_create_requests.clear()
    with pytest.raises(NotFoundError):
        restored.poll()


def test_deserialized_persistent_sandbox_wait_uses_lookup(app, client, servicer):
    sb = _create(app, client)
    sb.terminate()
    with servicer.intercept() as ctx:
        restored = _deserialize(serialize(sb), client)
        restored.wait(raise_on_termination=False)
        assert restored.returncode is not None
        assert len(ctx.get_requests("SxSandboxGet")) == 1
        assert not ctx.get_requests("SxSandboxResume")


def test_persistent_sandbox_create(app, client, servicer):
    sb = _create(app, client)

    assert sb.object_id == "sx-0000000000000000000000001"
    assert sb._get_app_id() == app.app_id
    [req] = servicer.persistent_sandbox_create_requests
    assert not req.definition.name
    assert req.definition.timeout_secs == PERSISTENT_SANDBOX_SESSION_TIMEOUT
    assert req.definition.idle_timeout_secs == PERSISTENT_SANDBOX_SESSION_IDLE_TIMEOUT
    assert req.definition.drain_timeout_secs == PERSISTENT_SANDBOX_DRAIN_TIMEOUT
    assert not servicer.sandbox_create_v2_requests
    assert sb.poll() is None


def test_persistent_sandbox_tags_are_set_at_create(app, client, servicer):
    with servicer.intercept() as ctx:
        sb = _create(app, client, tags={"team": "core", "env": "prod"})
        [req] = servicer.persistent_sandbox_create_requests
        assert {tag.tag_name: tag.tag_value for tag in req.tags} == {"team": "core", "env": "prod"}

        assert sb.get_tags() == {"team": "core", "env": "prod"}
        assert Sandbox.from_id(sb.object_id, client=client).get_tags() == {"team": "core", "env": "prod"}
        assert not ctx.get_requests("SxSandboxResume"), "reading the tags doesn't resume the Sandbox"


def test_persistent_sandbox_listed_with_the_apps_other_sandboxes(app, client, servicer):
    persistent = _create(app, client, tags={"team": "core"})
    regular = Sandbox.create("sleep", "100", app=app, client=client)

    with servicer.intercept() as ctx:
        listed = {sb.object_id: sb for sb in Sandbox.list(app_id=app.app_id, client=client)}

    assert set(listed) == {persistent.object_id, regular.object_id}
    assert listed[persistent.object_id]._get_app_id() == app.app_id
    assert listed[persistent.object_id].get_tags() == {"team": "core"}
    (request,) = ctx.get_requests("SandboxListPage")
    assert request.app_id == app.app_id
    assert ctx.get_requests("SandboxListV2") == []


def test_persistent_sandbox_list_filters_on_tags(app, client, servicer):
    persistent = _create(app, client, tags={"team": "core"})
    Sandbox.create("sleep", "100", app=app, client=client)

    with servicer.intercept() as ctx:
        listed = [sb.object_id for sb in Sandbox.list(app_id=app.app_id, tags={"team": "core"}, client=client)]

    assert listed == [persistent.object_id]
    (request,) = ctx.get_requests("SandboxListPage")
    assert {tag.tag_name: tag.tag_value for tag in request.tags} == {"team": "core"}


def test_persistent_sandbox_list_follows_page_tokens(app, client, servicer):
    created = [_create(app, client).object_id for _ in range(2)]
    created.append(Sandbox.create("sleep", "100", app=app, client=client).object_id)
    servicer.sandbox_list_page_size = 1

    with servicer.intercept() as ctx:
        listed = [sb.object_id for sb in Sandbox.list(app_id=app.app_id, client=client)]

    assert sorted(listed) == sorted(created)
    assert [request.page_token for request in ctx.get_requests("SandboxListPage")] == ["", "1", "2"]


def test_persistent_sandbox_list_skips_entries_of_unknown_kinds(app, client, servicer):
    with servicer.intercept() as ctx:
        ctx.add_response(
            "SandboxListPage",
            api_pb2.SandboxListPageResponse(
                sandboxes=[
                    api_pb2.SandboxEntry(),
                    api_pb2.SandboxEntry(sx_sandbox=api_pb2.SxSandboxInfo(sx_id="sx-" + "1" * 25, app_id=app.app_id)),
                ]
            ),
        )
        listed = [sb.object_id for sb in Sandbox.list(app_id=app.app_id, client=client)]

    assert listed == ["sx-" + "1" * 25]


def test_persistent_sandbox_without_tags(app, client, servicer):
    sb = _create(app, client)
    [req] = servicer.persistent_sandbox_create_requests
    assert not req.tags
    assert sb.get_tags() == {}


@pytest.mark.parametrize("explicit_client", [False, True])
def test_persistent_sandbox_hydrates_client(app, client, container_client, servicer, monkeypatch, explicit_client):
    sb = _create(app, client)
    monkeypatch.setattr(synchronizer._translate_in(client), "_snapshotted", True)
    from_env = mock.AsyncMock(return_value=synchronizer._translate_in(container_client))
    monkeypatch.setattr("modal.client._Client.from_env", from_env)
    with servicer.intercept() as ctx:
        sb.hydrate(container_client if explicit_client else None)
        assert sb.client is container_client
        assert sb._is_hydrated
        assert ctx.calls == []
    assert from_env.await_count == (0 if explicit_client else 1)


def test_persistent_sandbox_rejects_local_secrets_in_outbound_policy(app, client, servicer):
    secret = modal.Secret.from_dict({"API_TOKEN": "local-token"})
    policy = modal.OutboundPolicy(
        allow_tls_decryption=True,
        routes=[
            modal.OutboundRoute.https(
                domains=["api.example.com"],
                header_replacements=[{"secret": secret, "headers": {"Authorization": "Bearer $API_TOKEN"}}],
            ),
            modal.OutboundRoute.any(),
        ],
    )
    with servicer.intercept() as ctx:
        with pytest.raises(InvalidError, match="Ephemeral credentials are not supported by persistent Sandboxes"):
            _create(app, client, outbound_policy=policy)
    assert not servicer.persistent_sandbox_create_requests
    assert not ctx.get_requests("ImageGetOrCreate")


def test_persistent_sandbox_drain_timeout(app, client, servicer):
    _create(app, client, experimental_options={"drain_timeout_secs": 300, "enable_exit_snapshot": True})

    [req] = servicer.persistent_sandbox_create_requests
    assert req.definition.drain_timeout_secs == 300
    assert dict(req.definition.experimental_options_v2) == {"enable_exit_snapshot": "True"}


def test_persistent_sandbox_rejects_drain_timeout_of_wrong_type(app, client, servicer):
    with pytest.raises(InvalidError, match="must be an int"):
        _create(app, client, experimental_options={"drain_timeout_secs": "60"})
    assert not servicer.persistent_sandbox_create_requests


@pytest.mark.parametrize("drain_timeout", [0, 601])
def test_persistent_sandbox_rejects_drain_timeout_out_of_range(app, client, servicer, drain_timeout):
    with pytest.raises(InvalidError, match="must be between 1 and 600 seconds"):
        _create(app, client, experimental_options={"drain_timeout_secs": drain_timeout})
    assert not servicer.persistent_sandbox_create_requests


def test_regular_sandbox_rejects_drain_timeout(app, client, servicer):
    with pytest.raises(InvalidError, match="only supported for experimental persistent Sandboxes"):
        Sandbox.create(app=app, experimental_options={"drain_timeout_secs": 60}, client=client)
    assert not servicer.sandbox_create_v2_requests


def test_persistent_sandbox_session_timeouts(app, client, servicer):
    _create(
        app,
        client,
        experimental_options={
            "persistent_sandbox_session_timeout": 7200,
            "persistent_sandbox_session_idle_timeout": 600,
            "enable_exit_snapshot": True,
        },
    )

    [req] = servicer.persistent_sandbox_create_requests
    assert req.definition.timeout_secs == 7200
    assert req.definition.idle_timeout_secs == 600
    assert dict(req.definition.experimental_options_v2) == {"enable_exit_snapshot": "True"}


@pytest.mark.parametrize(
    "option, value, match",
    [
        ("persistent_sandbox_session_timeout", "3600", "must be an int"),
        ("persistent_sandbox_session_timeout", 0, "must be positive"),
        ("persistent_sandbox_session_idle_timeout", 1.5, "must be an int"),
        ("persistent_sandbox_session_idle_timeout", -1, "must be positive"),
    ],
)
def test_persistent_sandbox_rejects_invalid_session_timeouts(app, client, servicer, option, value, match):
    with pytest.raises(InvalidError, match=match):
        _create(app, client, experimental_options={option: value})
    assert not servicer.persistent_sandbox_create_requests


@pytest.mark.parametrize("option", ["persistent_sandbox_session_timeout", "persistent_sandbox_session_idle_timeout"])
def test_regular_sandbox_rejects_session_timeouts(app, client, servicer, option):
    with pytest.raises(InvalidError, match="only supported for experimental persistent Sandboxes"):
        Sandbox.create(app=app, experimental_options={option: 600}, client=client)
    assert not servicer.sandbox_create_v2_requests


def test_persistent_sandbox_resume_on_connect(app, client, servicer):
    _create(app, client)
    _create(app, client, encrypted_ports=[8080], experimental_options={"resume_on_connect": True})

    default, opted_in = servicer.persistent_sandbox_create_requests
    assert not default.definition.resume_on_connect
    assert opted_in.definition.resume_on_connect
    assert not opted_in.definition.experimental_options_v2


def test_persistent_sandbox_rejects_resume_on_connect_of_wrong_type(app, client, servicer):
    with pytest.raises(InvalidError, match="must be a bool"):
        _create(app, client, experimental_options={"resume_on_connect": "true"})
    assert not servicer.persistent_sandbox_create_requests


def test_regular_sandbox_rejects_resume_on_connect(app, client, servicer):
    for value in (True, False):
        with pytest.raises(InvalidError, match="only supported for experimental persistent Sandboxes"):
            Sandbox.create(app=app, experimental_options={"resume_on_connect": value}, client=client)


def test_persistent_sandbox_create_requests_v2_oidc_subject(app, client, servicer):
    _create(app, client)

    [req] = servicer.persistent_sandbox_create_requests
    assert req.definition.oidc_subject_version == api_pb2.OIDC_SUBJECT_VERSION_V2


def test_persistent_sandbox_create_with_name_and_find_it_by_name(app, client, servicer):
    sb = _create(app, client, name="my-persistent-sandbox")
    [req] = servicer.persistent_sandbox_create_requests
    assert req.definition.name == "my-persistent-sandbox"

    with servicer.intercept() as ctx:
        found = Sandbox.from_name("my-app", "my-persistent-sandbox", client=client)
    assert found.object_id == sb.object_id
    assert type(synchronizer._translate_in(found)._impl) is SandboxImplPersistent
    (request,) = ctx.get_requests("SandboxGetByName")
    assert request.name == "my-persistent-sandbox"
    assert ctx.get_requests("SandboxGetFromName") == []


@pytest.mark.parametrize(
    "kwargs",
    [{"timeout": 300}, {"timeout": 600}, {"timeout": None, "idle_timeout": 60}],
)
def test_persistent_sandbox_rejects_timeouts(app, client, servicer, kwargs):
    with pytest.raises(InvalidError, match="require `timeout=None` and don't support `idle_timeout`"):
        _create(app, client, **kwargs)
    assert not servicer.persistent_sandbox_create_requests


def test_persistent_sandbox_rejects_default_timeout(app, client):
    with pytest.raises(InvalidError, match="require `timeout=None`"):
        Sandbox.create(app=app, _experimental_persistent=True, client=client)


def test_regular_sandbox_rejects_timeout_none(app, client):
    with pytest.raises(InvalidError, match="only supported for experimental persistent Sandboxes"):
        Sandbox.create(app=app, timeout=None, client=client)


@pytest.mark.parametrize("kwargs", [{"gpu": "any"}, {"env": {"A": "1"}}])
def test_persistent_sandbox_rejects_unsupported_options(app, client, servicer, kwargs):
    with pytest.raises(InvalidError, match="not supported by persistent Sandboxes"):
        _create(app, client, **kwargs)
    assert not servicer.persistent_sandbox_create_requests


class _FakeClock:
    """A clock for retried requests that only moves when `advance` is called, once `install`ed."""

    def __init__(self, monkeypatch):
        self.now = 0.0
        self._monkeypatch = monkeypatch

    def time(self):
        return self.now

    def monotonic(self):
        return self.now

    def advance(self, seconds: float):
        self.now += seconds

    def install(self):
        from modal._utils import grpc_utils

        self._monkeypatch.setattr(grpc_utils, "time", self)


@pytest.fixture
def fake_resume_clock(monkeypatch):
    """Retry resumes without delay, on a fake clock."""
    import dataclasses

    from modal.sandbox import _impl_persistent

    retry = dataclasses.replace(_impl_persistent._RESUME_RETRY, base_delay=0, max_delay=0)
    monkeypatch.setattr(_impl_persistent, "_RESUME_RETRY", retry)
    return _FakeClock(monkeypatch)


def test_persistent_app_id_comes_from_lifecycle_info(app, client, servicer):
    created = _create(app, client)
    created._experimental_pause()
    looked_up = Sandbox.from_id(created.object_id, client=client)
    with servicer.intercept() as ctx:
        assert created._get_app_id() == app.app_id
        assert looked_up._get_app_id() == app.app_id
        assert looked_up._get_app_id() == app.app_id
        assert len(ctx.get_requests("SxSandboxGet")) == 1
        assert not ctx.get_requests("SandboxWaitV2")
        assert not ctx.get_requests("SxSandboxResume")


def test_persistent_sandbox_pause_does_not_wait_by_default(app, client, servicer):
    sb = _create(app, client)

    with servicer.intercept() as ctx:
        sb._experimental_pause()
        assert ctx.get_requests("SandboxWaitV2") == []
    assert len(servicer.persistent_sandbox_pause_requests) == 1


def test_persistent_sandbox_resume_waits_out_a_long_drain(app, client, servicer, fake_resume_clock):
    sb = _create(app, client)
    sb._experimental_pause()

    async def busy_for_15_minutes(servicer, stream):
        # The previous session drains, then saves its snapshot, for 15 minutes.
        await stream.recv_message()
        fake_resume_clock.advance(5 * 60)
        if fake_resume_clock.now < 15 * 60:
            raise GRPCError(Status.UNAVAILABLE, "busy")
        await stream.send_message(
            api_pb2.SxSandboxResumeResponse(
                sandbox_id="sb-resumed",
                sandbox=api_pb2.SxSandboxInfo(current_sandbox_id="sb-resumed", generation=2),
                access=api_pb2.SxSandboxSessionAccess(generation=2, sb_id="sb-resumed", task_id="ta-resumed"),
            )
        )

    with servicer.intercept() as ctx:
        ctx.set_responder("SxSandboxResume", busy_for_15_minutes)
        fake_resume_clock.install()
        sb._experimental_resume()
    assert fake_resume_clock.now >= 15 * 60


def test_persistent_sandbox_resume_gives_up_eventually(app, client, servicer, fake_resume_clock):
    sb = _create(app, client)
    sb._experimental_pause()

    async def busy(servicer, stream):
        await stream.recv_message()
        fake_resume_clock.advance(5 * 60)
        raise GRPCError(Status.UNAVAILABLE, "busy")

    with servicer.intercept() as ctx:
        ctx.set_responder("SxSandboxResume", busy)
        fake_resume_clock.install()
        with pytest.raises(modal.exception.TimeoutError, match="busy"):
            sb._experimental_resume()
    # Resuming gave up after 20 minutes of the fake clock.
    assert 20 * 60 <= fake_resume_clock.now <= 25 * 60


def test_persistent_sandbox_resume_retries_transient_errors(app, client, servicer, fake_resume_clock):
    sb = _create(app, client)
    sb._experimental_pause()
    calls = 0

    async def flaky(servicer, stream):
        nonlocal calls
        calls += 1
        await stream.recv_message()
        if calls == 1:
            raise GRPCError(Status.INTERNAL, "hiccup")
        await stream.send_message(
            api_pb2.SxSandboxResumeResponse(
                sandbox_id="sb-resumed",
                sandbox=api_pb2.SxSandboxInfo(current_sandbox_id="sb-resumed", generation=2),
                access=api_pb2.SxSandboxSessionAccess(generation=2, sb_id="sb-resumed", task_id="ta-resumed"),
            )
        )

    with servicer.intercept() as ctx:
        ctx.set_responder("SxSandboxResume", flaky)
        sb._experimental_resume()
    assert calls == 2


def test_persistent_sandbox_resume_stops_on_a_permanent_error(app, client, servicer, fake_resume_clock):
    sb = _create(app, client)
    sb._experimental_pause()
    calls = 0

    async def failed(servicer, stream):
        nonlocal calls
        calls += 1
        await stream.recv_message()
        raise GRPCError(Status.FAILED_PRECONDITION, "cannot be resumed")

    with servicer.intercept() as ctx:
        ctx.set_responder("SxSandboxResume", failed)
        with pytest.raises(ConflictError, match="cannot be resumed"):
            sb._experimental_resume()
    assert calls == 1
    # The failure is checked against the Sandbox's status once, in case it was terminated.
    assert len(ctx.get_requests("SxSandboxGet")) == 1


def test_persistent_sandbox_pause_resume(app, client, servicer):
    sb = _create(app, client)

    sb._experimental_pause()
    assert servicer._sandbox_terminated
    assert sb.poll() is None

    sb._experimental_resume()
    assert not servicer._sandbox_terminated
    assert servicer.persistent_sandbox_resumes == 1

    # Resuming a running persistent Sandbox keeps its session.
    sb._experimental_resume()
    assert servicer.persistent_sandbox_resumes == 1


@skip_windows("Needs subprocess support")
def test_persistent_sandbox_healthy_exec_reuses_session(app, client, servicer):
    sb = _create(app, client)
    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        for value in ("first", "second"):
            p = sb.exec("echo", value)
            assert p.stdout.read() == value + "\n"
            assert p.wait() == 0

    assert not ctx.get_requests("SxSandboxGet")
    assert not ctx.get_requests("SxSandboxResume")
    assert not ctx.get_requests("SandboxGetTaskIdV2")
    assert not ctx.get_requests("SandboxGetCommandRouterAccess")
    first, second = tcr_ctx.get_requests("TaskExecStart")
    assert first.task_id == second.task_id
    assert first.exec_id != second.exec_id


@pytest.mark.parametrize(
    "rejection",
    [
        GRPCError(Status.NOT_FOUND, "sandbox has stopped"),
        GRPCError(Status.FAILED_PRECONDITION, "draining", [sr_pb2.TaskShuttingDown()]),
    ],
)
@skip_windows("Needs subprocess support")
@pytest.mark.parametrize("disable_implicit_resume", [False, True])
def test_persistent_sandbox_resume_on_failed_operation(
    app, client, servicer, monkeypatch, rejection, disable_implicit_resume
):
    if disable_implicit_resume:
        monkeypatch.setenv("MODAL_SANDBOX_EXPLICIT_RESUME", "1")
    sb = _create(app, client)
    Sandbox.from_id(sb.object_id, client=client)._experimental_pause()

    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        tcr_ctx.add_response("TaskExecStart", rejection)
        if disable_implicit_resume:
            with pytest.raises(SandboxPaused):
                sb.exec("echo", "hello")
            assert not ctx.get_requests("SxSandboxResume")
            assert len(tcr_ctx.get_requests("TaskExecStart")) == 1

            sb._experimental_resume()
        p = sb.exec("echo", "hello")
        assert p.stdout.read() == "hello\n"
        assert p.wait() == 0

        assert len(ctx.get_requests("SxSandboxResume")) == 1
        assert len(tcr_ctx.get_requests("TaskExecStart")) == 2
    assert servicer.persistent_sandbox_resumes == 1


@skip_windows("Needs subprocess support")
def test_persistent_sandbox_from_id_requires_resume_to_switch_sessions(app, client, servicer, explicit_resume):
    sb = _create(app, client)
    sb2 = Sandbox.from_id(sb.object_id, client=client)
    sb2.poll()
    sb._experimental_pause()
    sb._experimental_resume()
    servicer.sandbox_task_ids["sb-v2-resumed-1"] = "ta-v2-resumed"

    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        assert sb2.poll() is None
        with pytest.raises(SandboxPaused):
            sb2.exec("echo", "hello")
        assert not tcr_ctx.get_requests("TaskExecStart")
        assert not ctx.get_requests("SxSandboxResume")
        assert len(ctx.get_requests("SxSandboxGet")) == 1

        sb2._experimental_resume()
        p = sb2.exec("echo", "hello")
        assert p.stdout.read() == "hello\n"
        assert p.wait() == 0

    [request] = tcr_ctx.get_requests("TaskExecStart")
    assert request.task_id == "ta-v2-resumed"


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["poll", "exec"])
@skip_windows("Needs subprocess support")
async def test_old_status_cannot_expire_a_resumed_session(app, client, servicer, operation, explicit_resume):
    sb = await Sandbox.create.aio(
        app=app,
        client=client,
        timeout=None,
        _experimental_persistent=True,
    )
    await Sandbox.from_id(sb.object_id, client=client)._experimental_pause.aio()

    async def delayed_status(servicer, stream):
        await stream.recv_message()
        await sb._experimental_resume.aio()
        if operation == "poll":
            await stream.send_message(
                api_pb2.SxSandboxGetResponse(
                    sandbox=api_pb2.SxSandboxInfo(current_sandbox_id="sb-v2-123", generation=1)
                )
            )
        else:
            await stream.send_message(
                api_pb2.SxSandboxSessionWaitStartResponse(
                    sandbox=api_pb2.SxSandboxInfo(current_sandbox_id="sb-v2-123", generation=1),
                    stopped=api_pb2.SxSandboxSessionStopped(generation=1),
                )
            )

    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        if operation == "poll":
            ctx.set_responder("SxSandboxGet", delayed_status)
            assert await sb.poll.aio() is None
        else:
            ctx.set_responder("SxSandboxSessionWaitStart", delayed_status)
            tcr_ctx.add_response("TaskExecStart", GRPCError(Status.NOT_FOUND, "task stopped"))
            with pytest.raises(SandboxPaused):
                await sb.exec.aio("true")
        process = await sb.exec.aio("true")
        assert await process.wait.aio() == 0
    if operation == "poll":
        assert len(ctx.get_requests("SxSandboxGet")) == 1
    else:
        assert len(ctx.get_requests("SxSandboxSessionWaitStart")) == 1


@skip_windows("Needs subprocess support")
def test_persistent_sandbox_from_id_running(app, client, servicer):
    sb = _create(app, client)

    with servicer.intercept() as ctx:
        sb2 = Sandbox.from_id(sb.object_id, client=client)
        assert ctx.calls == []
        assert sb2.object_id == sb.object_id
        assert type(_impl(sb2)) is type(_impl(sb))
        assert sb2.poll() is None
        p = sb2.exec("echo", "hello")
        assert p.stdout.read() == "hello\n"
        assert p.wait() == 0
    # The running session is adopted directly, without resuming.
    assert len(ctx.get_requests("SxSandboxGet")) == 1
    assert not ctx.get_requests("SxSandboxResume")


@skip_windows("Needs subprocess support")
def test_persistent_sandbox_from_id_paused(app, client, servicer, explicit_resume):
    sb = _create(app, client)
    sb._experimental_pause()

    sb2 = Sandbox.from_id(sb.object_id, client=client)
    assert sb2.poll() is None

    # Pausing an already paused Sandbox is a no-op and doesn't resume it.
    sb2._experimental_pause()
    assert servicer.persistent_sandbox_resumes == 0

    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        with pytest.raises(SandboxPaused):
            sb2.exec("echo", "hello")
        assert not ctx.get_requests("SxSandboxGet")
        assert not ctx.get_requests("SxSandboxResume")
        assert not tcr_ctx.get_requests("TaskExecStart")


@skip_windows("Needs subprocess support")
def test_persistent_sandbox_from_id_without_session_resumes_by_default(app, client, servicer):
    sb = _create(app, client)
    sb._experimental_pause()
    reattached = Sandbox.from_id(sb.object_id, client=client)
    with servicer.intercept() as ctx:
        p = reattached.exec("echo", "hello")
        assert p.stdout.read() == "hello\n"
        assert p.wait() == 0
        [resume] = ctx.get_requests("SxSandboxResume")
        assert resume.sx_id == sb.object_id
        assert resume.after_generation == 1


def test_persistent_sandbox_from_id_terminated(app, client, servicer):
    sb = _create(app, client)
    sb.terminate()

    with servicer.intercept() as ctx:
        sb2 = Sandbox.from_id(sb.object_id, client=client)
        assert sb2.returncode is None
        assert ctx.calls == []
        assert sb2.poll() is not None
        with pytest.raises(SandboxTerminatedError, match="has been terminated"):
            sb2.exec("echo", "hello")
        with pytest.raises(SandboxTerminatedError, match="has been terminated"):
            sb2._experimental_resume()
        with pytest.raises(SandboxTerminatedError, match="has been terminated"):
            sb2._experimental_pause()
    # The termination timestamp comes from the lookup; nothing is resumed.
    assert not ctx.get_requests("SxSandboxResume")


@pytest.mark.parametrize("state", ["running", "paused", "terminated"])
def test_persistent_sandbox_from_id_poll_one_rpc(app, client, servicer, state):
    original = _create(app, client)
    if state == "paused":
        original._experimental_pause()
    elif state == "terminated":
        original.terminate()

    with servicer.intercept() as ctx:
        sb = Sandbox.from_id(original.object_id, client=client)
        assert sb.returncode is None
        assert ctx.calls == []
        code = sb.poll()
        assert code == (137 if state == "terminated" else None)
        assert sb.returncode == code
    assert [rpc for rpc, _ in ctx.calls] == ["SxSandboxGet"]


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_client", [False, True])
async def test_persistent_sandbox_from_id_is_not_async(app, client, servicer, monkeypatch, explicit_client):
    original = await Sandbox.create.aio(app=app, client=client, timeout=None, _experimental_persistent=True)
    from_env = mock.AsyncMock(return_value=synchronizer._translate_in(client))
    monkeypatch.setattr("modal.client._Client.from_env", from_env)
    with servicer.intercept() as ctx:
        sandbox = Sandbox.from_id(original.object_id, client=client if explicit_client else None)
        with pytest.warns(DeprecationError, match=r"Please use Sandbox\.from_id\("):
            deprecated = await Sandbox.from_id.aio(original.object_id, client=client if explicit_client else None)
        assert isinstance(deprecated, Sandbox)
        assert sandbox.object_id == original.object_id
        assert sandbox.returncode is None
        from_env.assert_not_called()
        assert ctx.calls == []
        assert await sandbox.poll.aio() is None
    assert [rpc for rpc, _ in ctx.calls] == ["SxSandboxGet"]


def test_persistent_sandbox_from_id_not_found(client, servicer):
    sb = Sandbox.from_id("sx-000000000000000000000000z", client=client)
    with pytest.raises(NotFoundError):
        sb.poll()
    assert not servicer.persistent_sandbox_create_requests


@skip_windows("Needs subprocess support")
def test_persistent_sandbox_exec_reports_a_shutting_down_session(app, client, servicer, explicit_resume):
    sb = _create(app, client)

    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        tcr_ctx.add_response(
            "TaskExecStart",
            GRPCError(Status.FAILED_PRECONDITION, "Modal Sandbox is shutting down.", [sr_pb2.TaskShuttingDown()]),
        )
        with pytest.raises(SandboxPaused):
            sb.exec("echo", "hello")
        # A status read can still describe this session as running during the drain.
        assert sb.poll() is None
        with pytest.raises(SandboxPaused):
            sb.exec("echo", "again")
        assert not ctx.get_requests("SxSandboxResume")
        assert len(tcr_ctx.get_requests("TaskExecStart")) == 1
        # Resume passes after_generation=1 so the server waits for the draining session to stop
        # and returns generation 2 instead of handing back the dying session.
        ctx.add_response(
            "SxSandboxResume",
            api_pb2.SxSandboxResumeResponse(
                sandbox=api_pb2.SxSandboxInfo(current_sandbox_id="sb-v2-123", generation=1),
                wait_resume=api_pb2.SxSandboxSessionWait(generation=1, poll_after_ms=1),
            ),
        )
        ctx.add_response(
            "SxSandboxResume",
            api_pb2.SxSandboxResumeResponse(
                sandbox_id="sb-v2-resumed-1",
                sandbox=api_pb2.SxSandboxInfo(current_sandbox_id="sb-v2-resumed-1", generation=2),
                access=api_pb2.SxSandboxSessionAccess(
                    generation=2,
                    sb_id="sb-v2-resumed-1",
                    task_id="ta-v2-resumed",
                    command_router_access=api_pb2.CommandRouterAccess(
                        url=servicer.task_command_router_url, jwt="jwt-2"
                    ),
                ),
            ),
        )
        sb._experimental_resume()
        assert [r.after_generation for r in ctx.get_requests("SxSandboxResume")] == [1, 1]
        assert len(ctx.get_requests("SxSandboxGet")) == 1  # Only the explicit poll.
        assert len(ctx.get_requests("SxSandboxSessionWaitStart")) == 1  # Liveness check on first rejection.


def _task_error_detail(task_state, request_progress) -> sr_pb2.TaskErrorDetail:
    return sr_pb2.TaskErrorDetail(task_state=task_state, request_progress=request_progress)


@skip_windows("Needs subprocess support")
@pytest.mark.parametrize("disable_implicit_resume", [False, True])
def test_persistent_sandbox_exec_reports_a_draining_session_from_the_error_detail(
    app, client, servicer, monkeypatch, disable_implicit_resume
):
    if disable_implicit_resume:
        monkeypatch.setenv("MODAL_SANDBOX_EXPLICIT_RESUME", "1")
    sb = _create(app, client)
    detail = _task_error_detail(
        sr_pb2.TaskErrorDetail.TASK_STATE_DRAINING, sr_pb2.TaskErrorDetail.REQUEST_PROGRESS_NOT_STARTED
    )

    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        tcr_ctx.add_response("TaskExecStart", GRPCError(Status.FAILED_PRECONDITION, "draining", [detail]))
        if disable_implicit_resume:
            with pytest.raises(SandboxPaused):
                sb.exec("echo", "hello")
            assert not ctx.get_requests("SxSandboxResume")
            assert len(tcr_ctx.get_requests("TaskExecStart")) == 1
        else:
            servicer._sandbox_terminated = True  # The draining session has stopped by the time of the resume.
            assert sb.exec("echo", "hello").wait() == 0
            assert len(ctx.get_requests("SxSandboxResume")) == 1
            assert len(tcr_ctx.get_requests("TaskExecStart")) == 2


def test_persistent_sandbox_exec_not_moved_when_teardown_interrupts_it(app, client, servicer):
    sb = _create(app, client)
    detail = _task_error_detail(
        sr_pb2.TaskErrorDetail.TASK_STATE_TEARING_DOWN, sr_pb2.TaskErrorDetail.REQUEST_PROGRESS_UNSPECIFIED
    )

    with servicer.task_command_router.intercept() as tcr_ctx:
        tcr_ctx.add_response("TaskExecStart", GRPCError(Status.FAILED_PRECONDITION, "shutting down", [detail]))
        with pytest.raises(ConflictError, match="shutting down"):
            sb.exec("echo", "hello")


def test_persistent_sandbox_operation_reports_a_session_torn_down_under_it(app, client, servicer, explicit_resume):
    sb = _create(app, client)
    detail = _task_error_detail(
        sr_pb2.TaskErrorDetail.TASK_STATE_TEARING_DOWN, sr_pb2.TaskErrorDetail.REQUEST_PROGRESS_UNSPECIFIED
    )

    with servicer.task_command_router.intercept() as tcr_ctx:
        tcr_ctx.add_response("TaskReloadVolumes", GRPCError(Status.FAILED_PRECONDITION, "shutting down", [detail]))
        with pytest.raises(SandboxPaused):
            sb.reload_volumes()


@pytest.mark.parametrize(
    "outcome",
    [
        api_pb2.SxSandboxSessionWaitStartResponse(
            sandbox=api_pb2.SxSandboxInfo(current_sandbox_id="sb-v2-123", generation=1),
            stopped=api_pb2.SxSandboxSessionStopped(generation=1),
        ),
        api_pb2.SxSandboxSessionWaitStartResponse(
            sandbox=api_pb2.SxSandboxInfo(current_sandbox_id="sb-v2-123", generation=1),
            wait_stop=api_pb2.SxSandboxSessionWait(generation=1),
        ),
    ],
    ids=["session-stopped", "session-pausing"],
)
@skip_windows("Needs subprocess support")
def test_persistent_sandbox_exec_reports_a_stopped_session_it_cannot_reach(
    app, client, servicer, outcome, explicit_resume
):
    created = _create(app, client)
    sb = Sandbox.from_id(created.object_id, client=client)

    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        ctx.add_response("SxSandboxSessionWaitStart", outcome)

        with pytest.raises(SandboxPaused):
            sb.exec("echo", "hello")
        assert not ctx.get_requests("SxSandboxResume")
        assert not tcr_ctx.get_requests("TaskExecStart")


@skip_windows("Needs subprocess support")
def test_persistent_exec_reports_paused_after_refused_connection(
    app, client, servicer, unused_tcp_port, monkeypatch, explicit_resume
):
    with servicer.intercept() as create_ctx:
        create_ctx.add_response(
            "SxSandboxCreate",
            api_pb2.SxSandboxCreateResponse(
                sx_id="sx-0000000000000000000000001",
                sandbox_id="sb-v2-123",
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, current_sandbox_id="sb-v2-123", generation=1),
                access=api_pb2.SxSandboxSessionAccess(
                    generation=1,
                    sb_id="sb-v2-123",
                    task_id="ta-v2-123",
                    command_router_access=api_pb2.CommandRouterAccess(
                        url=f"http://127.0.0.1:{unused_tcp_port}", jwt="old"
                    ),
                ),
            ),
        )
        sb = _create(app, client)
    monkeypatch.setattr(modal._utils.async_utils, "RETRY_N_ATTEMPTS_OVERRIDE", 1)
    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        ctx.add_response(
            "SxSandboxSessionWaitStart",
            api_pb2.SxSandboxSessionWaitStartResponse(
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, current_sandbox_id="sb-v2-123", generation=1),
                stopped=api_pb2.SxSandboxSessionStopped(generation=1),
            ),
        )
        with pytest.raises(SandboxPaused):
            sb.exec("echo", "hello")
    assert not ctx.get_requests("SxSandboxResume")
    assert not tcr_ctx.get_requests("TaskExecStart")


def test_persistent_exec_surfaces_missing_secret(app, client, servicer):
    sb = _create(app, client)
    modal.Secret.objects.create("exec-secret", {"KEY": "value"}, client=client)
    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        tcr_ctx.add_response("TaskExecStart", GRPCError(Status.NOT_FOUND, "Secret not found"))
        with pytest.raises(NotFoundError, match="Secret not found"):
            sb.exec("true", secrets=[modal.Secret.from_name("exec-secret")])
    assert not ctx.get_requests("SxSandboxResume")
    assert len(tcr_ctx.get_requests("TaskExecStart")) == 1


def test_persistent_sidecar_exec_stays_on_its_session(app, client, servicer):
    sb = _create(app, client)
    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        info = sr_pb2.TaskContainerInfo(container_id="sidecar-1", container_name="worker", status="running")
        tcr_ctx.add_response("TaskContainerGet", sr_pb2.TaskContainerGetResponse(container=info))
        sidecar = sb._experimental_sidecars.get(name="worker")
        Sandbox.from_id(sb.object_id, client=client)._experimental_pause()
        tcr_ctx.add_response("TaskExecStart", GRPCError(Status.NOT_FOUND, "session stopped"))
        with pytest.raises(SandboxPaused):
            sidecar.exec("true")
    assert not ctx.get_requests("SxSandboxResume")
    assert len(tcr_ctx.get_requests("TaskExecStart")) == 1


def test_persistent_sandbox_exec_not_repeated_after_it_may_have_run(app, client, servicer):
    sb = _create(app, client)

    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        servicer._sandbox_terminated = True
        # Nothing in this error says the command didn't run before the session stopped.
        tcr_ctx.add_response("TaskExecStart", GRPCError(Status.RESOURCE_EXHAUSTED, "exec failed"))
        with pytest.raises(ResourceExhaustedError, match="exec failed"):
            sb.exec("echo", "hello")

        assert ctx.get_requests("SxSandboxResume") == []
        assert len(tcr_ctx.get_requests("TaskExecStart")) == 1


def test_persistent_exec_recovers_lost_ack_on_same_session(app, client, servicer):
    sb = _create(app, client)
    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        tcr_ctx.add_response("TaskExecStart", GRPCError(Status.UNAVAILABLE, "start acknowledgement lost"))
        tcr_ctx.add_response("TaskExecStart", sr_pb2.TaskExecStartResponse())
        sb.exec("true")

    first, retried = tcr_ctx.get_requests("TaskExecStart")
    assert first == retried
    assert not ctx.get_requests("SxSandboxResume")
    assert not ctx.get_requests("SxSandboxGet")


@pytest.mark.parametrize("terminal_status", [Status.NOT_FOUND, Status.FAILED_PRECONDITION])
@skip_windows("Needs subprocess support")
def test_persistent_exec_keeps_uncertainty_across_retries(app, client, servicer, tmp_path, terminal_status):
    sb = _create(app, client)
    marker = tmp_path / "executions"
    command = (
        sys.executable,
        "-c",
        "import sys\nwith open(sys.argv[1], 'a') as f:\n    f.write('ran\\n')\n",
        str(marker),
    )
    attempts = []

    async def exec_start(_router, stream):
        request = await stream.recv_message()
        attempts.append(request)
        if len(attempts) == 2:
            servicer._sandbox_terminated = True
            details = [sr_pb2.TaskShuttingDown()] if terminal_status == Status.FAILED_PRECONDITION else None
            raise GRPCError(terminal_status, "session stopped", details)

        # A start succeeds before its acknowledgement is lost. Replaying the
        # command in another session repeats its externally visible effect.
        proc = await asyncio.create_subprocess_exec(*request.command_args)
        assert await proc.wait() == 0
        if len(attempts) == 1:
            raise GRPCError(Status.UNAVAILABLE, "start acknowledgement lost")
        await stream.send_message(sr_pb2.TaskExecStartResponse())

    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        tcr_ctx.set_responder("TaskExecStart", exec_start)
        with pytest.raises(ServiceError, match="start acknowledgement lost") as error:
            sb.exec(*command)

        assert marker.read_text().splitlines() == ["ran"]
        assert not ctx.get_requests("SxSandboxResume")
        assert len(attempts) == 2
        assert error.value._grpc_status == Status.UNAVAILABLE
        assert any("may already have started" in note for note in error.value.__notes__)
        assert all(req == attempts[0] for req in attempts)


@pytest.mark.parametrize(
    "rejection",
    [
        GRPCError(Status.NOT_FOUND, "session stopped"),
        GRPCError(Status.FAILED_PRECONDITION, "draining", [sr_pb2.TaskShuttingDown()]),
    ],
)
def test_persistent_exec_stops_on_termination(app, client, servicer, rejection):
    sb = _create(app, client)
    Sandbox.from_id(sb.object_id, client=client).terminate()
    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        tcr_ctx.add_response("TaskExecStart", rejection)
        with pytest.raises(SandboxTerminatedError, match="has been terminated"):
            sb.exec("true")
        assert sb.poll() == 137
        with pytest.raises(SandboxTerminatedError, match="has been terminated"):
            sb.exec("true")

    assert not ctx.get_requests("SxSandboxResume")
    assert len(ctx.get_requests("SxSandboxSessionWaitStart")) == 1
    assert len(tcr_ctx.get_requests("TaskExecStart")) == 1


def test_persistent_exec_without_a_session_requires_explicit_resume(app, client, servicer, explicit_resume):
    original = _create(app, client)
    original._experimental_pause()
    sb = Sandbox.from_id(original.object_id, client=client)
    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        ctx.add_response(
            "SxSandboxSessionWaitStart",
            api_pb2.SxSandboxSessionWaitStartResponse(
                sandbox=api_pb2.SxSandboxInfo(generation=1),
                stopped=api_pb2.SxSandboxSessionStopped(generation=1),
            ),
        )
        with pytest.raises(SandboxPaused):
            sb.exec("true")

    assert not ctx.get_requests("SxSandboxResume")
    assert not tcr_ctx.get_requests("TaskExecStart")


@pytest.mark.parametrize("stream_name", ["stdin", "stdout", "stderr"])
def test_persistent_sandbox_stdio_is_unsupported(app, client, servicer, stream_name):
    sb = _create(app, client)
    stream = getattr(sb, stream_name)

    with servicer.task_command_router.intercept() as tcr_ctx:
        with pytest.raises(NotImplementedError, match="persistent Sandboxes"):
            if stream_name == "stdin":
                stream.write(b"hello")
            else:
                stream.read()
    assert tcr_ctx.calls == []


@pytest.mark.timeout(5)
def test_persistent_sandbox_detached_does_not_resume(app, client, servicer):
    sb = _create(app, client)
    stdout = sb.stdout
    sb._experimental_pause()
    sb.detach()

    with servicer.intercept() as ctx:
        with pytest.raises(ClientClosed):
            stdout.read()
    assert ctx.get_requests("SandboxGetTaskIdV2") == []
    assert ctx.get_requests("SxSandboxGet") == []
    assert ctx.get_requests("SxSandboxResume") == []
    assert servicer.persistent_sandbox_resumes == 0


def test_persistent_sandbox_terminate(app, client, servicer):
    sb = _create(app, client)
    sb.terminate()

    assert set(servicer.persistent_sandbox_terminated) == {"sx-0000000000000000000000001"}
    assert sb.poll() is not None
    with pytest.raises(SandboxTerminatedError, match="has been terminated"):
        sb._experimental_pause()
    with pytest.raises(SandboxTerminatedError, match="has been terminated"):
        sb._experimental_resume()


@ignore_deprecated_network_apis
def test_persistent_sandbox_unsupported_operations(app, client):
    sb = _create(app, client)
    with pytest.raises(NotImplementedError):
        sb._experimental_update_outbound_policy(OutboundPolicy())
    with pytest.raises(NotImplementedError, match="Setting the outbound policy"):
        sb.set_outbound_policy(modal.OutboundPolicy(routes=[modal.OutboundRoute.any()]))
    with pytest.raises(NotImplementedError):
        sb.mount_image("/mnt", Image.from_id("im-123", client=client))
    with pytest.raises(NotImplementedError):
        sb.unmount_image("/mnt")
    with pytest.raises(NotImplementedError, match="Statistics"):
        sb._experimental_stats()
    with pytest.raises(NotImplementedError, match="tags of a persistent Sandbox can't be changed"):
        sb.set_tags({"a": "b"})
    with pytest.raises(NotImplementedError, match="Memory snapshots"):
        sb._experimental_snapshot()
    with pytest.raises(NotImplementedError, match="Status"):
        sb.status()
    with pytest.raises(NotImplementedError, match="network access"):
        sb._experimental_set_outbound_network_policy(outbound_cidr_allowlist=["10.0.0.0/8"])
    with pytest.raises(InvalidError, match="can't be changed"):
        sb._experimental_set_name("other")


@pytest.mark.parametrize("sandbox_v2", [False, True])
def test_regular_sandbox_pause_resume_unsupported(app, client, sandbox_v2, monkeypatch):
    monkeypatch.setenv("MODAL_SANDBOX_V2", "1" if sandbox_v2 else "0")
    sb = Sandbox.create(app=app, client=client)
    with pytest.raises(NotImplementedError, match="requires a persistent Sandbox"):
        sb._experimental_pause()
    with pytest.raises(NotImplementedError, match="requires a persistent Sandbox"):
        sb._experimental_resume()


def test_persistent_sandbox_terminated_result(app, client):
    sb = _create(app, client)
    sb.terminate()
    sb.wait(raise_on_termination=False)
    assert _impl(sb).result.status == api_pb2.GenericResult.GENERIC_STATUS_TERMINATED


@pytest.mark.parametrize("paused", [False, True])
def test_persistent_sandbox_poll_observes_external_termination(app, client, servicer, paused):
    sandbox_a = _create(app, client)
    if paused:
        sandbox_a._experimental_pause()
    sandbox_b = Sandbox.from_id(sandbox_a.object_id, client=client)
    assert sandbox_b.poll() is None
    sandbox_a.terminate()
    with servicer.intercept() as ctx:
        assert sandbox_b.poll() == 137
        assert sandbox_b.poll() == 137
        assert len(ctx.get_requests("SxSandboxGet")) == 1
        assert not ctx.get_requests("SxSandboxResume")


@pytest.mark.asyncio
@pytest.mark.timeout(5)
@pytest.mark.parametrize("operation", ["poll", "resume"])
async def test_persistent_sandbox_delayed_response_preserves_final_session(app, client, servicer, operation):
    created = await Sandbox.create.aio(app=app, client=client, timeout=None, _experimental_persistent=True)
    sandbox = Sandbox.from_id(created.object_id, client=client)

    async def delayed_response(servicer, stream):
        await stream.recv_message()
        await sandbox.terminate.aio()
        if operation == "poll":
            await stream.send_message(
                api_pb2.SxSandboxGetResponse(sandbox=api_pb2.SxSandboxInfo(current_sandbox_id="sb-v2-stale"))
            )
        else:
            await stream.send_message(
                api_pb2.SxSandboxResumeResponse(
                    sandbox_id="sb-v2-stale", sandbox=api_pb2.SxSandboxInfo(current_sandbox_id="sb-v2-stale")
                )
            )

    with servicer.intercept() as ctx:
        ctx.add_response(
            "SxSandboxSessionWaitStop",
            api_pb2.SxSandboxSessionWaitStopResponse(
                sandbox=api_pb2.SxSandboxInfo(current_sandbox_id="sb-v2-123", generation=1),
                stopped=api_pb2.SxSandboxSessionStopped(generation=1, exit_snapshot_image_id="im-exit-snapshot-123"),
            ),
        )
        if operation == "poll":
            ctx.set_responder("SxSandboxGet", delayed_response)
            assert await sandbox.poll.aio() == 137
        else:
            ctx.set_responder("SxSandboxResume", delayed_response)
            with pytest.raises(SandboxTerminatedError, match="has been terminated"):
                await sandbox._experimental_resume.aio()
        image = await sandbox._experimental_get_exit_snapshot.aio(timeout=0)

    assert image.object_id == "im-exit-snapshot-123"
    (req,) = ctx.get_requests("SxSandboxSessionWaitStop")
    assert req.sx_id == sandbox.object_id
    assert req.generation == 1
    assert not ctx.get_requests("SandboxGetExitSnapshotV2")


@pytest.mark.asyncio
@pytest.mark.parametrize("paused", [False, True])
@pytest.mark.parametrize("raise_on_termination", [False, True])
async def test_persistent_sandbox_wait_observes_external_termination(
    app, client, servicer, paused, raise_on_termination
):
    sandbox_a = await Sandbox.create.aio(app=app, client=client, timeout=None, _experimental_persistent=True)
    if paused:
        await sandbox_a._experimental_pause.aio()
    sandbox_b = Sandbox.from_id(sandbox_a.object_id, client=client)
    first_get = True

    async def get(self, stream):
        nonlocal first_get
        await stream.recv_message()
        response = api_pb2.SxSandboxGetResponse()
        if first_get:
            first_get = False
            await sandbox_a.terminate.aio()
        else:
            response.sandbox.terminated_at.SetInParent()
        await stream.send_message(response)

    with servicer.intercept() as ctx:
        ctx.set_responder("SxSandboxGet", get)
        waited = sandbox_b.wait.aio(raise_on_termination=raise_on_termination)
        if raise_on_termination:
            with pytest.raises(SandboxTerminatedError):
                await asyncio.wait_for(waited, 3)
        else:
            await asyncio.wait_for(waited, 3)
        assert sandbox_b.returncode == 137
        assert len(ctx.get_requests("SxSandboxGet")) == 2
        assert not ctx.get_requests("SxSandboxResume")


@pytest.mark.parametrize("operation", ["poll", "wait"])
def test_persistent_sandbox_refresh_error(app, client, servicer, operation):
    sandbox = _create(app, client)
    servicer.persistent_sandbox_create_requests.clear()
    with pytest.raises(NotFoundError):
        getattr(sandbox, operation)()


@pytest.mark.parametrize("stream_name", ["stdin", "stdout", "stderr"])
@pytest.mark.parametrize("serialized", [False, True])
def test_detached_sessionless_persistent_stream_does_not_resume(app, client, servicer, stream_name, serialized):
    sandbox = _create(app, client)
    sandbox._experimental_pause()
    if serialized:
        sandbox = _deserialize(serialize(sandbox), client)
    else:
        sandbox = Sandbox.from_id(sandbox.object_id, client=client)
    stream = getattr(sandbox, stream_name)
    sandbox.detach()
    with servicer.intercept() as ctx:
        with pytest.raises(ClientClosed, match="detached sandbox"):
            if stream_name == "stdin":
                stream.write(b"hello")
                stream.drain()
            else:
                stream.read()
        assert not ctx.get_requests("SxSandboxGet")
        assert not ctx.get_requests("SxSandboxResume")


def test_persistent_sandbox_tunnels(app, client, servicer):
    sb = _create(app, client, encrypted_ports=[8080, 8443])

    tunnels = sb.tunnels()
    assert {port: tunnel.host for port, tunnel in tunnels.items()} == {
        8080: "0000000000000000000000001-8080.tunnel.modal.host",
        8443: "0000000000000000000000001-8443.tunnel.modal.host",
    }


def test_persistent_sandbox_pause_stops_session_started_elsewhere(app, client, servicer):
    sb = _create(app, client)

    with servicer.intercept() as ctx:
        # Another handle paused and resumed the Sandbox, so generation 2 is running.
        ctx.add_response(
            "SxSandboxPause",
            api_pb2.SxSandboxPauseResponse(
                sandbox_id="sb-v2-other",
                sandbox=api_pb2.SxSandboxInfo(current_sandbox_id="sb-v2-other", generation=2),
                wait_stop=api_pb2.SxSandboxSessionWait(generation=2),
            ),
        )
        ctx.add_response(
            "SxSandboxSessionWaitStop",
            api_pb2.SxSandboxSessionWaitStopResponse(
                sandbox=api_pb2.SxSandboxInfo(current_sandbox_id="sb-v2-other", generation=2),
                stopped=api_pb2.SxSandboxSessionStopped(generation=2),
            ),
        )
        sb._experimental_pause(wait=True)
    assert [req.sx_id for req in ctx.get_requests("SxSandboxPause")] == [sb.object_id]
    assert [(req.sx_id, req.generation) for req in ctx.get_requests("SxSandboxSessionWaitStop")] == [(sb.object_id, 2)]
    assert ctx.get_requests("SandboxWaitV2") == []
    assert ctx.get_requests("SxSandboxGet") == []
    assert ctx.get_requests("SandboxTerminateV2") == []
    assert ctx.get_requests("SxSandboxResume") == []


def test_persistent_sandbox_pause_does_not_resume(app, client, servicer):
    sb = _create(app, client)
    sb._experimental_pause()

    with servicer.intercept() as ctx:
        sb._experimental_pause(wait=True)
    # Pausing a paused Sandbox stops nothing, so there is nothing to wait for.
    assert [req.sx_id for req in ctx.get_requests("SxSandboxPause")] == [sb.object_id]
    assert ctx.get_requests("SandboxWaitV2") == []
    assert ctx.get_requests("SandboxTerminateV2") == []
    assert ctx.get_requests("SxSandboxResume") == []


def test_persistent_sandbox_pause_retries_while_starting(app, client, servicer):
    sb = _create(app, client)

    with servicer.intercept() as ctx:
        # A session is still starting, so the first attempt is turned away.
        ctx.add_response("SxSandboxPause", GRPCError(Status.UNAVAILABLE, "starting"))
        sb._experimental_pause()
    assert len(ctx.get_requests("SxSandboxPause")) == 2
    assert servicer._sandbox_terminated
    assert servicer.persistent_sandbox_resumes == 0


@pytest.mark.parametrize("from_id", [False, True])
def test_persistent_sandbox_exit_snapshot_requires_termination(app, client, servicer, from_id):
    sb = _create(app, client)
    sb._experimental_pause()
    if from_id:
        sb = Sandbox.from_id(sb.object_id, client=client)

    # A paused Sandbox has not exited: it is neither resumed nor asked for a snapshot.
    with servicer.intercept() as ctx:
        with pytest.raises(modal.exception.TimeoutError):
            sb._experimental_get_exit_snapshot(timeout=0)
    assert ctx.get_requests("SxSandboxResume") == []
    assert ctx.get_requests("SandboxGetExitSnapshot") == []


@pytest.mark.parametrize("terminated_by", ["this_handle", "other_handle"])
def test_persistent_sandbox_from_id_exit_snapshot_after_terminate(app, client, servicer, terminated_by):
    created = _create(app, client)
    sb = Sandbox.from_id(created.object_id, client=client)

    with servicer.intercept() as ctx:
        ctx.add_response(
            "SxSandboxSessionWaitStop",
            api_pb2.SxSandboxSessionWaitStopResponse(
                sandbox=api_pb2.SxSandboxInfo(current_sandbox_id="sb-v2-123", generation=1),
                stopped=api_pb2.SxSandboxSessionStopped(generation=1, exit_snapshot_image_id="im-exit-snapshot-123"),
            ),
        )
        if terminated_by == "this_handle":
            sb.terminate()
        else:
            created.terminate()
        image = sb._experimental_get_exit_snapshot(timeout=0)

    assert image.object_id == "im-exit-snapshot-123"
    (req,) = ctx.get_requests("SxSandboxSessionWaitStop")
    assert req.sx_id == sb.object_id
    assert req.generation == 1
    assert not ctx.get_requests("SandboxGetExitSnapshotV2")
    # Terminating reports the last session, so only the other handle's termination needs a lookup.
    assert len(ctx.get_requests("SxSandboxGet")) == (0 if terminated_by == "this_handle" else 1)
    assert ctx.get_requests("SxSandboxResume") == []


@pytest.mark.parametrize("observe", ["poll", "resume", "terminate"])
def test_exit_snapshot_without_a_registered_session(client, servicer, observe):
    sb = Sandbox.from_id("sx-0000000000000000000000001", client=client)
    with servicer.intercept() as ctx:
        if observe == "terminate":
            response = api_pb2.SxSandboxTerminateResponse()
            response.sandbox.terminated_at.seconds = 123
            ctx.add_response("SxSandboxTerminate", response)
            sb.terminate()
        elif observe == "resume":
            status = api_pb2.SxSandboxGetResponse()
            status.sandbox.terminated_at.seconds = 123
            ctx.add_response("SxSandboxResume", GRPCError(Status.FAILED_PRECONDITION, "terminated"))
            ctx.add_response("SxSandboxGet", status)
            with pytest.raises(SandboxTerminatedError, match="has been terminated"):
                sb._experimental_resume()
        else:
            status = api_pb2.SxSandboxGetResponse()
            status.sandbox.terminated_at.seconds = 123
            ctx.add_response("SxSandboxGet", status)
        assert sb.poll() == 137

    with servicer.intercept() as ctx:
        with pytest.raises(InvalidError, match="terminated without a session"):
            sb._experimental_get_exit_snapshot()
        assert ctx.calls == []


@pytest.mark.parametrize("observe", ["poll", "resume", "terminate"])
def test_persistent_sandbox_exit_snapshot_uses_terminal_session_after_external_resume(app, client, servicer, observe):
    sb = _create(app, client)
    other = Sandbox.from_id(sb.object_id, client=client)
    other._experimental_pause()
    other._experimental_resume()
    final_session = servicer.persistent_sandbox_session_id
    other.terminate()

    with servicer.intercept() as ctx:
        if observe == "resume":
            with pytest.raises(SandboxTerminatedError, match="has been terminated"):
                sb._experimental_resume()
        elif observe == "terminate":
            sb.terminate()
        assert sb.poll() == 137
        with pytest.raises(SandboxTerminatedError, match="has been terminated"):
            sb.exec("true")
        ctx.add_response(
            "SxSandboxSessionWaitStop",
            api_pb2.SxSandboxSessionWaitStopResponse(
                sandbox=api_pb2.SxSandboxInfo(current_sandbox_id=final_session, generation=2),
                wait_stop=api_pb2.SxSandboxSessionWait(generation=2),
            ),
        )
        with pytest.raises(modal.exception.TimeoutError):
            sb._experimental_get_exit_snapshot(timeout=0)
        ctx.add_response(
            "SxSandboxSessionWaitStop",
            api_pb2.SxSandboxSessionWaitStopResponse(
                sandbox=api_pb2.SxSandboxInfo(current_sandbox_id=final_session, generation=2),
                stopped=api_pb2.SxSandboxSessionStopped(generation=2, exit_snapshot_image_id="im-final"),
            ),
        )
        assert sb._experimental_get_exit_snapshot(timeout=0).object_id == "im-final"

    assert [(r.sx_id, r.generation) for r in ctx.get_requests("SxSandboxSessionWaitStop")] == [
        (sb.object_id, 2),
        (sb.object_id, 2),
    ]
    assert not ctx.get_requests("SandboxGetExitSnapshotV2")
    assert len(ctx.get_requests("SxSandboxGet")) == (0 if observe == "terminate" else 1)


def test_persistent_sandbox_from_id_logs_do_not_resume(app, client, servicer):
    sb = _create(app, client)
    sb._experimental_pause()

    sb2 = Sandbox.from_id(sb.object_id, client=client)
    with servicer.intercept() as ctx:

        async def fetch_logs(servicer, stream):
            await stream.recv_message()
            await stream.send_message(api_pb2.AppFetchLogsResponse())

        ctx.set_responder("AppFetchLogs", fetch_logs)
        assert list(sb2.logs.tail()) == []
    requests = ctx.get_requests("AppFetchLogs")
    assert requests
    assert {(req.sandbox_id, req.task_id) for req in requests} == {(sb.object_id, "")}
    assert ctx.get_requests("SxSandboxResume") == []


@pytest.mark.parametrize("detached", [False, True])
def test_persistent_sandbox_logs_span_sessions(app, client, servicer, detached):
    sb = _create(app, client)
    sb._experimental_pause()
    sb._experimental_resume()
    sb._experimental_pause()
    if detached:
        sb.detach()

    with servicer.intercept() as ctx:

        async def fetch_logs(servicer, stream):
            await stream.recv_message()
            await stream.send_message(api_pb2.AppFetchLogsResponse())

        ctx.set_responder("AppFetchLogs", fetch_logs)
        assert list(sb.logs.tail()) == []
    requests = ctx.get_requests("AppFetchLogs")
    assert requests
    assert {(req.sandbox_id, req.task_id) for req in requests} == {(sb.object_id, "")}
    assert ctx.get_requests("SxSandboxResume") == []


def test_persistent_sandbox_create_connect_token(app, client, servicer):
    sb = _create(app, client)
    sb._experimental_pause()

    with servicer.intercept() as ctx:
        creds = sb.create_connect_token(user_metadata={"user": "alice"}, port=3000)
    assert creds.url == f"https://a-{sb.object_id}-3000.tunnel.modal.host"
    assert creds.token == f'token-{sb.object_id}-{{"user": "alice"}}'
    (req,) = ctx.get_requests("SxSandboxCreateConnectToken")
    assert req.sx_id == sb.object_id
    assert req.port == 3000
    # The token is addressed by the persistent Sandbox, so creating it doesn't resume a paused one.
    assert ctx.get_requests("SxSandboxResume") == []
    assert ctx.get_requests("SandboxCreateConnectTokenV2") == []


@pytest.mark.asyncio
@skip_windows("Needs subprocess support")
async def test_persistent_sandbox_concurrent_operations_share_one_implicit_resume(app, client, servicer):
    sb = await Sandbox.create.aio(app=app, client=client, timeout=None, _experimental_persistent=True)
    await Sandbox.from_id(sb.object_id, client=client)._experimental_pause.aio()

    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        stale_requests = 0
        all_stale_requests_received = asyncio.Event()

        async def exec_start(router, stream):
            nonlocal stale_requests
            if stale_requests == 3:
                tcr_ctx.custom_defaults.pop("TaskExecStart", None)
                return await router.TaskExecStart(stream)
            stale_requests += 1
            if stale_requests == 3:
                all_stale_requests_received.set()
            await all_stale_requests_received.wait()
            raise GRPCError(Status.NOT_FOUND, "sandbox has stopped")

        tcr_ctx.set_responder("TaskExecStart", exec_start)
        processes = await asyncio.gather(*(sb.exec.aio("echo", "hello") for _ in range(3)))
        for p in processes:
            assert await p.wait.aio() == 0
        assert len(ctx.get_requests("SxSandboxResume")) == 1
    assert servicer.persistent_sandbox_resumes == 1


@skip_windows("Needs subprocess support")
@pytest.mark.parametrize("pauses, resumes", [(2, 2), (10, 3)])
def test_persistent_exec_resumes_each_time_another_caller_pauses_the_session(app, client, servicer, pauses, resumes):
    sb = _create(app, client)
    starts = 0

    async def exec_start(_router, stream):
        nonlocal starts
        await stream.recv_message()
        starts += 1
        if starts <= pauses:
            servicer._sandbox_terminated = True
            raise GRPCError(Status.FAILED_PRECONDITION, "draining", [sr_pb2.TaskShuttingDown()])
        await stream.send_message(sr_pb2.TaskExecStartResponse())

    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        tcr_ctx.set_responder("TaskExecStart", exec_start)
        if pauses > resumes:
            with pytest.raises(ConflictError, match="draining"):
                sb.exec("echo", "hello")
        else:
            sb.exec("echo", "hello")

        assert len(ctx.get_requests("SxSandboxResume")) == resumes
        assert starts == resumes + 1


@skip_windows("Needs subprocess support")
def test_persistent_sandbox_create_polls_wait_start(app, client, servicer):
    sx_id = "sx-0000000000000000000000001"
    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        ctx.add_response(
            "SxSandboxCreate",
            api_pb2.SxSandboxCreateResponse(
                sx_id=sx_id,
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, generation=1),
                wait_start=api_pb2.SxSandboxSessionWait(generation=1, poll_after_ms=1),
            ),
        )
        ctx.add_response(
            "SxSandboxSessionWaitStart",
            api_pb2.SxSandboxSessionWaitStartResponse(
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, generation=1),
                wait_start=api_pb2.SxSandboxSessionWait(generation=1, poll_after_ms=1),
            ),
        )
        ctx.add_response(
            "SxSandboxSessionWaitStart",
            api_pb2.SxSandboxSessionWaitStartResponse(
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, current_sandbox_id="sb-v2-123", generation=1),
                access=api_pb2.SxSandboxSessionAccess(
                    generation=1,
                    sb_id="sb-v2-123",
                    task_id="ta-v2-123",
                    command_router_access=api_pb2.CommandRouterAccess(
                        url=servicer.task_command_router_url, jwt="jwt-1"
                    ),
                ),
            ),
        )
        sb = _create(app, client)
        p = sb.exec("echo", "ready")
        assert p.stdout.read() == "ready\n"
        assert p.wait() == 0

    wait_reqs = ctx.get_requests("SxSandboxSessionWaitStart")
    assert [(r.sx_id, r.generation, r.wait_until_ready) for r in wait_reqs] == [(sx_id, 1, False), (sx_id, 1, False)]
    assert not ctx.get_requests("SandboxGetTaskIdV2")
    assert not ctx.get_requests("SandboxGetCommandRouterAccess")
    assert len(tcr_ctx.get_requests("TaskExecStart")) == 1


def test_persistent_sandbox_resume_waits_through_wait_resume_and_wait_start(app, client, servicer):
    sb = _create(app, client)
    sb._experimental_pause()

    with servicer.intercept() as ctx:
        ctx.add_response(
            "SxSandboxResume",
            api_pb2.SxSandboxResumeResponse(
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, generation=1),
                wait_resume=api_pb2.SxSandboxSessionWait(generation=1, poll_after_ms=1),
            ),
        )
        ctx.add_response(
            "SxSandboxResume",
            api_pb2.SxSandboxResumeResponse(
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, generation=2),
                wait_start=api_pb2.SxSandboxSessionWait(generation=2, poll_after_ms=1),
            ),
        )
        ctx.add_response(
            "SxSandboxSessionWaitStart",
            api_pb2.SxSandboxSessionWaitStartResponse(
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, current_sandbox_id="sb-v2-resumed-1", generation=2),
                access=api_pb2.SxSandboxSessionAccess(
                    generation=2,
                    sb_id="sb-v2-resumed-1",
                    task_id="ta-v2-resumed",
                    command_router_access=api_pb2.CommandRouterAccess(
                        url=servicer.task_command_router_url, jwt="jwt-2"
                    ),
                ),
            ),
        )
        sb._experimental_resume()

    assert [r.after_generation for r in ctx.get_requests("SxSandboxResume")] == [1, 1]
    assert [(r.sx_id, r.generation, r.wait_until_ready) for r in ctx.get_requests("SxSandboxSessionWaitStart")] == [
        (sb.object_id, 2, False)
    ]


def test_persistent_sandbox_wait_until_ready_uses_sx_wait_start(app, client, servicer):
    sb = _create(app, client)
    with servicer.intercept() as ctx:
        ctx.add_response(
            "SxSandboxSessionWaitStart",
            api_pb2.SxSandboxSessionWaitStartResponse(
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, current_sandbox_id="sb-v2-123", generation=1),
                wait_start=api_pb2.SxSandboxSessionWait(generation=1, poll_after_ms=1),
            ),
        )
        ctx.add_response(
            "SxSandboxSessionWaitStart",
            api_pb2.SxSandboxSessionWaitStartResponse(
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, current_sandbox_id="sb-v2-123", generation=1),
                access=api_pb2.SxSandboxSessionAccess(
                    generation=1,
                    sb_id="sb-v2-123",
                    task_id="ta-v2-123",
                    command_router_access=api_pb2.CommandRouterAccess(
                        url=servicer.task_command_router_url, jwt="jwt-1"
                    ),
                ),
            ),
        )
        sb.wait_until_ready(timeout=10)

    assert [(r.generation, r.wait_until_ready) for r in ctx.get_requests("SxSandboxSessionWaitStart")] == [
        (1, True),
        (1, True),
    ]
    assert [rpc for rpc, _ in ctx.calls] == ["SxSandboxSessionWaitStart", "SxSandboxSessionWaitStart"]


def test_persistent_sandbox_pause_wait_uses_stopped_fast_path(app, client, servicer):
    sb = _create(app, client)
    with servicer.intercept() as ctx:
        ctx.add_response(
            "SxSandboxPause",
            api_pb2.SxSandboxPauseResponse(
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, current_sandbox_id="sb-v2-123", generation=1),
                stopped=api_pb2.SxSandboxSessionStopped(generation=1),
            ),
        )
        sb._experimental_pause(wait=True)

    assert not ctx.get_requests("SxSandboxSessionWaitStop")
    assert not ctx.get_requests("SandboxWaitV2")


def test_persistent_sandbox_exit_snapshot_error_surfaces_snapshot_creation_error(app, client, servicer):
    sb = _create(app, client)
    sb.terminate()
    with servicer.intercept() as ctx:
        ctx.add_response(
            "SxSandboxSessionWaitStop",
            api_pb2.SxSandboxSessionWaitStopResponse(
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, current_sandbox_id="sb-v2-123", generation=1),
                stopped=api_pb2.SxSandboxSessionStopped(generation=1, error="snapshot failed on worker"),
            ),
        )
        with pytest.raises(modal.exception.SnapshotCreationError, match="snapshot failed on worker"):
            sb._experimental_get_exit_snapshot(timeout=5)


@skip_windows("Needs subprocess support")
def test_persistent_sandbox_jwt_refresh_uses_sx_wait_start(app, client, servicer):
    sb = _create(app, client)
    impl = _impl(sb)
    assert impl._current_session is not None
    # Simulate opening a fresh command router after the initial access token expires.
    impl._current_session._init_command_router_access = None
    with servicer.intercept() as ctx:
        ctx.add_response(
            "SxSandboxSessionWaitStart",
            api_pb2.SxSandboxSessionWaitStartResponse(
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, current_sandbox_id="sb-v2-123", generation=1),
                access=api_pb2.SxSandboxSessionAccess(
                    generation=1,
                    sb_id="sb-v2-123",
                    task_id="ta-v2-123",
                    command_router_access=api_pb2.CommandRouterAccess(
                        url=servicer.task_command_router_url, jwt="refreshed-jwt"
                    ),
                ),
            ),
        )
        p = sb.exec("echo", "refreshed")
        assert p.stdout.read() == "refreshed\n"
        assert p.wait() == 0
    assert [(r.generation, r.wait_until_ready) for r in ctx.get_requests("SxSandboxSessionWaitStart")] == [(1, False)]
    assert not ctx.get_requests("SandboxGetCommandRouterAccess")


@skip_windows("Needs subprocess support")
def test_persistent_sandbox_create_keeps_handle_when_gen1_stopped(app, client, servicer, explicit_resume):
    sx_id = "sx-0000000000000000000000001"
    with servicer.intercept() as ctx:
        ctx.add_response(
            "SxSandboxCreate",
            api_pb2.SxSandboxCreateResponse(
                sx_id=sx_id,
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, generation=1),
                wait_start=api_pb2.SxSandboxSessionWait(generation=1, poll_after_ms=1),
            ),
        )
        ctx.add_response(
            "SxSandboxSessionWaitStart",
            api_pb2.SxSandboxSessionWaitStartResponse(
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, generation=1),
                stopped=api_pb2.SxSandboxSessionStopped(generation=1),
            ),
        )
        sb = _create(app, client)
    assert sb.object_id == sx_id
    with pytest.raises(SandboxPaused):
        sb.exec("echo", "hi")


def test_persistent_sandbox_pause_wait_surfaces_stopped_error(app, client, servicer):
    sb = _create(app, client)
    with servicer.intercept() as ctx:
        ctx.add_response(
            "SxSandboxPause",
            api_pb2.SxSandboxPauseResponse(
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, generation=1),
                wait_stop=api_pb2.SxSandboxSessionWait(generation=1),
            ),
        )
        ctx.add_response(
            "SxSandboxSessionWaitStop",
            api_pb2.SxSandboxSessionWaitStopResponse(
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, generation=1),
                stopped=api_pb2.SxSandboxSessionStopped(generation=1, error="exit snapshot failed"),
            ),
        )
        with pytest.raises(RemoteError, match="exit snapshot failed"):
            sb._experimental_pause(wait=True)


def test_persistent_sandbox_wait_start_surfaces_stopped_error_without_implicit_resume(app, client, servicer):
    sb = _create(app, client)
    sb._experimental_pause()
    with servicer.intercept() as ctx:
        ctx.add_response(
            "SxSandboxResume",
            api_pb2.SxSandboxResumeResponse(
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, generation=2),
                wait_start=api_pb2.SxSandboxSessionWait(generation=2),
            ),
        )
        ctx.add_response(
            "SxSandboxSessionWaitStart",
            api_pb2.SxSandboxSessionWaitStartResponse(
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, generation=2),
                stopped=api_pb2.SxSandboxSessionStopped(generation=2, error="quota exceeded"),
            ),
        )
        with pytest.raises(RemoteError, match="quota exceeded"):
            sb.exec("echo", "hi")
        assert len(ctx.get_requests("SxSandboxResume")) == 1


@skip_windows("Needs subprocess support")
def test_persistent_sandbox_check_session_after_error_surfaces_failed_precondition(app, client, servicer):
    sb = _create(app, client)
    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        tcr_ctx.add_response("TaskExecStart", GRPCError(Status.NOT_FOUND, "router gone"))
        ctx.add_response(
            "SxSandboxSessionWaitStart",
            GRPCError(Status.FAILED_PRECONDITION, "session failed unexpectedly"),
        )
        with pytest.raises(ConflictError, match="session failed unexpectedly"):
            sb.exec("echo", "hi")
        assert not ctx.get_requests("SxSandboxResume")


def test_persistent_sandbox_wait_start_retries_transient_error_and_times_out_at_deadline(app, client, servicer):
    sb = _create(app, client)
    with servicer.intercept() as ctx:
        ctx.add_response(
            "SxSandboxSessionWaitStart",
            GRPCError(Status.UNAVAILABLE, "transient spanner hiccup"),
        )
        sb.wait_until_ready(timeout=5)
        assert len(ctx.get_requests("SxSandboxSessionWaitStart")) == 2

    with servicer.intercept() as ctx:
        ctx.add_response(
            "SxSandboxSessionWaitStart",
            api_pb2.SxSandboxSessionWaitStartResponse(
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, generation=1),
                wait_start=api_pb2.SxSandboxSessionWait(generation=1, poll_after_ms=500),
            ),
        )
        with pytest.raises(modal.exception.TimeoutError, match="Timed out waiting"):
            sb.wait_until_ready(timeout=0.05)


@skip_windows("Needs subprocess support")
def test_persistent_sandbox_cold_attach_ignores_stale_refused_resume_error(app, client, servicer):
    sb = _create(app, client)
    sb._experimental_pause()
    fresh = Sandbox.from_id(sb.object_id, client=client)
    with servicer.intercept() as ctx:
        ctx.add_response(
            "SxSandboxSessionWaitStart",
            api_pb2.SxSandboxSessionWaitStartResponse(
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, generation=2),
                stopped=api_pb2.SxSandboxSessionStopped(generation=2, error="earlier spend limit exceeded"),
            ),
        )
        p = fresh.exec("echo", "resumed-after-stale-error")
        assert p.stdout.read() == "resumed-after-stale-error\n"
        assert p.wait() == 0
        resumes = ctx.get_requests("SxSandboxResume")
        assert len(resumes) == 1
        assert resumes[0].after_generation == 2


@skip_windows("Needs subprocess support")
def test_persistent_sandbox_implicit_resume_retries_when_resume_sees_paused(app, client, servicer):
    sb = _create(app, client)
    sb._experimental_pause()
    with servicer.intercept() as ctx:
        ctx.add_response(
            "SxSandboxResume",
            api_pb2.SxSandboxResumeResponse(
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, generation=2),
                wait_start=api_pb2.SxSandboxSessionWait(generation=2),
            ),
        )
        ctx.add_response(
            "SxSandboxSessionWaitStart",
            api_pb2.SxSandboxSessionWaitStartResponse(
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, generation=2),
                stopped=api_pb2.SxSandboxSessionStopped(generation=2),
            ),
        )
        p = sb.exec("echo", "retried")
        assert p.stdout.read() == "retried\n"
        assert p.wait() == 0
        resumes = ctx.get_requests("SxSandboxResume")
        assert len(resumes) == 2
        assert resumes[0].after_generation == 1


def test_persistent_sandbox_rejects_unset_outcomes(app, client, servicer):
    with servicer.intercept() as ctx:
        ctx.add_response(
            "SxSandboxCreate",
            api_pb2.SxSandboxCreateResponse(
                sx_id="sx-0000000000000000000000001",
                sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, generation=1),
            ),
        )
        with pytest.raises(ServiceError, match="unexpected outcome"):
            _create(app, client)

    sb = _create(app, client)
    with servicer.intercept() as ctx:
        ctx.add_response(
            "SxSandboxPause",
            api_pb2.SxSandboxPauseResponse(sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, generation=1)),
        )
        with pytest.raises(ServiceError, match="unexpected outcome"):
            sb._experimental_pause(wait=True)

    with servicer.intercept() as ctx:
        ctx.add_response(
            "SxSandboxResume",
            api_pb2.SxSandboxResumeResponse(sandbox=api_pb2.SxSandboxInfo(app_id=app.app_id, generation=2)),
        )
        with pytest.raises(ServiceError, match="unexpected outcome"):
            sb._experimental_resume()


@pytest.mark.parametrize("method", ["wait", "poll"])
@pytest.mark.parametrize("terminated", [False, True])
@skip_windows("Needs subprocess support")
def test_persistent_process_task_shutdown_raises_instead_of_exit_code(app, client, servicer, method, terminated):
    sb = _create(app, client)
    p = sb.exec("true")
    if terminated:
        Sandbox.from_id(sb.object_id, client=client).terminate()
    else:
        Sandbox.from_id(sb.object_id, client=client)._experimental_pause()
    rpc = "TaskExecWait" if method == "wait" else "TaskExecPoll"
    resp_cls = sr_pb2.TaskExecWaitResponse if method == "wait" else sr_pb2.TaskExecPollResponse
    expected_exc = SandboxTerminatedError if terminated else SandboxPaused
    with servicer.task_command_router.intercept() as tcr_ctx:
        tcr_ctx.add_response(
            rpc,
            resp_cls(signal=9, stop_reason=sr_pb2.TASK_EXEC_STOP_REASON_TASK_SHUTDOWN),
        )
        with pytest.raises(expected_exc):
            getattr(p, method)()


@skip_windows("Needs subprocess support")
def test_persistent_process_wait_teardown_not_found_reports_paused(app, client, servicer):
    sb = _create(app, client)
    p = sb.exec("true")
    Sandbox.from_id(sb.object_id, client=client)._experimental_pause()
    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        tcr_ctx.add_response("TaskExecWait", GRPCError(Status.NOT_FOUND, "exec gone"))
        with pytest.raises(SandboxPaused):
            p.wait()
    assert len(ctx.get_requests("SxSandboxSessionWaitStart")) == 1


@skip_windows("Needs subprocess support")
def test_persistent_process_wait_breaks_infinite_retries_on_lost_worker(app, client, servicer):
    sb = _create(app, client)
    p = sb.exec("true")
    Sandbox.from_id(sb.object_id, client=client)._experimental_pause()
    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        for _ in range(3):
            tcr_ctx.add_response("TaskExecWait", GRPCError(Status.UNAVAILABLE, "worker lost"))
        with pytest.raises(SandboxPaused):
            p.wait()
    assert len(tcr_ctx.get_requests("TaskExecWait")) == 3
    assert len(ctx.get_requests("SxSandboxSessionWaitStart")) == 1


@skip_windows("Needs subprocess support")
def test_persistent_exec_wait_surfaces_failed_precondition_from_liveness_check(app, client, servicer):
    sb = _create(app, client)
    p = sb.exec("true")
    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        for _ in range(3):
            tcr_ctx.add_response("TaskExecWait", GRPCError(Status.UNAVAILABLE, "router unreachable"))
        ctx.add_response(
            "SxSandboxSessionWaitStart",
            GRPCError(Status.FAILED_PRECONDITION, "session failed unexpectedly"),
        )
        with pytest.raises(ConflictError, match="session failed unexpectedly"):
            p.wait()
    assert len(tcr_ctx.get_requests("TaskExecWait")) == 3
    assert len(ctx.get_requests("SxSandboxSessionWaitStart")) == 1


@skip_windows("Needs subprocess support")
@pytest.mark.asyncio
async def test_persistent_process_wait_detects_stopped_session_after_handle_resumed(app, client, servicer):
    sb = await Sandbox.create.aio(app=app, client=client, timeout=None, _experimental_persistent=True)
    p = await sb.exec.aio("true")

    async def _pause_and_resume_then_not_found(tcr_servicer, stream):
        await stream.recv_message()
        await sb._experimental_pause.aio()
        await sb._experimental_resume.aio()
        raise GRPCError(Status.NOT_FOUND, "old session gone")

    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        tcr_ctx.set_responder("TaskExecWait", _pause_and_resume_then_not_found)
        with pytest.raises(SandboxPaused):
            await p.wait.aio()
    reqs = ctx.get_requests("SxSandboxSessionWaitStart")
    assert any(r.generation == 1 for r in reqs)


@skip_windows("Needs subprocess support")
def test_persistent_process_wait_time_probe_breaks_deadline_exceeded_loop(app, client, servicer, monkeypatch):
    import modal.sandbox._impl_persistent as persistent_mod

    monkeypatch.setattr(persistent_mod, "_SESSION_LIVENESS_TIME_PROBE_INITIAL_SECS", 0.05)
    sb = _create(app, client)
    p = sb.exec("true")
    Sandbox.from_id(sb.object_id, client=client)._experimental_pause()
    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:

        async def _always_timeout(tcr_servicer, stream):
            await stream.recv_message()
            raise GRPCError(Status.DEADLINE_EXCEEDED, "60s attempt timed out")

        tcr_ctx.set_responder("TaskExecWait", _always_timeout)
        with pytest.raises(SandboxPaused):
            p.wait()
    assert len(ctx.get_requests("SxSandboxSessionWaitStart")) == 1


@skip_windows("Needs subprocess support")
def test_persistent_process_poll_unreachable_worker_raises_paused(app, client, servicer, monkeypatch):
    import modal.sandbox._task_command_router_client as tcr_mod

    async def _no_sleep(_secs):
        return None

    monkeypatch.setattr(tcr_mod.asyncio, "sleep", _no_sleep)
    sb = _create(app, client)
    p = sb.exec("true")
    Sandbox.from_id(sb.object_id, client=client)._experimental_pause()

    orig_call = tcr_mod.TaskCommandRouterClient._call_with_auth_retry
    poll_calls = 0

    async def _client_connection_refused(self, fn, *args, **kwargs):
        nonlocal poll_calls
        if getattr(fn, "name", "").endswith("/TaskExecPoll"):
            poll_calls += 1
            raise OSError("connection refused")
        return await orig_call(self, fn, *args, **kwargs)

    monkeypatch.setattr(tcr_mod.TaskCommandRouterClient, "_call_with_auth_retry", _client_connection_refused)
    with servicer.intercept() as ctx:
        with pytest.raises(SandboxPaused):
            p.poll()
    assert poll_calls > 0
    assert len(ctx.get_requests("SxSandboxSessionWaitStart")) == 1


@skip_windows("Needs subprocess support")
def test_persistent_process_poll_internal_error_raises_paused(app, client, servicer, monkeypatch):
    import modal.sandbox._task_command_router_client as tcr_mod

    async def _no_sleep(_secs):
        return None

    monkeypatch.setattr(tcr_mod.asyncio, "sleep", _no_sleep)
    sb = _create(app, client)
    p = sb.exec("true")
    Sandbox.from_id(sb.object_id, client=client)._experimental_pause()
    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:

        async def _internal_error(tcr_servicer, stream):
            await stream.recv_message()
            raise GRPCError(Status.INTERNAL, "worker router crashed")

        tcr_ctx.set_responder("TaskExecPoll", _internal_error)
        with pytest.raises(SandboxPaused):
            p.poll()
    assert len(ctx.get_requests("SxSandboxSessionWaitStart")) == 1


@skip_windows("Needs subprocess support")
def test_persistent_process_wait_and_poll_after_session_replaced_raise_paused(app, client, servicer):
    sb = _create(app, client)
    p = sb.exec("true")
    sb._experimental_pause()
    sb._experimental_resume()

    with servicer.intercept() as ctx:
        with pytest.raises(SandboxPaused):
            p.poll()
        with pytest.raises(SandboxPaused):
            p.wait()
    reqs = ctx.get_requests("SxSandboxSessionWaitStart")
    assert len(reqs) == 2
    assert all(r.generation == 1 for r in reqs)

    p2 = sb.exec("true")
    sb.detach()
    with servicer.intercept() as ctx:
        with pytest.raises(ClientClosed):
            p2.poll()
        with pytest.raises(ClientClosed):
            p2.wait()
    assert ctx.get_requests("SxSandboxSessionWaitStart") == []


@skip_windows("Needs subprocess support")
@pytest.mark.asyncio
async def test_persistent_process_wait_in_flight_after_session_replaced_raises_paused(app, client, servicer):
    sb = await Sandbox.create.aio(app=app, client=client, timeout=None, _experimental_persistent=True)
    p = await sb.exec.aio("true")

    async def _replace_session_then_timeout(tcr_servicer, stream):
        await stream.recv_message()
        await sb._experimental_pause.aio()
        await sb._experimental_resume.aio()
        raise GRPCError(Status.DEADLINE_EXCEEDED, "60s attempt timed out")

    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:
        tcr_ctx.set_responder("TaskExecWait", _replace_session_then_timeout)
        with pytest.raises(SandboxPaused):
            await p.wait.aio()
    reqs = ctx.get_requests("SxSandboxSessionWaitStart")
    assert any(r.generation == 1 for r in reqs)


@skip_windows("Needs subprocess support")
def test_persistent_process_terminate_surfaces_pause_and_respects_detach(app, client, servicer):
    sb = _create(app, client)
    p = sb.exec("true")
    sb._experimental_pause()
    sb._experimental_resume()

    with servicer.intercept() as ctx:
        with pytest.raises(SandboxPaused):
            p.terminate()
    reqs = ctx.get_requests("SxSandboxSessionWaitStart")
    assert len(reqs) == 1
    assert reqs[0].generation == 1

    # On a live session, backend NOT_FOUND is preserved after the liveness check.
    p_live = sb.exec("true")
    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:

        async def _not_found(tcr_servicer, stream):
            await stream.recv_message()
            raise GRPCError(Status.NOT_FOUND, "exec already gone")

        tcr_ctx.set_responder("TaskExecTerminate", _not_found)
        with pytest.raises(NotFoundError):
            p_live.terminate()
    assert len(ctx.get_requests("SxSandboxSessionWaitStart")) == 1

    # After pause without resume, router NOT_FOUND surfaces SandboxPaused.
    Sandbox.from_id(sb.object_id, client=client)._experimental_pause()
    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as tcr_ctx:

        async def _not_found_paused(tcr_servicer, stream):
            await stream.recv_message()
            raise GRPCError(Status.NOT_FOUND, "session stopped")

        tcr_ctx.set_responder("TaskExecTerminate", _not_found_paused)
        with pytest.raises(SandboxPaused):
            p_live.terminate()
    assert len(ctx.get_requests("SxSandboxSessionWaitStart")) == 1

    # Detached handle propagates ClientClosed without probing.
    sb2 = _create(app, client)
    p_detached = sb2.exec("true")
    sb2.detach()
    with servicer.intercept() as ctx:
        with pytest.raises(ClientClosed):
            p_detached.terminate()
    assert ctx.get_requests("SxSandboxSessionWaitStart") == []
