# Copyright Modal Labs 2026
import os
import pickle
import pytest
import uuid
from typing import Any, cast

import aiohttp.web
import pytest_asyncio

from modal import exception
from modal._utils.http_utils import run_temporary_http_server
from modal._workflow import Workflow, WorkflowCancelledError, WorkflowFailedError, WorkflowRunInfo

OUTPUT = {"answer": 42}
RUN_ID = "rn-us-east_01JFM2Q8R4K7P9V3X6Z8B1N4M2"
WEST_RUN_ID = "rn-us-west_01JFM2Q8R4K7P9V3X6Z8B1N4M2"
INFO = WorkflowRunInfo(RUN_ID, "wf", "completed", "us-east", 1000, OUTPUT, None, 2)
WEST_INFO = WorkflowRunInfo(WEST_RUN_ID, "wf", "completed", "us-west", 1000, OUTPUT)
RUN_PATH = f"/v1/runs/{RUN_ID}"
_json = aiohttp.web.json_response


@pytest_asyncio.fixture
async def service(monkeypatch):
    state: dict[str, Any] = {"states": ["completed"], "script": {}, "requests": [], "bodies": [], "error": None}
    run: dict[str, Any] = {
        **dict(run_id=RUN_ID, workflow="wf", state="completed", region="us-east", created_at_ms=1000),
        **dict(output=OUTPUT, error=None, events_count=2),
    }

    async def handle(request):
        state["requests"].append(request)
        state["bodies"].append(await request.json() if request.can_read_body else None)
        if (statuses := state["script"].get(request.path)) and (code := statuses.pop(0)):
            return _json({"error": "unavailable"}, status=code)
        if request.path == "/v1/runs":
            if request.method == "POST":
                return _json({"run_id": RUN_ID, "created": True})
            return _json({"runs": [{k: v for k, v in run.items() if k != "events_count"}]})
        if request.path == RUN_PATH:
            run["state"] = state["states"].pop(0) if len(state["states"]) > 1 else state["states"][0]
            run["error"] = state["error"] or ("boom" if run["state"] == "failed" else None)
            return _json(run)
        if request.path.endswith("/events"):
            return _json({"events": [{"event": "step"}]})
        if request.path.endswith("/outbox"):
            return _json({"entries": [{"entry": "out"}]})
        return _json({"command_id": "cmd-1"}, status=202)

    app = aiohttp.web.Application()
    app.router.add_route("*", "/{path:.*}", handle)
    monkeypatch.setattr("modal._workflow.RETRY_BASE_DELAY_S", 0)
    async with run_temporary_http_server(app) as url:
        monkeypatch.setenv("MODAL_WORKFLOWS_URL", url)
        yield state


@pytest.mark.asyncio
async def test_start_list_get_and_inspect(client, servicer, service):
    wf = Workflow.from_name("app", "wf", environment_name="main", client=client)
    assert (await wf.start.aio(1, start_key="k", region="us-east")).run_id == RUN_ID
    assert service["bodies"][0] == {"workflow": "wf", "input": 1, "region": "us-east", "start_key": "k"}
    run = wf.get_run(RUN_ID)
    assert (run.run_id, run.app_name, run.workflow_name) == (RUN_ID, "app", "wf")
    assert await wf.list_runs.aio(state="completed", limit=5) == [
        WorkflowRunInfo(RUN_ID, "wf", "completed", "us-east", 1000, OUTPUT)
    ]
    assert await run.info.aio() == INFO and await run.events.aio() == [{"event": "step"}]
    assert await run.outbox.aio() == [{"entry": "out"}]
    assert [(r.method, r.path) for r in service["requests"]] == [
        ("POST", "/v1/runs"),
        ("GET", "/v1/runs"),
        ("GET", RUN_PATH),
        ("GET", RUN_PATH + "/events"),
        ("GET", RUN_PATH + "/outbox"),
    ]
    assert dict(service["requests"][1].query) == {"workflow": "wf", "state": "completed", "limit": "5"}
    tok = f"Bearer {servicer.auth_token}"
    assert {
        (r.headers["Authorization"], r.headers["x-workflows-app"], r.headers["x-workflows-environment"])
        for r in service["requests"]
    } == {(tok, "app", "main")}
    await wf.start.aio(start_key="k-empty")
    await wf.start.aio(None, start_key="k-none")
    assert service["bodies"][-2:] == [
        {"workflow": "wf", "region": "us-east", "start_key": "k-empty"},
        {"workflow": "wf", "region": "us-east", "start_key": "k-none", "input": None},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "states,err,expected",
    [
        (("running", "completed"), None, OUTPUT),
        (("completed",), "workflow output is not JSON", exception.DeserializationError),
        (("failed",), None, WorkflowFailedError),
        (("abandoned",), None, WorkflowFailedError),
        (("cancelled",), None, WorkflowCancelledError),
    ],
)
async def test_wait(client, service, states, err, expected):
    service["states"], service["error"] = list(states), err
    run = Workflow.from_name("app", "wf", client=client).get_run(RUN_ID)
    if isinstance(expected, dict):
        assert await run.wait.aio(poll_interval=0) == expected
    else:
        with pytest.raises(expected):
            await run.wait.aio(poll_interval=0)
    assert len(service["requests"]) == len(states)


@pytest.mark.asyncio
async def test_timeout_retry_errors_and_pickle(client, credentials, set_env_client, service, monkeypatch):
    wf = Workflow.from_name("app", "wf", client=client)
    run = wf.get_run(RUN_ID)
    service["states"] = ["running"]
    for call, arg in (
        (wf.start.aio(start_key=""), "start_key"),
        (run.signal.aio("s", idempotency_key=""), "idempotency_key"),
        (run.cancel.aio(idempotency_key=""), "idempotency_key"),
    ):
        with pytest.raises(exception.InvalidError, match=f"`{arg}` must be a non-empty string"):
            await call
    assert service["requests"] == []
    with pytest.raises(TimeoutError, match="within 0 seconds"):
        await run.wait.aio(timeout=0)
    with pytest.raises(TimeoutError, match="within 0.05 seconds"):
        await run.wait.aio(timeout=0.05, poll_interval=5)
    i = len(service["bodies"])
    service["script"][RUN_PATH + "/signal"] = [502, 0]
    assert await run.signal.aio("approve", {"n": 1}) == "cmd-1"
    s0, s1 = service["bodies"][i : i + 2]
    assert s0["name"] == s1["name"] == "approve" and s0["idempotency_key"] == s1["idempotency_key"]
    uuid.UUID(s0["idempotency_key"])
    i = len(service["bodies"])
    service["script"][RUN_PATH + "/cancel"] = [503, 0]
    assert await run.cancel.aio("done", idempotency_key="cancel-1") == "cmd-1"
    assert service["bodies"][i : i + 2] == [{"reason": "done", "idempotency_key": "cancel-1"}] * 2
    errs = ((401, exception.AuthError), (403, exception.PermissionDeniedError), (404, exception.NotFoundError))
    for status, exc in (*errs, (400, exception.InvalidError)):
        service["script"]["/v1/runs"] = [status]
        with pytest.raises(exc, match="unavailable"):
            await wf.list_runs.aio()
    i, service["script"][RUN_PATH] = len(service["requests"]), [503, 0]
    with pytest.raises(exception.ServiceError, match="unavailable"):
        await run.wait.aio(timeout=0)
    assert len(service["requests"]) == i + 1
    monkeypatch.setattr("modal._workflow.RETRY_DEADLINE_S", 0)
    service["script"][RUN_PATH] = [503]
    with pytest.raises(exception.ServiceError, match="unavailable"):
        await run.info.aio()
    for bad_id in ("", ".", "..", f"{RUN_ID}/events"):
        pytest.raises(exception.InvalidError, wf.get_run, bad_id)
    for bad_app in ("", "app\n"):
        pytest.raises(exception.InvalidError, Workflow.from_name, bad_app, "wf")
    service["states"] = ["completed"]
    assert all(credentials[1].encode() not in pickle.dumps(h) for h in (wf, run))
    rwf, rrun = pickle.loads(pickle.dumps(wf)), pickle.loads(pickle.dumps(run))
    assert (rwf.app_name, rwf.workflow_name) == ("app", "wf") and await rrun.wait.aio(timeout=-1) == OUTPUT
    for bad_url in ("https://evil.example.com", "https://modal-labs-evil--collect.modal.run"):
        monkeypatch.setenv("MODAL_WORKFLOWS_URL", bad_url)
        with pytest.raises(exception.InvalidError, match="MODAL_WORKFLOWS_URL"):
            await run.info.aio()
    await client.close.aio()
    monkeypatch.setenv("MODAL_WORKFLOWS_URL", "http://127.0.0.1:1")
    with pytest.raises(exception.ClientClosed):
        await run.info.aio()


@pytest.mark.asyncio
async def test_region(client, service, set_env_client, monkeypatch):
    from modal._workflow import _service_url, _unpickle

    west: dict[str, Any] = {"requests": [], "bodies": []}
    record: dict[str, Any] = {
        "run_id": WEST_RUN_ID,
        "workflow": "wf",
        "state": "completed",
        "region": "us-west",
        "created_at_ms": 1000,
        "output": OUTPUT,
        "error": None,
        "events_count": None,
    }

    async def handle(request):
        west["requests"].append(request)
        west["bodies"].append(await request.json() if request.can_read_body else None)
        if request.method == "GET" and request.path == "/v1/runs":
            return _json({"runs": []})
        return _json(record if request.method == "GET" else {"run_id": WEST_RUN_ID, "created": True})

    app = aiohttp.web.Application()
    app.router.add_route("*", "/{path:.*}", handle)
    async with run_temporary_http_server(app) as west_url:
        east_url = os.environ["MODAL_WORKFLOWS_URL"]
        monkeypatch.setattr("modal._workflow.DEFAULT_WORKFLOWS_US_WEST_URL", west_url)
        monkeypatch.setattr("modal._workflow.DEFAULT_WORKFLOWS_URL", east_url)
        monkeypatch.setenv("MODAL_WORKFLOWS_URL", "")
        assert _service_url() == east_url

        wf = Workflow.from_name("app", "wf", environment_name="main", client=client)
        west_run = await wf.start.aio(1, region="us-west")
        west_wf = Workflow.from_name("app", "wf", environment_name="main", client=client, region="us-west")
        assert (await west_wf.start.aio(2)).run_id == WEST_RUN_ID
        assert await west_run.info.aio() == WEST_INFO
        east_run = await west_wf.start.aio(3, region="us-east")
        assert await east_run.info.aio() == INFO
        assert await wf.get_run(WEST_RUN_ID).info.aio() == WEST_INFO
        assert await west_wf.get_run(RUN_ID).info.aio() == INFO
        assert await west_wf.list_runs.aio() == []
        assert [(r.method, r.path) for r in west["requests"]] == [
            ("POST", "/v1/runs"),
            ("POST", "/v1/runs"),
            ("GET", f"/v1/runs/{WEST_RUN_ID}"),
            ("GET", f"/v1/runs/{WEST_RUN_ID}"),
            ("GET", "/v1/runs"),
        ]
        assert west["bodies"][0]["region"] == "us-west" and west["bodies"][1]["region"] == "us-west"
        assert [(r.method, r.path) for r in service["requests"]] == [
            ("POST", "/v1/runs"),
            ("GET", RUN_PATH),
            ("GET", RUN_PATH),
        ]
        assert service["bodies"][0]["region"] == "us-east"

        # Default us-east pickles stay on the 3- and 4-arg legacy wire shape, and legacy west run pickles route west.
        assert wf.__reduce__()[1] == ("app", "main", "wf")
        assert east_run.__reduce__()[1] == ("app", "main", "wf", RUN_ID)
        assert await _unpickle("app", "main", "wf", WEST_RUN_ID).info.aio() == WEST_INFO
        assert await pickle.loads(pickle.dumps(west_run)).info.aio() == WEST_INFO
        assert await pickle.loads(pickle.dumps(west_wf)).list_runs.aio() == []

    bad_region = cast(Any, "eu-west")
    with pytest.raises(exception.InvalidError, match="'us-east' or 'us-west'"):
        Workflow.from_name("app", "wf", region=bad_region)
    with pytest.raises(exception.InvalidError, match="'us-east' or 'us-west'"):
        await wf.start.aio(region=bad_region)
    # A run ID from a region this SDK does not serve stays on the handle's region, for its service to refuse.
    foreign = "rn-eu-west_01JFM2Q8R4K7P9V3X6Z8B1N4M2"
    service["script"][f"/v1/runs/{foreign}"] = [400]
    with pytest.raises(exception.InvalidError, match="unavailable"):
        await wf.get_run(foreign).info.aio()
    assert (service["requests"][-1].method, service["requests"][-1].path) == ("GET", f"/v1/runs/{foreign}")
