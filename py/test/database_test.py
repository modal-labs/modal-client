# Copyright Modal Labs 2026
import pickle
import pytest
import uuid
from datetime import datetime
from typing import Any

import jwt
import pytest_asyncio
from aiohttp.web import Application, Response, json_response
from grpclib import GRPCError, Status

from modal import exception
from modal._database import Database
from modal._utils.http_utils import run_temporary_http_server
from modal_proto import api_pb2

ID, OTHER_ID = "db-m9s346q3d25vt4f5v37e3s3e28", "db-01arz3ndde2tsv4rrffq69g5f2"
PATH, BY_NAME, CREATE = "/v1/databases/", "/v1/databases/by-name", "/v1/databases"
MISSING, SECRET = {"code": "NOT_FOUND"}, "a-shared-secret-of-at-least-32-bytes"
ERRORS = {400: exception.InvalidError, 401: exception.AuthError, 403: exception.PermissionDeniedError}
ERRORS.update({404: exception.NotFoundError, 409: exception.ConflictError})
DETAIL: dict[str, Any] = {"id": ID, "name": "orders", "environment_name": "main", "size": "small"}
DETAIL.update(durability="regional", region="us-east-1", status="ready", created_at="2026-12-25", pg_version=17)
DETAIL.update(current_operation={"id": "op-1"}, endpoint={"id": "ep-1", "host": None, "port": None})
pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def service(monkeypatch, servicer):
    st: dict[str, Any] = {"records": {ID: dict(DETAIL)}, "requests": [], "responses": {}, "tokens": {}}

    async def mint(_servicer, stream):  # each token is scoped to the environment that asks for it
        env = (await stream.recv_message()).environment_name
        st["tokens"][env] = token = jwt.encode({"exp": 4102444800, "environment": env}, SECRET, "HS256")
        await stream.send_message(api_pb2.EnvironmentAuthTokenGetResponse(token=token))

    async def serve(request):
        method, path, query = request.method, request.path, dict(request.query)
        st["requests"].append((method, path, query, request.headers))
        if queued := st["responses"].get(path):
            status, payload = queued.pop(0)
            if payload is None:
                return Response(status=status)
            return json_response(payload, status=status, headers={"Location": path} if status == 302 else None)
        if method == "POST":
            oid = f"db-created-{len(st['records'])}"
            st["records"][oid] = {**DETAIL, "id": oid, "name": (await request.json())["name"]}
            return json_response({"id": oid}, status=202)
        if path == BY_NAME:
            live = [i for i, d in st["records"].items() if (d["name"], d["status"]) == (query["name"], "ready")]
            return json_response({"id": live[0]}) if live else json_response(MISSING, status=404)
        if (row := st["records"].get(path.removeprefix(PATH))) is None:
            return json_response(MISSING, status=404)
        if method == "DELETE":  # a deleted record is kept by ID, which frees its name for another database
            row.update(status="deleted", deleted_at="2026-12-26")
        return json_response(row)

    app = Application()
    app.router.add_route("*", "/{path:.*}", serve)
    with servicer.intercept() as ctx:
        ctx.set_responder("EnvironmentAuthTokenGet", mint)
        st["ctx"] = ctx
        async with run_temporary_http_server(app) as url:
            monkeypatch.setenv("MODAL_DATABASES_URL", url)
            monkeypatch.setattr("modal._database.RETRY_BASE_DELAY_S", 0)
            yield st


async def test_handle_lifecycle(client, service, credentials):
    for bad in ("", "-orders", "orders-", "Orders", "a" * 64):
        with pytest.raises(exception.InvalidError, match="cannot start or end"):
            Database.from_name(bad)
    db = Database.from_name("orders", client=client, environment_name="main")
    with pytest.raises(AttributeError, match="hydrated"):  # an unbound handle sends nothing and reports no ID
        db.object_id
    assert not service["requests"] and await db.hydrate.aio() is db and db.object_id == ID
    restored = pickle.loads(payload := pickle.dumps(db))  # a pickled handle keeps its ID and no credentials
    assert restored.object_id == ID and not any(c.encode() in payload for c in credentials)


async def test_delete_keeps_the_record_and_frees_the_name(client, service):
    db = Database.from_name("orders", client=client, environment_name="main")
    ready = await db.info.aio()
    assert (ready.id, ready.pg_version, ready.created_at) == (ID, 17, datetime(2026, 12, 25))
    assert (ready.deleted_at, ready.current_operation_id, ready.endpoint.host) == (None, "op-1", None)
    await db.delete.aio()
    assert (gone := await db.info.aio()).status == "deleted" and gone.deleted_at == datetime(2026, 12, 26)
    await db.delete.aio()  # the service keeps a deleted database by ID, so deleting it again works
    fresh = Database.from_name("orders", client=client, environment_name="main", create_if_missing=True)
    assert (await fresh.hydrate.aio()).object_id != db.object_id  # the freed name now holds another database
    del service["records"][db.object_id]  # an ID the service never held is a missing database
    for call in (db.info.aio, db.delete.aio):
        with pytest.raises(exception.NotFoundError):
            await call()
    await db.delete.aio(allow_missing=True)
    service["ctx"].add_response("EnvironmentGetOrCreate", GRPCError(Status.NOT_FOUND, "no such environment"))
    with pytest.raises(exception.NotFoundError, match="no such environment"):  # not a missing database
        await Database.from_name("orders", client=client).delete.aio(allow_missing=True)


async def test_create_clash_and_idempotency(client, service):
    creator = dict(client=client, environment_name="main", create_if_missing=True)
    clash = (409, {"code": "ALREADY_EXISTS"})
    service["records"][OTHER_ID] = {**DETAIL, "id": OTHER_ID, "name": "reports"}
    service["responses"] = {BY_NAME: [(404, MISSING)], CREATE: [clash]}
    assert (await Database.from_name("reports", **creator).hydrate.aio()).object_id == OTHER_ID
    assert [r[:2] for r in service["requests"][-3:]] == [("GET", BY_NAME), ("POST", CREATE), ("GET", BY_NAME)]
    service["responses"] = {CREATE: [clash]}
    with pytest.raises(exception.AlreadyExistsError):
        await Database.from_name("ghost", **creator).hydrate.aio()
    # A create retried after a transient failure keeps one key, so it cannot create a second database.
    service["responses"] = {CREATE: [(503, {"message": "unavailable"})]}
    await Database.from_name("new", **creator).hydrate.aio()
    assert [r[:2] for r in service["requests"][-3:]] == [("GET", BY_NAME), ("POST", CREATE), ("POST", CREATE)]
    assert len(keys := {r[3]["Idempotency-Key"] for r in service["requests"][-2:]}) == 1 and uuid.UUID(keys.pop())


async def test_failures_errors_and_auth(client, service, monkeypatch):
    db = Database.from_name("orders", client=client)  # resolves the client's own environment on first use
    for status, exc in ERRORS.items():
        # A refusal is final, maps each status onto its exception, and carries that environment's token.
        service["responses"][BY_NAME] = [(status, {"code": "NOT_FOUND", "message": "refused"})]
        with pytest.raises(exc, match="refused"):
            await db.info.aio()
        _, path, query, headers = service["requests"].pop()
        token = f"Bearer {service['tokens']['main']}"
        assert (path, query["environment_name"], headers["Authorization"]) == (BY_NAME, "main", token)
    service["responses"][BY_NAME] = [(404, {"error": "front door has no such route"})]  # a proxy is not the service
    with pytest.raises(exception.ServiceError) as proxy:
        await db.info.aio()
    assert not isinstance(proxy.value, exception.NotFoundError)
    service["responses"][BY_NAME] = [(503, {"message": "unavailable"})]  # retried, so the handle still binds
    assert (await db.info.aio()).id == ID
    monkeypatch.setattr("modal._database.RETRY_DEADLINE_S", 0)
    for status, message in ((503, "unavailable"), (302, "moved")):
        # Past the deadline the service's own message is reported, and a redirect is not followed.
        service["responses"][PATH + ID] = [(status, {"message": message})]
        with pytest.raises(exception.ServiceError, match=message):
            await db.info.aio()
    assert [r[1] for r in service["requests"][-2:]] == [PATH + ID] * 2  # no token followed the redirect
    service["responses"][PATH + ID] = [(204, None)]  # an empty response body is not a malformed one
    await db.delete.aio()
    monkeypatch.setenv("MODAL_DATABASES_URL", "http://127.0.0.1:1")
    unreachable = r"^Could not reach the database service: (ClientConnectorError|TimeoutError)$"
    with pytest.raises(exception.ServiceError, match=unreachable):
        await db.info.aio()
    sent, calls = len(service["requests"]), len(service["ctx"].calls)
    unbound = Database.from_name("orders", client=client)
    for bad in ("https://evil.example.com", "https://modal-labs-evil--collect.modal.run", ""):
        monkeypatch.setenv("MODAL_DATABASES_URL", bad)  # refused before any credential or environment is fetched
        for call in (unbound.hydrate.aio, unbound.info.aio, unbound.delete.aio):
            with pytest.raises(exception.InvalidError, match="MODAL_DATABASES_URL"):
                await call()
    assert await db.hydrate.aio() is db and len(service["requests"]) == sent and len(service["ctx"].calls) == calls
