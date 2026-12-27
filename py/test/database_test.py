# Copyright Modal Labs 2026
import asyncio
import os
import pickle
import pytest
import sys
import threading
import types
import uuid
from datetime import datetime
from typing import Any, cast
from unittest.mock import AsyncMock

import jwt
import pytest_asyncio
from aiohttp.web import Application, Response, json_response
from grpclib import GRPCError, Status

from modal import exception
from modal._database import Database, QueryResult
from modal._utils.async_utils import synchronizer
from modal._utils.http_utils import run_temporary_http_server
from modal.client import _Client
from modal_proto import api_pb2

ID, OTHER_ID = "db-m9s346q3d25vt4f5v37e3s3e28", "db-01arz3ndde2tsv4rrffq69g5f2"
KEY = "11111111-2222-4333-8444-555555555555"
PATH, BY_NAME, CREATE = "/v1/databases/", "/v1/databases/by-name", "/v1/databases"
INFO = PATH + ID + "/connection-info"
SQL = "/sql"
MISSING, SECRET = {"code": "NOT_FOUND"}, "a-shared-secret-of-at-least-32-bytes"
ERRORS = {400: exception.InvalidError, 401: exception.AuthError, 403: exception.PermissionDeniedError}
ERRORS.update({404: exception.NotFoundError, 409: exception.ConflictError})
CONNECTION = {"host": "ep-1", "port": 5432, "database": "db", "username": "app", "password": "p@ss/w ord?"}
CONNECTION.update(sslmode="require", options="endpoint=ep-01")
DETAIL: dict[str, Any] = {"id": ID, "name": "orders", "environment_name": "main", "size": "small"}
DETAIL.update(durability="regional", region="us-east-1", status="ready", created_at="2026-12-25", pg_version=17)
DETAIL.update(current_operation={"id": "op-1"}, endpoint={"id": "ep-1", "host": None, "port": None})
pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def service(monkeypatch, servicer):
    st: dict[str, Any] = {"records": {ID: dict(DETAIL)}, "requests": [], "responses": {}, "tokens": {}, "bodies": []}
    result = {"rows": [{"id": 1}], "command": "SELECT", "rowCount": 1}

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
        if path == SQL:
            st["bodies"].append(await request.json())
            return json_response(result)
        if path.endswith("/connection-info"):
            return json_response(st["connection"])
        if method == "POST":
            name = (await request.json())["name"]
            if any((d["name"], d["status"]) == (name, "ready") for d in st["records"].values()):
                return json_response({"code": "ALREADY_EXISTS", "message": "exists"}, status=409)
            oid = f"db-created-{len(st['records'])}"
            st["records"][oid] = {**DETAIL, "id": oid, "name": name}
            return json_response({"id": oid}, status=202)
        if method == "GET" and path == CREATE:
            if "page_size" in query and not 1 <= int(query["page_size"]) <= 100:
                return json_response({"message": "page_size must be 1 to 100"}, status=400)
            keys = ("id", "name", "environment_name", "size", "durability", "region", "status", "created_at")
            rows = [{k: d[k] for k in keys} for _, d in sorted(st["records"].items())]
            limit = int(query["page_size"]) if "page_size" in query else 1
            start = next((n + 1 for n, r in enumerate(rows) if r["id"] == query.get("cursor")), 0)
            page = rows[start : start + limit]
            cursor = page[-1]["id"] if start + limit < len(rows) else None
            return json_response({"databases": page, "next_cursor": cursor})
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
    assert restored.object_id == ID and b"us-east" not in payload
    assert not any(c.encode() in payload for c in credentials)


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


async def test_objects_create(client, service):
    # A create that fails once is resent with the same key and body, so it creates one database.
    service["responses"][CREATE] = [(503, {"message": "unavailable"})]
    db = await Database.objects.create.aio("extra", client=client, environment_name="main", idempotency_key=KEY)
    first, second = service["requests"]
    assert first[1:] == second[1:] and first[3]["Idempotency-Key"] == KEY
    assert (db.name, db.object_id) == ("extra", "db-created-1") and len(service["records"]) == 2
    with pytest.raises(exception.AlreadyExistsError):
        await Database.objects.create.aio("orders", client=client, environment_name="main")
    # With `allow_existing`, a name clash is resolved by looking up the database that holds the name.
    existing = await Database.objects.create.aio("orders", client=client, environment_name="main", allow_existing=True)
    assert existing.object_id == ID
    assert [r[0] for r in service["requests"][2:]] == ["POST", "POST", "GET"]
    # A non-string or malformed key is refused before anything is sent; valid keys are normalized.
    sent = len(service["requests"])
    for bad in ("not-a-uuid", uuid.uuid4()):
        with pytest.raises(exception.InvalidError, match="idempotency_key"):
            await Database.objects.create.aio("x", client=client, environment_name="main", idempotency_key=bad)  # type: ignore[arg-type]
    assert len(service["requests"]) == sent
    await Database.objects.create.aio("upper", client=client, environment_name="main", idempotency_key=KEY.upper())
    assert service["requests"][-1][3]["Idempotency-Key"] == KEY


async def test_objects_list(client, service):
    await Database.objects.create.aio("extra", client=client, environment_name="main")
    service["requests"].clear()
    # A listing follows the cursor to a second page without sending a client-side page limit.
    listed = await Database.objects.list.aio(client=client, environment_name="main")
    assert [(d.name, d.id) for d in listed] == [("extra", "db-created-1"), ("orders", ID)]
    pages = [(q.get("page_size"), q.get("cursor")) for _, _, q, _ in service["requests"]]
    assert pages == [(None, None), (None, "db-created-1")]
    service["requests"].clear()
    # A limit stops early and accepts values above the server page cap without sending page_size.
    one = await Database.objects.list.aio(max_objects=1, client=client, environment_name="main")
    assert [d.name for d in one] == ["extra"] and one[0].status == "ready"
    many = await Database.objects.list.aio(max_objects=101, client=client, environment_name="main")
    assert [d.name for d in many] == ["extra", "orders"]
    sent, calls = len(service["requests"]), len(service["ctx"].calls)
    assert await Database.objects.list.aio(max_objects=0, client=client) == []
    assert len(service["requests"]) == sent and len(service["ctx"].calls) == calls
    assert all("page_size" not in q for _, _, q, _ in service["requests"])


async def test_objects_delete(client, service):
    await Database.objects.create.aio("extra", client=client, environment_name="main")
    service["requests"].clear()
    await Database.objects.delete.aio("extra", client=client, environment_name="main")
    assert [r[:2] for r in service["requests"]] == [("GET", BY_NAME), ("DELETE", PATH + "db-created-1")]
    assert service["records"]["db-created-1"]["status"] == "deleted"
    # Deleting a missing database raises by default, and `allow_missing` makes it a no-op.
    with pytest.raises(exception.NotFoundError):
        await Database.objects.delete.aio("extra", client=client, environment_name="main")
    await Database.objects.delete.aio("extra", allow_missing=True, client=client, environment_name="main")
    assert [r[0] for r in service["requests"][-2:]] == ["GET", "GET"]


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
    monkeypatch.setattr("modal._database.DEFAULT_DATABASES_URL", os.environ["MODAL_DATABASES_URL"])
    monkeypatch.setenv("MODAL_DATABASES_URL", "")
    assert (await db.info.aio()).id == ID
    monkeypatch.setenv("MODAL_DATABASES_URL", "http://127.0.0.1:1")
    unreachable = r"^Could not reach the database service: (ClientConnectorError|TimeoutError)$"
    with pytest.raises(exception.ServiceError, match=unreachable):
        await db.info.aio()
    sent, calls = len(service["requests"]), len(service["ctx"].calls)
    unbound = Database.from_name("orders", client=client)
    for bad in ("https://evil.example.com", "https://modal-labs-evil--collect.modal.run"):
        monkeypatch.setenv("MODAL_DATABASES_URL", bad)  # refused before any credential or environment is fetched
        for call in (unbound.hydrate.aio, unbound.info.aio, unbound.delete.aio):
            with pytest.raises(exception.InvalidError, match="MODAL_DATABASES_URL"):
                await call()
    assert await db.hydrate.aio() is db and len(service["requests"]) == sent and len(service["ctx"].calls) == calls


@pytest.fixture
def driver(monkeypatch) -> list[tuple[Any, ...]]:
    calls: list[tuple[Any, ...]] = []

    def dial(**params: Any) -> str:
        calls.append((threading.get_ident(), None, params))
        return "connection"

    async def dial_aio(**params: Any) -> str:
        calls.append((threading.get_ident(), asyncio.get_running_loop(), params))
        return "connection"

    fake: Any = types.ModuleType("psycopg")
    fake.connect, fake.AsyncConnection = dial, types.SimpleNamespace(connect=dial_aio)
    monkeypatch.setitem(sys.modules, "psycopg", fake)
    return calls


async def test_connect(client, service, driver, monkeypatch):
    db = Database.from_name("orders", client=client, environment_name="main")
    main_thread, main_loop = threading.get_ident(), asyncio.get_running_loop()
    service["connection"] = {
        "host": "ep-1",
        "port": 5432,
        "database": "db",
        "username": "app",
        "password": "pw",
        "sslmode": "require",
        "options": "endpoint=ep-1",
        "dsn": "postgresql://app:pw@ep-1/db",
    }
    sync_thread, connection = await asyncio.to_thread(lambda: (threading.get_ident(), db.connect()))
    assert connection == "connection" and await db.connect.aio() == "connection"
    expected = {
        "host": "ep-1",
        "port": 5432,
        "dbname": "db",
        "user": "app",
        "password": "pw",
        "sslmode": "require",
        "options": "endpoint=ep-1",
    }
    assert driver == [(sync_thread, None, expected), (main_thread, main_loop, expected)]
    assert [r[:2] for r in service["requests"]] == [("GET", BY_NAME), ("POST", INFO), ("POST", INFO)]
    # Sync connect() refuses a running event loop rather than blocking it.
    with pytest.raises(exception.InvalidError, match=r"connect\.aio\(\)"):
        db.connect()
    # A database still creating is polled until ready, including when it turns ready between requests.
    service["responses"][INFO] = [(409, {"code": "FAILED_PRECONDITION", "message": "creating"})] * 2
    service["responses"][PATH + ID] = [(200, {**DETAIL, "status": "creating"})]
    assert await db.connect.aio() == "connection"
    service["responses"][INFO] = [(409, {"code": "FAILED_PRECONDITION", "message": "deleting"})]
    service["responses"][PATH + ID] = [(200, {**DETAIL, "status": "deleting"})]
    with pytest.raises(exception.ConflictError, match="deleting"):
        await db.connect.aio()
    # The status check can answer after the deadline, which keeps the conflict instead of starting a retry.
    before = len(service["requests"])
    service["responses"][INFO] = [(409, {"code": "FAILED_PRECONDITION", "message": "creating"})]
    service["responses"][PATH + ID] = [(200, {**DETAIL, "status": "ready"})]

    def elapsed() -> float:
        # Past the deadline once the status request has been sent.
        return 60.0 if len(service["requests"]) > before + 1 else 0.0

    with monkeypatch.context() as expired:
        expired.setattr("modal._database.time", types.SimpleNamespace(monotonic=elapsed))
        with pytest.raises(exception.ConflictError, match="creating"):
            await db.connect.aio()
    assert [r[:2] for r in service["requests"][before:]] == [("POST", INFO), ("GET", PATH + ID)]
    sent = len(service["requests"])
    monkeypatch.setitem(sys.modules, "psycopg", None)
    with pytest.raises(ImportError, match="pip install"):
        await db.connect.aio()
    assert len(service["requests"]) == sent


async def test_query(client, service):
    db = Database.from_name("orders", client=client, environment_name="main")
    service["connection"] = CONNECTION
    params: list[Any] = [None, True, False, 3, "x", b"ab", [1, "two"]]
    expected = QueryResult(rows=[{"id": 1}], command="SELECT", row_count=1)
    assert await db.query.aio("SELECT $1, $2, $3, $4, $5, $6, $7", params) == expected
    method, path, _, headers = service["requests"][-1]
    assert (method, path) == ("POST", SQL) and "Authorization" not in headers
    # The endpoint is the first host label, and credentials are escaped so they survive the URL.
    assert headers["Neon-Connection-String"] == "postgresql://app:p%40ss%2Fw%20ord%3F@ep-01.modal-db/db"
    assert headers["Neon-Pool-Opt-In"] == "true"
    # Parameters are sent as Postgres text, with booleans checked ahead of the ints they subclass and bytes
    # hex-encoded so the stored value is the caller's.
    assert service["bodies"][-1]["params"] == [None, "true", "false", "3", "x", "\\x6162", ["1", "two"]]
    await db.query.aio("SELECT 1")
    assert service["bodies"][-1]["params"] == []
    # The connection string is cached, and the sync method shares that cache.
    assert await asyncio.to_thread(db.query, "SELECT 1") == expected
    assert [r[1] for r in service["requests"]].count(INFO) == 1
    # A pickled handle holds no connection string, so it holds no database password.
    assert b"postgresql://" not in pickle.dumps(db)
    # A database reached through its own hostname needs no options override.
    direct = Database.from_name("orders", client=client, environment_name="main")
    service["connection"] = {**CONNECTION, "options": None, "host": "ep-02.db.example.com"}
    await direct.query.aio("SELECT 1")
    assert service["requests"][-1][3]["Neon-Connection-String"].endswith("@ep-02.db.example.com/db")
    service["connection"] = {**CONNECTION, "options": None, "host": None}
    hostless = Database.from_name("orders", client=client, environment_name="main")
    with pytest.raises(exception.InvalidError, match="does not support SQL over HTTP"):
        await hostless.query.aio("SELECT 1")
    # A bad statement or parameter list is refused before anything is sent.
    sent = (len(service["requests"]), len(service["bodies"]))
    for bad_sql in ("", b"SELECT 1", None):
        with pytest.raises(exception.InvalidError, match="non-empty SQL string"):
            await db.query.aio(bad_sql)  # type: ignore[arg-type]
    for bad_params in ("abc", b"abc", bytearray(b"abc"), 1):
        with pytest.raises(exception.InvalidError, match="sequence of parameter values"):
            await db.query.aio("SELECT 1", bad_params)  # type: ignore[arg-type]
    assert (len(service["requests"]), len(service["bodies"])) == sent
    # Deleting drops the cached connection string, so the next query refetches it and a deleted database refuses.
    service["responses"][INFO] = [(409, {"code": "FAILED_PRECONDITION", "message": "deleted"})]
    await db.delete.aio()
    infos = [r[1] for r in service["requests"]].count(INFO)
    with pytest.raises(exception.ConflictError, match="deleted"):
        await db.query.aio("SELECT 1")
    assert [r[1] for r in service["requests"]].count(INFO) == infos + 1
    # A closed client stops a warm handle from reusing its cached connection string.
    service["responses"].clear()
    service["connection"] = CONNECTION
    service["records"][ID]["status"] = "ready"
    warm = Database.from_name("orders", client=client, environment_name="main")
    await warm.query.aio("SELECT 1")
    await client.close.aio()
    with pytest.raises(exception.ClientClosed):
        await warm.query.aio("SELECT 1")


async def test_query_failures(client, service, monkeypatch):
    db = Database.from_name("orders", client=client, environment_name="main")
    service["connection"] = CONNECTION
    service["responses"][SQL] = [(400, {"message": "syntax error at or near"})]
    with pytest.raises(exception.InvalidError, match="syntax error"):
        await db.query.aio("SELECT nope")
    for status in (502, 503):
        # The statement may already have run, so a failing request is reported once and not retried.
        service["responses"][SQL] = [(status, {"message": "unavailable"})]
        with pytest.raises(exception.ServiceError, match="unavailable") as err:
            await db.query.aio("INSERT INTO t VALUES (1)")
        assert type(err.value) is exception.ServiceError
    service["responses"][SQL] = [(302, {"message": "moved"})]
    with pytest.raises(exception.ServiceError, match="moved"):
        await db.query.aio("SELECT 1")
    assert [r[1] for r in service["requests"]].count(SQL) == 4
    monkeypatch.setenv("MODAL_DATABASES_URL", "http://127.0.0.1:1")
    with pytest.raises(exception.ServiceError, match="did not answer") as unreachable:
        await db.query.aio("SELECT 1")
    # aiohttp errors carry the request headers, so neither the credential nor the header may reach the error.
    leaked = [str(unreachable.value), *(str(arg) for arg in unreachable.value.args)]
    assert unreachable.value.__suppress_context__
    assert not any(secret in text for text in leaked for secret in ("p@ss", "p%40ss", "Neon-Connection-String"))


async def test_region(client, service, monkeypatch):
    records: dict[str, dict[str, Any]] = {}
    hits: list[tuple[str, str]] = []

    async def west_serve(request):
        hits.append((request.method, request.path))
        if request.path == SQL:
            return json_response({"rows": [], "command": "SELECT", "rowCount": 0})
        if request.path.endswith("/connection-info"):
            return json_response(CONNECTION)
        if request.method == "POST":
            oid = f"db-w-{len(records)}"
            records[oid] = {**DETAIL, "id": oid, "name": (await request.json())["name"], "region": "us-west-2"}
            return json_response({"id": oid}, status=202)
        if request.path == CREATE:
            return json_response({"databases": list(records.values()), "next_cursor": None})
        if request.path == BY_NAME:
            live = [i for i, d in records.items() if (d["name"], d["status"]) == (request.query["name"], "ready")]
            return json_response({"id": live[0]}) if live else json_response(MISSING, status=404)
        row = records[request.path.removeprefix(PATH)]
        if request.method == "DELETE":
            row.update(status="deleted", deleted_at="2026-12-26")
        return json_response(row)

    app = Application()
    app.router.add_route("*", "/{path:.*}", west_serve)
    async with run_temporary_http_server(app) as west_url:
        monkeypatch.setattr("modal._database.DEFAULT_DATABASES_US_WEST_URL", west_url)
        monkeypatch.setattr("modal._database.DEFAULT_DATABASES_URL", os.environ["MODAL_DATABASES_URL"])
        in_west = dict(client=client, environment_name="main", region="us-west")

        db = await Database.objects.create.aio("west-orders", **in_west)
        restored = pickle.loads(pickle.dumps(db))
        monkeypatch.setattr(_Client, "from_env", AsyncMock(return_value=synchronizer._translate_in(client)))
        assert (await restored.info.aio()).name == "west-orders" and restored.object_id == db.object_id
        assert [d.name for d in await Database.objects.list.aio(**in_west)] == ["west-orders"]
        await Database.objects.delete.aio("west-orders", **in_west)
        assert records[db.object_id]["status"] == "deleted" and not service["requests"]
        assert await db.query.aio("SELECT 1") == QueryResult([], "SELECT", 0)  # answered in the database's region
        assert hits[-1] == ("POST", SQL) and not service["requests"]

        sent = len(hits)
        assert (await Database.from_name("orders", client=client, environment_name="main").info.aio()).id == ID
        assert len(hits) == sent

        monkeypatch.setenv("MODAL_DATABASES_URL", west_url)
        monkeypatch.setattr("modal._database.DEFAULT_DATABASES_US_WEST_URL", "https://db-west.example.invalid")
        assert len(await Database.objects.list.aio(**in_west)) == 1
        monkeypatch.setenv("MODAL_DATABASES_URL", "https://evil.example.com")
        with pytest.raises(exception.InvalidError, match="MODAL_DATABASES_URL"):
            await Database.objects.list.aio(**in_west)

    bad = cast(Any, "eu-west")
    with pytest.raises(exception.InvalidError, match="'us-east' or 'us-west'"):
        Database.from_name("orders", region=bad)
    with pytest.raises(exception.InvalidError, match="'us-east' or 'us-west'"):
        await Database.objects.list.aio(max_objects=0, client=client, region=bad)
