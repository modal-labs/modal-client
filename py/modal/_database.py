# Copyright Modal Labs 2026
import asyncio
import builtins
import json
import re
import time
import urllib.parse
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from synchronicity import classproperty
from synchronicity.combined_types import MethodWithAio

from modal import exception

from ._environments import _Environment
from ._ipython import is_interactive_ipython
from ._object import _get_environment_name
from ._utils.async_utils import synchronize_api, synchronizer
from ._utils.http_utils import ClientSessionRegistry
from .client import _Client
from .config import DEFAULT_DATABASES_URL, DEFAULT_DATABASES_US_WEST_URL, config
from .exception import AlreadyExistsError, InvalidError, NotFoundError, ServiceError

RETRY_DEADLINE_S, RETRY_BASE_DELAY_S, RETRY_MAX_DELAY_S, REQUEST_TIMEOUT_S = 60.0, 0.1, 5.0, 30.0
_NAME_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")


@dataclass(frozen=True)
class Endpoint:
    id: str
    host: str | None
    port: int | None


@dataclass(frozen=True)
class DatabaseSummary:
    id: str
    name: str
    environment_name: str
    size: str
    durability: Literal["regional", "relaxed", "regional_nvme"]
    region: str
    status: Literal["creating", "ready", "unavailable", "failed", "deleting", "deleted"]
    created_at: datetime


@dataclass(frozen=True)
class DatabaseInfo(DatabaseSummary):
    pg_version: int
    deleted_at: datetime | None
    current_operation_id: str | None
    endpoint: Endpoint | None


@dataclass(frozen=True)
class QueryResult:
    rows: list[dict[str, Any]]
    command: str
    row_count: int


class _Transient(ServiceError):
    pass


DatabaseRegion = Literal["us-east", "us-west"]


def _check_region(region: str) -> DatabaseRegion:
    if region == "us-east":
        return "us-east"
    if region == "us-west":
        return "us-west"
    raise InvalidError(f"`region` must be 'us-east' or 'us-west', not {region!r}.")


def _service_url(region: DatabaseRegion) -> str:
    url = (config.get("databases_url") or "").rstrip("/")
    if not url or url == DEFAULT_DATABASES_URL:
        return DEFAULT_DATABASES_US_WEST_URL if region == "us-west" else DEFAULT_DATABASES_URL
    # Requests carry Modal credentials, so they may only be redirected to a service on this machine.
    if urllib.parse.urlsplit(url).hostname not in ("localhost", "127.0.0.1", "::1"):
        raise InvalidError("`MODAL_DATABASES_URL` can only point at a database service on localhost.")
    return url


def _error_for(status: int, body: bytes) -> Exception:
    try:
        fields = json.loads(body)
    except (ValueError, TypeError):
        fields = None
    parsed = fields if isinstance(fields, dict) else {}
    msg = parsed.get("message") or parsed.get("error") or f"Database request failed with status {status}"
    if status in (429, 500, 502, 503, 504):
        return _Transient(msg)
    if status == 409 and parsed.get("code") == "ALREADY_EXISTS":
        return AlreadyExistsError(msg)
    if status == 404 and parsed.get("code") != "NOT_FOUND":
        # A proxy answered with its own not-found page instead of the database service.
        return ServiceError(msg)
    errs = {400: InvalidError, 401: exception.AuthError, 403: exception.PermissionDeniedError}
    errs.update({404: NotFoundError, 409: exception.ConflictError})
    return errs.get(status, ServiceError)(msg)


def _summary(r: dict[str, Any]) -> DatabaseSummary:
    return DatabaseSummary(
        id=r["id"],
        name=r["name"],
        environment_name=r["environment_name"],
        size=r["size"],
        durability=r["durability"],
        region=r["region"],
        status=r["status"],
        created_at=datetime.fromisoformat(r["created_at"]),
    )


def _info(r: dict[str, Any]) -> DatabaseInfo:
    operation, endpoint = r.get("current_operation") or {}, r.get("endpoint")
    return DatabaseInfo(
        id=r["id"],
        name=r["name"],
        environment_name=r["environment_name"],
        size=r["size"],
        durability=r["durability"],
        region=r["region"],
        status=r["status"],
        created_at=datetime.fromisoformat(r["created_at"]),
        pg_version=r["pg_version"],
        deleted_at=datetime.fromisoformat(r["deleted_at"]) if r.get("deleted_at") else None,
        current_operation_id=operation.get("id"),
        endpoint=Endpoint(endpoint["id"], endpoint["host"], endpoint["port"]) if endpoint else None,
    )


async def _request(handle: "_Database", method: str, path: str, **kwargs: Any) -> Any:
    import aiohttp

    url, deadline, attempt = _service_url(handle._region) + path, time.monotonic() + RETRY_DEADLINE_S, 0
    headers, params = kwargs.pop("headers", {}), kwargs.pop("params", None)
    session = ClientSessionRegistry.get_session()
    while True:
        attempt += 1
        timeout = aiohttp.ClientTimeout(total=min(REQUEST_TIMEOUT_S, max(deadline - time.monotonic(), 0.1)))
        try:
            auth = {**await handle._headers(), **headers}
            async with session.request(
                method, url, params=params, headers=auth, timeout=timeout, allow_redirects=False, **kwargs
            ) as resp:
                body = await resp.read()
                if resp.status >= 300:
                    raise _error_for(resp.status, body)
                return json.loads(body) if body and resp.status != 204 else {}
        except (aiohttp.ClientError, TimeoutError, _Transient) as exc:
            delay = min(RETRY_BASE_DELAY_S * 2 ** (attempt - 1), RETRY_MAX_DELAY_S)
            if time.monotonic() + delay >= deadline:
                if isinstance(exc, _Transient):
                    raise ServiceError(str(exc)) from None
                # aiohttp exceptions carry request headers, which hold credentials.
                raise ServiceError(f"Could not reach the database service: {type(exc).__name__}") from None
            await asyncio.sleep(delay)


def _path(object_id: str) -> str:
    return "/v1/databases/" + urllib.parse.quote(object_id, safe="")


def _pg_text_param(value: Any) -> Any:
    # The SQL endpoint reads each parameter as its Postgres text form, except for the values whose text form
    # is not what Postgres parses: byte strings, arrays and objects.
    if isinstance(value, (bytes, bytearray, memoryview)):
        return "\\x" + bytes(value).hex()
    if isinstance(value, (list, tuple)):
        return [_pg_text_param(v) for v in value]
    if isinstance(value, dict):
        return value
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _psycopg() -> Any:
    # Imported before any request, so a missing driver provisions nothing.
    try:
        import psycopg  # type: ignore[import-not-found]
    except ImportError:
        raise ImportError(
            "Opening a database connection needs the psycopg driver. "
            "Install it with: pip install 'psycopg[binary]>=3.2,<4'"
        ) from None
    return psycopg


def _connect(self) -> Any:
    psycopg = _psycopg()
    if asyncio._get_running_loop() is not None and not is_interactive_ipython():
        raise InvalidError(
            "You can't run `Database.connect()` from an async function. Use `await Database.connect.aio()` instead."
        )
    return psycopg.connect(**self._connection_params())


async def _connect_aio(self) -> Any:
    psycopg = _psycopg()
    params = await self._connection_params.aio()
    return await psycopg.AsyncConnection.connect(**params)


class _Database:
    def __init__(
        self,
        name: str,
        environment_name: str,
        create_if_missing: bool,
        client: _Client | None,
        region: DatabaseRegion,
    ):
        self._name, self._environment_name = name, environment_name
        self._create_if_missing, self._client = create_if_missing, client
        self._region: DatabaseRegion = region
        self._object_id: str | None = None
        self._sql_dsn: str | None = None
        self._lock = asyncio.Lock()

    @property
    def name(self) -> str:
        return self._name

    @classproperty
    @classmethod
    def objects(cls) -> "_DatabaseManager":
        return _DatabaseManager()

    @property
    def object_id(self) -> str:
        if self._object_id is None:
            raise AttributeError(f"Database '{self.name}' has no object_id until it is hydrated.")
        return self._object_id

    @staticmethod
    def from_name(
        name: str,
        *,
        environment_name: str | None = None,
        create_if_missing: bool = False,
        client: _Client | None = None,
        region: DatabaseRegion = "us-east",
    ) -> "_Database":
        """Reference the database named `name`; nothing is sent until first use.

        `region` selects the region the database lives in (`us-east` or `us-west`); a database is only visible in the
        region it was created in.
        """
        if not _NAME_RE.fullmatch(name):
            raise InvalidError(
                f"Invalid database name: '{name}'. Names are 1-63 lowercase letters, digits or hyphens, "
                "and cannot start or end with a hyphen."
            )
        return _Database(
            name, _get_environment_name(environment_name), create_if_missing, client, region=_check_region(region)
        )

    async def _environment(self) -> str:
        if not self._environment_name:
            self._client = self._client or await _Client.from_env()
            self._environment_name = (await _Environment.from_context(client=self._client).hydrate()).name or ""
        return self._environment_name

    async def _headers(self) -> dict[str, str]:
        self._client = self._client or await _Client.from_env()
        if self._client.is_closed():
            raise exception.ClientClosed(id(self._client))
        manager = self._client._environment_auth_token_manager(await self._environment())
        held, token = manager._token, await manager.get_token()
        if token == held and manager._is_expired():
            prefix = f"Database '{self.name}'" if self.name else "Databases"
            raise ServiceError(f"{prefix}: Modal could not renew this client's expired credentials")
        return {"Authorization": f"Bearer {token}"}

    async def _create(self, *, idempotency_key: str | None = None) -> str:
        if idempotency_key is None:
            key = str(uuid.uuid4())
        else:
            if not isinstance(idempotency_key, str):
                raise InvalidError("`idempotency_key` must be a UUID string, such as `str(uuid.uuid4())`.")
            try:
                key = str(uuid.UUID(idempotency_key))
            except ValueError:
                raise InvalidError("`idempotency_key` must be a UUID string, such as `str(uuid.uuid4())`.") from None
        body = {"name": self.name, "environment_name": await self._environment(), "size": "small"}
        # One key for all attempts lets a create resent after a lost response return the same database.
        out = await _request(self, "POST", "/v1/databases", json=body, headers={"Idempotency-Key": key})
        self._object_id = oid = str(out["id"])
        return oid

    async def _bind(self, *, create: bool = False) -> str:
        if self._object_id is not None:
            return self._object_id
        _service_url(self._region)  # An unusable address is refused before any environment or credential is fetched.
        async with self._lock:
            if self._object_id is None:
                params = {"name": self.name, "environment_name": await self._environment()}
                try:
                    out = await _request(self, "GET", "/v1/databases/by-name", params=params)
                except NotFoundError:
                    if not (create and self._create_if_missing):
                        raise
                    try:
                        return await self._create()
                    except AlreadyExistsError as clash:
                        # A database created since the lookup now holds the name, so this handle adopts it.
                        try:
                            out = await _request(self, "GET", "/v1/databases/by-name", params=params)
                        except NotFoundError:
                            raise clash from None
                # The ID is kept for the handle's lifetime, so a name reused by another database is never followed.
                self._object_id = oid = str(out["id"])
                return oid
        return self._object_id

    async def hydrate(self, client: _Client | None = None) -> "_Database":
        self._client = self._client or client
        await self._bind(create=True)
        return self

    async def info(self) -> DatabaseInfo:
        return _info(await _request(self, "GET", _path(await self._bind(create=True))))

    async def delete(self, *, allow_missing: bool = False) -> None:
        # An unusable address, environment or credential is not a missing database, so it is resolved first.
        _service_url(self._region)
        async with self._lock:
            await self._environment()
        try:
            await _request(self, "DELETE", _path(await self._bind()))
        except NotFoundError:
            if not allow_missing:
                raise
        finally:
            self._sql_dsn = None

    async def _connection_params(self) -> dict[str, Any]:
        oid, deadline, attempt, saw_ready = (
            await self._bind(create=True),
            time.monotonic() + RETRY_DEADLINE_S,
            0,
            False,
        )
        while True:
            attempt += 1
            try:
                out = await _request(self, "POST", _path(oid) + "/connection-info")
                break
            except exception.ConflictError:
                if time.monotonic() >= deadline:
                    raise
                status = (await self.info()).status
                # The status request can outlast the deadline, and every retry starts a new request budget.
                if time.monotonic() >= deadline:
                    raise
                if status == "ready" and not saw_ready:
                    saw_ready = True
                    continue
                delay = min(RETRY_BASE_DELAY_S * 2 ** (attempt - 1), RETRY_MAX_DELAY_S)
                if status != "creating" or time.monotonic() + delay >= deadline:
                    raise
                await asyncio.sleep(delay)
        # Unpacked so psycopg escapes each field and ignores arbitrary libpq options in the response's DSN.
        return {
            "host": out["host"],
            "port": out["port"],
            "dbname": out["database"],
            "user": out["username"],
            "password": out["password"],
            "sslmode": out["sslmode"],
            "options": out.get("options"),
        }

    async def _sql_connection_string(self) -> str:
        if self._client is not None and self._client.is_closed():
            raise exception.ClientClosed(id(self._client))
        if self._sql_dsn is not None:
            return self._sql_dsn
        out = await self._connection_params()
        options = out["options"] or ""
        endpoint = next((t.removeprefix("endpoint=") for t in options.split() if t.startswith("endpoint=")), None)
        if endpoint:
            # The SQL endpoint reads the endpoint ID from the first label of the connection string's host.
            host = f"{endpoint}.modal-db"
        elif not options and out["host"]:
            host = out["host"]
        else:
            raise InvalidError(
                f"Database '{self.name}' does not support SQL over HTTP, because its connection info has no "
                "endpoint ID or hostname."
            )
        user, password, dbname = (urllib.parse.quote(out[k], safe="") for k in ("user", "password", "dbname"))
        async with self._lock:
            self._sql_dsn = self._sql_dsn or f"postgresql://{user}:{password}@{host}/{dbname}"
            return self._sql_dsn

    async def query(self, sql: str, params: Sequence[Any] | None = None) -> QueryResult:
        """Run one SQL statement over HTTPS and return its rows, command and row count.

        `params` fill the statement's `$1`, `$2`, ... placeholders. Each statement is sent once and never retried.
        """
        if not isinstance(sql, str) or not sql:
            raise InvalidError("`sql` must be a non-empty SQL string.")
        if params is not None and (isinstance(params, (str, bytes, bytearray)) or not isinstance(params, Sequence)):
            raise InvalidError("`params` must be a sequence of parameter values, such as a list or tuple.")
        import aiohttp

        dsn = await self._sql_connection_string()
        url, session = _service_url(self._region) + "/sql", ClientSessionRegistry.get_session()
        body = {"query": sql, "params": [_pg_text_param(p) for p in ([] if params is None else params)]}
        try:
            async with session.post(
                url,
                json=body,
                headers={"Neon-Connection-String": dsn, "Neon-Pool-Opt-In": "true"},
                timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_S),
                allow_redirects=False,
            ) as resp:
                raw = await resp.read()
                if resp.status >= 300:
                    err = _error_for(resp.status, raw)
                    if isinstance(err, _Transient):
                        # The statement may have run, so a retryable status is reported without being retried.
                        raise ServiceError(str(err)) from None
                    raise err
                data = json.loads(raw)
        except (aiohttp.ClientError, TimeoutError) as exc:
            # aiohttp exceptions carry the request headers, which hold the database password.
            raise ServiceError(
                f"The database service did not answer ({type(exc).__name__}), so the statement may still have run."
            ) from None
        return QueryResult(
            rows=data.get("rows", []), command=data.get("command") or "", row_count=data.get("rowCount") or 0
        )

    connect = MethodWithAio(_connect, _connect_aio, synchronizer)

    @synchronizer.no_io_translation
    def __reduce__(self) -> tuple[Any, ...]:
        return _unpickle, (
            self.name,
            self._environment_name,
            self._create_if_missing,
            self._object_id,
            *(() if self._region == "us-east" else (self._region,)),
        )


def _unpickle(
    name: str, environment_name: str, create_if_missing: bool, object_id: str | None, region: DatabaseRegion = "us-east"
) -> Any:
    handle = _Database(name, environment_name, create_if_missing, None, region)
    handle._object_id = object_id
    return synchronizer._translate_out(handle)


class _DatabaseManager:
    """Namespace with methods for managing the databases of an environment."""

    async def create(
        self,
        name: str,
        *,
        allow_existing: bool = False,
        idempotency_key: str | None = None,
        environment_name: str | None = None,
        client: _Client | None = None,
        region: DatabaseRegion = "us-east",
    ) -> "_Database":
        """Create a database named `name` and return a handle to it.

        `idempotency_key` lets a request that is resent return the same database. With `allow_existing=True`, a
        database that already has this name is returned instead of raising `AlreadyExistsError`.
        `region` selects the region the database lives in, `us-east` or `us-west`.
        """
        handle = _Database.from_name(name, environment_name=environment_name, client=client, region=region)
        try:
            await handle._create(idempotency_key=idempotency_key)
        except AlreadyExistsError:
            if not allow_existing:
                raise
            await handle._bind()
        return handle

    async def list(
        self,
        *,
        max_objects: int | None = None,
        environment_name: str | None = None,
        client: _Client | None = None,
        region: DatabaseRegion = "us-east",
    ) -> builtins.list[DatabaseSummary]:
        """List the databases of an environment, at most `max_objects` of them.

        `region` selects the region the databases live in, `us-east` or `us-west`.
        """
        validated_region = _check_region(region)
        if max_objects is not None and max_objects < 0:
            raise InvalidError("max_objects cannot be negative")
        if max_objects == 0:
            return []
        # A handle with no name only supplies the client and the environment used to authenticate.
        handle = _Database("", _get_environment_name(environment_name), False, client, region=validated_region)
        params: dict[str, Any] = {"environment_name": await handle._environment()}
        rows: builtins.list[DatabaseSummary] = []
        while max_objects is None or len(rows) < max_objects:
            page = await _request(handle, "GET", "/v1/databases", params=params)
            rows += [_summary(r) for r in page["databases"]]
            if not page.get("next_cursor"):
                break
            params["cursor"] = page["next_cursor"]
        return rows[:max_objects]

    async def delete(
        self,
        name: str,
        *,
        allow_missing: bool = False,
        environment_name: str | None = None,
        client: _Client | None = None,
        region: DatabaseRegion = "us-east",
    ) -> None:
        """Delete the database named `name`. With `allow_missing=True`, a missing database is not an error.

        `region` selects the region the database lives in, `us-east` or `us-west`.
        """
        handle = _Database.from_name(name, environment_name=environment_name, client=client, region=region)
        await handle.delete(allow_missing=allow_missing)


Database = synchronize_api(_Database, target_module=__name__)
DatabaseManager = synchronize_api(_DatabaseManager, target_module=__name__)
