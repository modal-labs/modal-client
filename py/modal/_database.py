# Copyright Modal Labs 2026
import asyncio
import json
import re
import time
import urllib.parse
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from modal import exception

from ._environments import _Environment
from ._object import _get_environment_name
from ._utils.async_utils import synchronize_api, synchronizer
from ._utils.http_utils import ClientSessionRegistry
from .client import _Client
from .config import config
from .exception import AlreadyExistsError, InvalidError, NotFoundError, ServiceError

RETRY_DEADLINE_S, RETRY_BASE_DELAY_S, RETRY_MAX_DELAY_S, REQUEST_TIMEOUT_S = 60.0, 0.1, 5.0, 30.0
_NAME_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")


@dataclass(frozen=True)
class Endpoint:
    id: str
    host: str | None
    port: int | None


@dataclass(frozen=True)
class DatabaseInfo:
    id: str
    name: str
    environment_name: str
    size: str
    durability: Literal["regional", "relaxed", "regional_nvme"]
    region: str
    status: Literal["creating", "ready", "unavailable", "failed", "deleting", "deleted"]
    created_at: datetime
    pg_version: int
    deleted_at: datetime | None
    current_operation_id: str | None
    endpoint: Endpoint | None


class _Transient(ServiceError):
    pass


def _service_url() -> str:
    url = (config.get("databases_url") or "").rstrip("/")
    if not url:
        raise InvalidError("No database service address is configured. Set `MODAL_DATABASES_URL` to one.")
    # Requests carry Modal credentials, so they may only be sent to a service on this machine.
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

    url, deadline, attempt = _service_url() + path, time.monotonic() + RETRY_DEADLINE_S, 0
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


class _Database:
    def __init__(self, name: str, environment_name: str, create_if_missing: bool, client: _Client | None):
        self._name, self._environment_name = name, environment_name
        self._create_if_missing, self._client = create_if_missing, client
        self._object_id: str | None = None
        self._lock = asyncio.Lock()

    @property
    def name(self) -> str:
        return self._name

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
    ) -> "_Database":
        """Reference the database named `name`; nothing is sent until first use."""
        if not _NAME_RE.fullmatch(name):
            raise InvalidError(
                f"Invalid database name: '{name}'. Names are 1-63 lowercase letters, digits or hyphens, "
                "and cannot start or end with a hyphen."
            )
        return _Database(name, _get_environment_name(environment_name), create_if_missing, client)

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
            raise ServiceError(f"Database '{self.name}': Modal could not renew this client's expired credentials")
        return {"Authorization": f"Bearer {token}"}

    async def _create(self) -> str:
        body = {"name": self.name, "environment_name": await self._environment(), "size": "small"}
        # One key for all attempts lets a create resent after a lost response return the same database.
        out = await _request(self, "POST", "/v1/databases", json=body, headers={"Idempotency-Key": str(uuid.uuid4())})
        self._object_id = oid = str(out["id"])
        return oid

    async def _bind(self, *, create: bool = False) -> str:
        if self._object_id is not None:
            return self._object_id
        _service_url()  # An unusable address is refused before any environment or credential is fetched.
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
        _service_url()
        async with self._lock:
            await self._environment()
        try:
            await _request(self, "DELETE", _path(await self._bind()))
        except NotFoundError:
            if not allow_missing:
                raise

    @synchronizer.no_io_translation
    def __reduce__(self) -> tuple[Any, ...]:
        return _unpickle, (self.name, self._environment_name, self._create_if_missing, self._object_id)


def _unpickle(name: str, environment_name: str, create_if_missing: bool, object_id: str | None) -> Any:
    handle = _Database(name, environment_name, create_if_missing, None)
    handle._object_id = object_id
    return synchronizer._translate_out(handle)


Database = synchronize_api(_Database, target_module=__name__)
