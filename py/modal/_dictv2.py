# Copyright Modal Labs 2026
import asyncio
import base64
import contextlib
import json
import re
import secrets
import struct
import time
import urllib.parse
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Any, Literal, NoReturn

from synchronicity.async_wrap import asynccontextmanager

from modal import exception

from ._environments import _Environment
from ._object import _get_environment_name
from ._serialization import check_pickle_allowed, deserialize, serialize
from ._utils.async_utils import synchronize_api, synchronizer
from ._utils.http_utils import ClientSessionRegistry
from .client import _Client
from .config import DEFAULT_KVQ_URL, DEFAULT_KVQ_US_WEST_URL, config

ENVIRONMENT_HEADER = "x-kvq-environment"
# Transient failures are retried for this long, which covers the KVQ service recovering from a restart.
RETRY_DEADLINE_S, RETRY_BASE_DELAY_S, RETRY_MAX_DELAY_S, REQUEST_TIMEOUT_S = 60.0, 0.1, 5.0, 30.0
_NAME_RE = re.compile(r"[A-Za-z0-9._-]{1,128}")
_BAD_KEY_MSG = "DictV2 keys must be None, bool, int, str, bytes, or tuples of those"
KvqRegion = Literal["us-east", "us-west"]


def _encode_key(key: Any) -> bytes:
    if key is None:
        return b"\x00"
    if type(key) is bool:
        return bytes([1, key])
    if type(key) is int:
        raw = key.to_bytes((key.bit_length() + 8) // 8, "big", signed=True)
        return b"\x02" + struct.pack(">I", len(raw)) + raw
    if type(key) is str:
        raw, tag = key.encode("utf-8", "surrogatepass"), 3
    elif type(key) is bytes:
        raw, tag = key, 4
    elif type(key) is tuple:
        return b"\x05" + struct.pack(">I", len(key)) + b"".join(map(_encode_key, key))
    else:
        raise exception.InvalidError(f"{_BAD_KEY_MSG}; got {type(key).__name__}")
    return bytes([tag]) + struct.pack(">I", len(raw)) + raw


@dataclass(frozen=True)
class Fence:
    grant_id: bytes
    generation: int


@dataclass(frozen=True)
class DictV2Entry:
    version: int
    value: Any


class _Transient(exception.ServiceError):
    pass


def _check_region(region: str) -> KvqRegion:
    if region == "us-east":
        return "us-east"
    if region == "us-west":
        return "us-west"
    raise exception.InvalidError(f"`region` must be 'us-east' or 'us-west', not {region!r}.")


def _service_url(region: KvqRegion) -> str:
    url = (config.get("kvq_url") or "").rstrip("/")
    if not url or url == DEFAULT_KVQ_URL:
        return DEFAULT_KVQ_US_WEST_URL if region == "us-west" else DEFAULT_KVQ_URL
    # Requests carry Modal credentials, so they may only be redirected to a service on this machine.
    if urllib.parse.urlsplit(url).hostname not in ("localhost", "127.0.0.1", "::1"):
        raise exception.InvalidError("`MODAL_KVQ_URL` can only point at a KVQ service on localhost.")
    return url


def _fence_dict(fence: Fence) -> dict[str, Any]:
    return {"grant_id_b64": base64.b64encode(fence.grant_id).decode(), "generation": fence.generation}


def _lock_dict(lock: "_LockGrant | None") -> dict[str, Any] | None:
    return None if lock is None else {"epoch": lock._op_id, "fence": _fence_dict(lock._fence)}


def _error_for(status: int, body: bytes, name: str) -> Exception:
    try:
        parsed = json.loads(body)
        err_text = parsed.get("error") if isinstance(parsed, dict) else None
    except (ValueError, TypeError):
        err_text = None
    msg = f"DictV2 '{name}': {err_text or body.decode(errors='replace')[:500] or status}"
    if status in (429, 500, 502, 503, 504):
        return _Transient(msg)
    errs = {400: exception.InvalidError, 401: exception.AuthError, 403: exception.PermissionDeniedError}
    errs.update({404: exception.NotFoundError, 409: exception.ConflictError})
    return errs.get(status, exception.ServiceError)(msg)


class _LockGrant:
    """Held lock from `DictV2.lock`; pass as `lock` to writes or extend with `renew`."""

    def __init__(self, dict_obj: "_DictV2", key_b64: str, op_id: int, fence: Fence):
        self._dict, self._key_b64, self._op_id, self._fence = dict_obj, key_b64, op_id, fence

    @synchronizer.no_io_translation
    def __reduce__(self) -> tuple[Any, ...]:
        return LockGrant, (self._dict, self._key_b64, self._op_id, self._fence)

    @property
    def fence(self) -> Fence:
        return self._fence

    async def renew(self, ttl_ms: int = 30_000) -> int:
        body = {"key_b64": self._key_b64, "op_id": self._op_id, "fence": _fence_dict(self._fence), "ttl_ms": ttl_ms}
        data, _ = await self._dict._call("renew", body)
        return int(json.loads(data)["lasts_ms"])

    async def _unlock(self) -> None:
        body = {"key_b64": self._key_b64, "op_id": self._op_id, "fence": _fence_dict(self._fence)}
        await self._dict._call("unlock", body)


class _DictV2:
    """Named dictionary with versioned writes and keyed locks (internal to Modal)."""

    def __init__(self, name: str, environment_name: str, client: _Client | None, region: KvqRegion):
        self._name = name
        self._path = f"/v1/dicts/{urllib.parse.quote(name, safe='')}"
        self._environment_name, self._client = environment_name, client
        self._region: KvqRegion = region

    @property
    def name(self) -> str:
        return self._name

    @staticmethod
    def from_name(
        name: str, *, environment_name: str | None = None, client: _Client | None = None, region: KvqRegion = "us-east"
    ) -> "_DictV2":
        if not _NAME_RE.fullmatch(name) or name in (".", ".."):
            raise exception.InvalidError(f"Invalid DictV2 name: '{name}'.")
        return _DictV2(name, _get_environment_name(environment_name), client, region=_check_region(region))

    @staticmethod
    def _key_b64(key: Any) -> str:
        return base64.b64encode(_encode_key(key)).decode()

    async def _call(
        self, route: str, body: dict[str, Any], *, timeout_s: float = REQUEST_TIMEOUT_S
    ) -> tuple[bytes, int]:
        import aiohttp

        url = _service_url(self._region) + self._path + "/" + route
        deadline = time.monotonic() + max(RETRY_DEADLINE_S, timeout_s)
        timeout = aiohttp.ClientTimeout(total=timeout_s)
        attempt = 0
        while True:
            attempt += 1
            try:
                async with ClientSessionRegistry.get_session().request(
                    "POST", url, json=body, headers=await self._headers(), timeout=timeout
                ) as resp:
                    data = await resp.read()
                    if resp.status < 400 or (route == "unlock" and resp.status == 409 and attempt > 1):
                        return data, attempt
                    raise _error_for(resp.status, data, self._name)
            except (TimeoutError, aiohttp.ClientError, _Transient) as exc:
                delay = min(RETRY_BASE_DELAY_S * 2 ** (attempt - 1), RETRY_MAX_DELAY_S)
                if time.monotonic() + delay > deadline:
                    if isinstance(exc, _Transient):
                        raise
                    # aiohttp exceptions carry request headers, which hold credentials.
                    msg = f"DictV2 '{self._name}': could not reach the KVQ service: {type(exc).__name__}"
                    raise exception.ServiceError(msg) from None
                await asyncio.sleep(delay)

    async def _headers(self) -> dict[str, str]:
        if self._client is None:
            self._client = await _Client.from_env()
        if self._client.is_closed():
            raise exception.ClientClosed(id(self._client))
        if not self._environment_name:
            self._environment_name = (await _Environment.from_context(client=self._client).hydrate()).name or ""
        manager = self._client._environment_auth_token_manager(self._environment_name)
        held, token = manager._token, await manager.get_token()
        if token == held and manager._is_expired():
            raise exception.ServiceError(
                f"DictV2 '{self._name}': Modal could not renew this client's expired credentials"
            )
        return {"Authorization": f"Bearer {token}", ENVIRONMENT_HEADER: self._environment_name}

    async def put(self, key: Any, value: Any, *, if_version: int | None = None, lock: _LockGrant | None = None) -> int:
        val_b64 = base64.b64encode(serialize(value)).decode()
        data = await self._mutate("put", key, if_version=if_version, lock=lock, value_b64=val_b64)
        return int(json.loads(data)["version"])

    async def delete(self, key: Any, *, if_version: int | None = None, lock: _LockGrant | None = None) -> None:
        await self._mutate("delete", key, if_version=if_version, lock=lock)

    async def _mutate(
        self, route: str, key: Any, *, if_version: int | None = None, lock: _LockGrant | None = None, **extra: Any
    ) -> bytes:
        body = {
            "key_b64": self._key_b64(key),
            "op_id": secrets.randbits(63) or 1,
            "if_version": if_version,
            "lock": _lock_dict(lock),
            **extra,
        }
        data, _ = await self._call(route, body)
        return data

    @synchronizer.no_io_translation
    async def get(self, key: Any, default: Any = None) -> Any:
        entry = await self.get_entry(key)
        return default if entry is None else entry.value

    async def get_entry(self, key: Any) -> DictV2Entry | None:
        check_pickle_allowed("DictV2.get_entry")
        data, _ = await self._call("get", {"key_b64": self._key_b64(key)})
        out = json.loads(data)
        if not out["found"]:
            return None
        value = deserialize(base64.b64decode(out["value_b64"]), self._client)
        return DictV2Entry(int(out["version"]), synchronizer._translate_out(value))

    @asynccontextmanager
    async def lock(self, key: Any, *, ttl_ms: int = 30_000, wait_ms: int = 0) -> AsyncGenerator[_LockGrant, None]:
        """Hold a lock on `key` for `ttl_ms`, releasing on exit."""
        key_b64, op_id = self._key_b64(key), secrets.randbits(63) or 1
        body = {"key_b64": key_b64, "op_id": op_id, "ttl_ms": ttl_ms, "wait_ms": wait_ms}
        started = time.monotonic()
        data, attempts = await self._call("lock", body, timeout_s=REQUEST_TIMEOUT_S + max(wait_ms, 0) / 1000)
        out = json.loads(data)
        g = out["fence"]
        grant = _LockGrant(self, key_b64, op_id, Fence(base64.b64decode(g["grant_id_b64"]), int(g["generation"])))
        if attempts > 1 and (time.monotonic() - started) * 1000 >= int(out["lasts_ms"]):
            with contextlib.suppress(exception.ConflictError):
                await grant._unlock()
            raise exception.ConflictError(f"DictV2 '{self._name}': lock expired before acquisition returned")
        body_raised = False
        try:
            yield grant
        except BaseException:
            body_raised = True
            raise
        finally:
            try:
                await grant._unlock()
            except Exception:
                if not body_raised:
                    raise

    @synchronizer.no_io_translation
    async def __getitem__(self, key: Any) -> Any:
        entry = await self.get_entry(key)
        if entry is None:
            raise KeyError(f"{key!r} not in DictV2 '{self._name}'")
        return entry.value

    async def __setitem__(self, key: Any, value: Any) -> None:
        await self.put(key, value)

    async def __delitem__(self, key: Any) -> None:
        await self.delete(key)

    async def __contains__(self, key: Any) -> bool:
        data, _ = await self._call("get", {"key_b64": self._key_b64(key)})
        return bool(json.loads(data)["found"])

    def __aiter__(self) -> NoReturn:
        raise TypeError("DictV2 objects are not iterable. Look up keys with `get` or `in`.")

    @synchronizer.no_io_translation
    def __reduce__(self) -> tuple[Any, ...]:
        # Omitting the default region keeps pickles readable by SDKs that predate regional KVQ.
        return _from_pickle, (
            self._name,
            self._environment_name,
            *(() if self._region == "us-east" else (self._region,)),
        )


def _from_pickle(name: str, environment_name: str, region: KvqRegion = "us-east") -> Any:
    return synchronizer._translate_out(_DictV2.from_name(name, environment_name=environment_name, region=region))


LockGrant = synchronize_api(_LockGrant, target_module=__name__)
DictV2 = synchronize_api(_DictV2, target_module=__name__)
