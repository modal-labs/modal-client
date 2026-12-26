# Copyright Modal Labs 2026
import asyncio
import base64
import json
import math
import os
import re
import secrets
import time
import urllib.parse
from typing import Any

from ._dictv2 import KvqRegion, _check_region
from ._environments import _Environment
from ._object import _get_environment_name
from ._serialization import check_pickle_allowed, deserialize, serialize
from ._utils.async_utils import synchronize_api, synchronizer
from ._utils.http_utils import ClientSessionRegistry
from .client import _Client
from .config import DEFAULT_KVQ_URL, DEFAULT_KVQ_US_WEST_URL
from .exception import (
    AuthError,
    ClientClosed,
    ConflictError,
    DeserializationError,
    InvalidError,
    NotFoundError,
    PermissionDeniedError,
    ServiceError,
)

ENVIRONMENT_HEADER = "x-kvq-environment"
# Transient failures are retried for this long, which covers the KVQ service recovering from a restart.
RETRY_DEADLINE_S, RETRY_BASE_DELAY_S, RETRY_MAX_DELAY_S, REQUEST_TIMEOUT_S = 60.0, 0.1, 5.0, 30.0
_NAME_RE = re.compile(r"[A-Za-z0-9._-]{1,128}")


class _Transient(ServiceError):
    pass


def _service_url(region: KvqRegion) -> str:
    url = os.environ.get("MODAL_KVQ_URL", "").rstrip("/")
    if not url or url == DEFAULT_KVQ_URL:
        return DEFAULT_KVQ_US_WEST_URL if region == "us-west" else DEFAULT_KVQ_URL
    # Requests carry Modal credentials, so they may only be redirected to a service on this machine.
    if urllib.parse.urlsplit(url).hostname not in ("localhost", "127.0.0.1", "::1"):
        raise InvalidError("`MODAL_KVQ_URL` can only point at a KVQ service on localhost.")
    return url


def _error_for(status: int, body: bytes, queue_name: str) -> Exception:
    detail = None
    try:
        parsed = json.loads(body)
        if isinstance(parsed, dict):
            detail = parsed.get("error")
    except (ValueError, TypeError):
        pass
    message = f"QueueV2 '{queue_name}': {detail or body.decode(errors='replace')[:500] or status}"
    if status in (429, 500, 502, 503, 504):
        return _Transient(message)
    errors = {
        400: InvalidError,
        401: AuthError,
        403: PermissionDeniedError,
        404: NotFoundError,
        409: ConflictError,
        413: InvalidError,
    }
    return errors.get(status, ServiceError)(message)


class _QueueV2Message:
    """A value leased from a `QueueV2`. `ack` it once processed, or it is redelivered when its lease ends."""

    def __init__(
        self,
        queue: "_QueueV2",
        item: int,
        receipt_id: int,
        consumer_op_id: int,
        attempt: int,
        value: Any,
        decode_error: DeserializationError | None = None,
        lease_deadline_ms: int = 0,
    ):
        """mdmd:hidden"""
        self._queue = queue
        self._item = item
        self._receipt_id = receipt_id
        self._consumer_op_id = consumer_op_id
        self._attempt = attempt
        self._value = synchronizer._translate_out(value)
        self._decode_error = decode_error
        self._lease_deadline_ms = lease_deadline_ms

    @synchronizer.no_io_translation
    def __reduce__(self) -> tuple[Any, ...]:
        args = (
            self._queue,
            self._item,
            self._receipt_id,
            self._consumer_op_id,
            self._attempt,
            self._value,
            self._decode_error,
            self._lease_deadline_ms,
        )
        return QueueV2Message, args

    @property
    def item(self) -> int:
        return self._item

    @property
    def receipt_id(self) -> int:
        return self._receipt_id

    @property
    def attempt(self) -> int:
        return self._attempt

    @property
    def lasts_ms(self) -> int:
        """Milliseconds until the lease ends by the local clock, 0 once it has expired or been settled."""
        return max(0, self._lease_deadline_ms - time.time_ns() // 1_000_000)

    @property
    @synchronizer.no_io_translation  # Translation copies lists and dicts, so changes to them would be lost.
    def value(self) -> Any:
        if self._decode_error is not None:
            raise self._decode_error
        return self._value

    async def ack(self) -> None:
        """Remove the value from the queue. Raises `ConflictError` if its lease has ended."""
        await self._queue._settle(self._item, self._receipt_id, self._consumer_op_id, action="ack")
        self._lease_deadline_ms = 0

    async def nack(self, *, delay_ms: int = 0) -> None:
        """Redeliver the value after `delay_ms`. Raises `ConflictError` if its lease has ended."""
        await self._queue._settle(self._item, self._receipt_id, self._consumer_op_id, action="nack", delay_ms=delay_ms)
        self._lease_deadline_ms = 0

    async def extend(self, *, lease_ms: int = 30_000) -> None:
        """Extend the lease for `lease_ms`. Raises `ConflictError` if it has ended."""
        sent_ms = await self._queue._settle(
            self._item, self._receipt_id, self._consumer_op_id, action="extend", lease_ms=lease_ms
        )
        self._lease_deadline_ms = max(self._lease_deadline_ms, sent_ms + lease_ms)


class _QueueV2:
    """Named durable queue that leases each value to one consumer at a time (internal to Modal)."""

    def __init__(self, name: str, environment_name: str, client: _Client | None, region: KvqRegion = "us-east"):
        """mdmd:hidden"""
        self._name = name
        self._path = f"/v1/queues/{urllib.parse.quote(name, safe='')}"
        self._environment_name = environment_name
        self._client = client
        self._region: KvqRegion = _check_region(region)

    @synchronizer.no_io_translation
    def __reduce__(self) -> tuple[Any, ...]:
        # Omitting the default region keeps pickles readable by SDKs that predate regional KVQ.
        region = () if self._region == "us-east" else (self._region,)
        return QueueV2, (self._name, self._environment_name, None, *region)

    @staticmethod
    def from_name(
        name: str, *, environment_name: str | None = None, client: _Client | None = None, region: KvqRegion = "us-east"
    ) -> "_QueueV2":
        if name in (".", "..") or not _NAME_RE.fullmatch(name):
            raise InvalidError(
                f"Invalid QueueV2 name: '{name}'. Names are 1-128 letters, digits, '.', '_' and '-', not '.' or '..'."
            )
        return _QueueV2(name, _get_environment_name(environment_name), client, region=_check_region(region))

    async def _headers(self) -> dict[str, str]:
        if self._client is None:
            self._client = await _Client.from_env()
        if self._client.is_closed():
            raise ClientClosed(id(self._client))
        if not self._environment_name:
            self._environment_name = (await _Environment.from_context(client=self._client).hydrate()).name or ""
        manager = self._client._environment_auth_token_manager(self._environment_name)
        held, token = manager._token, await manager.get_token()
        if token == held and manager._is_expired():
            raise ServiceError(f"QueueV2 '{self._name}': Modal could not renew this client's expired credentials")
        return {"Authorization": f"Bearer {token}", ENVIRONMENT_HEADER: self._environment_name}

    async def _call(self, operation: str, body: dict[str, Any], *, wait_ms: int = 0) -> tuple[dict[str, Any], int]:
        """Returns the answer and the wall-clock time in milliseconds at which the answered request was sent."""
        import aiohttp

        url = f"{_service_url(self._region)}{self._path}/{operation}"
        now, wait_s = time.monotonic(), max(wait_ms, 0) / 1000
        wait_deadline = now + wait_s
        deadline = now + RETRY_DEADLINE_S + wait_s
        attempt = 0
        while True:
            attempt += 1
            if attempt > 1 and "wait_ms" in body:
                rem_ms = max(0, math.ceil((wait_deadline - time.monotonic()) * 1000))
                req_body = {**body, "wait_ms": rem_ms}
            else:
                rem_ms, req_body = max(wait_ms, 0), body
            timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_S + rem_ms / 1000)
            try:
                headers = await self._headers()
                sent_ms = time.time_ns() // 1_000_000
                async with ClientSessionRegistry.get_session(unbounded=wait_ms > 0).post(
                    url, json=req_body, headers=headers, timeout=timeout
                ) as resp:
                    data = await resp.read()
                    if resp.status == 200:
                        return json.loads(data), sent_ms
                    raise _error_for(resp.status, data, self._name)
            except (TimeoutError, aiohttp.ClientError, _Transient) as exc:
                delay = min(RETRY_BASE_DELAY_S * 2 ** (attempt - 1), RETRY_MAX_DELAY_S)
                if time.monotonic() + delay > deadline:
                    if isinstance(exc, _Transient):
                        raise
                    # aiohttp exceptions carry the request's headers, which hold credentials.
                    raise ServiceError(f"QueueV2 '{self._name}': service unreachable: {type(exc).__name__}") from None
                await asyncio.sleep(delay)

    async def put(self, value: Any) -> None:
        """Add a value to the queue. A `ServiceError` leaves it unknown whether the value was added."""
        payload = base64.b64encode(serialize(value)).decode()
        await self._call("enqueue", {"payload_b64": payload, "op_id": secrets.randbits(63) or 1})

    async def get(self, *, lease_ms: int = 30_000, wait_ms: int = 0) -> _QueueV2Message | None:
        check_pickle_allowed("QueueV2.get")
        op_id = secrets.randbits(63) or 1
        body = {"lease_ms": lease_ms, "wait_ms": wait_ms, "op_id": op_id}
        out, sent_ms = await self._call("dequeue", body, wait_ms=wait_ms)
        if not out["delivered"]:
            return None
        value, decode_error = None, None
        try:
            value = deserialize(base64.b64decode(out["payload_b64"]), self._client)
        except DeserializationError as exc:
            decode_error = exc
        # `lasts_ms` counts from when the request arrived, so adding it to the send time never overstates the lease.
        lease_deadline_ms = sent_ms + out["lasts_ms"]
        return _QueueV2Message(
            self, out["item"], out["receipt_id"], op_id, out["attempt"], value, decode_error, lease_deadline_ms
        )

    async def _settle(self, item: int, receipt_id: int, consumer_op_id: int, **how: Any) -> int:
        body = {"item": item, "receipt_id": receipt_id, "op_id": consumer_op_id, **how}
        _, sent_ms = await self._call("settle", body)
        return sent_ms


QueueV2Message = synchronize_api(_QueueV2Message, target_module=__name__)
QueueV2 = synchronize_api(_QueueV2, target_module=__name__)
