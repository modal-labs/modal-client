# Copyright Modal Labs 2026
import asyncio
import base64
import pickle
import pytest
import time
from typing import Any, cast
from unittest.mock import patch

import aiohttp.web
import pytest_asyncio

from modal._queuev2 import QueueV2
from modal._serialization import serialize
from modal._utils.http_utils import ClientSessionRegistry, run_temporary_http_server
from modal.exception import (
    AuthError,
    ClientClosed,
    ConflictError,
    DeserializationError,
    InvalidError,
    NotFoundError,
    PermissionDeniedError,
    ServiceError,
)

pytestmark = pytest.mark.asyncio
LEASE_MS, LAG_MS = 10_000, 3_500


class FakeQueueService:
    """Queue HTTP API enforcing KVQ's consumer op_id rule on settle."""

    def __init__(self):
        self.requests: list[tuple[str, dict, dict]] = []
        self.ready: list[dict] = []
        # receipt_id -> (consumer_op_id, message)
        self.leased: dict[int, tuple[int, dict]] = {}
        self.applied: dict[int, dict] = {}
        self.statuses: list[int] = []
        # The service's clock, and how long each answer takes to reach the client.
        self.now_ms, self.lag_ms = 0, 0
        self.lease_ends: dict[int, int] = {}
        self.app = aiohttp.web.Application()
        self.app.router.add_post("/v1/queues/{name}/{operation}", self.handle)

    async def handle(self, request):
        body, status = await request.json(), self.statuses.pop(0) if self.statuses else 200
        self.requests.append((request.path, dict(request.headers), body))
        answer = getattr(self, request.match_info["operation"])(body) if status in (200, 503, 0) else None
        self.now_ms += self.lag_ms
        if status == 200:
            return aiohttp.web.json_response(answer)
        if status == 0:
            request.transport.close()
        return aiohttp.web.json_response({"error": "refused"}, status=status or 500)

    def enqueue(self, body):
        if body["op_id"] not in self.applied:
            self.applied[body["op_id"]] = {"ok": True}
            self.ready.append({"item": len(self.applied), "attempt": 0, "payload_b64": body["payload_b64"]})
        return self.applied[body["op_id"]]

    def dequeue(self, body):
        if body["op_id"] in self.applied:
            return self.delivery(body["op_id"])
        if not self.ready:
            return {"delivered": False}
        message = self.ready.pop(0)
        message["attempt"] += 1
        receipt_id = (1 << 64) + len(self.requests)
        self.leased[receipt_id] = (body["op_id"], message)
        self.lease_ends[body["op_id"]] = self.now_ms + body["lease_ms"]
        self.applied[body["op_id"]] = {"delivered": True, "receipt_id": receipt_id, **message}
        return self.delivery(body["op_id"])

    def delivery(self, op_id):
        # As in KVQ, a lease is counted from when the request arrives, so a repeated request reports less of it.
        return {**self.applied[op_id], "lasts_ms": self.lease_ends[op_id] - self.now_ms - 1}

    def settle(self, body):
        entry = self.leased.get(body["receipt_id"])
        if entry is None or entry[0] != body["op_id"]:
            raise aiohttp.web.HTTPConflict(text='{"error": "stale receipt", "code": "conflict"}')
        if body["action"] != "extend":
            _, message = self.leased.pop(body["receipt_id"])
            if body["action"] == "nack" and body.get("delay_ms", 0) == 0:
                self.ready.append(message)
        return {"ok": True}


@pytest_asyncio.fixture
async def service(monkeypatch):
    fake = FakeQueueService()
    async with run_temporary_http_server(fake.app) as url:
        monkeypatch.setenv("MODAL_KVQ_URL", url)
        yield fake


async def test_lease_settle_and_poison_pill(client, servicer, service):
    queue = QueueV2.from_name("jobs", environment_name="dev", client=client)
    assert await queue.get.aio(wait_ms=5) is None
    await queue.put.aio({"id": 1})
    first = await queue.get.aio(lease_ms=1000)
    first.value["seen"] = True
    assert (first.value, first.item, first.attempt) == ({"id": 1, "seen": True}, 1, 1)
    await first.extend.aio(lease_ms=60_000)
    await first.nack.aio(delay_ms=0)
    assert first.lasts_ms == 0
    second = await queue.get.aio()
    assert (second.item, second.attempt) == (1, 2)
    with pytest.raises(ConflictError, match="stale receipt"):
        await first.ack.aio()
    await second.nack.aio(delay_ms=500)
    assert service.requests[-1][2]["delay_ms"] == 500
    # Unparseable payloads deserialize lazily, so the consumer can still ack the message.
    service.ready.append({"item": 99, "attempt": 1, "payload_b64": base64.b64encode(b"not-pickle").decode()})
    poison = await queue.get.aio()
    with pytest.raises(DeserializationError):
        _ = poison.value
    await poison.ack.aio()
    assert poison.lasts_ms == 0
    assert not service.ready and not service.leased
    with patch.object(ClientSessionRegistry.get_session(), "post", side_effect=AssertionError("used shared session")):
        assert await queue.get.aio(wait_ms=5) is None
    for path, headers, _ in service.requests:
        assert path.startswith("/v1/queues/jobs/") and headers["x-kvq-environment"] == "dev"
        assert headers["Authorization"] == f"Bearer {servicer.auth_token}"


async def test_retries_and_default_env(client, service, monkeypatch):
    queue = QueueV2.from_name("jobs", client=client)
    service.statuses = [503, 0, 200, 503, 200]
    await queue.put.aio("a")
    msg = await queue.get.aio(wait_ms=500)
    assert msg is not None and msg.value == "a"
    await msg.ack.aio()
    assert not service.ready and not service.leased
    put_op, get_op = service.requests[0][2]["op_id"], service.requests[3][2]["op_id"]
    assert [body["op_id"] for _, _, body in service.requests] == [put_op, put_op, put_op, get_op, get_op, get_op]
    assert {headers["x-kvq-environment"] for _, headers, _ in service.requests} == {"main"}
    monkeypatch.setattr("modal._queuev2.RETRY_DEADLINE_S", 0)
    service.statuses = [503, 0]
    for message in ("refused", "unreachable"):
        with pytest.raises(ServiceError, match=message):
            await queue.put.aio("b")


async def test_lease_time_left(client, service, monkeypatch):
    # The client reads the service's clock, and every answer takes LAG_MS to arrive.
    monkeypatch.setattr(time, "time_ns", lambda: service.now_ms * 1_000_000)
    service.lag_ms = LAG_MS
    queue = QueueV2.from_name("jobs", environment_name="dev", client=client)
    await queue.put.aio("a")
    # The first answer is lost, so the retry finds the lease already running.
    service.statuses = [0]
    msg = await queue.get.aio(lease_ms=LEASE_MS)
    assert msg.lasts_ms == LEASE_MS - 1 - 2 * LAG_MS
    await msg.extend.aio(lease_ms=60_000)
    assert msg.lasts_ms == 60_000 - LAG_MS
    await msg.extend.aio(lease_ms=1_000)
    assert pickle.loads(pickle.dumps(msg)).lasts_ms == msg.lasts_ms == 60_000 - 2 * LAG_MS
    service.now_ms += 60_000
    assert msg.lasts_ms == 0


async def test_refusals_validation_and_pickle(client, servicer, credentials, service, set_env_client, monkeypatch):
    queue = QueueV2.from_name("jobs", environment_name="dev", client=client)
    errors = {400: InvalidError, 401: AuthError, 403: PermissionDeniedError, 404: NotFoundError, 413: InvalidError}
    service.statuses = list(errors)
    for error in errors.values():
        with pytest.raises(error, match="QueueV2 'jobs': refused"):
            await queue.put.aio(1)
    assert len(service.requests) == len(errors)
    for name in ("", ".", "..", "n" * 129, "a/b", "a\n"):
        with pytest.raises(InvalidError, match="1-128"):
            QueueV2.from_name(name)
    with pytest.raises(InvalidError, match="'us-east' or 'us-west'"):
        QueueV2.from_name("jobs", region=cast(Any, "eu-west"))
    monkeypatch.setenv("MODAL_ALLOW_PICKLE", "0")
    with pytest.raises(InvalidError, match="allow_pickle"):
        await queue.get.aio()
    monkeypatch.delenv("MODAL_ALLOW_PICKLE")
    await queue.put.aio({"k": 1})
    msg = await queue.get.aio()
    msg.value["seen"] = True
    data = pickle.dumps((queue, msg))
    assert not any(secret.encode() in data for secret in (*credentials, servicer.auth_token))
    restored, message = pickle.loads(data)
    assert (message.value, message.attempt) == ({"k": 1, "seen": True}, 1)
    await message.ack.aio()
    assert await restored.get.aio() is None and not service.leased
    # Pickled by SDK 1.7.2.dev9, whose messages carry no lease deadline.
    old = pickle.loads(
        b"\x80\x04\x8c\x0emodal._queuev2\x94\x8c\x0eQueueV2Message\x93(h\x00\x8c\x07QueueV2\x93\x8c\x04jobs\x8c\x03dev"
        b"N\x87RK\x01K\x02K\x03K\x01\x8c\x01aNtR."
    )
    assert (old.value, old.lasts_ms) == ("a", 0)
    for bad_url in ("https://evil.example.com", "https://modal-labs-attacker--x.modal.run"):
        monkeypatch.setenv("MODAL_KVQ_URL", bad_url)
        with pytest.raises(InvalidError, match="MODAL_KVQ_URL"):
            await queue.put.aio(1)
    await client.close.aio()
    monkeypatch.setenv("MODAL_KVQ_URL", "http://127.0.0.1:1")
    with pytest.raises(ClientClosed):
        await queue.put.aio(1)


async def test_region(client, set_env_client, monkeypatch):
    east, west = FakeQueueService(), FakeQueueService()
    async with run_temporary_http_server(east.app) as east_url, run_temporary_http_server(west.app) as west_url:
        monkeypatch.setenv("MODAL_KVQ_URL", "")
        monkeypatch.setattr("modal._queuev2.DEFAULT_KVQ_URL", east_url)
        monkeypatch.setattr("modal._queuev2.DEFAULT_KVQ_US_WEST_URL", west_url)
        east_q = QueueV2.from_name("jobs", environment_name="dev", client=client)
        west_q = QueueV2.from_name("jobs", environment_name="dev", client=client, region="us-west")
        await asyncio.gather(east_q.put.aio("east"), west_q.put.aio("west"))
        east_msg = await east_q.get.aio()
        await east_msg.ack.aio()
        restored, message = pickle.loads(pickle.dumps((west_q, await west_q.get.aio())))
        await message.ack.aio()
        await restored.put.aio("again")
        assert (east_msg.value, message.value) == ("east", "west")
        assert [m["payload_b64"] for m in west.ready] == [base64.b64encode(serialize("again")).decode()]
        assert not east.leased and not east.ready
        old_bytes = base64.b64decode("gASVMAAAAAAAAACMDm1vZGFsLl9xdWV1ZXYylIwHUXVldWVWMpSTlIwEam9ic5SMA2RldpROh5RSlC4=")
        assert pickle.dumps(east_q, protocol=4) == old_bytes
        monkeypatch.setattr("modal._queuev2.DEFAULT_KVQ_US_WEST_URL", "https://kvq-west.example.invalid")
        await pickle.loads(old_bytes).put.aio("old")
        monkeypatch.setenv("MODAL_KVQ_URL", west_url)
        await west_q.put.aio("via-env")
        assert [base64.b64decode(m["payload_b64"]) for m in east.ready] == [serialize("old")]
        assert [base64.b64decode(m["payload_b64"]) for m in west.ready][-1] == serialize("via-env")
