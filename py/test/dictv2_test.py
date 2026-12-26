# Copyright Modal Labs 2026
import asyncio
import base64
import json
import pickle
import pytest
from typing import Any, cast

import aiohttp.web
import pytest_asyncio

from modal import Dict
from modal._dictv2 import DictV2, Fence, _encode_key
from modal._serialization import deserialize
from modal._utils.http_utils import run_temporary_http_server
from modal.exception import AuthError, ClientClosed, ConflictError, InvalidError, NotFoundError, PermissionDeniedError

GRANT = b"0123456789abcdef"
ERRORS = {401: AuthError, 403: PermissionDeniedError, 400: InvalidError, 404: NotFoundError, 409: ConflictError}
_json = aiohttp.web.json_response


class FakeKvq:
    def __init__(self):
        self.entries, self.locks, self.bodies, self.requests, self.statuses, self.seq = {}, {}, [], [], [], 0

    async def route(self, request: aiohttp.web.Request) -> aiohttp.web.Response:
        body, tail = await request.json(), request.match_info["tail"]
        self.requests.append(request)
        self.bodies.append(body)
        if self.statuses:
            status, payload = self.statuses.pop(0)
            return aiohttp.web.Response(text=payload, status=status, content_type="application/json")
        key = base64.b64decode(body["key_b64"])
        if tail == "get":
            ver, val = self.entries.get(key, (0, None))
            if val is None:
                return _json({"found": False})
            return _json({"found": True, "version": ver, "value_b64": base64.b64encode(val).decode()})
        if tail == "lock":
            if body.get("wait_ms") == 50:
                await asyncio.sleep(0.02)
            if key in self.locks and self.locks[key][0] != body["op_id"]:
                return _json({"error": "locked", "code": "conflict"}, status=409)
            self.locks[key] = (body["op_id"], Fence(GRANT, body["ttl_ms"]))
            f_wire = {"grant_id_b64": base64.b64encode(GRANT).decode(), "generation": body["ttl_ms"]}
            return _json({"granted": True, "fence": f_wire, "lasts_ms": body["ttl_ms"]})
        held = self.locks.get(key)
        if tail in ("renew", "unlock"):
            sent = body.get("fence") or {}
            if held is None or held[0] != body["op_id"] or sent.get("generation") != held[1].generation:
                return _json({"error": "stale fence", "code": "conflict"}, status=409)
            return _json(
                {"ok": True} if (tail == "unlock" and self.locks.pop(key, None)) else {"lasts_ms": body["ttl_ms"]}
            )
        current, lk = self.entries.get(key, (0, b""))[0], body["lock"]
        bad_lock = (
            held is None or held[0] != lk["epoch"] or lk["fence"]["generation"] != held[1].generation
            if lk
            else held is not None
        )
        if (body["if_version"] is not None and body["if_version"] != current) or bad_lock:
            return _json({"error": "conflict", "code": "conflict"}, status=409)
        if tail == "delete":
            self.entries.pop(key, None)
            return _json({"ok": True})
        self.seq += 1
        self.entries[key] = (self.seq, base64.b64decode(body["value_b64"]))
        return _json({"ok": True, "version": self.seq})


@pytest_asyncio.fixture
async def service(monkeypatch):
    fake, app = FakeKvq(), aiohttp.web.Application()
    app.add_routes([aiohttp.web.post("/v1/dicts/d/{tail}", fake.route)])
    async with run_temporary_http_server(app) as url:
        monkeypatch.setenv("MODAL_KVQ_URL", url)
        yield fake


@pytest.mark.asyncio
async def test_put_get_cas_and_lock(client, service):
    def blocking(d):
        assert d.get("missing") is None and d.get("missing", 7) == 7 and d.get_entry("missing") is None
        d[(1, "k")] = {"n": 1}
        entry = d.get_entry((1, "k"))
        assert (entry.version, entry.value) == (1, {"n": 1}) and d[(1, "k")] == {"n": 1}
        pytest.raises(ConflictError, d.put, (1, "k"), 2, if_version=0)
        v2 = d.put((1, "k"), 2, if_version=entry.version)
        v3 = d.put((1, "k"), 3, if_version=v2)
        assert v3 > v2 > entry.version and d.get_entry((1, "k")).version == v3
        pytest.raises(ConflictError, d.delete, (1, "k"), if_version=v2)
        d.delete((1, "k"), if_version=v3)
        d["a"] = 1
        del d["a"]
        assert d.get_entry((1, "k")) is None
        u = "alice"
        vu = d.put((u, u), 1)
        same = tuple(json.loads('["alice", "alice"]'))
        assert d.get(same) == 1 and d.get_entry(same).version == vu
        with d.lock(same):
            with pytest.raises(ConflictError), d.lock((u, u), wait_ms=5):
                pass
        pytest.raises(KeyError, d.__getitem__, "a")
        key = ("k",)
        with d.lock(key) as grant:
            assert grant.fence == Fence(GRANT, 30_000) and grant.renew(60_000) == 60_000
            d.put(key, 1, lock=grant)
            pytest.raises(ConflictError, d.put, key, 2)
            with pytest.raises(ConflictError), d.lock(key, wait_ms=5):
                pass
        pytest.raises(ConflictError, d.put, key, 3, lock=grant)
        with pytest.raises(ValueError), d.lock("j"):
            service.locks.clear()
            raise ValueError("body error")

    await asyncio.to_thread(blocking, DictV2.from_name("d", client=client))
    put_body = next(b for r, b in zip(service.requests, service.bodies, strict=True) if r.match_info["tail"] == "put")
    assert base64.b64decode(put_body["key_b64"]) == b"\x05\x00\x00\x00\x02\x02\x00\x00\x00\x01\x01\x03\x00\x00\x00\x01k"
    assert deserialize(base64.b64decode(put_body["value_b64"]), client) == {"n": 1}
    for a, b in [
        (("ab", "c"), ("a", "bc")),
        ((("a",), "b"), (("a", "b"),)),
        (b"a", "a"),
        (True, 1),
        (False, 0),
        (None, ()),
        ((), (None,)),
        (0, (0,)),
        ((0, False), (1, None)),
        ("\ud800", "\ud801"),
    ]:
        assert _encode_key(a) != _encode_key(b), (a, b)
    for key in (1.0, ["k"], {"k": 1}, object(), (1.0,), type("S", (str,), {})("k")):
        with pytest.raises(InvalidError, match="None, bool, int, str, bytes, or tuples of those"):
            _encode_key(key)
    for n in (0, 1, -1, 127, 128, -128, -129, 255, 256, 2**64, 2**64 - 1, -(2**64)):
        assert int.from_bytes(_encode_key(n)[5:], "big", signed=True) == n
    d = DictV2.from_name("d", client=client)
    with pytest.raises(InvalidError, match="DictV2 keys must be"):
        await d.put.aio(1.0, 1)
    async with d.lock.aio("j", ttl_ms=10, wait_ms=50):
        with pytest.raises(ConflictError):
            async with d.lock.aio("j"):
                pass
    assert not service.locks


@pytest.mark.asyncio
async def test_auth_retry_validation_and_pickle(client, servicer, credentials, service, monkeypatch):
    d = DictV2.from_name("d", client=client, environment_name="staging")
    service.statuses = [(503, "null"), (502, '{"error":"gw"}')]
    await d.put.aio("k", 1)
    h, op_ids = service.requests[0].headers, [b["op_id"] for b in service.bodies]
    assert (h["x-kvq-environment"], h["Authorization"]) == ("staging", f"Bearer {servicer.auth_token}")
    assert len(op_ids) == 3 and len(set(op_ids)) == 1 and 0 < op_ids[0] < 2**64
    service.statuses = [(503, '{"error":"gw"}')]
    with pytest.raises(ConflictError):
        async with d.lock.aio("exp", ttl_ms=1):
            pass
    assert not service.locks
    for status, exc in ERRORS.items():
        service.statuses = [(status, '{"error":"refused"}')]
        with pytest.raises(exc):
            await d.get_entry.aio("k")
    for bad in ("", ".", "..", "../admin", "d/unlock#", "n" * 129):
        pytest.raises(InvalidError, DictV2.from_name, bad)
    with pytest.raises(InvalidError, match="'us-east' or 'us-west'"):
        DictV2.from_name("d", region=cast(Any, "eu-west"))
    for bad_url in ("https://evil.example.com", "https://modal-labs-attacker--x.modal.run"):
        monkeypatch.setenv("MODAL_KVQ_URL", bad_url)
        with pytest.raises(InvalidError, match="MODAL_KVQ_URL"):
            await d.get_entry.aio("k")
    data = pickle.dumps(d)
    assert (
        credentials[1].encode() not in data and credentials[0].encode() not in data and pickle.loads(data).name == "d"
    )
    await client.close.aio()
    monkeypatch.setenv("MODAL_KVQ_URL", "http://127.0.0.1:1")
    with pytest.raises(ClientClosed):
        await d.get_entry.aio("k")


@pytest.mark.asyncio
async def test_membership(client, service, monkeypatch):
    def blocking(d):
        d[0], d["none"] = 5, None
        assert 0 in d and "none" in d
        assert 5 not in d and "missing" not in d
        with pytest.raises(TypeError, match="not iterable"):
            iter(d)

    d = DictV2.from_name("d", client=client)
    await asyncio.to_thread(blocking, d)
    monkeypatch.setenv("MODAL_ALLOW_PICKLE", "0")
    assert await d.__contains__.aio(0) and not await d.__contains__.aio("missing")


@pytest.mark.asyncio
async def test_get_entry_returns_public_handles(client, service):
    d = DictV2.from_name("d", client=client)
    handle = await Dict.from_name("stored", create_if_missing=True).hydrate.aio(client)
    await d.put.aio("k", {"handles": [handle]})
    entry = await d.get_entry.aio("k")
    assert type(entry.value["handles"][0]) is Dict


@pytest.mark.asyncio
async def test_region(client, set_env_client, monkeypatch):
    east, west = FakeKvq(), FakeKvq()
    apps = [aiohttp.web.Application() for _ in (east, west)]
    for app, fake in zip(apps, (east, west)):
        app.add_routes([aiohttp.web.post("/v1/dicts/d/{tail}", fake.route)])
    async with run_temporary_http_server(apps[0]) as east_url, run_temporary_http_server(apps[1]) as west_url:
        monkeypatch.setenv("MODAL_KVQ_URL", "")
        monkeypatch.setattr("modal._dictv2.DEFAULT_KVQ_URL", east_url)
        monkeypatch.setattr("modal._dictv2.DEFAULT_KVQ_US_WEST_URL", west_url)
        d, w = DictV2.from_name("d", client=client), DictV2.from_name("d", client=client, region="us-west")
        await asyncio.gather(d.put.aio("k", "east"), w.put.aio("k", "west"))
        assert (await d.get.aio("k"), await w.get.aio("k")) == ("east", "west")
        restored = pickle.loads(pickle.dumps(w))
        async with w.lock.aio("k") as grant:
            await restored.put.aio("k", 2, lock=pickle.loads(pickle.dumps(grant)))
        assert (await restored.get.aio("k"), await d.get.aio("k"), west.locks) == (2, "east", {})
        old_bytes = base64.b64decode("gASVMAAAAAAAAACMDW1vZGFsLl9kaWN0djKUjAxfZnJvbV9waWNrbGWUk5SMAWSUjANkZXaUhpRSlC4=")
        assert pickle.dumps(DictV2.from_name("d", environment_name="dev"), protocol=4) == old_bytes
        monkeypatch.setattr("modal._dictv2.DEFAULT_KVQ_US_WEST_URL", "https://kvq-west.example.invalid")
        await pickle.loads(old_bytes).put.aio("old", 1)
        monkeypatch.setenv("MODAL_KVQ_URL", west_url)
        await w.put.aio("via-env", 1)
        assert _encode_key("old") in east.entries and _encode_key("via-env") in west.entries


@pytest.mark.asyncio
async def test_pickled_grant_renews(client, service, set_env_client):
    def blocking(d):
        with d.lock("k") as grant:
            restored = pickle.loads(pickle.dumps(grant))
            assert restored.fence == grant.fence and restored.renew(60_000) == 60_000
            d.put("k", 1, lock=restored)
        assert d["k"] == 1

    await asyncio.to_thread(blocking, DictV2.from_name("d", client=client))
