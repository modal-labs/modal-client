# Copyright Modal Labs 2026
import asyncio
import base64
import concurrent.futures.thread
import contextlib
import gc
import hashlib
import json
import logging
import os
import pickle
import pytest
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
import warnings
import weakref
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta, timezone
from typing import Any, cast
from unittest.mock import AsyncMock, Mock, patch
from zoneinfo import ZoneInfo

import aiohttp.web
import jwt
import pytest_asyncio
from grpclib import GRPCError, Status
from grpclib.exceptions import StreamTerminatedError

from modal import App, Sandbox, _stream
from modal._serialization import deserialize, serialize
from modal._stream import (
    MAX_VALUE_BYTES,
    Annotation,
    AppendResult,
    IdempotencyConflict,
    Stream,
    StreamInfo,
    StreamToken,
)
from modal._utils import blob_utils
from modal._utils.async_utils import synchronizer
from modal._utils.grpc_utils import DEFAULT_MAX_RETRIES
from modal._utils.http_utils import ClientSessionRegistry, run_temporary_http_server
from modal.client import Client, _Client
from modal.exception import (
    AlreadyExistsError,
    AuthError,
    ConflictError,
    InvalidError,
    NotFoundError,
    PermissionDeniedError,
    ServiceError,
    VersionError,
)
from modal_proto import api_pb2

WORKSPACE_ID = "ac-" + "a" * 22


def _error(status: int, code: str, **extra):
    return aiohttp.web.json_response({"error": {"code": code, "message": code, **extra}}, status=status)


class UploadValue(str):
    pass


class FakeStreamsService:
    """The streams HTTP API for one environment, stamping entry `seq` at `seq` seconds past the epoch."""

    def __init__(self):
        self.runs: dict[str, dict] = {}
        self.created = 0
        self.tokens: dict[str, dict] = {}
        # Identity tokens the service accepts, by the sandbox each proves.
        self.identities: dict[str, str] = {}
        self.refreshes: list[dict] = []
        self.patches: list[dict] = []
        self.failures: dict[str, list[int]] = {}
        self.expired_rejections = 0
        # Refreshes wait while `hold_refreshes` is set.
        self.hold_refreshes: asyncio.Event | None = None
        # Blob uploads by `<run id>/<sha256>`, served at presigned URLs that need no credentials.
        self.blobs: dict[str, bytes] = {}
        self.max_blob_bytes = 1 << 30
        # The blob server storing uploads in parts. `part_failures` answers 503 that many times to that part of each
        # upload, `part_status` answers a given part with a status and body, and `parts_down` answers 503 to that many
        # part requests in all (-1 for every one), as an outage of the storage service does.
        self.blob_host, self.parts_down = "", 0
        self.part_status: dict[int, tuple[int, str]] = {}
        self.part_failures: dict[int, int] = {}
        self.part_attempts: dict[tuple[str, int], int] = {}
        self.completion_headers: dict[str, str] = {}
        self.uploading = self.max_uploading = 0
        # Uploads wait while `hold_uploads` is set.
        self.hold_uploads: asyncio.Event | None = None
        # S3 error codes that the next uploads answer with, each as a 400.
        self.upload_errors: list[str] = []
        self.requests: list[aiohttp.web.Request] = []
        # Ends the next follow response, without a seal, after this many entries.
        self.drop_follow_after: int | None = None
        # Appends set `append_arrived`, then wait while `hold_appends` is set.
        self.append_arrived = asyncio.Event()
        self.hold_appends: asyncio.Event | None = None
        # Seconds each append takes, as a real service does, so a write in flight at exit stays unfinished.
        self.append_delay_s = 0.0
        self.read_arrived = asyncio.Event()
        self.hold_read: asyncio.Event | None = None
        # Set when a waited read finds no entry and starts waiting for one.
        self.read_waiting = asyncio.Event()
        self.wait_timeout_s: float | None = None
        self.event_chunk_delay_s = 0.0
        # Per follow request in order: an error status to send, or 0 to end the response with no entries.
        self.follow_script: list[int] = []
        # Follows past `follow_script` set `follow_arrived`, then wait while `hold_follows` is set.
        self.follow_arrived = asyncio.Event()
        self.hold_follows: asyncio.Event | None = None
        self.send_first_seq_header = True
        # Advances `first_seq` on the next follow right after it writes its first entry.
        self.trim_after_follow_entry: int | None = None
        # Raw SSE bytes each follow writes before that sequence number's entry.
        self.extra_sse_before: dict[int, bytes] = {}
        # Creates, acquires, deletes and appends that apply and then answer 503, as if the response were lost.
        self.lose_write_responses = 0
        # Awaited after an acquire bumps the generation and before it answers, so another writer can act in between.
        self.after_acquire: Callable[[], Awaitable[None]] | None = None
        self.after_lost_response: Callable[[], Awaitable[None]] | None = None
        self.during_annotation_page: Callable[[], Awaitable[None]] | None = None
        # An error status every listing answers with, if set.
        self.list_status = 0
        self.malformed_path, self.presigned_status = "", 0
        # Runs omitted from listing pages after slicing, producing short or empty pages with a next_cursor.
        self.expired_runs: set[str] = set()
        self.changed = asyncio.Condition()
        self.app = aiohttp.web.Application(middlewares=[self._record])
        self.app.add_routes(
            [
                aiohttp.web.post("/v1/runs", self.create),
                aiohttp.web.get("/v1/runs", self.list_runs),
                aiohttp.web.get("/v1/runs/{run}", self.get_run),
                aiohttp.web.delete("/v1/runs/{run}", self.delete),
                aiohttp.web.post("/v1/runs/{run}/append", self.append),
                aiohttp.web.post("/v1/runs/{run}/acquire", self.acquire),
                aiohttp.web.post("/v1/runs/{run}/append_if_head", self.append),
                aiohttp.web.post("/v1/runs/{run}/seal", self.seal),
                aiohttp.web.post("/v1/runs/{run}/trim", self.trim),
                aiohttp.web.get("/v1/runs/{run}/events", self.events),
                aiohttp.web.patch("/v1/runs/{run}/metadata", self.update_metadata),
                aiohttp.web.post("/v1/runs/{run}/annotations", self.annotate),
                aiohttp.web.get("/v1/runs/{run}/annotations", self.annotations),
                aiohttp.web.post("/v1/runs/{run}/tokens", self.mint_token),
                aiohttp.web.post("/v1/tokens/refresh", self.refresh_token),
                aiohttp.web.post("/v1/runs/{run}/blobs", self.presign_put),
                aiohttp.web.get("/v1/runs/{run}/blobs/{run_id}/{sha256}", self.presign_get),
                aiohttp.web.put("/presigned/{run_id}/{sha256}", self.put_blob),
                aiohttp.web.get("/presigned/{run_id}/{sha256}", self.get_blob),
                aiohttp.web.route("*", "/presigned/{action}", self.store_parts),
            ]
        )

    @aiohttp.web.middleware
    async def _record(self, request, handler):
        self.requests.append(request)
        if self.malformed_path and request.path.startswith(self.malformed_path):
            return aiohttp.web.Response(headers={"x-oversized": "signature=fake-" + "z" * 9000})
        if request.path.startswith("/presigned/"):
            assert "Authorization" not in request.headers
            if self.presigned_status:
                return aiohttp.web.Response(status=self.presigned_status, text="signature=fake")
            return await handler(request)
        grant = self.tokens.get(request.headers["Authorization"].removeprefix("Bearer "))
        if grant is not None and request.path != "/v1/tokens/refresh":
            if "x-streams-environment" in request.headers:
                return _error(400, "invalid")
            if time.time() >= grant["expires_at"]:
                self.expired_rejections += 1
                return _error(401, "token_expired")
            suffix = request.path.removeprefix(f"/v1/runs/{grant['run']}")
            if request.match_info.get("run") != grant["run"] or suffix == "/tokens":
                return _error(403, "permission_denied")
            if grant["access"] == "read" and request.method != "GET":
                return _error(403, "permission_denied")
            if grant["access"] == "write" and suffix == "/annotations":
                return _error(403, "permission_denied")
            narrow = {("PATCH", "/metadata"): "write_metadata", ("POST", "/annotations"): "write_annotations"}
            route = narrow.get((request.method, suffix))
            if route != (grant["access"] if grant["access"] in narrow.values() else None):
                return _error(403, "permission_denied")
        # On a fork the header identifies the parent, which `create` checks.
        bound, name = request.headers.get("x-streams-incarnation"), request.match_info.get("run")
        if bound is not None and name is not None and self.runs.get(name, {}).get("incarnation") != bound:
            return _error(404, "not_found")
        if failures := self.failures.get(request.method + " " + request.path):
            status = failures.pop(0)
            if isinstance(status, tuple):
                return aiohttp.web.json_response(status[1], status=status[0])
            return _error(status, {401: "token_expired", 413: "too_large"}.get(status, "unavailable"))
        response = await handler(request)
        if response.status == 503 and (after := self.after_lost_response) is not None:
            self.after_lost_response = None
            await after()
        return response

    async def mint_token(self, request):
        body, run = await request.json(), request.match_info["run"]
        if run not in self.runs:
            if not body.get("create_if_missing"):
                return _error(404, "not_found")
            created = self._create(request, {**body, "run_id": run})
            if created.status >= 400:
                return created
        grant = {"run": run, "access": body["access"], "ttl_s": body["ttl_s"], "sandbox": body.get("sandbox_id")}
        response = self._mint(grant)
        response.headers["x-streams-incarnation"] = self.runs[run]["incarnation"]
        return self._maybe_lose(response)

    def _mint(self, grant):
        expires_at = int(time.time()) + grant["ttl_s"]
        sandbox = grant["sandbox"] or ""
        token = f"v4.{WORKSPACE_ID}.main.{grant['run']}.r1.{grant['access']}.{sandbox}.{grant['ttl_s']}.{expires_at}."
        token += uuid.uuid4().hex
        self.tokens[token] = {**grant, "expires_at": expires_at}
        return aiohttp.web.json_response({"token": token, "expires_at": expires_at})

    async def refresh_token(self, request):
        body = await request.json()
        self.refreshes.append({"token": request.headers["Authorization"].removeprefix("Bearer "), **body})
        if self.hold_refreshes is not None:
            await self.hold_refreshes.wait()
        grant = self.tokens.get(self.refreshes[-1]["token"])
        if grant is None:
            return _error(401, "unauthenticated")
        if grant["sandbox"] is None:
            return _error(403, "forbidden")
        if self.identities.get(body["identity_token"]) != grant["sandbox"]:
            return _error(403, "forbidden")
        return self._mint(grant)

    async def create(self, request):
        return self._create(request, await request.json())

    def _create(self, request, body):
        if body["run_id"] in self.runs:
            return _error(409, "already_exists")
        meta = body.get("meta", {})
        if len(json.dumps(meta, separators=(",", ":"), ensure_ascii=False).encode()) > 4096:
            return _error(400, "invalid")
        events, retention_s = [], body.get("retention_s")
        if (parent := body.get("parent_run_id")) is not None:
            bound = request.headers.get("x-streams-incarnation")
            if parent not in self.runs or bound not in (None, self.runs[parent]["incarnation"]):
                return _error(404, "not_found")
            parent_events = [e for e in self.runs[parent]["events"] if e["kind"] != "seal"]
            events = parent_events[: body.get("fork_seq", len(parent_events))]
            retention_s = retention_s or self.runs[parent]["retention_s"]
        self.created += 1
        incarnation = f"st-{self.created}"
        self.runs[body["run_id"]] = {
            "gen": 1,
            "incarnation": incarnation,
            "parent_incarnation": self.runs[parent]["incarnation"] if parent else None,
            "events": events,
            "sealed": False,
            "retention_s": retention_s,
            "meta": meta,
            "parent_run_id": parent,
            "fork_seq": len(events) if parent else None,
        }
        record, headers = {"run_id": body["run_id"], "gen": 1}, {"x-streams-incarnation": incarnation}
        return self._maybe_lose(aiohttp.web.json_response(record, headers=headers))

    def _maybe_lose(self, response):
        if self.lose_write_responses:
            self.lose_write_responses -= 1
            return _error(503, "unavailable")
        return response

    async def delete(self, request):
        if self.runs.pop(request.match_info["run"], None) is None:
            return _error(404, "not_found")
        return self._maybe_lose(aiohttp.web.Response(status=204))

    async def list_runs(self, request):
        if self.list_status:
            return _error(self.list_status, "permission_denied")
        q = request.query
        limit = int(q.get("limit", 100))
        if not 1 <= limit <= 100:
            return _error(400, "invalid")
        meta = {k.removeprefix("meta."): v for k, v in q.items() if k.startswith("meta.")}
        names = sorted(
            n
            for n, run in self.runs.items()
            if n.startswith(q.get("prefix", ""))
            and n > q.get("cursor", "")
            and (not meta or (isinstance(run.get("meta"), dict) and meta.items() <= run["meta"].items()))
        )
        page = names[:limit]
        next_cursor = page[-1] if len(names) > limit else None
        runs = [{"run_id": name, **self._record_of(self.runs[name])} for name in page if name not in self.expired_runs]
        return aiohttp.web.json_response({"runs": runs, "next_cursor": next_cursor})

    async def get_run(self, request):
        if (run := self.runs.get(request.match_info["run"])) is None:
            return _error(404, "not_found")
        self.read_arrived.set()
        if self.hold_read is not None:
            await self.hold_read.wait()
        return aiohttp.web.json_response(self._record_of(run))

    def _record_of(self, run):
        fields = {
            "gen": run["gen"],
            "first_seq": run.get("first_seq", 1),
            "head_seq": len(run["events"]),
            "sealed": run["sealed"],
            "created_ts_us": 0,
            "last_event_ts_us": len(run["events"]) * 1_000_000,
            "expires_ts_us": run["retention_s"] and (len(run["events"]) + run["retention_s"]) * 1_000_000,
        }
        if run["sealed"]:
            fields["sealed_seq"] = len(run["events"])
        return {
            **fields,
            "incarnation": run["incarnation"],
            "parent_incarnation": run.get("parent_incarnation"),
            "meta": run.get("meta", {}),
            "parent_run_id": run.get("parent_run_id"),
            "fork_seq": run.get("fork_seq"),
            **{k: run[k] for k in ("meta_version", "annotations_seq") if k in run},
        }

    async def update_metadata(self, request):
        run, body = self.runs.get(request.match_info["run"]), await request.json()
        if run is None:
            return _error(404, "not_found")
        self.patches.append(body)
        if body["op_id"] != run.get("meta_op_id"):
            if body.get("expected_version", run.get("meta_version", 0)) != run.get("meta_version", 0):
                return _error(409, "version_conflict")
            meta = {k: v for k, v in {**run["meta"], **body["meta"]}.items() if v is not None}
            version = run.get("meta_version", 0) + (meta != run["meta"])
            run.update(meta=meta, meta_version=version, meta_op_id=body["op_id"])
        record = self._record_of(run)
        if request.headers["Authorization"].removeprefix("Bearer ") in self.tokens:
            del record["meta"]
        return self._maybe_lose(aiohttp.web.json_response(record))

    async def annotate(self, request):
        run, body = self.runs.get(request.match_info["run"]), await request.json()
        if run is None:
            return _error(404, "not_found")
        notes = run.setdefault("annotations", [])
        grant = self.tokens.get(request.headers["Authorization"].removeprefix("Bearer "))
        note = next((n for n in notes if n["op_id"] == body["op_id"]), None)
        if note is None:
            principal = f"token:{grant['access']}" if grant else "user:us-test"
            seq = len(notes) + 1
            note = {**body, "seq": seq, "ts_us": seq * 1_000_000, "principal": principal}
            notes.append(note)
            run["annotations_seq"] = seq
        elif {k: note[k] for k in body} != body:
            return _error(409, "idempotency_conflict", op_id=body["op_id"], seq=note["seq"])
        elif grant:
            note = {k: v for k, v in note.items() if k != "principal"}
        return self._maybe_lose(aiohttp.web.json_response({**note, "incarnation": run["incarnation"]}))

    async def annotations(self, request):
        """Scans `limit` annotations after `after_seq` and returns those matching, so a filtered page can be short."""
        run = self.runs.get(request.match_info["run"])
        if run is None:
            return _error(404, "not_found")
        q, notes = request.query, run.get("annotations", [])
        after, limit = int(q.get("after_seq", 0)), int(q["limit"])
        page = [
            n for n in notes[after : after + limit] if all(n[k] == q[k] for k in ("target_kind", "target_id") if k in q)
        ]
        more = {"next_after_seq": after + limit} if after + limit < len(notes) else {}
        if (during := self.during_annotation_page) is not None:
            self.during_annotation_page = None
            await during()
        return aiohttp.web.json_response({"annotations": page, **more, "incarnation": run["incarnation"]})

    async def append(self, request):
        self.append_arrived.set()
        if self.append_delay_s:
            await asyncio.sleep(self.append_delay_s)
        if self.hold_appends is not None:
            await self.hold_appends.wait()
        if (run := self.runs.get(request.match_info["run"])) is None:
            return _error(404, "not_found")
        body = await request.json()
        if (request_id := body.get("request_id")) is not None:
            if any("op_id" in ev for ev in body["events"]):
                return _error(400, "invalid_argument")
            body["events"] = [{**ev, "op_id": f"dlog:req:{request_id}:{i}"} for i, ev in enumerate(body["events"])]
            # A repeat must carry the original request's values, no more and no fewer.
            original = [e for e in run["events"] if e["op_id"].rpartition(":")[0] == f"dlog:req:{request_id}"]
            if original and [(e.get("value"), e.get("ref")) for e in original] != [
                (ev.get("value"), ev.get("ref")) for ev in body["events"]
            ]:
                return _error(409, "idempotency_conflict", request_id=request_id, seq=original[0]["seq"])
        if not all(ev["op_id"] for ev in body["events"]):
            return _error(400, "invalid_argument")
        if any(len(json.dumps(ev.get("value"), separators=(",", ":")).encode()) > 64 * 1024 for ev in body["events"]):
            return _error(413, "too_large")
        # A conditional append checks the generation before deduplicating, an unconditional one after.
        conditional = request.path.endswith("/append_if_head")
        if conditional and body["gen"] != run["gen"]:
            return _error(409, "fenced")
        stored = {e["op_id"]: e for e in run["events"]}
        for ev in body["events"]:
            prior = stored.get(ev["op_id"])
            if prior is not None and (prior.get("value"), prior.get("ref")) != (ev.get("value"), ev.get("ref")):
                return _error(409, "idempotency_conflict", op_id=ev["op_id"], seq=prior["seq"])
        if any(ev["op_id"] not in stored for ev in body["events"]):
            if body["gen"] != run["gen"]:
                return _error(409, "fenced")
            if conditional and body["expected_head"] != len(run["events"]):
                return _error(412, "head_mismatch", expected_head=body["expected_head"], head_seq=len(run["events"]))
        results = []
        for ev in body["events"]:
            if (prior := stored.get(ev["op_id"])) is None:
                prior = stored[ev["op_id"]] = {**ev, "seq": len(run["events"]) + 1}
                prior["ts_us"] = prior["seq"] * 1_000_000
                run["events"].append(prior)
                results.append({"seq": prior["seq"], "deduped": False})
            else:
                results.append({"seq": prior["seq"], "deduped": True})
        async with self.changed:
            self.changed.notify_all()
        return self._maybe_lose(aiohttp.web.json_response({"results": results}))

    async def presign_put(self, request):
        body, run_id = await request.json(), f"st-{request.match_info['run']}"
        assert body.keys() in ({"sha256", "size"}, {"size", "part_length", "part_sha256s_base64"})
        if request.match_info["run"] not in self.runs:
            return _error(404, "not_found")
        if body["size"] > self.max_blob_bytes:
            return _error(413, "too_large", message=f"blobs are limited to {self.max_blob_bytes} bytes")
        if digests := body.get("part_sha256s_base64"):
            key = f"{run_id}/{hashlib.sha256(''.join(digests).encode()).hexdigest()}"
            query = f"blob_id={key}&checksum=sha256&X-Amz-SignedHeaders=x-amz-checksum-sha256&signature=fake"
            url = f"{request.url.origin()}/presigned"
            self.completion_headers = {
                "x-amz-checksum-sha256": f"composite-{len(digests)}",
                "x-amz-mp-object-size": str(body["size"]),
            }
            return aiohttp.web.json_response(
                {
                    "ref": f"blob:{key}",
                    "part_urls": [f"{url}/upload?{query}&part_number={n}" for n in range(1, len(digests) + 1)],
                    "completion_url": f"{url}/complete_multipart?{query}",
                    "completion_headers": self.completion_headers,
                }
            )
        checksum = base64.b64encode(bytes.fromhex(body["sha256"])).decode()
        return aiohttp.web.json_response(
            {
                "ref": f"blob:{run_id}/{body['sha256']}",
                "url": f"{request.url.origin()}/presigned/{run_id}/{body['sha256']}?signature=fake",
                "headers": {"content-length": str(body["size"]), "x-amz-checksum-sha256": checksum},
                "expires_at": int(time.time()) + 600,
            }
        )

    async def presign_get(self, request):
        run_id, sha256 = request.match_info["run_id"], request.match_info["sha256"]
        if run_id != f"st-{request.match_info['run']}":
            return _error(403, "forbidden")
        url = f"{request.url.origin()}/presigned/{run_id}/{sha256}?signature=fake"
        return aiohttp.web.json_response({"url": url, "expires_at": int(time.time()) + 600})

    async def put_blob(self, request):
        self.uploading += 1
        self.max_uploading = max(self.max_uploading, self.uploading)
        async with self.changed:
            self.changed.notify_all()
        try:
            if self.hold_uploads is not None:
                await self.hold_uploads.wait()
            data, sha256 = await request.read(), request.match_info["sha256"]
            if self.upload_errors:
                xml = f"<Error><Code>{self.upload_errors.pop(0)}</Code><Message>signature=fake</Message></Error>"
                return aiohttp.web.Response(status=400, text=xml)
            checksum = base64.b64encode(hashlib.sha256(data).digest()).decode()
            if request.headers.get("x-amz-checksum-sha256") != checksum or hashlib.sha256(data).hexdigest() != sha256:
                return aiohttp.web.Response(status=400)
            self.blobs[f"{request.match_info['run_id']}/{sha256}"] = data
            return aiohttp.web.Response()
        finally:
            self.uploading -= 1

    async def store_parts(self, request):
        """Pass parts and completions to the blob server, failing the ones its knobs make fail."""
        headers = request.headers
        if request.method == "PUT":
            part = (request.query["blob_id"], int(request.query["part_number"]))
            attempt = self.part_attempts[part] = self.part_attempts.get(part, 0) + 1
            if attempt <= self.part_failures.get(part[1], 0):
                return aiohttp.web.Response(status=503)
            if status := self.part_status.get(part[1]):
                return aiohttp.web.Response(status=status[0], text=status[1])
            if self.parts_down:
                self.parts_down = self.parts_down if self.parts_down == -1 else self.parts_down - 1
                return aiohttp.web.Response(status=503)
        if request.method == "POST" and any(headers.get(k) != v for k, v in self.completion_headers.items()):
            return aiohttp.web.Response(status=403)
        url = self.blob_host + request.path_qs.removeprefix("/presigned")
        checksum = {"x-amz-checksum-sha256": headers.get("x-amz-checksum-sha256", "")}
        async with (
            aiohttp.ClientSession() as session,
            session.request(request.method, url, data=await request.read(), headers=checksum) as resp,
        ):
            returned = {k: resp.headers[k] for k in ("ETag", "x-amz-checksum-sha256") if k in resp.headers}
            return aiohttp.web.Response(status=resp.status, body=await resp.read(), headers=returned)

    async def get_blob(self, request):
        key = f"{request.match_info['run_id']}/{request.match_info['sha256']}"
        if key not in self.blobs:
            return aiohttp.web.Response(status=404)
        return aiohttp.web.Response(body=self.blobs[key])

    async def acquire(self, request):
        if (run := self.runs.get(request.match_info["run"])) is None:
            return _error(404, "not_found")
        if run["sealed"]:
            return _error(409, "sealed")
        run["gen"] += 1
        gen = run["gen"]
        if (after := self.after_acquire) is not None:
            self.after_acquire = None
            await after()
        headers = {"x-streams-incarnation": run["incarnation"]}
        return self._maybe_lose(aiohttp.web.json_response({"gen": gen}, headers=headers))

    async def seal(self, request):
        run = self.runs[request.match_info["run"]]
        if (await request.json())["gen"] != run["gen"]:
            return _error(409, "fenced")
        if not run["sealed"]:
            seq = len(run["events"]) + 1
            seal = {"op_id": "dlog:seal", "kind": "seal", "value": {"gen": run["gen"]}}
            run["events"].append({**seal, "seq": seq, "ts_us": seq * 1_000_000})
            run["sealed"] = True
        async with self.changed:
            self.changed.notify_all()
        return aiohttp.web.json_response({"sealed_seq": len(run["events"])})

    async def trim(self, request):
        if (run := self.runs.get(request.match_info["run"])) is None:
            return _error(404, "not_found")
        body = await request.json()
        assert body.keys() == {"until_seq"}
        if not 1 <= body["until_seq"] <= len(run["events"]) + 1:
            return _error(400, "invalid_argument")
        run["first_seq"] = max(run.get("first_seq", 1), body["until_seq"])
        return self._maybe_lose(aiohttp.web.json_response({"first_seq": run["first_seq"]}))

    async def events(self, request):
        if (run := self.runs.get(request.match_info["run"])) is None:
            return _error(404, "not_found")
        if request.query.get("follow") == "true" and self.hold_follows is not None and not self.follow_script:
            self.follow_arrived.set()
            await self.hold_follows.wait()
        q, events, floor = request.query, run["events"], run.get("first_seq", 1)
        start = int(q.get("from_seq", 0)) or floor
        if q.get("follow") != "true":
            if start < floor:
                return _error(416, "trimmed", first_seq=floor)
            if q.get("wait") == "true" and start > len(events) and not run["sealed"]:
                self.read_waiting.set()
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(self.wait_timeout_s):
                        async with self.changed:
                            await self.changed.wait_for(lambda: start <= len(events) or run["sealed"])
            stop = start - 1 + int(q["limit"])
            page = events[start - 1 : stop if "to_seq" not in q else min(stop, int(q["to_seq"]))]
            headers = {"x-dlog-head-seq": str(len(events)), "x-dlog-next-seq": str(start + len(page))}
            if self.event_chunk_delay_s:
                resp = aiohttp.web.StreamResponse(headers=headers)
                await resp.prepare(request)
                for e in page:
                    await asyncio.sleep(self.event_chunk_delay_s)
                    await resp.write((json.dumps(e) + "\n").encode())
                await resp.write_eof()
                return resp
            return aiohttp.web.Response(text="".join(json.dumps(e) + "\n" for e in page), headers=headers)
        headers = {"content-type": "text/event-stream"}
        if self.send_first_seq_header:
            headers["x-dlog-first-seq"] = str(floor)
        resp = aiohttp.web.StreamResponse(headers=headers)
        await resp.prepare(request)
        if self.follow_script:
            if status := self.follow_script.pop(0):
                error = {"status": status, "code": "unavailable", "message": "read failed"}
                await resp.write(f"event: error\ndata: {json.dumps(error)}\n\n".encode())
            return resp
        drop_after, self.drop_follow_after = self.drop_follow_after, None
        sent = 0
        while True:
            while start <= len(events):
                if start < (floor := run.get("first_seq", 1)):
                    error = {"status": 416, "code": "trimmed", "message": "trimmed", "first_seq": floor}
                    await resp.write(f"event: error\ndata: {json.dumps(error)}\n\n".encode())
                    return resp
                if sent == drop_after:
                    return resp
                if extra := self.extra_sse_before.get(start):
                    await resp.write(extra)
                await resp.write(f"id: {start}\ndata: {json.dumps(events[start - 1])}\n\n".encode())
                if self.trim_after_follow_entry is not None:
                    run["first_seq"] = max(run.get("first_seq", 1), self.trim_after_follow_entry)
                    self.trim_after_follow_entry = None
                start, sent = start + 1, sent + 1
            if run["sealed"]:
                await resp.write(b"event: sealed\ndata:\n\n")
                return resp
            async with self.changed:
                await self.changed.wait()


@pytest_asyncio.fixture
async def service(monkeypatch, servicer):
    servicer.auth_token = jwt.encode(
        {"exp": int(time.time()) + 3600, "workspace_id": WORKSPACE_ID},
        "a-shared-secret-of-at-least-32-bytes",
        algorithm="HS256",
    )
    fake = FakeStreamsService()
    async with run_temporary_http_server(fake.app) as url:
        monkeypatch.setenv("MODAL_STREAMS_URL", url)
        yield fake


@pytest.mark.asyncio
async def test_from_name_and_append(client, servicer, service, monkeypatch):
    with pytest.raises(NotFoundError):
        await Stream.from_name("missing", client=client).append.aio(1)
    missing = Stream.from_name("missing", client=client)
    assert [e async for e in missing.read.aio(2, end=2)] == []
    creating = Stream.from_name("missing", create_if_missing=True, client=client)
    assert [e async for e in creating.read.aio(2, end=2)] == []
    assert (await missing.info.aio()).last_seq == 0

    stream = Stream.from_name("s", create_if_missing=True, retention=timedelta(days=2), client=client)
    assert await stream.append.aio("a") == AppendResult(seq=1, deduped=False)
    assert service.runs["s"]["retention_s"] == 2 * 86400
    with pytest.raises(InvalidError, match="at least one hour"):
        Stream.from_name("s", create_if_missing=True, retention=timedelta(minutes=59))
    # A second handle finds the stream and writes alongside the first.
    other = Stream.from_name("s", create_if_missing=True, client=client)
    assert await other.append.aio("b") == AppendResult(seq=2, deduped=False)
    assert await stream.append.aio("c") == AppendResult(seq=3, deduped=False)
    # A writer outside this API takes a new generation; the handle picks it up and resends.
    service.runs["s"]["gen"] = 2
    assert await stream.append.aio("d") == AppendResult(seq=4, deduped=False)

    assert {r.headers["x-streams-environment"] for r in service.requests} == {"main"}
    assert {r.headers["Authorization"] for r in service.requests} == {f"Bearer {servicer.auth_token}"}

    with pytest.raises(InvalidError, match="JSON"):
        await stream.append.aio(float("nan"))
    with pytest.raises(InvalidError, match="surrogates"):
        await stream.append.aio("\ud800")
    with pytest.raises(InvalidError, match="Invalid Stream name"):
        Stream.from_name("a.b", client=client)

    # An empty setting means the default service, here pointed at the fake one.
    monkeypatch.setattr("modal._stream.DEFAULT_STREAMS_URL", os.environ["MODAL_STREAMS_URL"])
    monkeypatch.setenv("MODAL_STREAMS_URL", "")
    assert await Stream.from_name("s", client=client).append.aio("e") == AppendResult(seq=5, deduped=False)

    # An inline value holds 64-bit numbers, so one outside that reads back as a float and is refused instead.
    for value in (2**64, -(2**63) - 1, [1, {"n": 2**64}]):
        with pytest.raises(InvalidError, match="64-bit range"):
            await stream.append.aio(value)
    await stream.append_many.aio([-(2**63), 2**64 - 1, True, {2**64: [{"n": -(2**63)}]}])
    read_back = [e.value async for e in stream.read.aio(6)]
    assert read_back == [-(2**63), 2**64 - 1, True, {str(2**64): [{"n": -(2**63)}]}]
    assert type(read_back[0]) is int and type(read_back[2]) is bool

    sent = len(service.requests)
    for url in ("https://streams.example.com", "https://localhost.example.com", "https://127.0.0.1.nip.io"):
        monkeypatch.setenv("MODAL_STREAMS_URL", url)
        with pytest.raises(InvalidError, match="localhost"):
            await Stream.from_name("s", client=client).append.aio("e")
    assert len(service.requests) == sent


@pytest.mark.asyncio
async def test_default_environment_is_per_client(client, servicer, service, credentials):
    tokens: dict[str, str] = {}

    async def environment_auth_token_get(_servicer, stream):
        request = await stream.recv_message()
        claims = {"exp": int(time.time()) + 3600, "environment": request.environment_name}
        token = jwt.encode(claims, "a-shared-secret-of-at-least-32-bytes", "HS256")
        await stream.send_message(api_pb2.EnvironmentAuthTokenGetResponse(token=token))
        tokens[request.environment_name] = token

    with servicer.intercept() as ctx:
        ctx.set_responder("EnvironmentAuthTokenGet", environment_auth_token_get)
        await Stream.from_name("s", create_if_missing=True, client=client).append.aio(1)
        # A second client whose workspace has a different default environment.
        servicer.environments = {"staging": "en-2", **servicer.environments}
        async with Client(servicer.client_addr, api_pb2.CLIENT_TYPE_CLIENT, credentials) as other:
            await Stream.from_name("s", create_if_missing=True, client=other).append.aio(2)
        for r in service.requests:
            assert r.headers["Authorization"] == f"Bearer {tokens[r.headers['x-streams-environment']]}"
    assert [r.headers["x-streams-environment"] for r in service.requests] == ["main"] * 2 + ["staging"] * 3
    assert [r.environment_name for name, r in ctx.calls if name == "EnvironmentAuthTokenGet"] == ["main", "staging"]


@pytest.mark.asyncio
async def test_region(client, servicer, service, monkeypatch):
    west = FakeStreamsService()
    async with run_temporary_http_server(west.app) as west_url:
        east_url = os.environ["MODAL_STREAMS_URL"]
        # Both regional defaults point at a local service, so a request sent to the wrong region is observed.
        monkeypatch.setattr("modal._stream.DEFAULT_STREAMS_US_WEST_URL", west_url)
        monkeypatch.setattr("modal._stream.DEFAULT_STREAMS_URL", east_url)
        monkeypatch.setenv("MODAL_STREAMS_URL", "")

        stream = await Stream.from_name("s", create_if_missing=True, region="us-west", client=client).acquire.aio()
        assert await stream.append.aio("a") == AppendResult(seq=1, deduped=False)
        fork = await stream.fork.aio("f")
        assert await fork.append.aio("b") == AppendResult(seq=2, deduped=False)
        await fork.seal.aio()
        token = await fork.create_token.aio(access="read")
        from_token = Stream.from_token(token.token, name="f", region="us-west")
        unpickled = pickle.loads(pickle.dumps(from_token))
        assert [e.value async for e in unpickled.read.aio(follow=True)] == ["a", "b"]
        assert [i.name for i in await Stream.objects.list.aio(client=client, region="us-west")] == ["f", "s"]
        await Stream.objects.delete.aio("f", region="us-west", client=client)
        assert not service.requests

        monkeypatch.setattr("modal._stream.DEFAULT_STREAMS_US_WEST_URL", "https://streams-west.example.invalid")
        monkeypatch.setenv("MODAL_STREAMS_URL", west_url)
        assert (await Stream.from_name("s", region="us-west", client=client).info.aio()).last_seq == 1

    bad_region = cast(Any, "eu-west")
    for invalid_sync in (
        lambda: Stream.from_name("s", region=bad_region),
        lambda: Stream.from_token("tok", name="s", region=bad_region),
    ):
        with pytest.raises(InvalidError, match="'us-east' or 'us-west'"):
            invalid_sync()
    for invalid_async in (
        lambda: Stream.objects.list.aio(client=client, region=bad_region),
        lambda: Stream.objects.delete.aio("s", region=bad_region, client=client),
    ):
        with pytest.raises(InvalidError, match="'us-east' or 'us-west'"):
            await invalid_async()


@pytest.mark.asyncio
async def test_name_limits(client, service):
    await Stream.from_name("n" * 64, create_if_missing=True, client=client).append.aio(1)
    for name in ["n" * 65, "", "a.b"]:
        with pytest.raises(InvalidError, match="1-64 alphanumeric"):
            Stream.from_name(name)


@pytest.mark.asyncio
async def test_append_many_dedupe(client, service):
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    assert await stream.append.aio({"n": 1}, idempotency_key="k1") == AppendResult(1, False)
    assert await stream.append.aio({"n": 1}, idempotency_key="k1") == AppendResult(1, True)
    results = await stream.append_many.aio([{"n": 1}, {"n": 2}], idempotency_keys=["k1", "k2"])
    assert results == [AppendResult(1, True), AppendResult(2, False)]

    with pytest.raises(IdempotencyConflict) as exc_info:
        await stream.append_many.aio([{"n": 3}, {"n": 99}], idempotency_keys=["k3", "k2"])
    assert (exc_info.value.idempotency_key, exc_info.value.seq) == ("k2", 2)
    assert len(service.runs["s"]["events"]) == 2
    with pytest.raises(InvalidError, match="distinct"):
        await stream.append_many.aio([{"n": 3}, {"n": 4}], idempotency_keys=["k3", "k3"])
    assert await stream.append_many.aio(v for v in [{"n": 5}]) == [AppendResult(3, False)]

    # One key for a whole call, first sent under a stale lease: a repeat returns its results, and a different
    # number of values conflicts at its first entry without writing.
    service.runs["s"]["gen"] = 2
    values = [{"n": 6}, {"n": 7}]
    for deduped in (False, True):
        results = await stream.append_many.aio(values, idempotency_key="req")
        assert results == [AppendResult(4, deduped), AppendResult(5, deduped)]
    with pytest.raises(IdempotencyConflict) as exc_info:
        await stream.append_many.aio([*values, {"n": 8}], idempotency_key="req")
    assert (exc_info.value.idempotency_key, exc_info.value.seq) == ("req", 4)
    assert len(service.runs["s"]["events"]) == 5
    # Both kinds of key at once, keys of 0 and 258 bytes, and keys of the wrong type raise before any upload.
    large = ["x" * MAX_VALUE_BYTES, "y" * MAX_VALUE_BYTES]
    bad_keys: list[tuple[Any, Any]] = [
        (["k6", "k7"], "req"),
        (None, ""),
        (None, "é" * 129),
        ("ab", None),
        (None, ["a"]),
    ]
    for keys, key in bad_keys:
        with pytest.raises(InvalidError):
            await stream.append_many.aio(large, idempotency_keys=keys, idempotency_key=key)
    assert not service.blobs
    with pytest.raises(InvalidError, match="at least one"):
        await stream.append_many.aio([], idempotency_key="req")
    for single in ("abc", b"abc", bytearray(b"abc"), {"role": "user", "content": "hi"}):
        with pytest.raises(InvalidError, match="iterable of JSON values"):
            await stream.append_many.aio(single)
    assert len(service.runs["s"]["events"]) == 5


@pytest.mark.asyncio
async def test_conditional_append(client, service):
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    # A resend after a lost response, and a retry under a stale generation, return the original result although
    # the stream has moved past 0.
    await stream.info.aio()
    service.lose_write_responses = 1
    assert await stream.append.aio("a", idempotency_key="k1", expected_last_seq=0) == AppendResult(1, True)
    service.runs["s"]["gen"] = 2
    assert await stream.append.aio("a", idempotency_key="k1", expected_last_seq=0) == AppendResult(1, True)
    with pytest.raises(_stream.HeadMismatch):
        await stream.append.aio("b", idempotency_key="k2", expected_last_seq=0)
    for keys in ({"idempotency_keys": ["k2", "k3"]}, {"idempotency_key": "req"}):
        with pytest.raises(_stream.HeadMismatch) as exc_info:
            await stream.append_many.aio(["b", "c"], expected_last_seq=0, **keys)
        # The details survive being raised from a Modal Function.
        mismatch = pickle.loads(pickle.dumps(exc_info.value))
        assert (mismatch.expected_last_seq, mismatch.last_seq) == (0, 1)
    results = await stream.append_many.aio(["b", "c"], expected_last_seq=1, idempotency_key="req")
    assert results == [AppendResult(2, False), AppendResult(3, False)]
    service.runs["s"]["gen"] = 3
    with pytest.raises(_stream.HeadMismatch):
        await stream.append.aio("b", idempotency_key="req", expected_last_seq=1)
    with pytest.raises(IdempotencyConflict):
        await stream.append_many.aio(["b"], idempotency_key="req", expected_last_seq=1)
    # It needs real keys, checked before a large value is uploaded.
    for bad_keys in (None, [""]):
        with pytest.raises(InvalidError, match="idempotency keys"):
            await stream.append_many.aio(["x" * MAX_VALUE_BYTES], idempotency_keys=bad_keys, expected_last_seq=3)
    bad_heads: tuple[Any, ...] = (-1, True, 0.0, "0", 2**64)
    for bad_head in bad_heads:
        with pytest.raises(InvalidError, match="expected_last_seq"):
            await stream.append.aio("x" * MAX_VALUE_BYTES, idempotency_key="bad", expected_last_seq=bad_head)
    assert not service.blobs


@pytest.mark.asyncio
async def test_fork(client, service, monkeypatch):
    monkeypatch.setattr("modal._stream.RETRY_MAX_DELAY_S", 0)
    stream = Stream.from_name("s", create_if_missing=True, retention=timedelta(days=3), client=client)
    await stream.append_many.aio(["a", "b", "c"])
    fork = await stream.fork.aio("f", at=2, retention=timedelta(hours=2))
    assert service.runs["f"]["retention_s"] == 7200
    assert await fork.append.aio("x") == AppendResult(seq=3, deduped=False)
    assert [e.value async for e in fork.read.aio()] == ["a", "b", "x"]
    assert [e.value async for e in stream.read.aio()] == ["a", "b", "c"]

    # A fork created by a request whose response was lost is found by the retry.
    service.lose_write_responses = 1
    whole = await stream.fork.aio("g")
    assert service.runs["g"]["retention_s"] == 3 * 86400
    assert [e.value async for e in whole.read.aio()] == ["a", "b", "c"]
    with pytest.raises(AlreadyExistsError):
        await stream.fork.aio("f", at=1)
    with pytest.raises(AlreadyExistsError):
        await whole.fork.aio("f")
    # An older fork of the same parent is not mistaken for one of all its current entries.
    await stream.append.aio("d")
    with pytest.raises(AlreadyExistsError):
        await stream.fork.aio("g")
    service.runs["f"]["parent_incarnation"] = "st-other"
    with pytest.raises(AlreadyExistsError):
        await stream.fork.aio("f", at=2)
    # A fork is bound when created, so it cannot write to a Stream created since under its own name.
    del service.runs["f"]
    await Stream.from_name("f", create_if_missing=True, client=client).append.aio("replacement")
    with pytest.raises(NotFoundError):
        await fork.append.aio("late")
    assert [e["value"] for e in service.runs["f"]["events"]] == ["replacement"]


@pytest.mark.asyncio
async def test_delete(client, servicer, service):
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    await stream.append.aio("a")
    await Stream.objects.delete.aio("s", client=client)
    with pytest.raises(NotFoundError):
        await stream.append.aio("b")
    with pytest.raises(NotFoundError):
        await Stream.objects.delete.aio("s", client=client)
    await Stream.objects.delete.aio("s", allow_missing=True, client=client)

    # A delete is sent once, so a lost response surfaces instead of being resent.
    await Stream.from_name("t", create_if_missing=True, client=client).append.aio("a")
    service.lose_write_responses = 1
    with pytest.raises(ServiceError):
        await Stream.objects.delete.aio("t", client=client)
    assert [r.method for r in service.requests].count("DELETE") == 4

    with servicer.intercept() as ctx:
        ctx.add_response("EnvironmentAuthTokenGet", GRPCError(Status.NOT_FOUND, "environment token refused"))
        with pytest.raises(
            PermissionDeniedError, match="Environment 'typo' does not exist, or you do not have access to it"
        ):
            await Stream.objects.delete.aio("s", allow_missing=True, environment_name="typo", client=client)
    assert [r.method for r in service.requests].count("DELETE") == 4

    async def replace():
        await Stream.objects.delete.aio("u", client=client)
        await Stream.from_name("u", create_if_missing=True, client=client).append.aio("replacement")

    created = Stream.from_name("u", create_if_missing=True, client=client)
    await created.append.aio("first")
    written, inspected, replayed, indexed, followed, trimmed = [Stream.from_name("u", client=client) for _ in range(6)]
    await written.append.aio("second")
    await inspected.info.aio()
    await replayed.read.aio().__anext__()
    await asyncio.to_thread(indexed.__getitem__, 1)
    service.drop_follow_after = 1
    await followed.read.aio(start=1, follow=True).__anext__()
    await trimmed.trim.aio(until=2)
    patched = Stream.from_name("u", client=client)
    await patched.update_metadata.aio({"k": "v"})
    annotated = Stream.from_name("u", client=client)
    await annotated.annotate.aio("ok", True, source="rule", author="r")
    await replace()
    for stale in (created, written, inspected, replayed, indexed, followed, trimmed, patched, annotated):
        with pytest.raises(NotFoundError):
            await stale.append.aio("late")
    assert [e["value"] for e in service.runs["u"]["events"]] == ["replacement"]

    service.lose_write_responses = 1
    service.after_lost_response = replace
    with pytest.raises(NotFoundError):
        await Stream.from_name("u", client=client).annotate.aio("ok", True, source="rule", author="r")
    assert await Stream.from_name("u", client=client).annotations.aio() == []

    service.hold_uploads = asyncio.Event()
    uploading = asyncio.ensure_future(Stream.from_name("u", client=client).append.aio("x" * MAX_VALUE_BYTES))
    async with service.changed:
        await service.changed.wait_for(lambda: service.uploading)
    await replace()
    service.hold_uploads.set()
    with pytest.raises(NotFoundError):
        await uploading

    stream = Stream.from_name("u", client=client)
    service.read_arrived.clear()
    service.hold_read = asyncio.Event()
    reading = asyncio.ensure_future(stream.read.aio(follow=True).__anext__())
    await service.read_arrived.wait()
    await replace()
    started = asyncio.Event()

    async def seal():
        started.set()
        await stream.seal.aio()

    writing = asyncio.create_task(seal())
    await started.wait()
    service.hold_read.set()
    for request in (reading, writing):
        with pytest.raises(NotFoundError):
            await request


@pytest.mark.asyncio
async def test_read_and_info(client, service):
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    await stream.append_many.aio(["a", "b", "c"], idempotency_keys=["k1", "k2", "k3"])

    entries = [e async for e in stream.read.aio()]
    assert [(e.seq, e.idempotency_key, e.kind, e.value) for e in entries] == [
        (1, "k1", "value", "a"),
        (2, "k2", "value", "b"),
        (3, "k3", "value", "c"),
    ]
    assert entries[1].ts == datetime.fromtimestamp(2, tz=UTC)
    assert [e.value async for e in stream.read.aio(3)] == ["c"]
    assert (await asyncio.to_thread(lambda: stream[2])).value == "b"
    for seq in (4, 0):
        with pytest.raises(IndexError):
            await asyncio.to_thread(stream.__getitem__, seq)
    with pytest.raises(TypeError):
        await asyncio.to_thread(stream.__getitem__, slice(1, 2))  # type: ignore[arg-type]

    read_hint = r"stream\.read\(\)"

    def check_sync_iteration():
        with pytest.raises(TypeError, match=read_hint):
            for _ in stream:
                pass
        with pytest.raises(TypeError, match=read_hint):
            _ = "x" in stream

    await asyncio.to_thread(check_sync_iteration)
    with pytest.raises(TypeError, match=read_hint):
        async for _ in stream:
            pass

    epoch = datetime.fromtimestamp(0, tz=UTC)
    assert await stream.info.aio() == StreamInfo("s", 3, False, epoch, epoch + timedelta(seconds=3), None)
    kept = Stream.from_name("kept", create_if_missing=True, retention=timedelta(hours=1), client=client)
    info = await kept.info.aio()
    assert (info.last_seq, info.expires_at) == (0, epoch + timedelta(hours=1))

    service.runs["kept"]["retention_s"] = 10**12
    far_future = datetime.max.replace(tzinfo=UTC)
    assert (await kept.info.aio()).expires_at == far_future
    assert [i.expires_at for i in await Stream.objects.list.aio(prefix="kept", client=client)] == [far_future]
    service.runs["kept"]["retention_s"] = 3600

    with patch.object(service, "_record_of", return_value={"gen": 1}):
        unbound = Stream.from_name("s", client=client)
        writer = unbound.writer()
        await writer.append.aio("late")
        with pytest.raises(VersionError, match="Streams service is too old"):
            await writer.flush.aio(timeout=2)
        with pytest.raises(VersionError):
            await writer.close.aio(timeout=2)
        with pytest.raises(VersionError):
            await unbound.info.aio()

    service.read_arrived.clear()
    service.hold_read = asyncio.Event()
    reading = asyncio.ensure_future(kept.info.aio())
    await service.read_arrived.wait()
    try:
        await asyncio.wait_for(kept.append.aio("concurrent"), 2)
    finally:
        service.hold_read.set()
        await reading


@pytest.mark.asyncio
async def test_bounded_and_waited_reads(client, service, monkeypatch):
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    await stream.append_many.aio(["a", "b", "c"])

    def reads():
        return [dict(r.query) for r in service.requests if r.path.endswith("/events")]

    assert [e.value async for e in stream.read.aio()] == ["a", "b", "c"]
    assert reads() == [{"limit": "1000"}]
    for start, end, limit, values in [
        (1, None, 2, ["a", "b"]),
        (1, 3, None, ["a", "b"]),
        (1, 3, 1, ["a"]),
        (1, 10, 5, ["a", "b", "c"]),
        (2, 2, None, []),
    ]:
        assert [e.value async for e in stream.read.aio(start, end=end, limit=limit)] == values
    assert reads()[1:] == [{"from_seq": "1", "limit": "1000", "to_seq": str(to_seq)} for to_seq in (2, 2, 1, 5)]
    # A bounded follow ends at its bound though the stream is not sealed.
    with patch.object(ClientSessionRegistry.get_session(), "get", side_effect=AssertionError("used shared session")):
        assert [e.value async for e in stream.read.aio(2, limit=2, follow=True)] == ["b", "c"]
    with pytest.raises(InvalidError):
        [e async for e in stream.read.aio(limit=0)]
    with pytest.raises(InvalidError):
        [e async for e in stream.read.aio(wait=True, follow=True)]

    # A waited read sent before the entry it waits for is written gets that entry in the same request.
    del service.requests[:]

    async def waited_read():
        return [e.value async for e in stream.read.aio(4, limit=16, wait=True)]

    session = ClientSessionRegistry.get_session(unbounded=True)
    with patch.object(session, "request", wraps=session.request) as request:
        reader = asyncio.create_task(waited_read())
        await service.read_waiting.wait()
    # Allow for a 30-second server wait plus aiohttp rounding deadlines up to the next second.
    elapsed = 31
    monotonic = time.monotonic
    with patch.object(time, "monotonic", lambda: monotonic() + elapsed):
        await stream.append.aio("d")
        assert await reader == ["d"]
    # Some event loops use a clock independent of time.monotonic for HTTP deadlines.
    timeout = request.call_args.kwargs["timeout"]
    assert timeout.total is None and timeout.connect == _stream.REQUEST_TIMEOUT_S and timeout.sock_read > elapsed
    assert reads() == [{"from_seq": "4", "limit": "1000", "to_seq": "19", "wait": "true"}]
    service.wait_timeout_s = 0
    del service.requests[:]
    assert [e async for e in stream.read.aio(5, wait=True)] == []
    assert reads() == [{"from_seq": "5", "limit": "1000", "wait": "true"}]
    service.wait_timeout_s = None
    service.runs["s"]["events"].append({"op_id": "user-seal", "kind": "seal", "value": "kept", "seq": 5, "ts_us": 5})
    await stream.seal.aio()
    assert [(e.seq, e.value) async for e in stream.read.aio(5, wait=True)] == [(5, "kept")]
    assert [(e.seq, e.kind, e.value) async for e in stream.read.aio(5, wait=True, include_seal=True)] == [
        (5, "seal", "kept"),
        (6, "seal", None),
    ]
    assert (await stream.__getitem__.aio(5)).value == "kept"
    assert (await stream.__getitem__.aio(6)).value is None
    assert [e async for e in stream.read.aio(7, wait=True)] == []

    # A slow read page that keeps delivering chunks past REQUEST_TIMEOUT_S finishes; one silent past it times out.
    monkeypatch.setattr("modal._stream.REQUEST_TIMEOUT_S", 0.5)
    monkeypatch.setattr("modal._stream.RETRY_DEADLINE_S", 0.0)
    service.event_chunk_delay_s = 0.15
    assert [e.value async for e in stream.read.aio(1, limit=4)] == ["a", "b", "c", "d"]
    service.event_chunk_delay_s = 0.65
    with pytest.raises(ServiceError, match="TimeoutError"):
        [e async for e in stream.read.aio(1, limit=4)]
    service.event_chunk_delay_s = 0.0

    monkeypatch.setattr(_stream, "READ_PAGE_SIZE", 1)
    await stream.trim.aio(until=2)
    for wait in (False, True):
        del service.requests[:]
        assert [e.seq async for e in stream.read.aio(limit=2, wait=wait)] == [2, 3]
        assert reads() == [
            {"limit": "1", "wait": "true"} if wait else {"limit": "1"},
            {"limit": "1", "from_seq": "3", "to_seq": "3"},
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["cancel", "unread_error", "read_error"])
async def test_replay_prefetch(monkeypatch, outcome):
    monkeypatch.setattr(_stream, "READ_PAGE_SIZE", 2)
    stream = _stream._Stream.from_token("token", name="s")
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def fetch(method, path, *, params, read_idle_timeout, unbounded):
        if "from_seq" not in params:
            return b'{"seq":1}\n{"seq":2}\n', {"x-dlog-head-seq": "3", "x-dlog-next-seq": "3"}
        assert not started.is_set()
        assert params == {"from_seq": 3, "limit": 2}
        started.set()
        if outcome == "cancel":
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled.set()
                raise
        raise NotFoundError("page two")

    monkeypatch.setattr(stream, "_call", fetch)
    async with contextlib.aclosing(stream.read()) as entries:
        async for entry in entries:
            assert entry.seq == 1
            await asyncio.wait_for(started.wait(), 2)
            break
        if outcome == "read_error":
            assert (await anext(entries)).seq == 2
            with pytest.raises(NotFoundError, match="page two"):
                await anext(entries)
    assert cancelled.is_set() == (outcome == "cancel")


@pytest.mark.asyncio
async def test_list(client, service, monkeypatch):
    assert await Stream.objects.list.aio(client=client) == []
    monkeypatch.setattr("modal._stream.LIST_PAGE_SIZE", 2)
    for name in ["chat-b", "chat-a", "other", "chat-c"]:
        await Stream.from_name(name, create_if_missing=True, client=client).append.aio(name)
    await Stream.from_name("chat-a", client=client).seal.aio()

    infos = await Stream.objects.list.aio(client=client)
    assert [i.name for i in infos] == ["chat-a", "chat-b", "chat-c", "other"]
    epoch = datetime.fromtimestamp(0, tz=UTC)
    assert infos[0] == StreamInfo("chat-a", 2, True, epoch, epoch + timedelta(seconds=2), None)
    assert infos[1] == StreamInfo("chat-b", 1, False, epoch, epoch + timedelta(seconds=1), None)

    listings = [r for r in service.requests if r.method == "GET" and r.path == "/v1/runs"]
    assert [dict(r.query) for r in listings[1:]] == [
        {"limit": "2"},
        {"limit": "2", "cursor": "chat-b"},
    ]
    assert {r.headers["x-streams-environment"] for r in listings} == {"main"}

    start = len(service.requests)
    await Stream.objects.list.aio(created_after=epoch, created_before="1970-01-01T00:00:01Z", client=client)
    bounds = {"created_after_us": "0", "created_before_us": "1000000"}
    assert [dict(r.query) for r in service.requests[start:]] == [
        {"limit": "2", **bounds},
        {"limit": "2", "cursor": "chat-b", **bounds},
    ]
    start = len(service.requests)
    await Stream.objects.list.aio(created_after=datetime(1970, 1, 1, tzinfo=ZoneInfo("UTC")), client=client)
    assert dict(service.requests[start].query) == {"limit": "2", "created_after_us": "0"}
    local = timezone(timedelta(hours=-5))
    monkeypatch.setattr("modal._utils.time_utils.locale_tz", lambda: local)
    await Stream.objects.list.aio(
        created_after=datetime(1970, 1, 1, microsecond=1), created_before="1970-01-02", max_objects=1, client=client
    )
    assert dict(service.requests[-1].query) == {
        "limit": "1",
        "created_after_us": "1",
        "created_before_us": "86400000000",
    }

    assert [i.name for i in await Stream.objects.list.aio(prefix="chat-", client=client)] == [
        "chat-a",
        "chat-b",
        "chat-c",
    ]
    start = len(service.requests)
    assert [i.name for i in await Stream.objects.list.aio(max_objects=2, client=client)] == ["chat-a", "chat-b"]
    assert [r.query.get("cursor") for r in service.requests[start:]] == [None]
    start = len(service.requests)
    assert [i.name for i in await Stream.objects.list.aio(max_objects=3, client=client)] == [
        "chat-a",
        "chat-b",
        "chat-c",
    ]
    assert [r.query.get("cursor") for r in service.requests[start:]] == [None, "chat-b"]
    start = len(service.requests)
    assert await Stream.objects.list.aio(max_objects=0, client=client) == []
    assert len(service.requests) == start
    assert await Stream.objects.list.aio(prefix="none", client=client) == []

    # Short and empty pages still follow next_cursor until it is absent or max_objects is met.
    service.expired_runs = {"chat-a"}
    assert [i.name for i in await Stream.objects.list.aio(client=client)] == ["chat-b", "chat-c", "other"]
    start = len(service.requests)
    assert [i.name for i in await Stream.objects.list.aio(max_objects=2, client=client)] == ["chat-b", "chat-c"]
    assert [r.query.get("cursor") for r in service.requests[start:]] == [None, "chat-b"]
    service.expired_runs = {"chat-a", "chat-b"}
    assert [i.name for i in await Stream.objects.list.aio(client=client)] == ["chat-c", "other"]
    service.expired_runs.clear()

    dev_start = len(service.requests)
    dev_infos = await Stream.objects.list.aio(environment_name="dev", client=client)
    await Stream.from_name(dev_infos[0].name, environment_name="dev", client=client).info.aio()
    assert {r.headers["x-streams-environment"] for r in service.requests[dev_start:]} == {"dev"}

    sent = len(service.requests)
    with pytest.raises(InvalidError, match="created_before.*UTC"):
        await Stream.objects.list.aio(created_before="1970-01-01T01:00:01+01:00", client=client)
    with pytest.raises(InvalidError, match="created_after.*UTC"):
        await Stream.objects.list.aio(created_after=epoch.astimezone(local), client=client)
    with pytest.raises(InvalidError, match="negative"):
        await Stream.objects.list.aio(max_objects=-1, client=client)
    with pytest.raises(InvalidError, match="prefix"):
        await Stream.objects.list.aio(prefix="a.b", client=client)
    assert len(service.requests) == sent


@pytest.mark.asyncio
async def test_metadata(client, service):
    history = {"chat": "1", "kind": "history"}
    stream = Stream.from_name("chat-1-history", create_if_missing=True, metadata=history, client=client)
    info = await stream.info.aio()
    assert info.metadata == history
    assert len({info, await stream.info.aio()}) == 1
    # Metadata is recorded only by the call that creates the stream.
    again = Stream.from_name("chat-1-history", create_if_missing=True, metadata={"chat": "2"}, client=client)
    assert (await again.info.aio()).metadata == history
    turns = {"chat": "1", "kind": "turns"}
    await Stream.from_name("chat-1-turns", create_if_missing=True, metadata=turns, client=client).append.aio(1)
    plain = Stream.from_name("plain", create_if_missing=True, client=client)
    assert (await plain.info.aio()).metadata == {}
    service.runs["plain"]["meta"] = ["chat", "c1"]
    listed = await Stream.objects.list.aio(client=client)
    assert {i.name: i.metadata for i in listed} == {"chat-1-history": history, "chat-1-turns": turns, "plain": {}}
    assert (await plain.info.aio()).metadata == {}
    # A token that creates its stream records the handle's metadata too.
    minted = Stream.from_name("chat-2-history", metadata={"chat": "2"}, client=client)
    await minted.create_token.aio(create_if_missing=True)
    assert (await Stream.from_name("chat-2-history", client=client).info.aio()).metadata == {"chat": "2"}
    await Stream.objects.delete.aio("chat-2-history", client=client)
    await Stream.from_name("chat-2-history", create_if_missing=True, client=client).info.aio()
    with pytest.raises(NotFoundError):
        await minted.append.aio("late")
    at_limit = {"k": "x" * (4096 - len('{"k":""}'))}
    at_limit_stream = Stream.from_name("at-limit", create_if_missing=True, metadata=at_limit, client=client)
    assert (await at_limit_stream.info.aio()).metadata == at_limit
    invalid_metadata: list[Any] = [{"chat": 1}, {"chat": None}, {"": "1"}, {"k": at_limit["k"] + "x"}, {"k": "\ud800"}]
    sent = len(service.requests)
    for invalid in invalid_metadata:
        with pytest.raises(InvalidError, match="metadata"):
            Stream.from_name("s", metadata=invalid, client=client)
        with pytest.raises(InvalidError, match="metadata"):
            await Stream.objects.list.aio(metadata=invalid, client=client)
    assert len(service.requests) == sent

    listed = await Stream.objects.list.aio(metadata={"chat": "1"}, client=client)
    assert [(i.name, i.metadata) for i in listed] == [("chat-1-history", history), ("chat-1-turns", turns)]
    assert [i.name for i in await Stream.objects.list.aio(metadata=turns, client=client)] == ["chat-1-turns"]
    assert dict(service.requests[-1].query) == {"limit": "100", "meta.chat": "1", "meta.kind": "turns"}


@pytest.mark.asyncio
async def test_update_metadata(client, service):
    stream = Stream.from_name("s", create_if_missing=True, metadata={"a": "1", "b": "2"}, client=client)
    await stream.append.aio("created")
    info = await stream.update_metadata.aio({"b": None, "c": "3"})
    assert (info.metadata, info.meta_version) == ({"a": "1", "c": "3"}, 1)
    with pytest.raises(ConflictError) as stale:
        await stream.update_metadata.aio({"a": "x"}, expected_version=0)
    assert type(stale.value) is ConflictError
    service.lose_write_responses = 1
    del service.patches[:]
    info = await stream.update_metadata.aio({"a": "x"}, expected_version=1)
    assert (info.metadata, info.meta_version) == ({"a": "x", "c": "3"}, 2)
    # Resending an unconditional change after its op_id expires could overwrite a later change.
    service.lose_write_responses = 1
    with pytest.raises(ServiceError):
        await stream.update_metadata.aio({"a": "y"})
    assert [p.get("expected_version") for p in service.patches] == [1, 1, None]
    info = await stream.update_metadata.aio({"a": None, "c": None, "k": "x" * 4088}, expected_version=3)
    assert info.metadata == {"k": "x" * 4088}
    for invalid in [None, {"": None}, {"a": 1}]:
        with pytest.raises(InvalidError, match="or None"):
            await stream.update_metadata.aio(cast(Any, invalid))

    late = Stream.from_name("late", create_if_missing=True, client=client)
    with pytest.raises(NotFoundError):
        await late.update_metadata.aio({"k": "v"})
    with pytest.raises(NotFoundError):
        await late.annotate.aio("ok", True, source="rule", author="r")
    with pytest.raises(NotFoundError):
        await late.annotations.aio()
    assert "late" not in service.runs
    await Stream.from_name("late", create_if_missing=True, client=client).create_token.aio(access="write_metadata")
    sent = len(service.requests)
    assert (await late.update_metadata.aio({"k": "v"})).metadata == {"k": "v"}
    assert (await late.info.aio()).meta_version == 1
    assert not any(r.method == "POST" and r.path == "/v1/runs" for r in service.requests[sent:])


@pytest.mark.asyncio
async def test_annotations(client, service, monkeypatch):
    name = "annotations"
    stream = Stream.from_name(name, create_if_missing=True, client=client)
    token = await stream.create_token.aio()
    writer = Stream.from_token(token.token, name=name)
    await writer.seal.aio()
    with pytest.raises(PermissionDeniedError):
        await writer.annotations.aio()
    judge: dict[str, Any] = {"source": "judge", "author": "judge-v1", "idempotency_key": "j1"}
    verdict = await stream.annotate.aio("helpful", {"score": 1}, **judge)
    at_1s = datetime.fromtimestamp(1, tz=UTC)
    assert verdict == Annotation(
        1, "helpful", {"score": 1}, "judge", "judge-v1", "conversation", None, "j1", at_1s, "user:us-test"
    )
    assert await stream.annotate.aio("helpful", {"score": 1}, **judge) == verdict
    with pytest.raises(IdempotencyConflict):
        await stream.annotate.aio("helpful", {"score": 0}, **judge)
    note = OrderedDict(tags=["clear"])

    async def edit_note():
        note["tags"].append("edited")

    service.lose_write_responses, service.after_lost_response = 1, edit_note
    clear = await stream.annotate.aio("clear", note, source="human", author="a", target_kind="turn", target_id="t1")
    assert (clear.value, note["tags"]) == ({"tags": ["clear"]}, ["clear", "edited"])
    await stream.annotate.aio("slow", True, source="rule", author="latency", target_kind="span", target_id="s1")
    assert (await stream.info.aio()).annotations_seq == 3

    monkeypatch.setattr("modal._stream.READ_PAGE_SIZE", 2)
    assert [a.seq for a in await stream.annotations.aio()] == [1, 2, 3]
    assert [a.seq for a in await stream.annotations.aio(after_seq=1, limit=1)] == [2]
    assert [a.seq for a in await stream.annotations.aio(limit=2)] == [1, 2]
    start = len(service.requests)
    assert [a.name for a in await stream.annotations.aio(target_kind="span", target_id="s1")] == ["slow"]
    # The first page matches nothing, and listing still follows its cursor.
    assert [dict(r.query) for r in service.requests[start:]] == [
        {"limit": "2", "target_kind": "span", "target_id": "s1"},
        {"limit": "2", "target_kind": "span", "target_id": "s1", "after_seq": "2"},
    ]
    # A filtered listing asks for full pages however few matches remain, so a late match is found in one
    # request instead of one per annotation examined.
    monkeypatch.setattr("modal._stream.READ_PAGE_SIZE", 1000)
    await stream.annotate.aio("slow", False, source="rule", author="latency", target_kind="span", target_id="s2")
    start = len(service.requests)
    assert [a.seq for a in await stream.annotations.aio(target_kind="span", limit=1)] == [3]
    assert [dict(r.query) for r in service.requests[start:]] == [{"limit": "1000", "target_kind": "span"}]

    sent = len(service.requests)
    assert await Stream.from_name("missing", client=client).annotations.aio(limit=0) == []
    for value in (float("nan"), object()):
        with pytest.raises(InvalidError, match="JSON"):
            await stream.annotate.aio("score", value, source="rule", author="r")
    with pytest.raises(InvalidError, match="target_kind"):
        await stream.annotate.aio("n", 1, source="human", author="a", target_id="t1")
    with pytest.raises(InvalidError, match="non-empty"):
        await stream.annotations.aio(target_kind="turn", target_id="", limit=0)
    assert len(service.requests) == sent

    async def replace():
        await Stream.objects.delete.aio(name, client=client)
        await Stream.from_name(name, create_if_missing=True, client=client).seal.aio()

    monkeypatch.setattr("modal._stream.READ_PAGE_SIZE", 2)
    service.during_annotation_page = replace
    with pytest.raises(NotFoundError):
        await Stream.from_name(name, client=client).annotations.aio(target_kind="span")


@pytest.mark.asyncio
async def test_list_errors_name_no_stream(client, service):
    service.list_status = 403
    with pytest.raises(PermissionDeniedError, match="^Streams: permission_denied$"):
        await Stream.objects.list.aio(client=client)


@pytest.mark.asyncio
async def test_follow_resumes_after_dropped_connection(client, service):
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    await stream.append_many.aio(["a", "b", "c"])
    service.drop_follow_after = 1
    service.extra_sse_before = {2: b'event: notice\ndata: {"info": "ok"}\n\n', 3: b"event: keepalive\ndata: ping\n\n"}

    seen = []
    async for entry in stream.read.aio(2, follow=True):
        seen.append(entry.value)
        if entry.value == "c":
            await stream.append.aio("d")
            await stream.seal.aio()
    assert seen == ["b", "c", "d"]
    follows = [dict(r.query) for r in service.requests if r.query.get("follow") == "true"]
    assert follows == [{"follow": "true", "from_seq": "2"}, {"follow": "true", "from_seq": "3"}]


@pytest.mark.asyncio
async def test_follow_gives_up_on_repeated_errors(client, service, monkeypatch):
    # Each scripted error waits 0.02 s, far inside the 0.5 s deadline, so scheduling delays cannot flake this.
    for name, value in [("RETRY_DEADLINE_S", 0.5), ("RETRY_BASE_DELAY_S", 0.02), ("RETRY_MAX_DELAY_S", 0.02)]:
        monkeypatch.setattr(f"modal._stream.{name}", value)
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    service.follow_script = [503] * 100
    with pytest.raises(ServiceError, match="read failed"):
        async for _ in stream.read.aio(follow=True):
            pass
    assert 1 < 100 - len(service.follow_script) < 100
    # Errors between connections that end cleanly do not add up, though together they outlast the deadline.
    service.follow_script = [503, 503, 0] * 15
    await stream.seal.aio()
    assert [e.kind async for e in stream.read.aio(follow=True, include_seal=True)] == ["seal"]
    service.follow_script = [410]
    with pytest.raises(NotFoundError):
        async for _ in stream.read.aio(follow=True):
            pass


@pytest.mark.asyncio
async def test_unreachable_errors_redact_request_secrets(client, servicer, service, monkeypatch):
    monkeypatch.setattr("modal._stream.RETRY_DEADLINE_S", 0)
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    token = (await stream.create_token.aio()).token
    await Stream.from_token(token, name="s").append.aio("x" * MAX_VALUE_BYTES)
    unreachable = "could not reach the streams service: ClientResponseError"
    service.malformed_path = "/v1/runs/s"
    errors = []
    for request in (Stream.from_token(token, name="s").info.aio(), stream.read.aio(follow=True).__anext__()):
        with pytest.raises(ServiceError, match=unreachable) as info:
            await request
        errors.append(info.value)
    token_requests = len(service.requests)
    service.malformed_path = "/presigned/"
    with pytest.raises(ServiceError, match=unreachable) as info:
        await Stream.from_token(token, name="s").read.aio().__anext__()
    assert any(r.path.startswith("/presigned/") for r in service.requests[token_requests:])
    errors.append(info.value)
    service.malformed_path, service.presigned_status = "", 403
    with pytest.raises(PermissionDeniedError) as denied:
        await Stream.from_token(token, name="s").read.aio().__anext__()
    service.presigned_status, service.upload_errors = 0, ["InvalidDigest"]
    with pytest.raises(InvalidError, match="InvalidDigest") as refused:
        await Stream.from_token(token, name="s").append.aio("y" * MAX_VALUE_BYTES)
    for exc in (*errors, denied.value, refused.value):
        assert exc.__cause__ is None
        report = "".join(traceback.format_exception(exc))
        assert not any(s in report for s in (token, servicer.auth_token, "Authorization", "signature=fake"))


@pytest.mark.asyncio
async def test_trim(client, service):
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    await stream.append_many.aio(["a", "b", "c", "d", "e"])

    async def trim_during_follow(until: int, end: int | None = None) -> None:
        service.follow_arrived, service.hold_follows = asyncio.Event(), asyncio.Event()
        follower = asyncio.ensure_future(stream.read.aio(end=end, follow=True).__anext__())
        try:
            await service.follow_arrived.wait()
            await stream.trim.aio(until=until)
        finally:
            service.hold_follows.set()
            service.hold_follows = None
        with pytest.raises(_stream.StreamTrimmedError) as exc_info:
            await follower
        assert pickle.loads(pickle.dumps(exc_info.value)).first_seq == until

    service.lose_write_responses = 1
    assert await stream.trim.aio(until=3) == 3
    assert await stream.trim.aio(until=2) == 3
    assert (await stream.info.aio()).first_seq == 3
    with pytest.raises(InvalidError):
        await stream.trim.aio(until=0)

    # Reads without `start` begin at the first kept entry and count `limit` from it.
    assert [e.seq async for e in stream.read.aio()] == [3, 4, 5]
    assert [e.seq async for e in stream.read.aio(limit=2)] == [3, 4]
    assert [e.seq async for e in stream.read.aio(limit=1, follow=True)] == [3]
    service.send_first_seq_header = False
    try:
        async with asyncio.timeout(5):
            service.follow_script = [0]
            assert [e.seq async for e in stream.read.aio(limit=1, follow=True)] == [3]
            assert [e.seq async for e in stream.read.aio(end=3, follow=True)] == []
    finally:
        service.send_first_seq_header = True
    for read_trimmed in (
        lambda: stream.read.aio(2).__anext__(),
        lambda: stream.read.aio(0).__anext__(),
        lambda: asyncio.to_thread(stream.__getitem__, 2),
    ):
        with pytest.raises(_stream.StreamTrimmedError) as exc_info:
            await read_trimmed()
        assert exc_info.value.first_seq == 3

    # A follow that loses its connection before its first entry resumes where it began, even without the
    # first-sequence header, so a trim before it reconnects raises with the new first entry.
    for send_header, initial, trimmed_to in ((True, 3, 4), (False, 4, 5)):
        del service.requests[:]
        service.send_first_seq_header = send_header
        service.follow_script = [0]
        try:
            await trim_during_follow(trimmed_to)
        finally:
            service.send_first_seq_header = True
        follows = [dict(r.query) for r in service.requests if r.query.get("follow") == "true"]
        assert follows == [{"follow": "true", "from_seq": str(initial)}] * 2

    # On a stream trimmed to its end, a follow bounded below the first kept entry ends at once, and a waited
    # read without `start` gets the next entry in one request.
    await stream.trim.aio(until=6)
    assert [e async for e in stream.read.aio(end=3, follow=True)] == []
    del service.requests[:]
    reader = asyncio.ensure_future(stream.read.aio(limit=1, wait=True).__anext__())
    await service.read_waiting.wait()
    await stream.append.aio("f")
    assert (await reader).seq == 6
    assert [dict(r.query) for r in service.requests if r.method == "GET"] == [{"limit": "1", "wait": "true"}]

    # A trim after a headerless follow starts neither silently drops queued entries nor hides a trim error.
    await stream.append_many.aio(["g", "h"])
    service.send_first_seq_header = False
    try:
        async with asyncio.timeout(5):
            service.trim_after_follow_entry = 7
            assert [e.seq async for e in stream.read.aio(end=7, follow=True)] == [6]
            service.trim_after_follow_entry = 8
            assert [e.seq async for e in stream.read.aio(limit=1, follow=True)] == [7]
            await trim_during_follow(9, end=9)
    finally:
        service.send_first_seq_header = True
        service.trim_after_follow_entry = None
        # Wakes the fake's handlers for the follows above that stopped early, which the test server waits for on exit.
        await stream.seal.aio()


@pytest.mark.asyncio
async def test_writer_reports_written_and_rejected(client, service):
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    await stream.append.aio("taken", idempotency_key="dup")
    written: list[tuple[str, AppendResult]] = []
    rejected: list[_stream.Rejected] = []

    def on_reject(r: _stream.Rejected):
        rejected.append(r)
        return None if r.key == "k3" else (f"gap-{r.key}", r.reason * 100)

    limit = 5 * (_stream.WRITER_ENTRY_OVERHEAD_BYTES + 5)
    async with stream.writer(
        max_pending_bytes=limit, on_written=lambda k, r: written.append((k, r)), on_reject=on_reject
    ) as w:
        await w.append.aio("a", idempotency_key="k1")
        await w.flush.aio()
        service.hold_appends, service.append_arrived = asyncio.Event(), asyncio.Event()
        await w.append.aio("b", idempotency_key="k2")
        await service.append_arrived.wait()
        for key, value in [("k3", "c"), ("dup", "other"), ("k4", "d"), ("k3", "not c")]:
            await w.append.aio(value, idempotency_key=key)
        service.hold_appends.set()
        await w.flush.aio()
        service.max_blob_bytes = MAX_VALUE_BYTES
        await w.append.aio("x" * MAX_VALUE_BYTES, idempotency_key="big")
        await w.flush.aio()
        await w.append.aio("\ud800", idempotency_key="surrogate")
    keys = ["k1", "k2", "k3", "gap-dup", "k4", "gap-big", "gap-surrogate"]
    assert written == [(key, AppendResult(i, False)) for i, key in enumerate(keys, 2)]
    assert [(r.key, r.reason, r.value[:5]) for r in rejected] == [
        ("dup", "conflict", "other"),
        ("k3", "conflict", "not c"),
        ("big", "too_large", "xxxxx"),
        ("surrogate", "unstorable", "\ud800"),
    ]
    assert isinstance(rejected[0].error, IdempotencyConflict) and rejected[0].error.seq == 1
    values = [e["value"] for e in service.runs["s"]["events"]]
    assert values[3:] == ["c", "conflict" * 100, "d", "too_large" * 100, "unstorable" * 100]
    with pytest.raises(InvalidError, match="closed"):
        await w.append.aio("late")

    writer = stream.writer()
    with pytest.raises(InvalidError):
        await writer.append.aio("\ud800")
    await writer.append.aio("other", idempotency_key="dup")
    with pytest.raises(IdempotencyConflict):
        await writer.flush.aio()
    with pytest.raises(IdempotencyConflict):
        await writer.append.aio("next")
    with pytest.raises(IdempotencyConflict):
        await writer.close.aio()

    service.hold_appends, service.append_arrived = asyncio.Event(), asyncio.Event()
    writer = stream.writer(on_reject=Mock(side_effect=TimeoutError("refused")))
    await writer.append.aio("held")
    await asyncio.wait_for(service.append_arrived.wait(), 5)
    for call in (writer.append.aio("\ud800"), writer.flush.aio(timeout=0), writer.close.aio()):
        with pytest.raises(TimeoutError, match="refused"):
            await call
    service.hold_appends.set()

    writer = stream.writer(on_reject=lambda r: (r.key, "another"))
    await writer.append.aio("other", idempotency_key="dup")
    with pytest.raises(InvalidError, match="different idempotency key"):
        await asyncio.wait_for(writer.flush.aio(), 10)

    # An empty key is sent as given, as `Stream.append` sends it.
    with pytest.raises(InvalidError):
        await stream.append.aio("v", idempotency_key="")
    writer = stream.writer()
    await writer.append.aio("v", idempotency_key="")
    with pytest.raises(InvalidError):
        await writer.close.aio()


@pytest.mark.asyncio
async def test_acquire_fences_earlier_exclusive_writers(client, service):
    shared = Stream.from_name("s", create_if_missing=True, client=client)
    first = await shared.acquire.aio()
    assert await first.append.aio("a", idempotency_key="k1") == AppendResult(1, False)
    second = await Stream.from_name("s", client=client).acquire.aio()
    assert await second.append.aio("b") == AppendResult(2, False)
    with pytest.raises(_stream.StreamFencedError, match="stop using this handle"):
        await first.append.aio("c")
    assert await first.append.aio("a", idempotency_key="k1") == AppendResult(1, True)
    writer = first.writer()
    await writer.append.aio("d")
    for refused in (writer.close.aio(), first.seal.aio()):
        with pytest.raises(_stream.StreamFencedError):
            await refused

    # A handle that never acquired keeps writing alongside the latest exclusive writer.
    assert await shared.append.aio("e") == AppendResult(3, False)
    assert await second.append.aio("f") == AppendResult(4, False)
    assert await second.seal.aio() == 5
    with pytest.raises(ConflictError, match="sealed"):
        await shared.acquire.aio()


@pytest.mark.asyncio
async def test_acquire_is_not_resent(client, service):
    stream, bob = Stream.from_name("s", create_if_missing=True, client=client), []
    await stream.info.aio()

    async def bob_acquires(lose_responses: int = 0):
        bob.append(await Stream.from_name("s", client=client).acquire.aio())
        service.lose_write_responses = lose_responses

    # Repeating the lost acquire would take the stream back from Bob.
    service.after_acquire = lambda: bob_acquires(1)
    with pytest.raises(ServiceError, match="unknown whether `acquire` took the stream") as exc:
        await stream.acquire.aio()
    assert "unavailable" not in str(exc.value)
    assert "unavailable" in str(exc.value.__cause__)
    assert await bob[0].append.aio("a") == AppendResult(1, False)

    sandbox_writer = await Stream.from_token((await stream.create_token.aio()).token, name="s").acquire.aio()
    assert await sandbox_writer.append.aio("b") == AppendResult(2, False)
    # An acquire whose response arrives after a second acquire returns its own earlier generation and is fenced.
    service.after_acquire = bob_acquires
    earlier = await stream.acquire.aio()
    assert await bob[1].append.aio("d") == AppendResult(3, False)
    for fenced in (bob[0], earlier):
        with pytest.raises(_stream.StreamFencedError):
            await fenced.append.aio("e")

    async def replace():
        del service.runs["s"]
        await Stream.from_name("s", create_if_missing=True, client=client).append.aio("f")

    service.after_acquire = replace
    source = Stream.from_name("s", client=client)
    delayed = await source.acquire.aio()
    for stale in (source, delayed):
        with pytest.raises(NotFoundError):
            await stale.append.aio("h")
    assert [e["value"] for e in service.runs["s"]["events"]] == ["f"]


@pytest.mark.asyncio
async def test_writer_retries_transient_failures(client, service, monkeypatch):
    monkeypatch.setattr("modal._stream.WRITER_RETRY_MAX_DELAY_S", 0.01)
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    await stream.append.aio("first")
    hashes = Mock(wraps=hashlib)
    monkeypatch.setattr(_stream, "hashlib", hashes)
    service.hold_uploads = asyncio.Event()
    value = "x" * MAX_VALUE_BYTES
    service.failures["POST /v1/runs/s/blobs"] = [413, 503, 503]
    w = stream.writer(on_reject=lambda r: (r.key, value))
    rejected = UploadValue("y" * MAX_VALUE_BYTES)
    ref = weakref.ref(rejected)
    try:
        await asyncio.wait_for(w.append.aio(rejected), 2)
        del rejected
        async with service.changed:
            await asyncio.wait_for(service.changed.wait_for(lambda: service.uploading == 1), 5)
        gc.collect()
        assert ref() is None
        await asyncio.wait_for(w.append.aio("b"), 2)
        assert not await w.flush.aio(timeout=0)
        service.upload_errors = ["RequestTimeout"]
        service.failures["POST /v1/runs/s/append"], service.lose_write_responses = (
            [
                (429, {"error": "too many requests per second"}),
                (503, {"error": "no upstreams available"}),
                500,
                502,
            ],
            1,
        )
    finally:
        service.hold_uploads.set()
    assert await w.flush.aio(timeout=10)
    assert hashes.sha256.call_count == 2
    assert await w.flush.aio(timeout=0)
    assert sum(r.method == "PUT" for r in service.requests) == 2
    assert [e.value async for e in stream.read.aio()] == ["first", value, "b"]
    service.failures["POST /v1/runs/s/append"] = [503] * 10_000
    await w.append.aio("c")
    flushed, unwritten = await asyncio.gather(w.flush.aio(), w.close.aio(timeout=0))
    assert not flushed and unwritten == 1
    assert not await w.flush.aio(timeout=0)
    service.failures.clear()
    assert await w.close.aio(timeout=5) == 1
    assert len(service.runs["s"]["events"]) == 3
    assert _stream._backoff(2_000, 30.0) == 30.0


@pytest.mark.parametrize(
    "method, status, expired",
    [
        ("EnvironmentGetOrCreate", Status.INTERNAL, False),
        ("EnvironmentAuthTokenGet", Status.RESOURCE_EXHAUSTED, False),
        ("EnvironmentAuthTokenGet", Status.INTERNAL, True),
        ("EnvironmentAuthTokenGet", Status.UNAUTHENTICATED, False),
        ("EnvironmentAuthTokenGet", None, False),
    ],
)
@pytest.mark.asyncio
async def test_writer_retries_lookups(client, servicer, service, monkeypatch, method, status, expired):
    w = Stream.from_name("s", create_if_missing=True, client=client).writer()
    manager = cast(_Client, synchronizer._translate_in(client))._environment_auth_token_manager("main")
    if expired:
        manager._token = servicer.auth_token
        manager._set_expiry(0.0)
    with servicer.intercept() as ctx:
        if status is None:
            failures = [StreamTerminatedError(), AttributeError(name="_write_appdata"), servicer.auth_token]
            monkeypatch.setattr(manager, "_fetch", AsyncMock(side_effect=failures))
        else:
            for _ in range(1 if status == Status.UNAUTHENTICATED else DEFAULT_MAX_RETRIES + 1):
                ctx.add_response(method, GRPCError(status, "Modal is failing"))
        await w.append.aio("a")
        if status == Status.UNAUTHENTICATED:
            with pytest.raises(AuthError):
                await w.flush.aio()
            return
        assert await w.close.aio(timeout=10) == 0
    assert [e["value"] for e in service.runs["s"]["events"]] == ["a"]


@pytest.mark.asyncio
async def test_writer_waits_while_full(client, service):
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    service.hold_appends = asyncio.Event()
    async with stream.writer(max_pending_bytes=1) as w:
        await w.append.aio("a")
        await service.append_arrived.wait()
        second = asyncio.ensure_future(w.append.aio("b"))
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(second), 0.2)
        service.hold_appends.set()
        await second
    assert [e["value"] for e in service.runs["s"]["events"]] == ["a", "b"]


@pytest.mark.asyncio
async def test_writer_drops_when_full(client, service):
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    dropped: list[tuple[str, object]] = []
    service.hold_appends = asyncio.Event()
    w = stream.writer(
        max_pending_bytes=2 * _stream.WRITER_ENTRY_OVERHEAD_BYTES + 20,
        overflow="drop",
        on_drop=lambda *d: dropped.append(d),
    )
    assert await w.append.aio("a", idempotency_key="a")
    await asyncio.wait_for(service.append_arrived.wait(), 5)
    value = OrderedDict(n=1)
    assert w.append_nowait(value, idempotency_key="v")
    value["n"] = 2
    assert not await w.append.aio("b", idempotency_key="b")
    results = await asyncio.gather(*(asyncio.to_thread(w.append_nowait, i, idempotency_key=str(i)) for i in range(8)))
    assert not any(results)
    big = "x" * MAX_VALUE_BYTES
    assert not await w.append.aio(big, idempotency_key="big-drop")
    assert not any(r.path.endswith("/blobs") for r in service.requests)
    assert w.dropped == len(dropped) == 10
    assert sorted(dropped) == [(str(i), i) for i in range(8)] + [("b", "b"), ("big-drop", big)]
    with pytest.raises(InvalidError, match="append_nowait"):
        w.append_nowait(big)
    service.hold_appends.set()
    assert await w.flush.aio(timeout=5)
    assert await w.append.aio(big, idempotency_key="big-ok")
    assert await w.flush.aio(timeout=5)
    service.append_arrived.clear()
    service.hold_appends = asyncio.Event()
    try:
        assert await asyncio.to_thread(w.append_nowait, "d")
        await asyncio.wait_for(service.append_arrived.wait(), 5)
        assert w.append_nowait("e")
    finally:
        service.hold_appends.set()
    assert await w.close.aio() == 0
    assert [e.value async for e in stream.read.aio()] == ["a", {"n": 1}, big, "d", "e"]

    rejected: list[_stream.Rejected] = []

    def replace(r: _stream.Rejected):
        rejected.append(r)
        record = OrderedDict(status="ok")
        vars(record)["lock"] = threading.Lock()
        return f"fixed-{r.key}", record

    class ChangingRecord(dict):
        def items(self):
            current = self.copy()
            self["n"] = big
            return current.items()

    class InvalidRecord(dict):
        def items(self):
            raise ValueError("invalid record")

    async with stream.writer(on_reject=replace) as w:
        cycle: OrderedDict[str, Any] = OrderedDict()
        cycle["self"] = cycle
        for invalid in (object(), big, cycle, InvalidRecord(n=1), {1: 2**64}):
            with pytest.raises(InvalidError):
                w.append_nowait(invalid)
        assert await w.append.aio(InvalidRecord(n=1), idempotency_key="invalid")
        assert w.append_nowait(ChangingRecord(n=1))
        original = OrderedDict({1: ["inline"]})
        assert w.append_nowait(original, idempotency_key="v")
        original[1].clear()
        await w.append.aio({1: big}, idempotency_key="big-ok")
        await w.append.aio("after")
    assert [(r.reason, r.value) for r in rejected] == [
        ("unstorable", {"n": 1}),
        ("conflict", {1: ["inline"]}),
        ("conflict", {1: big}),
    ]
    stored = [e["value"] for e in service.runs["s"]["events"][-5:]]
    assert stored == [{"status": "ok"}, {"n": 1}, {"status": "ok"}, {"status": "ok"}, "after"]

    w = stream.writer(max_pending_bytes=1)
    service.hold_appends = asyncio.Event()
    assert w.append_nowait("e")
    with pytest.raises(asyncio.QueueFull):
        w.append_nowait("f")
    service.hold_appends.set()
    assert await w.close.aio() == 0


@pytest.mark.asyncio
async def test_writer_releases_discarded_uploads(client, service):
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    w = stream.writer(overflow="drop", on_reject=lambda r: None)
    service.hold_appends = asyncio.Event()
    try:
        assert w.append_nowait("held")
        await asyncio.wait_for(service.append_arrived.wait(), 5)
        assert w.append_nowait("bad", idempotency_key="")
        uploads = [UploadValue(c * MAX_VALUE_BYTES) for c in "ab"]
        refs = [weakref.ref(value) for value in uploads]
        for value in uploads:
            assert await w.append.aio(value)
        del value, uploads
    finally:
        service.hold_appends.set()
    with pytest.raises(InvalidError, match="invalid_argument"):
        await w.close.aio()
    gc.collect()
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("error", ["closed", "invalid_argument"])
@pytest.mark.asyncio
async def test_writer_stops_during_threaded_append(client, service, error):
    entered, release = threading.Event(), threading.Event()

    class PausedValue(dict):
        def items(self):
            entered.set()
            assert release.wait(5)
            return super().items()

    w = Stream.from_name("s", create_if_missing=True, client=client).writer(overflow="drop")
    pending = asyncio.create_task(asyncio.to_thread(w.append_nowait, PausedValue(n=1)))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        if error == "closed":
            assert await w.close.aio() == 0
        else:
            await w.append.aio("bad", idempotency_key="")
            with pytest.raises(InvalidError, match=error):
                await asyncio.wait_for(w.flush.aio(), 5)
    finally:
        release.set()
    with pytest.raises(InvalidError, match=error):
        await pending
    with pytest.raises(InvalidError, match=error):
        w.append_nowait(object())
    assert w.dropped == 0


@pytest.mark.asyncio
async def test_writer_sync_append_from_threads(client, service):
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    w = stream.writer(max_pending_bytes=20 * _stream.WRITER_ENTRY_OVERHEAD_BYTES)

    def produce(i: int) -> None:
        for n in range(50):
            w.append(f"{i}-{n}")

    await asyncio.gather(*(asyncio.to_thread(produce, i) for i in range(4)))
    await w.close.aio()
    written = [e["value"] for e in service.runs["s"]["events"]]
    assert len(written) == 200
    for i in range(4):
        assert [v for v in written if v.startswith(f"{i}-")] == [f"{i}-{n}" for n in range(50)]


@pytest.mark.asyncio
async def test_writer_close_again_after_a_cancelled_close(client, service):
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    service.hold_appends = asyncio.Event()
    w = stream.writer()
    await w.append.aio("a")
    await service.append_arrived.wait()
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(w.close.aio(), 0.2)
    service.hold_appends.set()
    await asyncio.wait_for(w.close.aio(), 10)
    assert [e["value"] for e in service.runs["s"]["events"]] == ["a"]


@pytest.mark.asyncio
async def test_writer_close_rejects_waiting_append(client, service):
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    service.hold_appends = asyncio.Event()
    w = stream.writer(max_pending_bytes=1)
    await w.append.aio("a")
    await service.append_arrived.wait()
    waiting = asyncio.ensure_future(w.append.aio("b"))
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(asyncio.shield(waiting), 0.2)
    closing = asyncio.ensure_future(w.close.aio())
    try:
        with pytest.raises(InvalidError, match="closed"):
            await asyncio.wait_for(waiting, 5)
        with pytest.raises(InvalidError, match="closed"):
            await asyncio.to_thread(w.append_nowait, "after-close")
        assert not closing.done()
    finally:
        service.hold_appends.set()
    await closing
    assert [e["value"] for e in service.runs["s"]["events"]] == ["a"]


@pytest.mark.asyncio
async def test_exit_warning_counts_only_unconfirmed_values(client, service, caplog, monkeypatch):
    monkeypatch.setattr(_stream, "WRITER_EXIT_TIMEOUT_S", 1.0)
    service.append_delay_s = 0.1
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    # The service answers the first request during exit and none after it.
    w = stream.writer(on_written=lambda key, result: setattr(service, "hold_appends", asyncio.Event()))
    await w.append.aio("a")
    await service.append_arrived.wait()
    await w.append.aio("b")
    await w.append.aio("c")
    with caplog.at_level(logging.WARNING, logger="modal-client"):
        # Off the test's loop, which must stay free to answer the writer's requests while it drains.
        await asyncio.to_thread(_stream._close_writers_at_exit)
    assert "Stream 's' writer left open at exit with 2 values not confirmed written." in caplog.text
    assert "Use `with stream.writer() as w:`" in caplog.text
    assert [e.value async for e in stream.read.aio()] == ["a"]
    service.hold_appends.set()


EXIT_MAIN_THREAD = """
from modal._stream import Stream
writer = Stream.from_token(TOKEN, name="s").writer()
for i in range(20):
    writer.append_nowait(i)
"""
# The worker's first append comes once the main thread has ended and the values it queued are written.
EXIT_WORKER = """
import concurrent.futures.thread, threading
main_ended = threading.Event()
threading._register_atexit(main_ended.set)
from modal._stream import Stream
writer = Stream.from_token(TOKEN, name="s").writer()
writer.append_nowait(0)
def work():
    main_ended.wait()
    for i in range(1, 20):
        writer.append(i)
"""
# Registered before the thread pool's own hook, this event is set after it, so the worker opens every connection once
# the pool has stopped.
EXIT_FIRST_REQUEST_FROM_WORKER = """
import threading
pool_stopped = threading.Event()
threading._register_atexit(pool_stopped.set)
from modal._stream import Stream
writer = Stream.from_name("s", create_if_missing=True).writer()
def work():
    pool_stopped.wait()
    for i in range(20):
        writer.append(i)
"""
EXIT_FIRST_PLAIN_APPEND_FROM_WORKER = """
import threading
pool_stopped = threading.Event()
threading._register_atexit(pool_stopped.set)
from modal._stream import Stream
stream = Stream.from_name("s", create_if_missing=True)
def work():
    pool_stopped.wait()
    for i in range(20):
        stream.append(i)
"""


@pytest.mark.parametrize(
    "program",
    [
        pytest.param(EXIT_MAIN_THREAD, id="main"),
        pytest.param(EXIT_WORKER + "threading.Thread(target=work).start()", id="thread"),
        pytest.param(EXIT_WORKER + "concurrent.futures.ThreadPoolExecutor().submit(work)", id="pool"),
        pytest.param(EXIT_FIRST_REQUEST_FROM_WORKER + "threading.Thread(target=work).start()", id="first-request"),
        pytest.param(EXIT_FIRST_PLAIN_APPEND_FROM_WORKER + "threading.Thread(target=work).start()", id="plain-append"),
    ],
)
@pytest.mark.asyncio
async def test_exit_writes_values_from_every_thread(client, service, token_env, server_url_env, program):
    token = (await Stream.from_name("s", create_if_missing=True, client=client).create_token.aio()).token
    service.append_delay_s = 0.1
    # Without `aiodns`, resolving `localhost` needs a thread pool that CPython shuts down at exit.
    script = f"import sys\nsys.modules['aiodns'] = None\nTOKEN = {token!r}\n{program}"
    env = dict(os.environ)
    for url in ("MODAL_SERVER_URL", "MODAL_STREAMS_URL"):
        env[url] = env[url].replace("127.0.0.1", "localhost")
    # Off the loop thread so the fake service, on this test's loop, answers the child while it runs.
    child = await asyncio.to_thread(
        subprocess.run, [sys.executable, "-c", script], capture_output=True, text=True, env=env
    )
    assert (child.returncode, child.stderr) == (0, "")
    assert [e["value"] for e in service.runs["s"]["events"]] == list(range(20))


@pytest.mark.asyncio
async def test_access_tokens(client, service, monkeypatch):
    stream = Stream.from_name("s", client=client)
    with pytest.raises(NotFoundError):
        await stream.create_token.aio()
    service.failures["POST /v1/runs/s/tokens"] = [403]
    with pytest.raises(PermissionDeniedError):
        await Stream.from_name("s", create_if_missing=True, client=client).create_token.aio(access="read")
    assert "s" not in service.runs
    service.failures["POST /v1/runs/s/tokens"] = [503]
    write_token = (await stream.create_token.aio(create_if_missing=True, retention=timedelta(hours=2))).token
    assert service.runs["s"]["retention_s"] == 7200
    before = time.time()
    read = await stream.create_token.aio(access="read", ttl=timedelta(minutes=5))
    assert isinstance(read, StreamToken)
    assert read.token not in repr(read)
    assert int(before) + 300 <= read.expires_at.timestamp() <= time.time() + 300
    with pytest.raises(InvalidError, match="between one second and one hour"):
        await stream.create_token.aio(ttl=timedelta(hours=2))
    read_token = read.token

    # Token holders need no Modal credentials.
    async def no_client():
        raise AssertionError("token handles must not create a Modal client")

    monkeypatch.setattr("modal._stream._Client.from_env", no_client)
    writer = Stream.from_token(write_token, name="s")
    assert await writer.append.aio("a") == AppendResult(1, False)
    async with writer.writer() as w:
        await w.append.aio("b")
    reader = Stream.from_token(read_token, name="s")
    assert [e.value async for e in reader.read.aio()] == ["a", "b"]
    with pytest.raises(PermissionDeniedError):
        await reader.append.aio("c")
    with pytest.raises(PermissionDeniedError):
        await Stream.from_token(write_token, name="other").read.aio().__anext__()
    # None selects ambient Modal credentials; reject missing or non-string tokens.
    for token in (None, "", b"token"):
        with pytest.raises(InvalidError, match="non-empty string"):
            Stream.from_token(token, name="s")  # type: ignore[arg-type]
    assert await writer.seal.aio() == 3
    assert [e.seq async for e in reader.read.aio(follow=True)] == [1, 2]

    await stream.trim.aio(until=2)
    tagger = Stream.from_token((await stream.create_token.aio(access="write_metadata")).token, name="s")
    patched = await tagger.update_metadata.aio({"k": "v"})
    assert (patched.meta_version, patched.metadata, patched.first_seq) == (1, {}, 2)
    assert (await stream.info.aio()).metadata == {"k": "v"}
    judge = Stream.from_token((await stream.create_token.aio(access="write_annotations")).token, name="s")
    verdict = await judge.annotate.aio("ok", True, source="rule", author="r")
    assert (verdict.seq, verdict.principal) == (1, "token:write_annotations")
    repeat = await judge.annotate.aio("ok", True, source="rule", author="r", idempotency_key=verdict.idempotency_key)
    assert (repeat.seq, repeat.principal) == (1, None)
    assert await reader.annotations.aio() == [verdict]

    service.tokens[read_token]["expires_at"] = 0
    with pytest.raises(AuthError, match="token_expired"):
        async for _ in reader.read.aio(follow=True):
            pass
    with pytest.raises(InvalidError, match="Modal credentials"):
        await writer.create_token.aio()
    with pytest.raises(InvalidError, match="create_if_missing"):
        await stream.create_token.aio(retention=timedelta(hours=1))
    with pytest.raises(InvalidError):
        await stream.create_token.aio(access=cast(Any, "admin"))


@pytest_asyncio.fixture
async def sandbox(client, servicer):
    app = App()
    async with app.run(client=client):
        yield await Sandbox.create.aio(app=app, include_oidc_identity_token=True, client=client)


@pytest.mark.asyncio
async def test_sandbox_bound_token_refreshes(client, service, sandbox, monkeypatch, tmp_path):
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    bound = await stream.create_token.aio(sandbox=sandbox)
    assert service.tokens[bound.token]["sandbox"] == sandbox.object_id
    identity_file = tmp_path / "identity"
    identity_file.write_text("identity-1\n")
    monkeypatch.setenv("MODAL_IDENTITY_TOKEN_FILE", str(identity_file))
    service.identities = {"identity-1": sandbox.object_id, "identity-2": sandbox.object_id}

    handle = Stream.from_token(bound.token, name="s")
    assert await handle.append.aio("a") == AppendResult(1, False)
    assert service.refreshes == []
    # An expired token is refreshed with the identity token, and the request is resent with the new one.
    service.tokens[bound.token]["expires_at"] = 0
    assert await handle.append.aio("b") == AppendResult(2, False)
    assert service.refreshes == [{"token": bound.token, "identity_token": "identity-1"}]
    current = service.requests[-1].headers["Authorization"].removeprefix("Bearer ")
    assert current != bound.token and service.tokens[current]["sandbox"] == sandbox.object_id

    # The identity token file is reread, since it is rewritten as the identity token renews.
    identity_file.write_text("identity-2")
    service.tokens[current]["expires_at"] = 0
    assert await handle.append.aio("c") == AppendResult(3, False)
    assert service.refreshes[-1] == {"token": current, "identity_token": "identity-2"}

    # So is one that expires under a followed read.
    current = service.requests[-1].headers["Authorization"].removeprefix("Bearer ")
    service.tokens[current]["expires_at"] = 0
    await stream.seal.aio()
    assert [e.seq async for e in handle.read.aio(follow=True)] == [1, 2, 3]
    assert len(service.refreshes) == 3

    # Requests that find the token expired together share one refresh.
    current = service.requests[-1].headers["Authorization"].removeprefix("Bearer ")
    service.tokens[current]["expires_at"] = 0
    service.hold_refreshes, rejected = asyncio.Event(), service.expired_rejections
    reads = [asyncio.ensure_future(handle.read.aio().__anext__()) for _ in range(5)]
    while service.expired_rejections < rejected + 5:
        await asyncio.sleep(0.01)
    service.hold_refreshes.set()
    assert [(await r).seq for r in reads] == [1] * 5
    assert len(service.refreshes) == 4


@pytest.mark.asyncio
async def test_token_refresh_needs_a_bound_token_and_identity(client, service, sandbox, monkeypatch):
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    unbound = (await stream.create_token.aio()).token
    bound = (await stream.create_token.aio(sandbox=sandbox)).token
    service.identities = {"identity": sandbox.object_id}
    for token in (unbound, bound):
        service.tokens[token]["expires_at"] = 0

    # Without an identity token, an expired token raises without a refresh.
    with pytest.raises(AuthError, match="token_expired"):
        await Stream.from_token(bound, name="s").append.aio("a")
    assert service.refreshes == []
    # A refresh the service refuses, for an unbound token or another sandbox's identity, raises the expiry.
    monkeypatch.setenv("MODAL_IDENTITY_TOKEN", "identity")
    with pytest.raises(AuthError, match="token_expired"):
        await Stream.from_token(unbound, name="s").append.aio("a")
    monkeypatch.setenv("MODAL_IDENTITY_TOKEN", "another-sandbox")
    with pytest.raises(AuthError, match="token_expired"):
        await Stream.from_token(bound, name="s").append.aio("a")
    assert len(service.refreshes) == 2
    monkeypatch.setenv("MODAL_IDENTITY_TOKEN", "identity")
    assert await Stream.from_token(bound, name="s").append.aio("a") == AppendResult(1, False)

    monkeypatch.setattr("modal._stream.RETRY_DEADLINE_S", 0)
    service.failures["POST /v1/tokens/refresh"] = [503] * 3
    service.failures["GET /v1/runs/s"] = [503, 401]
    before = len(service.requests)
    async with Stream.from_token(bound, name="s").writer() as w:
        await w.append.aio("x" * MAX_VALUE_BYTES)
        await w.append.aio("b")
    assert sum(r.path == "/v1/tokens/refresh" for r in service.requests[before:]) == 5
    assert service.runs["s"]["events"][-1]["value"] == "b"
    for token in (unbound, bound):
        service.failures["GET /v1/runs/s"] = [401]
        w = Stream.from_token(token, name="s").writer()
        await w.append.aio("refused")
        with pytest.raises(AuthError, match="token_expired"):
            await asyncio.wait_for(w.flush.aio(), 5)
        with pytest.raises(AuthError):
            await w.append.aio("late")


@pytest.mark.asyncio
async def test_large_values_are_uploaded(client, service, monkeypatch):
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    # The largest value an entry holds, and the smallest that is uploaded instead (2 bytes are JSON quotes).
    inline, large = "x" * (MAX_VALUE_BYTES - 2), "y" * (MAX_VALUE_BYTES - 1)
    assert await stream.append_many.aio([inline, large], idempotency_keys=["k1", "k2"]) == [
        AppendResult(1, False),
        AppendResult(2, False),
    ]
    first, second = service.runs["s"]["events"]
    assert first["value"] == inline and "ref" not in first
    sha256 = hashlib.sha256(json.dumps(large).encode()).hexdigest()
    assert second["ref"] == f"blob:st-s/{sha256}" and "value" not in second
    assert json.loads(service.blobs[f"st-s/{sha256}"]) == large
    # Uploads are content-addressed, so a resent value dedupes and a changed one conflicts.
    assert await stream.append.aio(large, idempotency_key="k2") == AppendResult(2, True)
    with pytest.raises(IdempotencyConflict):
        await stream.append.aio(large + "z", idempotency_key="k2")

    token = (await stream.create_token.aio()).token
    handle = Stream.from_token(token, name="s")
    big = {"chunks": ["z" * 1000] * 1000}
    assert await handle.append.aio(big) == AppendResult(3, False)
    assert [e.value async for e in handle.read.aio()] == [inline, large, big]
    assert (await asyncio.to_thread(lambda: handle[2])).value == large
    # A value over 64 KiB travels whole, so an integer too large to inline comes back exactly.
    exact = {"body": "w" * MAX_VALUE_BYTES, "id": 10**30}
    service.upload_errors = ["RequestTimeout"]
    assert await stream.append.aio(exact) == AppendResult(4, False)
    assert [e.value async for e in stream.read.aio(4)] == [exact]
    # Refs other than uploads are left as they are.
    service.runs["s"]["events"].append({"op_id": "k", "kind": "value", "ref": "sha256:" + "0" * 64, "seq": 5})
    await stream.seal.aio()
    assert [e.value async for e in stream.read.aio(follow=True)] == [inline, large, big, exact, None]

    monkeypatch.setattr("modal._stream.MAX_BLOB_BYTES", MAX_VALUE_BYTES * 2)
    with pytest.raises(InvalidError, match=f"limited to {MAX_VALUE_BYTES * 2} bytes"):
        await stream.append.aio("x" * MAX_VALUE_BYTES * 2)
    sent = len(service.requests)
    service.max_blob_bytes = MAX_VALUE_BYTES
    with pytest.raises(InvalidError, match=f"blobs are limited to {MAX_VALUE_BYTES} bytes"):
        await stream.append.aio(large)
    assert len(service.requests) == sent + 1


@pytest.mark.asyncio
async def test_replay_blob_order(client, service, monkeypatch):
    monkeypatch.setattr(_stream, "READ_PAGE_SIZE", 4)
    monkeypatch.setattr(_stream, "READ_BLOB_CONCURRENCY", 2)
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    values = ["a" * MAX_VALUE_BYTES, "inline", "b" * MAX_VALUE_BYTES, "c" * MAX_VALUE_BYTES, "last"]
    await stream.append_many.aio(values)
    first, _, second, third, _ = service.runs["s"]["events"]
    downloaded, second_done = [], asyncio.Event()
    get_blob = _stream._Stream._get_blob

    async def download(self, ref, *, admit):
        if ref == first["ref"]:
            await asyncio.wait_for(second_done.wait(), 2)
        if ref == third["ref"]:
            assert first["ref"] in downloaded
        data = await get_blob(self, ref, admit=admit)
        downloaded.append(ref)
        if ref == second["ref"]:
            second_done.set()
        return data

    with patch.object(_stream._Stream, "_get_blob", download):
        assert [(e.seq, e.value) async for e in stream.read.aio()] == list(enumerate(values, 1))
    assert downloaded == [second["ref"], first["ref"], third["ref"]]

    # The budget holds one blob, so a second waits for the reader to take the first although both may start.
    monkeypatch.setattr(_stream, "READ_BLOB_CONCURRENCY", 4)
    monkeypatch.setattr(_stream, "READ_BLOB_BUDGET_BYTES", 2 * MAX_VALUE_BYTES)
    small, large = "d" * MAX_VALUE_BYTES, "z" * (2 * MAX_VALUE_BYTES)
    await stream.append_many.aio(["inline", small, large])
    refs = [e["ref"] for e in service.runs["s"]["events"][6:8]]
    # The second blob is refused when the first fills the budget, including when sizes are unknown;
    # a retried download replaces its prior charge instead of leaking budget.
    for first_size, second_size, retry_first in (
        (None, None, False),
        (MAX_VALUE_BYTES, 2 * MAX_VALUE_BYTES, False),
        (MAX_VALUE_BYTES, MAX_VALUE_BYTES, True),
    ):
        admitted, refused, retried = [], asyncio.Event(), False

        async def gated(self, ref, *, admit):
            async def gate(size):
                nonlocal retried
                charged = first_size if ref == refs[0] else second_size
                if retry_first and ref == refs[0] and not retried:
                    retried = True
                    assert await admit(charged)
                if await admit(charged):
                    admitted.append(ref)
                    return True
                refused.set()
                return False

            return await get_blob(self, ref, admit=gate)

        async with contextlib.aclosing(stream.read.aio(6)) as entries:
            with patch.object(_stream._Stream, "_get_blob", gated):
                # The reader stops on the inline entry, so the first blob stays charged while the second asks.
                assert (await anext(entries)).value == "inline"
                if retry_first:
                    async with asyncio.timeout(2):
                        while len(admitted) < 2:
                            await asyncio.sleep(0)
                    assert not refused.is_set()
                else:
                    async with asyncio.timeout(2):
                        while not refused.is_set():
                            await asyncio.sleep(0)
                    assert len(admitted) == 1
                assert [e.value async for e in entries] == [small, large]
        assert set(admitted) == set(refs)

    # A value larger than the whole budget still downloads when it is the entry due.
    monkeypatch.setattr(_stream, "READ_BLOB_BUDGET_BYTES", 1000)
    assert [e.value async for e in stream.read.aio(8)] == [large]

    del service.blobs[second["ref"].removeprefix("blob:")]
    async with contextlib.aclosing(stream.read.aio()) as entries:
        assert (await anext(entries)).value == values[0]
        assert (await anext(entries)).value == "inline"
        with pytest.raises(NotFoundError):
            await anext(entries)


@pytest.mark.asyncio
async def test_writer_uploads_large_values_in_order(client, service, monkeypatch):
    monkeypatch.setattr("modal._stream.MAX_CONCURRENT_UPLOADS", 2)
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    values = [f"{n}" * MAX_VALUE_BYTES for n in range(5)]
    service.hold_uploads = asyncio.Event()
    extending = asyncio.ensure_future(stream.append_many.aio(values))
    async with service.changed:
        await service.changed.wait_for(lambda: service.uploading == 2)
    service.hold_uploads.set()
    await extending
    assert service.max_uploading == 2

    async with stream.writer() as w:
        await w.append.aio("small")
        await w.append.aio(values[0] + "!")
        await w.append.aio("last")
    events = service.runs["s"]["events"]
    assert [e.get("value") for e in events[5:]] == ["small", None, "last"]
    assert [e.value async for e in stream.read.aio(6)] == ["small", values[0] + "!", "last"]

    service.max_blob_bytes = MAX_VALUE_BYTES
    w = stream.writer(on_reject=lambda r: ("still-too-large", values[2]))
    await w.append.aio(values[1])
    with pytest.raises(InvalidError, match=f"blobs are limited to {MAX_VALUE_BYTES} bytes"):
        await asyncio.wait_for(w.flush.aio(), 5)


@pytest.mark.asyncio
async def test_uploads_hold_a_bounded_number_of_bytes(client, service, monkeypatch):
    # Two values just over the inline limit fill the budget, so a third waits although four uploads may run.
    monkeypatch.setattr("modal._stream.UPLOAD_BUDGET_BYTES", 2 * MAX_VALUE_BYTES)
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    values = [f"{n}" * MAX_VALUE_BYTES for n in range(4)]
    service.hold_uploads = asyncio.Event()
    extending = asyncio.ensure_future(stream.append_many.aio(values))
    async with service.changed:
        await service.changed.wait_for(lambda: service.uploading == 2)
    service.hold_uploads.set()
    await extending
    assert service.max_uploading == 2

    # A value larger than the whole budget still uploads.
    monkeypatch.setattr("modal._stream.UPLOAD_BUDGET_BYTES", 1000)
    large = "z" * (2 * MAX_VALUE_BYTES)
    assert await stream.append.aio(large) == AppendResult(5, False)
    assert (await asyncio.to_thread(stream.__getitem__, 5)).value == large


async def part_upload(client, service, blob_server, monkeypatch):
    limit = 2 * MAX_VALUE_BYTES
    monkeypatch.setattr(_stream, "MAX_SINGLE_PART_BYTES", limit)
    monkeypatch.setattr(_stream, "UPLOAD_PART_BYTES", MAX_VALUE_BYTES)
    # Each part in flight is charged four chunks, so this budget admits two parts of a value at a time.
    monkeypatch.setattr(_stream, "UPLOAD_PARTS_BUDGET_BYTES", 2 * 4 * blob_utils.DEFAULT_SEGMENT_CHUNK_SIZE)
    sleep = asyncio.sleep
    # Retries wait at most 30 s; longer sleeps park background tasks, which must keep waiting.
    monkeypatch.setattr(asyncio, "sleep", lambda delay, *args, **kw: sleep(0 if delay <= 30 else delay, *args, **kw))
    service.blob_host, service.blobs, *_ = blob_server
    return Stream.from_name("s", create_if_missing=True, client=client), limit


@pytest.mark.asyncio
async def test_values_over_the_part_limit_upload_in_parts(client, service, blob_server, monkeypatch):
    stream, limit = await part_upload(client, service, blob_server, monkeypatch)
    service.part_failures[2] = 1
    in_flight = most_in_flight = 0

    async def counted(*args, upload=blob_utils._upload_to_s3_url, **kwargs):
        nonlocal in_flight, most_in_flight
        in_flight += 1
        most_in_flight = max(most_in_flight, in_flight)
        etag = await upload(*args, **kwargs)
        in_flight -= 1
        return etag

    monkeypatch.setattr(blob_utils, "_upload_to_s3_url", counted)
    # A value of exactly the limit (2 bytes are JSON quotes) uploads whole. One byte more uploads in three parts and
    # a larger value in nine, two at a time, and the second part of each fails once.
    whole, split, wide = "x" * (limit - 2), os.urandom(limit).hex()[: limit - 1], os.urandom(2 * limit).hex()
    await stream.append.aio(whole)
    await asyncio.to_thread(stream.append, split)
    await stream.append.aio(wide)
    presigned = [await r.json() for r in service.requests if r.path.endswith("/blobs")]
    assert [len(body.get("part_sha256s_base64", [])) for body in presigned] == [0, 3, 9] and most_in_flight == 2
    assert [e.value async for e in stream.read.aio()] == [whole, split, wide]
    # Each transient failure resends only the failed part, never the ones that stored.
    resends = {number for (_, number), attempts in service.part_attempts.items() if attempts > 1}
    assert resends == {2}

    # A service that refuses the fields of an upload in parts is sent the value whole.
    service.failures["POST /v1/runs/s/blobs"] = [400]
    await stream.append.aio(wide)
    # The whole value and the refused one were each sent in a single part.
    assert sum(r.method == "PUT" and "part_number" not in r.query for r in service.requests) == 2


@pytest.mark.asyncio
async def test_a_value_appended_at_exit_uploads_in_parts(client, service, blob_server, monkeypatch):
    stream, limit = await part_upload(client, service, blob_server, monkeypatch)
    wide = os.urandom(2 * limit).hex()
    await stream.append.aio(wide, idempotency_key="exit")

    # Appending at exit, with the thread pool that hashes already stopped, uploads in the same parts as before.
    # The append runs on a loop whose executor is stopped, as exit does, and this test's loop keeps its own.
    def append_at_exit():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(loop.shutdown_default_executor())
            with monkeypatch.context() as exiting:
                exiting.setattr(concurrent.futures.thread, "_shutdown", True)
                loop.run_until_complete(stream.append.aio(wide, idempotency_key="exit"))
                loop.run_until_complete(stream.append.aio(wide + "x", idempotency_key="new"))
        finally:
            loop.close()
            asyncio.set_event_loop(None)

    await asyncio.to_thread(append_at_exit)
    # Both values got the reference of an upload in parts, so a retry of either deduplicates.
    presigned = [await r.json() for r in service.requests if r.path.endswith("/blobs")]
    assert [len(body.get("part_sha256s_base64", [])) for body in presigned] == [9, 9, 9]
    assert (await asyncio.to_thread(lambda: stream[2])).value == wide + "x"


@pytest.mark.asyncio
async def test_storage_rejections_do_not_retry(client, service, blob_server, monkeypatch):
    stream, limit = await part_upload(client, service, blob_server, monkeypatch)
    wide = os.urandom(2 * limit).hex()
    # A part that storage rejects raises an error a writer stops on rather than uploading the value again.
    service.part_status[2] = (400, "<Error><Code>BadDigest</Code></Error>")
    with pytest.raises(InvalidError, match=r"rejected a value uploaded in parts: .*400 \(BadDigest\)") as info:
        await stream.append.aio(wide)
    assert "signature=fake" not in "".join(traceback.format_exception(info.value))
    w = stream.writer()
    await w.append.aio(wide)
    with pytest.raises(InvalidError, match="rejected a value uploaded in parts"):
        async with w:
            await w.flush.aio(timeout=5)
    # The rejection is permanent, so each value was signed for once and started over for nothing.
    presigned = [await r.json() for r in service.requests if r.path.endswith("/blobs")]
    assert [len(body["part_sha256s_base64"]) for body in presigned if "part_sha256s_base64" in body] == [9, 9]


@pytest.mark.asyncio
async def test_a_storage_outage_retries_until_it_ends_or_the_deadline(client, service, blob_server, monkeypatch):
    stream, limit = await part_upload(client, service, blob_server, monkeypatch)
    wide = os.urandom(2 * limit).hex()
    # Short waits keep the retries real but quick; the short deadline applies only to outages meant to time out.
    for name, value in (("RETRY_BASE_DELAY_S", 0.02), ("RETRY_MAX_DELAY_S", 0.02)):
        monkeypatch.setattr(_stream, name, value)
    # An outage shorter than the deadline is retried against fresh URLs until it ends.
    hashes = Mock(wraps=blob_utils.get_part_sha256s_base64)
    monkeypatch.setattr(_stream, "get_part_sha256s_base64", hashes)
    service.parts_down = 12
    await stream.append.aio(wide)
    assert service.parts_down == 0
    # One that outlasts the deadline fails the append rather than waiting on it forever.
    monkeypatch.setattr(_stream, "RETRY_DEADLINE_S", 0.3)
    before = sum(service.part_attempts.values())
    service.parts_down = -1
    with pytest.raises(ServiceError, match="in parts") as info:
        await stream.append.aio(wide)
    assert sum(service.part_attempts.values()) - before > 9
    # A retry resends the parts the value already has instead of hashing it again.
    assert hashes.call_count == 2
    assert "signature=fake" not in "".join(traceback.format_exception(info.value))
    # Transient S3 4xx responses (e.g. RequestTimeout, ExpiredToken) retry instead of stopping permanently.
    service.parts_down = 0
    for code in ("RequestTimeout", "ExpiredToken"):
        service.part_status[2] = (400, f"<Error><Code>{code}</Code></Error>")
        with pytest.raises(ServiceError, match="in parts"):
            await stream.append.aio(wide)
    assert hashes.call_count == 4


@pytest.mark.asyncio
async def test_a_failed_part_upload_names_no_url(client, service, blob_server, monkeypatch, caplog):
    stream, limit = await part_upload(client, service, blob_server, monkeypatch)
    wide = os.urandom(2 * limit).hex()
    # One attempt past the first retry logs the failure, which a short deadline ends before another value of time.
    monkeypatch.setattr(_stream, "RETRY_DEADLINE_S", 0.1)
    service.parts_down = -1
    with caplog.at_level(logging.DEBUG, logger="modal-utils"):
        with pytest.raises(ServiceError, match="in parts"):
            await stream.append.aio(wide)
    # The retry log line names the failure without carrying the signature the URL's query string holds.
    assert "failed with status 503" in caplog.text
    assert "signature=fake" not in caplog.text


@pytest.mark.asyncio
async def test_stream_and_idempotency_conflict_pickle_safely(client, service, monkeypatch):
    exc = IdempotencyConflict("conflict", idempotency_key="k1", seq=4)
    for restored_exc in (pickle.loads(pickle.dumps(exc)), deserialize(serialize(exc), client=client)):
        assert (str(restored_exc), restored_exc.idempotency_key, restored_exc.seq) == ("conflict", "k1", 4)

    secret = "as-secret-must-not-leak"
    secret_client = Client("https://example.invalid", api_pb2.CLIENT_TYPE_CLIENT, ("ak-test", secret))
    with_secret = Stream.from_name(
        "s",
        environment_name="dev",
        create_if_missing=True,
        retention=timedelta(hours=2),
        metadata={"k": "v"},
        client=secret_client,
    )
    for raw in (pickle.dumps(with_secret), serialize(lambda: with_secret)):
        assert secret.encode() not in raw

    monkeypatch.setattr(_Client, "from_env", AsyncMock(return_value=synchronizer._translate_in(client)))
    restored = deserialize(serialize(lambda: with_secret), client=client)()
    assert await restored.append.aio("hello") == AppendResult(1, False)
    assert service.requests[-1].headers["x-streams-environment"] == "dev"
    assert (service.runs["s"]["retention_s"], service.runs["s"]["meta"]) == (7200, {"k": "v"})

    exclusive = await Stream.from_name("s", create_if_missing=True, client=client).acquire.aio()
    fenced_bytes = serialize(lambda: exclusive)
    assert await deserialize(fenced_bytes, client=client)().append.aio("from-pickle") == AppendResult(2, False)

    await Stream.from_name("s", client=client).acquire.aio()
    with pytest.raises(_stream.StreamFencedError):
        await deserialize(fenced_bytes, client=client)().append.aio("stale")

    tok = (await exclusive.create_token.aio(access="read")).token
    restored_tok = pickle.loads(pickle.dumps(Stream.from_token(tok, name="s")))
    monkeypatch.setattr(_Client, "from_env", AsyncMock(side_effect=AssertionError("token handle must not use client")))
    assert [e.value async for e in restored_tok.read.aio()] == ["hello", "from-pickle"]
    with pytest.raises(PermissionDeniedError):
        await restored_tok.append.aio("nope")

    monkeypatch.setattr(_Client, "from_env", AsyncMock(return_value=synchronizer._translate_in(client)))
    await Stream.objects.delete.aio("s", client=client)
    await Stream.from_name("s", create_if_missing=True, client=client).info.aio()
    with pytest.raises(NotFoundError):
        await deserialize(fenced_bytes, client=client)().info.aio()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.asyncio
async def test_writer_rejects_inherited_use_after_fork(client, service):
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    writers = (stream.writer(overflow="block"), stream.writer(overflow="drop"))
    await writers[0].append.aio("parent")
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        with synchronizer._translate_in(writers[0])._lock, synchronizer._translate_in(writers[1])._lock:
            held.set()
            release.wait()

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    try:
        assert held.wait(5)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            pid = os.fork()
    finally:
        release.set()
    if pid == 0:
        signal.alarm(5)
        try:
            run = asyncio.run
            for w in writers:
                assert w.dropped == 0 and run(w.close.aio()) == 0
                for op in (lambda: run(w.append.aio("x")), lambda: w.append_nowait("x"), lambda: run(w.flush.aio())):
                    pytest.raises(InvalidError, op)
            os._exit(0)
        except BaseException:
            os._exit(1)
    holder.join(timeout=5)
    assert os.waitpid(pid, 0)[1] == 0 and [await w.close.aio() for w in writers] == [0, 0]
    assert [e.value async for e in stream.read.aio()] == ["parent"]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.asyncio
async def test_handle_works_after_fork_during_requests(client, service, sandbox, monkeypatch):
    monkeypatch.setenv("MODAL_IDENTITY_TOKEN", "identity")
    monkeypatch.setattr(_stream, "MAX_CONCURRENT_UPLOADS", 2)
    monkeypatch.setattr(_stream, "UPLOAD_BUDGET_BYTES", 2 * MAX_VALUE_BYTES)
    stream = Stream.from_name("s", create_if_missing=True, client=client)
    token = (await stream.create_token.aio(sandbox=sandbox)).token
    service.identities, service.tokens[token]["expires_at"] = {"identity": sandbox.object_id}, 0
    service.hold_refreshes = asyncio.Event()
    handle = Stream.from_token(token, name="s")
    # The first append waits on a token refresh while holding the handle's lock. The others wait on the same
    # refresh while holding every upload slot and the whole upload budget.
    values = ["parent", "x" * MAX_VALUE_BYTES, "y" * MAX_VALUE_BYTES]
    appends = [asyncio.ensure_future(handle.append.aio(value)) for value in values]
    async with asyncio.timeout(5):
        while service.expired_rejections < len(values):
            await asyncio.sleep(0.01)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        pid = os.fork()
    if pid == 0:
        signal.alarm(10)
        try:
            handle.append("child")
            os._exit(0)
        except BaseException:
            os._exit(1)
    service.hold_refreshes.set()
    # Off the loop thread so the fake service, on this test's loop, answers the child while it runs.
    assert (await asyncio.to_thread(os.waitpid, pid, 0))[1] == 0
    await asyncio.wait_for(asyncio.gather(*appends), 10)
    assert sorted(e["value"] for e in service.runs["s"]["events"] if "value" in e) == ["child", "parent"]
