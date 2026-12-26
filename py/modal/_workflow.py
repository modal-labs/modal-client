# Copyright Modal Labs 2026
import asyncio
import json
import re
import time
import urllib.parse
import uuid
from dataclasses import dataclass
from typing import Any, Literal

from . import exception
from ._environments import _Environment
from ._object import _get_environment_name
from ._utils.async_utils import synchronize_api, synchronizer
from ._utils.http_utils import ClientSessionRegistry
from .client import _Client
from .config import DEFAULT_WORKFLOWS_URL, config
from .dict import _NO_DEFAULT

WorkflowRegion = Literal["us-east", "us-west"]
DEFAULT_WORKFLOWS_US_WEST_URL = "https://modal-labs-streams--workflows-service-us-west-api-direct.us-west.modal.direct"

APP_HEADER, ENVIRONMENT_HEADER = "x-workflows-app", "x-workflows-environment"
# Transient failures are retried for this long, which covers the workflows service recovering from a restart.
RETRY_DEADLINE_S, RETRY_BASE_DELAY_S, RETRY_MAX_DELAY_S, REQUEST_TIMEOUT_S = 60.0, 0.1, 5.0, 30.0
_APP_NAME_RE = re.compile(r"[A-Za-z0-9._-]+")
_RUN_ID_RE = re.compile(r"rn-[a-z0-9-]+_[0-9A-HJKMNP-TV-Z]{26}")


class WorkflowFailedError(exception.Error):
    pass


class WorkflowCancelledError(exception.Error):
    pass


@dataclass(frozen=True)
class WorkflowRunInfo:
    run_id: str
    workflow: str
    state: str
    region: str
    created_at_ms: int
    output: Any = None
    error: str | None = None
    events_count: int | None = None


class _Transient(exception.ServiceError):
    pass


def _check_region(region: str) -> WorkflowRegion:
    if region == "us-east":
        return "us-east"
    if region == "us-west":
        return "us-west"
    raise exception.InvalidError(f"`region` must be 'us-east' or 'us-west', not {region!r}.")


def _service_url(region: WorkflowRegion = "us-east") -> str:
    url = (config.get("workflows_url") or "").rstrip("/")
    if not url or url == DEFAULT_WORKFLOWS_URL:
        return DEFAULT_WORKFLOWS_US_WEST_URL if region == "us-west" else DEFAULT_WORKFLOWS_URL
    # Requests carry Modal credentials, so they may only be redirected to a service on this machine.
    if urllib.parse.urlsplit(url).hostname not in ("localhost", "127.0.0.1", "::1"):
        raise exception.InvalidError("`MODAL_WORKFLOWS_URL` can only point at a workflows service on localhost.")
    return url


def _error_for(status: int, body: bytes) -> Exception:
    try:
        parsed = json.loads(body)
        msg = parsed.get("error") if isinstance(parsed, dict) else None
    except (ValueError, TypeError):
        msg = None
    msg = msg if isinstance(msg, str) and msg else f"Workflow request failed with status {status}"
    if status in (429, 500, 502, 503, 504):
        return _Transient(msg)
    errs = {400: exception.InvalidError, 401: exception.AuthError, 403: exception.PermissionDeniedError}
    errs.update({404: exception.NotFoundError, 409: exception.ConflictError})
    return errs.get(status, exception.ServiceError)(msg)


def _info(r: dict[str, Any]) -> WorkflowRunInfo:
    fields = (r["run_id"], r["workflow"], r["state"], r["region"], r["created_at_ms"])
    return WorkflowRunInfo(*fields, r.get("output"), r.get("error"), r.get("events_count"))


async def _request(
    wf: "_Workflow",
    method: str,
    path: str,
    *,
    region: WorkflowRegion | None = None,
    body: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    retry: bool = True,
) -> Any:
    import aiohttp

    target_region = wf._region if region is None else region
    url, deadline, attempt = _service_url(target_region) + path, time.monotonic() + RETRY_DEADLINE_S, 0
    while True:
        attempt += 1
        rem = REQUEST_TIMEOUT_S if not retry else min(REQUEST_TIMEOUT_S, max(deadline - time.monotonic(), 0.1))
        try:
            async with ClientSessionRegistry.get_session().request(
                method,
                url,
                json=body,
                params=params,
                headers=await wf._headers(),
                timeout=aiohttp.ClientTimeout(total=rem),
            ) as resp:
                data = await resp.read()
                if resp.status >= 400:
                    raise _error_for(resp.status, data)
                return json.loads(data)
        except (aiohttp.ClientError, TimeoutError, _Transient) as exc:
            delay = min(RETRY_BASE_DELAY_S * 2 ** (attempt - 1), RETRY_MAX_DELAY_S)
            if not retry or time.monotonic() + delay >= deadline:
                if isinstance(exc, _Transient):
                    raise exception.ServiceError(str(exc)) from None
                # aiohttp exceptions carry request headers, which hold credentials.
                raise exception.ServiceError(f"Could not reach the workflows service: {type(exc).__name__}") from None
            await asyncio.sleep(delay)


def _unpickle(
    app_name: str,
    environment_name: str,
    workflow_name: str,
    run_id: str | None = None,
    region: WorkflowRegion | None = None,
) -> Any:
    wf = _Workflow(app_name, environment_name, workflow_name, None, "us-east" if region is None else region)
    if run_id is None:
        return synchronizer._translate_out(wf)
    run = wf.get_run(run_id) if region is None else _WorkflowRun(wf, run_id, region)
    return synchronizer._translate_out(run)


class _Workflow:
    def __init__(
        self,
        app_name: str,
        environment_name: str,
        workflow_name: str,
        client: _Client | None,
        region: WorkflowRegion = "us-east",
    ):
        self._app_name, self._workflow_name = app_name, workflow_name
        self._environment_name, self._client = environment_name, client
        self._region: WorkflowRegion = region

    @property
    def app_name(self) -> str:
        return self._app_name

    @property
    def workflow_name(self) -> str:
        return self._workflow_name

    @staticmethod
    def from_name(
        app_name: str,
        workflow_name: str,
        *,
        environment_name: str | None = None,
        client: _Client | None = None,
        region: WorkflowRegion = "us-east",
    ) -> "_Workflow":
        if not _APP_NAME_RE.fullmatch(app_name):
            raise exception.InvalidError(
                f"Invalid App name: {app_name!r}. Names may only contain letters, digits, '.', '_' and '-'."
            )
        return _Workflow(
            app_name, _get_environment_name(environment_name), workflow_name, client, _check_region(region)
        )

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
            raise exception.ServiceError(f"Workflow '{self._workflow_name}': could not renew expired credentials")
        return {
            "Authorization": f"Bearer {token}",
            APP_HEADER: self._app_name,
            ENVIRONMENT_HEADER: self._environment_name,
        }

    async def start(
        self, input: Any = _NO_DEFAULT, *, start_key: str | None = None, region: WorkflowRegion | None = None
    ) -> "_WorkflowRun":
        target = self._region if region is None else _check_region(region)
        if start_key == "":
            raise exception.InvalidError("`start_key` must be a non-empty string.")
        # Mint a per-call start_key so retries on transient errors cannot create duplicate runs.
        key = start_key if start_key is not None else str(uuid.uuid4())
        body = {"workflow": self._workflow_name, "region": target, "start_key": key}
        if input is not _NO_DEFAULT:
            body["input"] = input
        run_id = (await _request(self, "POST", "/v1/runs", region=target, body=body))["run_id"]
        return _WorkflowRun(self, run_id, target)

    def get_run(self, run_id: str) -> "_WorkflowRun":
        if not _RUN_ID_RE.fullmatch(run_id):
            raise exception.InvalidError(
                f"Invalid run ID: {run_id!r}. Use the `run_id` of a run from `start` or `list_runs`."
            )
        # Each region's service refuses run IDs minted in another region, so follow the ID there.
        run_region = run_id.removeprefix("rn-").partition("_")[0]
        target: WorkflowRegion = (
            "us-east" if run_region == "us-east" else "us-west" if run_region == "us-west" else self._region
        )
        return _WorkflowRun(self, run_id, target)

    async def list_runs(self, *, state: str | None = None, limit: int = 50) -> list[WorkflowRunInfo]:
        params = {"workflow": self._workflow_name, "limit": limit, **({} if state is None else {"state": state})}
        return [_info(r) for r in (await _request(self, "GET", "/v1/runs", params=params))["runs"]]

    @synchronizer.no_io_translation
    def __reduce__(self) -> tuple[Any, ...]:
        args: tuple[Any, ...] = (self._app_name, self._environment_name, self._workflow_name)
        return _unpickle, args if self._region == "us-east" else (*args, None, self._region)


class _WorkflowRun:
    def __init__(self, workflow: _Workflow, run_id: str, region: WorkflowRegion | None = None):
        self._run_id, self._workflow = run_id, workflow
        self._region: WorkflowRegion = workflow._region if region is None else region

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def app_name(self) -> str:
        return self._workflow._app_name

    @property
    def workflow_name(self) -> str:
        return self._workflow._workflow_name

    async def info(self) -> WorkflowRunInfo:
        return _info(await self._call("GET"))

    async def wait(self, *, timeout: float | None = None, poll_interval: float = 0.5) -> Any:
        once = timeout is not None and timeout <= 0
        cm = asyncio.timeout(None if once else timeout)
        try:
            async with cm:
                while True:
                    info = _info(await self._call("GET", retry=not once))
                    if info.state == "completed":
                        if info.error:
                            raise exception.DeserializationError(info.error)
                        return info.output
                    if info.state in ("failed", "abandoned"):
                        raise WorkflowFailedError(info.error or f"workflow {info.state}")
                    if info.state == "cancelled":
                        raise WorkflowCancelledError(f"Workflow run {self.run_id} was cancelled")
                    if once:
                        raise TimeoutError(f"Workflow run {self.run_id} did not finish within {timeout} seconds")
                    await asyncio.sleep(poll_interval)
        except TimeoutError:
            if not cm.expired():
                raise
            raise TimeoutError(f"Workflow run {self.run_id} did not finish within {timeout} seconds") from None

    async def signal(self, name: str, payload: Any = None, *, idempotency_key: str | None = None) -> str:
        if idempotency_key == "":
            raise exception.InvalidError("`idempotency_key` must be a non-empty string.")
        key = idempotency_key if idempotency_key is not None else str(uuid.uuid4())
        body = {"name": name, "payload": payload, "idempotency_key": key}
        return (await self._call("POST", "/signal", body))["command_id"]

    async def cancel(self, reason: str | None = None, *, idempotency_key: str | None = None) -> str:
        if idempotency_key == "":
            raise exception.InvalidError("`idempotency_key` must be a non-empty string.")
        key = idempotency_key if idempotency_key is not None else str(uuid.uuid4())
        body = {"reason": reason, "idempotency_key": key}
        return (await self._call("POST", "/cancel", body))["command_id"]

    async def events(self) -> list[dict[str, Any]]:
        return (await self._call("GET", "/events"))["events"]

    async def outbox(self) -> list[dict[str, Any]]:
        return (await self._call("GET", "/outbox"))["entries"]

    async def _call(
        self, method: str, suffix: str = "", body: dict[str, Any] | None = None, *, retry: bool = True
    ) -> Any:
        run_id = urllib.parse.quote(self._run_id, safe="")
        return await _request(
            self._workflow, method, f"/v1/runs/{run_id}{suffix}", region=self._region, body=body, retry=retry
        )

    @synchronizer.no_io_translation
    def __reduce__(self) -> tuple[Any, ...]:
        w = self._workflow
        args: tuple[Any, ...] = (w._app_name, w._environment_name, w._workflow_name, self._run_id)
        return _unpickle, args if self._region == "us-east" else (*args, self._region)


Workflow = synchronize_api(_Workflow, target_module=__name__)
WorkflowRun = synchronize_api(_WorkflowRun, target_module=__name__)
