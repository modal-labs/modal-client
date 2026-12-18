# Copyright Modal Labs 2026
"""Rollout traces on Modal Streams.

A tracer is a naming convention over Streams in one environment. Its settings Stream, `<name>_settings`, holds
the sample rate and retention `configure` saves for every process that records under the name, each record
changing only the settings it names.
"""

import asyncio
import re
import time
from datetime import timedelta
from typing import Any

from ._object import _get_environment_name
from ._stream import Entry, _check_retention, _Stream
from ._utils.async_utils import synchronize_api
from .client import _Client
from .config import logger
from .exception import InvalidError, NotFoundError

# Stream names are at most 64 characters, reserving `_` and a 32-character trace ref inside the limit.
TRACER_NAME = re.compile(r"[A-Za-z0-9-]{1,31}")
# Trace data must expire, and the streams service keeps a stream without a retention forever.
TRACE_RETENTION: timedelta = timedelta(days=7)
# Caps retention below values that overflow Stream timestamp math while Streams enforces no service cap.
MAX_TRACE_RETENTION: timedelta = timedelta(days=3650)
SETTINGS_RETRY_S = 60.0


class _Tracer:
    """Records rollouts under one name in one environment; see `Tracer.from_name`."""

    def __init__(
        self,
        name: str,
        environment_name: str,
        client: _Client | None,
        sample_rate: float | None,
        retention: timedelta | None,
    ):
        """mdmd:hidden"""
        self._name = name
        self._environment_name = environment_name
        self._client = client
        self._sample_rate = sample_rate
        self._retention = retention
        self._settings: dict[str, Any] | None = None
        self._settings_retry_at = float("-inf")
        self._loading: asyncio.Task[None] | None = None

    @property
    def name(self) -> str:
        """Tracer name passed to `from_name`."""
        return self._name

    @staticmethod
    def from_name(
        name: str,
        *,
        environment_name: str | None = None,
        client: _Client | None = None,
        sample_rate: float | None = None,
        retention: timedelta | None = None,
    ) -> "_Tracer":
        """Reference a tracer by name; nothing is sent until `hydrate` or `configure` runs.

        `sample_rate` and `retention`, when given, override those settings for this handle immediately. Names are
        1-31 alphanumeric characters and dashes.
        """
        if not TRACER_NAME.fullmatch(name):
            raise InvalidError(f"Invalid tracer name: '{name}'. Names are 1-31 alphanumeric characters and dashes.")
        _check_settings(sample_rate, retention)
        return _Tracer(name, _get_environment_name(environment_name), client, sample_rate, retention)

    @property
    def sample_rate(self) -> float | None:
        """The fraction of traces this handle records: `from_name`'s, else the saved one, else 1.0. None until
        the settings are loaded, or while they cannot be read, unless passed to `from_name`."""
        if self._sample_rate is not None:
            return self._sample_rate
        if self._settings is None:
            return None
        return 1.0 if (rate := self._settings.get("sample_rate")) is None else rate

    @property
    def retention(self) -> timedelta | None:
        """How long the Streams this handle writes are kept after their last write: `from_name`'s, else the saved
        one, else 7 days. None until the settings are loaded, or while they cannot be read, unless passed to
        `from_name`."""
        if self._retention is not None:
            return self._retention
        if self._settings is None:
            return None
        retention_s = self._settings.get("retention_s")
        return TRACE_RETENTION if retention_s is None else timedelta(seconds=retention_s)

    async def hydrate(self) -> "_Tracer":
        """Load the settings `configure` saved. Settings that cannot be read are read again by a call a minute
        or more later."""
        await self._ensure_settings()
        return self

    async def configure(self, *, sample_rate: float | None = None, retention: timedelta | None = None) -> None:
        """Save the settings handles load from now on; each call changes only the settings it names, and handles
        already loaded keep theirs."""
        _check_settings(sample_rate, retention)
        changed = {"sample_rate": sample_rate, "retention_s": None if retention is None else _seconds(retention)}
        stream = _Stream.from_name(
            self._stream_name("settings"),
            environment_name=self._environment_name,
            create_if_missing=True,
            metadata={"tracer": self.name, "kind": "settings"},
            client=self._client,
        )
        await stream.append({k: v for k, v in changed.items() if v is not None})

    async def _ensure_settings(self) -> None:
        if self._settings is None and time.monotonic() >= self._settings_retry_at:
            if self._loading is None or self._loading.done():
                self._loading = asyncio.create_task(self._load())
            # Shielded so a caller that is cancelled does not cancel the load others wait on.
            await asyncio.shield(self._loading)

    async def _load(self) -> None:
        try:
            settings: dict[str, Any] = {}
            for entry in await self._read_all(self._stream_name("settings")):
                settings.update(entry.value)
            retention_s = settings.get("retention_s")
            _check_settings(
                settings.get("sample_rate"), None if retention_s is None else timedelta(seconds=retention_s)
            )
            self._settings = settings
        except Exception as exc:
            self._settings_retry_at = time.monotonic() + SETTINGS_RETRY_S
            logger.warning(f"Tracer '{self.name}' could not read its settings: {exc}")

    async def _read_all(self, name: str) -> list[Entry]:
        """Every value in a Stream, or none if it does not exist."""
        stream = _Stream.from_name(name, environment_name=self._environment_name, client=self._client)
        try:
            return [entry async for entry in stream.read() if entry.kind == "value"]
        except NotFoundError:
            return []

    def _stream_name(self, suffix: str) -> str:
        return f"{self.name}_{suffix}"


def _check_settings(sample_rate: Any, retention: timedelta | None) -> None:
    if sample_rate is not None and (
        isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, float)) or not 0 <= sample_rate <= 1
    ):
        raise InvalidError("`sample_rate` must be a number from 0 to 1.")
    _check_retention(retention)
    if retention is not None and retention > MAX_TRACE_RETENTION:
        raise InvalidError(f"`retention` must be at most {MAX_TRACE_RETENTION.days} days.")


def _seconds(retention: timedelta) -> int:
    return int(retention.total_seconds())


Tracer = synchronize_api(_Tracer, target_module=__name__)
