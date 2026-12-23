# Copyright Modal Labs 2026
"""Public data types returned by Modal APIs."""

import enum
import ipaddress
import json
from collections.abc import Iterator, Mapping
from dataclasses import FrozenInstanceError, dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Iterable, Literal, Optional, TypedDict, TypeVar

import typing_extensions
from google.protobuf.message import Message
from google.protobuf.timestamp_pb2 import Timestamp

from modal_proto import api_pb2

if TYPE_CHECKING:
    from .secret import Secret


def _parse_ip_address(value: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(value)
    except ValueError:
        return None


@dataclass(frozen=True)
class AuditEvent:
    """An audit event. Metadata is the decoded JSON object, or the original text if it cannot be decoded."""

    @dataclass(frozen=True)
    class Actor:
        """The actor responsible for an audit log event."""

        type: str
        id: str
        name: str
        email: str

    @dataclass(frozen=True)
    class Target:
        """An object affected by an audit log event."""

        type: str
        id: str

    @dataclass(frozen=True)
    class Context:
        """The workspace and request context of an audit log event."""

        workspace_id: str
        environment_id: str
        source: str
        ip_address: ipaddress.IPv4Address | ipaddress.IPv6Address | None
        """The caller's IP address, or `None` if it was not recorded or could not be parsed."""
        environment_name: str

    id: str
    timestamp: datetime
    action: str
    status: str
    actor: Actor
    targets: list[Target]
    context: Context
    metadata: dict[str, Any] | str

    @classmethod
    def _from_proto(cls, entry: api_pb2.AuditLogEntry) -> "AuditEvent":
        try:
            metadata = json.loads(entry.metadata_json) if entry.metadata_json else {}
        except ValueError:
            metadata = entry.metadata_json
        return cls(
            id=entry.id,
            timestamp=entry.event_at_timestamp.ToDatetime(tzinfo=UTC),
            action=entry.action,
            status=entry.status,
            actor=cls.Actor(type=entry.actor.type, id=entry.actor.id, name=entry.actor.name, email=entry.actor.email),
            targets=[cls.Target(type=t.type, id=t.id) for t in entry.targets],
            context=cls.Context(
                workspace_id=entry.context.workspace_id,
                environment_id=entry.context.environment_id,
                environment_name=entry.context.environment_name,
                source=entry.context.source,
                ip_address=_parse_ip_address(entry.context.ip_address),
            ),
            metadata=metadata,
        )


@dataclass(frozen=True)
class TimeSeriesPoint:
    """A metric sample at a UTC bucket start. A missing observation has value None."""

    time: datetime
    value: float | None


@dataclass(frozen=True)
class MetricSeries:
    """An individual metric series with points ordered by time."""

    name: str
    unit: str
    aggregation: str
    points: list[TimeSeriesPoint]
    description: str = ""


@dataclass(frozen=True)
class MetricDefinition:
    """The name, unit, and meaning of an individual exportable series."""

    name: str
    unit: str
    description: str


@dataclass(frozen=True)
class MetricsSchema:
    """A metrics group and its individual series definitions."""

    name: str
    definitions: list[MetricDefinition]


@dataclass(frozen=True)
class ObjectMetrics:
    """Exported metrics over the effective, UTC-aligned [since, until) range."""

    object_id: str
    since: datetime
    until: datetime
    bucket_size: timedelta
    point_count: int
    series: dict[str, MetricSeries]

    def __getitem__(self, name: str) -> MetricSeries:
        """Look up a series by its exact name."""
        return self.series[name]


class InputStatus(enum.IntEnum):
    """Enum representing status of a function input."""

    PENDING = 0
    SUCCESS = api_pb2.GenericResult.GENERIC_STATUS_SUCCESS
    FAILURE = api_pb2.GenericResult.GENERIC_STATUS_FAILURE
    INIT_FAILURE = api_pb2.GenericResult.GENERIC_STATUS_INIT_FAILURE
    TERMINATED = api_pb2.GenericResult.GENERIC_STATUS_TERMINATED
    TIMEOUT = api_pb2.GenericResult.GENERIC_STATUS_TIMEOUT

    @classmethod
    def _missing_(cls, value):
        return cls.PENDING


class FileEntryType(enum.IntEnum):
    """Type of a file entry listed from a Modal volume."""

    UNSPECIFIED = 0
    FILE = 1
    DIRECTORY = 2
    SYMLINK = 3
    FIFO = 4
    SOCKET = 5


class FileType(enum.Enum):
    """Type of a filesystem entry."""

    FILE = "file"
    DIRECTORY = "directory"
    SYMLINK = "symlink"


class FileWatchEventType(enum.Enum):
    """Type of a filesystem watch event reported by `Sandbox.filesystem.watch()`."""

    Unknown = "Unknown"
    Access = "Access"
    Create = "Create"
    Modify = "Modify"
    Remove = "Remove"


LogSource = Literal["stdout", "stderr", "system"]

SandboxRuntime = Literal["gvisor", "vm"]


@dataclass(frozen=True, slots=True)
class LogEntry:
    """A log entry queried through a Modal object or App.

    The object_id field identifies the object or App whose log manager produced the entry. The context_ids field
    contains progressively narrower IDs corresponding to the context in which the log entry was emitted. For example,
    for a function log entry, this will contain the function call ID, the input ID, and the container ID.
    """

    message: str
    timestamp: datetime
    source: LogSource
    object_id: str
    context_ids: list[str]

    def __str__(self) -> str:
        return self.message


@dataclass
class DictInfo:
    """Information about a Dict object."""

    # This dataclass should be limited to information that is unchanging over the lifetime of the Dict,
    # since it is transmitted from the server when the object is hydrated and could be stale when accessed.

    name: str | None
    created_at: datetime
    created_by: str | None


@dataclass
class QueueInfo:
    """Information about a Queue object."""

    # This dataclass should be limited to information that is unchanging over the lifetime of the Queue,
    # since it is transmitted from the server when the object is hydrated and could be stale when accessed.

    name: str | None
    created_at: datetime
    created_by: str | None


@dataclass
class SecretInfo:
    """Information about a Secret object."""

    # This information is transmitted from the server when the object is hydrated. `last_used` and `keys` can
    # change over the lifetime of the Secret, so they may be stale unless accessed via `Secret.info(refresh=True)`.

    name: str | None
    environment_name: str
    created_at: datetime
    created_by: str | None
    last_used: datetime | None
    keys: list[str]


class VolumeCreateOptions(TypedDict, total=False):
    """Options used when creating a Volume."""

    experimental_options: dict[str, Any]


class OutboundHeaderReplacement(typing_extensions.TypedDict):
    """Headers to set on requests matched by an HTTPS route of an `OutboundPolicy`.

    Header values support templating with keys in `secret`: a `$`-prefixed key
    name in the secret is replaced with the secret value. Literal `$`
    characters are written `$$`.
    """

    headers: dict[str, str]
    """Header name -> header value template."""
    secret: typing_extensions.NotRequired["Secret"]
    """Named Secret (e.g. from `Secret.from_name`) whose keys the header values may reference."""


@dataclass
class VolumeInfo:
    """Information about a Volume object."""

    # This dataclass should be limited to information that is unchanging over the lifetime of the Volume,
    # since it is transmitted from the server when the object is hydrated and could be stale when accessed.

    name: str | None
    created_at: datetime
    created_by: str | None


@dataclass(frozen=True)
class FunctionCurrentStats:
    """Simple data structure storing stats for a running function."""

    backlog: int
    num_total_runners: int
    num_running_inputs: int
    input_headroom: int


@dataclass(frozen=True)
class StatsPercentile:
    """A percentile measurement for a metric or strat."""

    percentile: float
    value: float

    @classmethod
    def _from_proto(cls, proto: api_pb2.StatsPercentile) -> "StatsPercentile":
        return cls(proto.percentile_basis_points / 100, proto.value)


@dataclass(frozen=True)
class StatsPercentileDistribution:
    unit: str
    percentiles: list[StatsPercentile]

    @classmethod
    def _from_proto(cls, proto: api_pb2.StatsPercentileDistribution) -> "StatsPercentileDistribution":
        return cls(
            unit=proto.unit,
            percentiles=[StatsPercentile._from_proto(p) for p in proto.percentiles],
        )


@dataclass(frozen=True)
class FunctionStats:
    """Historical Function statistics for a time range."""

    since: datetime
    until: datetime
    input_success_count: int
    input_failure_count: int
    input_timeout_count: int
    input_running_at_end_count: int
    input_percentile_stats: dict[str, StatsPercentileDistribution]

    container_started_count: int
    container_error_count: int
    container_creating_at_end_count: int
    container_percentile_stats: dict[str, StatsPercentileDistribution]
    container_total_count: int
    variant_count: int
    all_variants: bool

    @classmethod
    def _from_proto(cls, proto: api_pb2.FunctionGetTimeRangeStatsResponse, all_variants: bool) -> "FunctionStats":
        return cls(
            since=proto.since.ToDatetime(tzinfo=UTC),
            until=proto.until.ToDatetime(tzinfo=UTC),
            input_success_count=proto.input_success_count,
            input_failure_count=proto.input_failure_count,
            input_timeout_count=proto.input_timeout_count,
            input_running_at_end_count=proto.input_running_at_end_count,
            input_percentile_stats={
                k: StatsPercentileDistribution._from_proto(v) for k, v in proto.input_percentile_stats.items()
            },
            container_started_count=proto.container_started_count,
            container_error_count=proto.container_error_count,
            container_total_count=proto.container_total_count,
            container_creating_at_end_count=proto.container_creating_at_end_count,
            container_percentile_stats={
                k: StatsPercentileDistribution._from_proto(v) for k, v in proto.container_percentile_stats.items()
            },
            variant_count=proto.variant_count,
            all_variants=all_variants,
        )


@dataclass(frozen=True)
class ServerStats:
    """Historical Server statistics for a time range."""

    @dataclass(frozen=True)
    class InferenceStats:
        """Inference-engine statistics for a Server."""

        engine: str
        status: str
        percentile_stats: dict[str, StatsPercentileDistribution]
        scalar_stats: dict[str, float]

        @classmethod
        def _from_proto(
            cls, proto: api_pb2.ServerGetTimeRangeStatsResponse.ServerInferenceStats
        ) -> "ServerStats.InferenceStats":
            engine_to_proto = {
                api_pb2.LLMEngine.LLM_ENGINE_SGLANG: "sglang",
                api_pb2.LLMEngine.LLM_ENGINE_VLLM: "vllm",
                api_pb2.LLMEngine.LLM_ENGINE_UNSPECIFIED: "unspecified",
            }

            status_to_proto = {
                api_pb2.ServerInferenceStatsStatus.SERVER_INFERENCE_STATS_STATUS_NO_DATA: "no_data",
                api_pb2.ServerInferenceStatsStatus.SERVER_INFERENCE_STATS_STATUS_AVAILABLE: "available",
                api_pb2.ServerInferenceStatsStatus.SERVER_INFERENCE_STATS_STATUS_UNAVAILABLE: "unavailable",
                api_pb2.ServerInferenceStatsStatus.SERVER_INFERENCE_STATS_STATUS_UNSPECIFIED: "unspecified",
            }

            return cls(
                engine=engine_to_proto.get(proto.engine, "unrecognized"),
                status=status_to_proto.get(proto.status, "unrecognized"),
                percentile_stats={
                    name: StatsPercentileDistribution._from_proto(distribution)
                    for name, distribution in proto.percentile_stats.items()
                },
                scalar_stats=dict(proto.scalar_stats),
            )

    since: datetime
    until: datetime
    request_count: int
    request_count_by_status_code: dict[int, int]
    request_rate_per_second: float
    request_percentile_stats: dict[str, StatsPercentileDistribution]
    container_started_count: int
    container_error_count: int
    container_creating_at_end_count: int
    container_total_count: int
    container_percentile_stats: dict[str, StatsPercentileDistribution]
    inference: InferenceStats | None

    @classmethod
    def _from_proto(cls, proto: api_pb2.ServerGetTimeRangeStatsResponse) -> "ServerStats":
        return cls(
            since=proto.since.ToDatetime(tzinfo=UTC),
            until=proto.until.ToDatetime(tzinfo=UTC),
            request_count=proto.request_count,
            request_count_by_status_code={item.status_code: item.count for item in proto.request_count_by_status_code},
            request_rate_per_second=proto.request_rate_per_second,
            request_percentile_stats={
                name: StatsPercentileDistribution._from_proto(distribution)
                for name, distribution in proto.request_percentile_stats.items()
            },
            container_started_count=proto.container_started_count,
            container_error_count=proto.container_error_count,
            container_creating_at_end_count=proto.container_creating_at_end_count,
            container_total_count=proto.container_total_count,
            container_percentile_stats={
                name: StatsPercentileDistribution._from_proto(distribution)
                for name, distribution in proto.container_percentile_stats.items()
            },
            inference=ServerStats.InferenceStats._from_proto(proto.inference) if proto.HasField("inference") else None,
        )


@dataclass
class InputInfo:
    """Simple data structure storing information about a function input."""

    input_id: str
    function_call_id: str
    task_id: str
    status: InputStatus
    function_name: str
    module_name: str
    children: list["InputInfo"]


@dataclass(frozen=True)
class FileEntry:
    """A file or directory entry listed from a Modal volume."""

    path: str
    type: FileEntryType
    mtime: int
    size: int

    @classmethod
    def _from_proto(cls, proto: api_pb2.FileEntry) -> "FileEntry":
        return cls(
            path=proto.path,
            type=FileEntryType(proto.type),
            mtime=proto.mtime,
            size=proto.size,
        )


@dataclass(frozen=True)
class FileInfo:
    """Metadata for a file or directory entry in a Sandbox."""

    name: str
    path: str
    type: FileType
    size: int
    mode: int
    permissions: str
    owner: str
    group: str
    modified_time: float
    symlink_target: str | None

    def is_file(self) -> bool:
        """Return `True` if this entry is a regular file."""
        return self.type == FileType.FILE

    def is_dir(self) -> bool:
        """Return `True` if this entry is a directory."""
        return self.type == FileType.DIRECTORY

    def is_symlink(self) -> bool:
        """Return `True` if this entry is a symbolic link."""
        return self.type == FileType.SYMLINK


@dataclass
class FileWatchEvent:
    """A filesystem change event reported by `Sandbox.filesystem.watch()`.

    `paths` contains the absolute path(s) affected by the event. For most
    event types it holds a single entry. Rename operations are reported as
    `Modify` events: when both the source and destination fall within the
    watched scope, `paths` holds `[source, destination]`; when only one
    side of the rename is visible, `paths` holds that single path.
    """

    paths: list[str]
    type: FileWatchEventType


@dataclass(frozen=True)
class SandboxConnectCredentials:
    """Simple data structure storing credentials for making HTTP connections to a sandbox."""

    url: str
    token: str


class SandboxState(enum.Enum):
    """Lifecycle state of a Sandbox.

    Prefer the predicates (e.g. `is_running`) on `SandboxStatus` for lifecycle decisions. New states
    may be added, and states unknown to this version of the client are reported as `UNKNOWN`.
    `SandboxStatus.state_name` holds the state exactly as reported.
    """

    # Accepted, not yet scheduled
    CREATED = "created"
    # Assigned to a worker
    SCHEDULED = "scheduled"
    # Container is up and its entrypoint is executing
    STARTING = "starting"
    # Readiness probe is passing, or, if no readiness probe is configured, the Sandbox has started
    READY = "ready"
    # SIGINT sent to the Sandbox; in the process of shutting down
    TERMINATING = "terminating"
    # No longer running
    TERMINATED = "terminated"
    # Unknown to this version of the client; the state may have been added after this version
    UNKNOWN = "unknown"


class SandboxTerminationReason(enum.Enum):
    """The reason why a Sandbox terminated.

    New reasons may be added in the future, which may be represented to this version of the
    client as `UNKNOWN`.
    """

    # Exited on its own with code 0
    EXITED = "exited"
    # Exited on its own with a non-zero code
    FAILED = "failed"
    # Couldn't be set up before its command ran, e.g. because a Volume or CloudBucketMount couldn't
    # be mounted, or the Sandbox couldn't be restored from a snapshot
    START_FAILED = "start_failed"
    # Terminated via the API
    USER_TERMINATED = "user_terminated"
    # Host was preempted by the platform
    PREEMPTED = "preempted"
    # Over its memory request while the host was short on memory
    MEMORY_CONTENTION = "memory_contention"
    # Thrashing at its memory limit
    MEMORY_THRASHING = "memory_thrashing"
    # Over its memory limit
    MEMORY_LIMIT = "memory_limit"
    # Hit its timeout
    TIMEOUT = "timeout"
    # Hit its idle timeout while idle
    IDLE_TIMEOUT = "idle_timeout"
    # Killed due to a platform error; see `message`
    PLATFORM_ERROR = "platform_error"
    # Violated a security policy
    SECURITY_POLICY = "security_policy"
    # The Workspace or Environment reached its spend limit
    SPEND_LIMIT = "spend_limit"
    # Its App was stopped
    APP_STOPPED = "app_stopped"
    # Wasn't scheduled in time, e.g. because no capacity was available
    SCHEDULING_TIMEOUT = "scheduling_timeout"
    # Not reported, or added after this version of the client
    UNKNOWN = "unknown"


_K = TypeVar("_K")
_E = TypeVar("_E", bound=enum.Enum)

# Each member's value in the API. `Value()` raises for a member the API doesn't have, so a misspelled
# member fails on import instead of being reported as `UNKNOWN`.
_SANDBOX_STATES = {
    api_pb2.SandboxStatus.State.Value(f"STATE_{state.value.upper()}"): state
    for state in SandboxState
    if state is not SandboxState.UNKNOWN
}
_SANDBOX_TERMINATION_REASONS = {
    api_pb2.SandboxStatus.TerminationReason.Value(f"TERMINATION_REASON_{reason.value.upper()}"): reason
    for reason in SandboxTerminationReason
    if reason is not SandboxTerminationReason.UNKNOWN
}


def _first_known(known: Mapping[_K, _E], values: Iterable[_K]) -> _E | None:
    """Return the member in `known` for the first of `values` this client knows, if any."""
    for value in values:
        if value in known:
            return known[value]
    return None


@dataclass(frozen=True, repr=False)
class SandboxStatus:
    """A snapshot of a Sandbox's lifecycle, returned by `Sandbox.status()`.

    Prefer the predicates `is_running` and `terminated_with_error` for lifecycle decisions: their
    meaning stays the same as new states and termination reasons are added.

    To check for a specific state or termination reason, compare `state` or `termination_reason`
    with `==`, e.g. `status.termination_reason == SandboxTerminationReason.PREEMPTED`. These hold
    the closest value this version of the client recognizes.

    `state_name` and `termination_reason_name` hold the values exactly as reported, which may be
    newer than this client. Use them for display and logging; the status's repr shows them too.

    `since` is when the Sandbox entered its current state, e.g. when it became ready or when it
    terminated. `deadline` is set only while the Sandbox is terminating: it's when the Sandbox will
    be killed if it hasn't exited by then. Both are timezone-aware datetimes in UTC.
    """

    state: SandboxState
    # The state exactly as reported, e.g. "ready". Use `state` for lifecycle decisions so your
    # application doesn't break when the server reports newer states than this client. Use
    # `state_name` for display and logging.
    state_name: str
    # Why the Sandbox is terminating or terminated, or UNKNOWN if not reported; None in other states
    termination_reason: SandboxTerminationReason | None
    # The reason exactly as reported, e.g. "timeout". Use `termination_reason` for lifecycle
    # decisions so your application doesn't break when the server reports newer reasons than this
    # client. Use `termination_reason_name` for display and logging.
    termination_reason_name: str | None
    exit_code: int | None  # The process's exit code, or None if it isn't known
    message: str | None  # Human-readable detail
    since: datetime  # When the Sandbox entered its current state
    deadline: datetime | None  # While terminating, when the process will be killed
    is_running: bool  # The Sandbox's process is executing, including while terminating
    # Once terminated: whether it ended in error, e.g. because it exited with a non-zero code or hit
    # its timeout. Terminating it via the API or hitting its idle timeout is not an error.
    terminated_with_error: bool | None

    def __repr__(self) -> str:
        return (
            f"SandboxStatus(state={self.state_name!r}, termination_reason={self.termination_reason_name!r}, "
            f"exit_code={self.exit_code!r}, "
            f"message={self.message!r}, since={self.since!r}, deadline={self.deadline!r}, "
            f"is_running={self.is_running!r}, "
            f"terminated_with_error={self.terminated_with_error!r})"
        )

    @classmethod
    def _from_proto(cls, proto: api_pb2.SandboxStatus) -> "SandboxStatus":
        # A value may be newer than this client, so report the first of its fallbacks this client knows.
        state = _first_known(_SANDBOX_STATES, (proto.state, *proto.state_fallbacks)) or SandboxState.UNKNOWN
        termination_reason = termination_reason_name = None
        if state in (SandboxState.TERMINATING, SandboxState.TERMINATED):
            reasons = (proto.termination_reason, *proto.termination_reason_fallbacks)
            termination_reason = _first_known(_SANDBOX_TERMINATION_REASONS, reasons) or SandboxTerminationReason.UNKNOWN
            termination_reason_name = proto.termination_reason_str or termination_reason.value
        return cls(
            state=state,
            state_name=proto.state_str or state.value,
            termination_reason=termination_reason,
            termination_reason_name=termination_reason_name,
            exit_code=proto.exit_code if proto.HasField("exit_code") else None,
            message=proto.message if proto.HasField("message") else None,
            since=proto.since.ToDatetime(tzinfo=UTC),
            deadline=proto.deadline.ToDatetime(tzinfo=UTC) if proto.HasField("deadline") else None,
            is_running=proto.is_running,
            terminated_with_error=(proto.terminated_with_error if proto.HasField("terminated_with_error") else None),
        )


@dataclass(frozen=True)
class WorkspaceMemberInfo:
    """Metadata about a Workspace member."""

    name: str
    email: str
    user_id: str
    role: str
    joined_at: datetime
    last_active_at: Optional[datetime]  # None if the member has never been active


@dataclass(frozen=True)
class TokenData:
    """A token ID / secret pair."""

    token_id: str
    token_secret: str
    expires_at: datetime | None


@dataclass(frozen=True)
class MemberTokenInfo:
    name: str | None
    token_id: str
    user_id: str
    username: str
    created_at: datetime
    last_used_at: datetime | None
    expires_at: datetime | None
    disabled: bool

    @classmethod
    def _from_proto(cls, proto: api_pb2.TokensListResponse.Token) -> "MemberTokenInfo":
        return cls(
            name=proto.name if proto.name else None,
            token_id=proto.token_id,
            user_id=proto.user_id,
            username=proto.member_displayname,
            created_at=datetime.fromtimestamp(proto.created_at, UTC),
            last_used_at=datetime.fromtimestamp(proto.last_used_at, UTC) if proto.last_used_at else None,
            expires_at=datetime.fromtimestamp(proto.expires_at, UTC) if proto.expires_at else None,
            disabled=proto.disabled,
        )


@dataclass(frozen=True)
class ServiceUserInfo:
    """A lightweight dataclass containing metadata about a Modal Service User."""

    @dataclass(frozen=True)
    class TokenMetadata:
        token_id: str
        expires_at: datetime | None

    service_user_id: str
    name: str
    created_by: str
    created_at: datetime
    last_used_at: datetime | None
    expires_at: datetime | None

    # Environment Name -> Role
    environment_roles: dict[str, str]

    tokens: list[TokenMetadata]

    @property
    def token_id(self):
        from modal._utils.deprecation import deprecation_warning

        deprecation_warning((2026, 11, 19), "`ServiceUserInfo.token_id` is deprecated. Use `.token_ids` instead.")
        if len(self.tokens) == 0:
            return ""

        return self.tokens[0].token_id

    @classmethod
    def _from_proto(cls, proto: api_pb2.ServiceUser) -> "ServiceUserInfo":
        created_at = datetime.fromtimestamp(proto.created_at, tz=UTC)
        last_used_at = datetime.fromtimestamp(proto.last_used_at, tz=UTC) if proto.last_used_at else None
        expires_at = datetime.fromtimestamp(proto.expires_at, tz=UTC) if proto.expires_at else None

        environment_roles: dict[str, str] = {}
        for item in proto.environment_roles:
            environment_roles[item.environment_name] = item.role_str

        return cls(
            service_user_id=proto.service_user_id,
            name=proto.name,
            created_by=proto.created_by,
            created_at=created_at,
            last_used_at=last_used_at,
            expires_at=expires_at,
            environment_roles=environment_roles,
            tokens=[
                ServiceUserInfo.TokenMetadata(
                    t.token_id,
                    t.expires_at.ToDatetime(UTC) if t.HasField("expires_at") else None,
                )
                for t in proto.tokens
            ],
        )


@dataclass(frozen=True)
class ProxyTokenInfo:
    """Metadata about a proxy token, not including the token secret."""

    token_id: str
    created_at: datetime
    scoped: bool
    name: str = ""
    created_by: str = ""


@dataclass(frozen=True)
class WorkspaceSettings:
    """Current settings for the workspace."""

    default_environment: str
    image_builder_version: str


@dataclass(slots=True, frozen=True)
class BillingReportItem:
    """Costs generated by a specific object during a specific time interval."""

    object_id: str
    description: str
    environment_name: str
    interval_start: datetime
    cost: Decimal
    cost_by_resource: dict[str, Decimal]
    tags: dict[str, str]

    def __getitem__(self, key: str) -> Any:
        """mdmd:hidden"""
        if key not in self.__slots__:
            raise KeyError(key)

        return getattr(self, key)

    def __setitem__(self, key: str, _: Any):
        """mdmd:hidden"""
        raise FrozenInstanceError(f"cannot assign to field {key!r}")

    def keys(self) -> Iterable[str]:
        """mdmd:hidden"""
        yield from self.__slots__

    def values(self) -> Iterable[Any]:
        """mdmd:hidden"""
        for k in self.__slots__:
            yield getattr(self, k)

    def items(self) -> Iterable[tuple[str, Any]]:
        """mdmd:hidden"""
        for k in self.__slots__:
            yield k, getattr(self, k)

    @classmethod
    def _from_proto(cls, pb_item: "api_pb2.WorkspaceBillingReportItem") -> "BillingReportItem":
        return cls(
            object_id=pb_item.object_id,
            description=pb_item.description,
            environment_name=pb_item.environment_name,
            interval_start=pb_item.interval.ToDatetime().replace(tzinfo=UTC),
            cost=Decimal(pb_item.cost),
            cost_by_resource={k: Decimal(v) for k, v in pb_item.cost_by_resource.items()},
            tags=dict(pb_item.tags),
        )


def _optional_field(pb: Message, field: str) -> Any:
    return getattr(pb, field) if pb.HasField(field) else None


def _optional_timestamp(pb: Message, field: str) -> datetime | None:
    timestamp: Timestamp | None = _optional_field(pb, field)
    return timestamp.ToDatetime(tzinfo=UTC) if timestamp is not None else None


@dataclass(frozen=True, slots=True)
class SandboxExecEvent:
    """A Sandbox command execution. `command` is only the first argument (argv[0])."""

    command: str
    exit_code: int | None
    bytes_in: int | None
    bytes_stdout: int | None
    bytes_stderr: int | None
    received_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    type: Literal["exec"] = field(default="exec", init=False, repr=False)

    @property
    def duration(self) -> timedelta | None:
        if self.started_at is None or self.finished_at is None:
            return None
        return self.finished_at - self.started_at

    @classmethod
    def _from_proto(cls, pb: api_pb2.SandboxExecEvent) -> "SandboxExecEvent":
        return cls(
            command=pb.command,
            exit_code=_optional_field(pb, "exit_code"),
            bytes_in=_optional_field(pb, "bytes_in"),
            bytes_stdout=_optional_field(pb, "bytes_stdout"),
            bytes_stderr=_optional_field(pb, "bytes_stderr"),
            received_at=pb.received_at.ToDatetime(tzinfo=UTC),
            started_at=_optional_timestamp(pb, "started_at"),
            finished_at=_optional_timestamp(pb, "finished_at"),
        )


@dataclass(frozen=True, slots=True)
class SandboxTCPEvent:
    """A TCP connection received by a Sandbox."""

    source_ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None
    """The client's IP address, or `None` if it was not recorded or could not be parsed."""
    port: int
    bytes_in: int | None
    bytes_out: int | None
    error_reason: str | None
    received_at: datetime
    connected_at: datetime | None
    closed_at: datetime | None
    type: Literal["tcp"] = field(default="tcp", init=False, repr=False)

    @property
    def duration(self) -> timedelta | None:
        return self.closed_at - self.received_at if self.closed_at is not None else None

    @classmethod
    def _from_proto(cls, pb: api_pb2.SandboxTcpEvent) -> "SandboxTCPEvent":
        return cls(
            source_ip=_parse_ip_address(pb.source_ip),
            port=pb.port,
            bytes_in=_optional_field(pb, "bytes_in"),
            bytes_out=_optional_field(pb, "bytes_out"),
            error_reason=_optional_field(pb, "error_reason"),
            received_at=pb.received_at.ToDatetime(tzinfo=UTC),
            connected_at=_optional_timestamp(pb, "connected_at"),
            closed_at=_optional_timestamp(pb, "closed_at"),
        )


@dataclass(frozen=True, slots=True)
class SandboxHTTPEvent:
    """An HTTP request received by a Sandbox. `path` excludes the query string."""

    method: str
    path: str
    status_code: int | None
    source_ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None
    """The client's IP address, or `None` if it was not recorded or could not be parsed."""
    port: int
    bytes_in: int | None
    bytes_out: int | None
    received_at: datetime
    connected_at: datetime | None
    upgraded_at: datetime | None
    finished_at: datetime | None
    type: Literal["http"] = field(default="http", init=False, repr=False)

    @property
    def duration(self) -> timedelta | None:
        return self.finished_at - self.received_at if self.finished_at is not None else None

    @property
    def websocket(self) -> bool:
        """Whether the request was upgraded to a WebSocket connection."""
        return self.upgraded_at is not None

    @classmethod
    def _from_proto(cls, pb: api_pb2.SandboxHttpEvent) -> "SandboxHTTPEvent":
        return cls(
            method=pb.method,
            path=pb.path,
            status_code=_optional_field(pb, "status_code"),
            source_ip=_parse_ip_address(pb.source_ip),
            port=pb.port,
            bytes_in=_optional_field(pb, "bytes_in"),
            bytes_out=_optional_field(pb, "bytes_out"),
            received_at=pb.received_at.ToDatetime(tzinfo=UTC),
            connected_at=_optional_timestamp(pb, "connected_at"),
            upgraded_at=_optional_timestamp(pb, "upgraded_at"),
            finished_at=_optional_timestamp(pb, "finished_at"),
        )


SandboxEvent = SandboxExecEvent | SandboxTCPEvent | SandboxHTTPEvent


@dataclass(slots=True, frozen=True)
class SandboxGroupStats:
    """Statistics for a group of Sandboxes over a time range."""

    tags: dict[str, str | None]
    cost: Decimal
    cost_by_resource: dict[str, Decimal]

    @classmethod
    def _from_proto(cls, pb: "api_pb2.SandboxStatsGroup") -> "SandboxGroupStats":
        return cls(
            tags={name: tag.value if tag.HasField("value") else None for name, tag in pb.tags.items()},
            cost=Decimal(pb.cost_str),
            cost_by_resource={resource: Decimal(cost) for resource, cost in pb.cost_by_resource_str.items()},
        )


@dataclass(slots=True, frozen=True)
class SandboxStats:
    """Statistics for a single Sandbox over a time range."""

    since: datetime
    until: datetime
    duration: timedelta
    percentile_stats: dict[str, StatsPercentileDistribution]
    cost: Decimal | None
    cost_by_resource: dict[str, Decimal]
    billed_cpu_core_seconds: float
    billed_memory_gib_seconds: float

    @classmethod
    def _from_proto(cls, pb: "api_pb2.SandboxGetStatsResponse") -> "SandboxStats":
        return cls(
            since=pb.since.ToDatetime(tzinfo=UTC),
            until=pb.until.ToDatetime(tzinfo=UTC),
            duration=timedelta(hours=pb.duration_hours),
            percentile_stats={k: StatsPercentileDistribution._from_proto(v) for k, v in pb.percentile_stats.items()},
            cost=Decimal(pb.cost) if pb.HasField("cost") else None,
            cost_by_resource={resource: Decimal(cost) for resource, cost in pb.cost_by_resource.items()},
            billed_cpu_core_seconds=pb.billed_cpu_core_seconds,
            billed_memory_gib_seconds=pb.billed_memory_gib_seconds,
        )


@dataclass(slots=True, frozen=True)
class WorkspaceBillingSummary:
    start: datetime
    end: datetime
    metered_cost: Decimal
    metered_cost_breakdown: dict[str, Decimal]
    adjustments: dict[str, Decimal]
    billed_cost: Decimal

    @classmethod
    def _from_proto(cls, pb_item: api_pb2.WorkspaceBillingSummaryResponse) -> "WorkspaceBillingSummary":
        metered_cost_breakdown = {}
        for key, value in pb_item.metered_cost_breakdown.items():
            if value == "":
                value = "0"

            metered_cost_breakdown[key] = Decimal(value)

        adjustments = {}
        for key, value in pb_item.adjustments.items():
            if value == "":
                value = "0"

            adjustments[key] = Decimal(value)

        return cls(
            start=pb_item.start_timestamp.ToDatetime(UTC),
            end=pb_item.end_timestamp.ToDatetime(UTC),
            metered_cost=Decimal(pb_item.metered_cost),
            billed_cost=Decimal(pb_item.billed_cost),
            metered_cost_breakdown=metered_cost_breakdown,
            adjustments=adjustments,
        )


@dataclass(slots=True, frozen=True)
class EnvironmentBillingSummary:
    start: datetime
    end: datetime
    metered_cost: Decimal
    metered_cost_breakdown: dict[str, Decimal]

    @classmethod
    def _from_proto(cls, pb_item: api_pb2.EnvironmentBillingSummaryResponse) -> "EnvironmentBillingSummary":
        metered_cost_breakdown = {}
        for key, value in pb_item.metered_cost_breakdown.items():
            if value == "":
                value = "0"

            metered_cost_breakdown[key] = Decimal(value)

        return cls(
            start=pb_item.start_timestamp.ToDatetime(UTC),
            end=pb_item.end_timestamp.ToDatetime(UTC),
            metered_cost=Decimal(pb_item.metered_cost),
            metered_cost_breakdown=metered_cost_breakdown,
        )


@dataclass(slots=True, frozen=True)
class FunctionAutoscalerSettings:
    min_containers: int | None
    max_containers: int | None
    scaledown_window: int | None
    buffer_containers: int | None

    @classmethod
    def _from_proto(cls, pb_item: api_pb2.AutoscalerSettings) -> "FunctionAutoscalerSettings":
        return cls(
            min_containers=pb_item.min_containers if pb_item.HasField("min_containers") else None,
            max_containers=pb_item.max_containers if pb_item.HasField("max_containers") else None,
            scaledown_window=pb_item.scaledown_window if pb_item.HasField("scaledown_window") else None,
            buffer_containers=pb_item.buffer_containers if pb_item.HasField("buffer_containers") else None,
        )


@dataclass(slots=True, frozen=True)
class ServerAutoscalerSettings:
    target_concurrency: int | float | None
    min_containers: int | None
    max_containers: int | None
    buffer_containers: int | None
    scaleup_window: int | None
    scaledown_window: int | None

    @classmethod
    def _from_proto(cls, pb_item: api_pb2.AutoscalerSettings) -> "ServerAutoscalerSettings":
        if pb_item.HasField("target_concurrency_float"):
            target_concurrency = pb_item.target_concurrency_float
        elif pb_item.HasField("target_concurrency"):
            target_concurrency = pb_item.target_concurrency
        else:
            target_concurrency = None

        return cls(
            min_containers=pb_item.min_containers if pb_item.HasField("min_containers") else None,
            max_containers=pb_item.max_containers if pb_item.HasField("max_containers") else None,
            buffer_containers=pb_item.buffer_containers if pb_item.HasField("buffer_containers") else None,
            scaleup_window=pb_item.scaleup_window if pb_item.HasField("scaleup_window") else None,
            scaledown_window=pb_item.scaledown_window if pb_item.HasField("scaledown_window") else None,
            target_concurrency=target_concurrency,
        )


@dataclass(frozen=True)
class VolumeMountInfo:
    name: str | None
    volume_id: str | None  # None if the object has not yet been hydrated
    read_only: bool
    sub_path: str | None

    def __post_init__(self):
        assert (self.name is not None) or (self.volume_id is not None)


@dataclass(frozen=True)
class CloudBucketMountInfo:
    bucket_name: str
    bucket_type: Literal["s3", "r2", "gcp"]
    read_only: bool
    key_prefix: str | None

    @classmethod
    def _from_proto(cls, cbm: api_pb2.CloudBucketMount) -> "CloudBucketMountInfo":
        return cls(
            cbm.bucket_name,
            "r2"
            if cbm.bucket_type == api_pb2.CloudBucketMount.BucketType.R2
            else "gcp"
            if cbm.bucket_type == api_pb2.CloudBucketMount.BucketType.GCP
            else "s3",
            cbm.read_only,
            cbm.key_prefix or None,
        )


@dataclass(frozen=True)
class FunctionInfo:
    """A simple data structure containing static info about a Function handle."""

    @dataclass(frozen=True)
    class _InnerServerInfo:
        """mdmd:hidden"""

        server_url: str
        port: int
        unauthenticated: bool
        h2_enabled: bool
        routing_region: str | None
        sessioned: bool
        startup_timeout: int
        exit_grace_period: int

    @dataclass(frozen=True)
    class WebInfo:
        # `web_url` is an empty string if the handle is not yet hydrated
        web_url: str
        # `method` is not None iff the function is from `@modal.fastapi_endpoint` (kind == "function")
        method: str | None
        unauthenticated: bool

        @classmethod
        def _from_proto(cls, url: str, webhook_config: api_pb2.WebhookConfig) -> "FunctionInfo.WebInfo":
            return cls(
                web_url=url,
                method=webhook_config.method if webhook_config.method else None,
                unauthenticated=not webhook_config.requires_proxy_auth,
            )

    @dataclass(frozen=True)
    class ImageInfo:
        image_name: str | None
        image_id: str | None  # None if the object has not yet been hydrated

    @dataclass(frozen=True)
    class ClusterInfo:
        size: int
        rdma: bool
        fabric_size: int | None

    @dataclass(frozen=True)
    class BatchingInfo:
        max_batch_size: int
        wait_ms: int

    @dataclass(frozen=True)
    class ConcurrencyInfo:
        max_inputs: int | None
        target_inputs: int | None

    cpu: float | tuple[float, float] | None
    memory_mib: int | tuple[int, int] | None
    gpus: list[tuple[str, int]]
    ephemeral_disk_mib: int | None

    image_info: ImageInfo

    startup_timeout: int | None
    timeout: int
    max_retries: int | None

    nonpreemptible: bool
    regions: list[str] | None
    routing_region: str | None
    cloud: str | None

    cluster_info: ClusterInfo | None
    batching_info: BatchingInfo | None
    concurrency_info: ConcurrencyInfo | None

    schedule: str | None

    restrict_modal_access: bool
    block_network: bool
    single_use_containers: bool

    volumes: dict[str, VolumeMountInfo]
    cloud_bucket_mounts: dict[str, CloudBucketMountInfo]
    secrets: list[str]

    web_info: WebInfo | None

    method_names: list[str] | None
    method_details: dict[str, WebInfo] | None

    # If the calling Function is a Server's service function, this holds the private fields that we
    # need to pass to ServerInfo
    _inner_server_info: _InnerServerInfo | None = field(repr=False)

    @classmethod
    def _from_function_proto(cls, function_data: api_pb2.FunctionData) -> "FunctionInfo":
        functions = function_data.ranked_functions

        if len(functions) == 0:
            raise ValueError("Could not parse FunctionData proto - no functions provided")

        # note: the only thing that isn't shared across all function copies in the FunctionData struct
        # is GPU information. Everything else can be extracted from the first Function struct in the
        # response.
        first_function = functions[0].function
        resources = first_function.resources

        cpu: float | tuple[float, float] | None
        if resources.milli_cpu_max > 0:
            cpu = (resources.milli_cpu / 1000, resources.milli_cpu_max / 1000)
        elif resources.milli_cpu > 0:
            cpu = resources.milli_cpu / 1000
        else:
            cpu = None

        memory_mib: int | tuple[int, int] | None
        if resources.memory_mb_max > 0:
            # todo(ayush): this should be `(resources.memory_mb, resources.memory_mb_max)`
            memory_mib = resources.memory_mb_max
        elif resources.memory_mb > 0:
            memory_mib = resources.memory_mb
        else:
            memory_mib = None

        if resources.ephemeral_disk_mb > 0:
            ephemeral_disk_mib = resources.ephemeral_disk_mb
        else:
            ephemeral_disk_mib = None

        gpus = []
        for fn in functions:
            # note: we can't do `.HasField("gpu_config")` because in some places, non-GPU functions
            # set an empty GPUConfig instead of not setting a config, meaning that `HasField` returns
            # true despite the function not actually requesting a GPU.
            if fn.function.resources.gpu_config.count == 0:
                continue

            gpus.append(
                (
                    fn.function.resources.gpu_config.gpu_type,
                    fn.function.resources.gpu_config.count,
                )
            )

        scheduler_placement = first_function.scheduler_placement
        nonpreemptible = scheduler_placement.nonpreemptible
        if scheduler_placement.regions:
            regions = list(scheduler_placement.regions)
        else:
            regions = None

        if first_function.cloud_provider_str:
            cloud = first_function.cloud_provider_str
        else:
            cloud = None

        if not function_data.HasField("schedule"):
            schedule = None
        else:
            from modal._utils.function_utils import get_schedule_str

            schedule = get_schedule_str(function_data.schedule)

        volumes = {
            vm.mount_path: VolumeMountInfo(None, vm.volume_id, vm.read_only, vm.sub_path or None)
            for vm in first_function.volume_mounts
        }

        cloud_bucket_mounts = {}
        for cbm in first_function.cloud_bucket_mounts:
            cloud_bucket_mounts[cbm.mount_path] = CloudBucketMountInfo._from_proto(cbm)

        webhook_info: FunctionInfo.WebInfo | None = None
        if function_data.webhook_config.type != api_pb2.WEBHOOK_TYPE_UNSPECIFIED:
            webhook_info = FunctionInfo.WebInfo._from_proto(function_data.web_url, function_data.webhook_config)

        method_names: list[str] = []
        method_details: dict[str, FunctionInfo.WebInfo] = {}
        for name, method_def in function_data.method_definitions.items():
            method_names.append(name)

            if method_def.webhook_config.type != api_pb2.WEBHOOK_TYPE_UNSPECIFIED:
                method_details[name] = FunctionInfo.WebInfo._from_proto(method_def.web_url, method_def.webhook_config)

        cluster_info: FunctionInfo.ClusterInfo | None = None
        if function_data._experimental_group_size > 0:
            cluster_info = FunctionInfo.ClusterInfo(
                size=function_data._experimental_group_size,
                rdma=resources.rdma,
                fabric_size=function_data._experimental_fabric_size or None,
            )

        batching_info: FunctionInfo.BatchingInfo | None = None
        if first_function.batch_max_size > 0:
            batching_info = FunctionInfo.BatchingInfo(
                max_batch_size=first_function.batch_max_size,
                wait_ms=first_function.batch_linger_ms,
            )

        concurrency_info: FunctionInfo.ConcurrencyInfo | None = None
        if first_function.max_concurrent_inputs > 0 or first_function.target_concurrent_inputs > 0:
            concurrency_info = FunctionInfo.ConcurrencyInfo(
                max_inputs=first_function.max_concurrent_inputs if first_function.max_concurrent_inputs else None,
                target_inputs=first_function.target_concurrent_inputs
                if first_function.target_concurrent_inputs
                else None,
            )

        inner_server_info: FunctionInfo._InnerServerInfo | None = None
        if function_data.HasField("http_config"):
            inner_server_info = FunctionInfo._InnerServerInfo(
                port=function_data.http_config.port,
                unauthenticated=function_data.http_config.unauthenticated,
                h2_enabled=function_data.http_config.h2_enabled,
                routing_region=function_data.http_config.proxy_regions[0]
                if function_data.http_config.proxy_regions
                else None,
                server_url=function_data.flash_service_urls[0] if function_data.flash_service_urls else "",
                sessioned=function_data.is_sessioned,
                # different from the top level startup timeout (i.e. the one passed to app.function())
                startup_timeout=function_data.http_config.startup_timeout,
                exit_grace_period=function_data.http_config.exit_grace_period,
            )

        return cls(
            cpu=cpu,
            memory_mib=memory_mib,
            gpus=gpus,
            ephemeral_disk_mib=ephemeral_disk_mib,
            # ---
            image_info=FunctionInfo.ImageInfo(None, first_function.image_id),
            # ---
            startup_timeout=function_data.http_config.startup_timeout,
            timeout=function_data.timeout_secs,
            max_retries=first_function.retry_policy.retries if first_function.HasField("retry_policy") else None,
            # ---
            nonpreemptible=nonpreemptible,
            regions=regions,
            routing_region=function_data.routing_region,
            cloud=cloud,
            # ---
            cluster_info=cluster_info,
            batching_info=batching_info,
            concurrency_info=concurrency_info,
            # ---
            schedule=schedule,
            # ---
            block_network=first_function.block_network,
            restrict_modal_access=first_function.untrusted,
            single_use_containers=first_function.single_use_containers,
            # ---
            volumes=volumes,
            cloud_bucket_mounts=cloud_bucket_mounts,
            secrets=list(first_function.secret_ids),
            # ---
            web_info=webhook_info,
            # ---
            method_names=method_names or None,
            method_details=method_details if method_names else None,
            # ---
            _inner_server_info=inner_server_info,
        )


@dataclass(frozen=True)
class ServerContainerInfo:
    """Information about a container serving requests for a Server."""

    container_id: str
    host: str
    port: int


@dataclass(frozen=True)
class ServerInfo:
    """A simple data structure containing static info about a Server handle."""

    @dataclass(frozen=True)
    class ImageInfo:
        image_name: str | None
        image_id: str | None  # None if the object has not yet been hydrated

    @dataclass(frozen=True)
    class ClusterInfo:
        size: int
        rdma: bool
        fabric_size: int | None

    server_url: str
    port: int
    unauthenticated: bool
    h2_enabled: bool
    routing_region: str | None
    sessioned: bool
    startup_timeout: int
    exit_grace_period: int

    image_info: ImageInfo

    cpu: float | tuple[float, float] | None
    memory_mib: int | tuple[int, int] | None
    gpus: list[tuple[str, int]]
    ephemeral_disk_mib: int | None

    nonpreemptible: bool
    compute_regions: list[str] | None
    cloud: str | None

    cluster_info: ClusterInfo | None

    volumes: dict[str, VolumeMountInfo]
    cloud_bucket_mounts: dict[str, CloudBucketMountInfo]
    secrets: list[str]

    @classmethod
    def _from_function_info(cls, info: FunctionInfo) -> "ServerInfo":
        assert info._inner_server_info is not None

        return cls(
            server_url=info._inner_server_info.server_url,
            port=info._inner_server_info.port,
            unauthenticated=info._inner_server_info.unauthenticated,
            h2_enabled=info._inner_server_info.h2_enabled,
            routing_region=info._inner_server_info.routing_region,
            sessioned=info._inner_server_info.sessioned,
            startup_timeout=info._inner_server_info.startup_timeout,
            exit_grace_period=info._inner_server_info.exit_grace_period,
            # ---
            image_info=ServerInfo.ImageInfo(
                image_name=info.image_info.image_name,
                image_id=info.image_info.image_id,
            ),
            # ---
            cpu=info.cpu,
            memory_mib=info.memory_mib,
            gpus=list(info.gpus),
            ephemeral_disk_mib=info.ephemeral_disk_mib,
            # ---
            nonpreemptible=info.nonpreemptible,
            compute_regions=list(info.regions) if info.regions is not None else None,
            cloud=info.cloud,
            # ---
            cluster_info=ServerInfo.ClusterInfo(
                size=info.cluster_info.size,
                rdma=info.cluster_info.rdma,
                fabric_size=info.cluster_info.fabric_size,
            )
            if info.cluster_info
            else None,
            # ---
            volumes=dict(info.volumes),
            cloud_bucket_mounts=dict(info.cloud_bucket_mounts),
            secrets=[s for s in info.secrets],
        )


@dataclass(frozen=True)
class ServerSessionCredentials:
    """Credentials for a sticky session on a Server.

    Requests carrying `token` are routed to the same container.
    """

    session_id: str  # Identifier of this session, for display and logging
    token: str  # Session token to send with every request


class AppState(str, enum.Enum):
    EPHEMERAL = "ephemeral"
    DETACHED = "detached"
    DEPLOYED = "deployed"
    STOPPING = "stopping"
    STOPPED = "stopped"
    INITIALIZING = "initializing"
    DISABLED = "disabled"


@dataclass
class AppLifecycle:
    """Timestamps and attributions for events in an App's lifecycle.

    Timestamps or attributions may be None when they do not apply to this App
    (e.g., App is not deployed, App was not explicitly stopped).
    """

    state: AppState
    version: int | None
    created_at: datetime
    created_by: str
    deployed_at: datetime | None
    deployed_by: str | None
    stopped_at: datetime | None
    stopped_by: str | None

    @classmethod
    def _from_proto(cls, proto: api_pb2.AppLifecycle) -> "AppLifecycle":
        proto_to_state = {
            api_pb2.AppState.APP_STATE_UNSPECIFIED: AppState.EPHEMERAL,
            api_pb2.AppState.APP_STATE_EPHEMERAL: AppState.EPHEMERAL,
            api_pb2.AppState.APP_STATE_DETACHED: AppState.DETACHED,
            api_pb2.AppState.APP_STATE_DEPLOYED: AppState.DEPLOYED,
            api_pb2.AppState.APP_STATE_STOPPING: AppState.STOPPING,
            api_pb2.AppState.APP_STATE_STOPPED: AppState.STOPPED,
            api_pb2.AppState.APP_STATE_INITIALIZING: AppState.INITIALIZING,
            api_pb2.AppState.APP_STATE_DISABLED: AppState.DISABLED,
            api_pb2.AppState.APP_STATE_DETACHED_DISCONNECTED: AppState.DETACHED,
        }
        return cls(
            state=proto_to_state[proto.app_state],
            version=proto.version if proto.version else None,
            deployed_by=proto.deployed_by if proto.deployed_by else None,
            stopped_at=datetime.fromtimestamp(proto.stopped_at, tz=UTC) if proto.stopped_at > 0 else None,
            stopped_by=proto.stopped_by if proto.stopped_by else None,
            created_by=proto.created_by,
            deployed_at=datetime.fromtimestamp(proto.deployed_at, tz=UTC) if proto.deployed_at > 0 else None,
            created_at=datetime.fromtimestamp(proto.created_at, tz=UTC),
        )


@dataclass(frozen=True)
class AppInfo:
    """Information about a modal App, including its lifecycle and member Functions and Servers."""

    app_id: str
    description: str
    lifecycle: AppLifecycle
    functions: dict[str, str]  # function name -> id
    servers: dict[str, str]  # server name -> id

    @classmethod
    def _from_proto(cls, proto: api_pb2.AppHandleMetadata, app_id: str) -> "AppInfo":
        return cls(
            description=proto.description,
            lifecycle=AppLifecycle._from_proto(proto.lifecycle),
            functions=dict(proto.functions),
            servers=dict(proto.servers),
            app_id=app_id,
        )


@dataclass(frozen=True)
class AppStats:
    """App-wide statistics over [since, until), with current Functions and Servers indexed by name.

    Lifecycle metadata describes the App when queried, including for historical windows.
    """

    @dataclass(frozen=True)
    class CallCounts:
        """Completed Function inputs; each map item counts separately."""

        total: int
        succeeded: int
        failed: int

    @dataclass(frozen=True)
    class ContainerCounts:
        """Terminal container errors and distinct containers reporting resource activity in the window."""

        errors: int
        total: int

        @classmethod
        def _from_proto(cls, proto: api_pb2.AppContainerCounts) -> "AppStats.ContainerCounts":
            return cls(errors=proto.container_errors, total=proto.container_active_count)

    @dataclass(frozen=True)
    class FunctionCounts:
        """Function call and container counts."""

        calls: "AppStats.CallCounts"
        containers: "AppStats.ContainerCounts"

        @classmethod
        def _from_proto(cls, proto: api_pb2.AppFunctionCounts) -> "AppStats.FunctionCounts":
            return cls(
                AppStats.CallCounts(proto.calls.total, proto.calls.succeeded, proto.calls.failed),
                AppStats.ContainerCounts._from_proto(proto.containers),
            )

    @dataclass(frozen=True)
    class FunctionStats:
        """Object ID and counts for a Function."""

        object_id: str
        counts: "AppStats.FunctionCounts"

    @dataclass(frozen=True)
    class RequestCounts:
        """Server requests split into HTTP 1xx/2xx/3xx and all other outcomes, including status zero."""

        total: int
        ok: int
        failed: int

    @dataclass(frozen=True)
    class ServerCounts:
        """Server request and container counts."""

        requests: "AppStats.RequestCounts"
        containers: "AppStats.ContainerCounts"

        @classmethod
        def _from_proto(cls, proto: api_pb2.AppServerCounts) -> "AppStats.ServerCounts":
            return cls(
                AppStats.RequestCounts(proto.requests.total, proto.requests.ok, proto.requests.failed),
                AppStats.ContainerCounts._from_proto(proto.containers),
            )

    @dataclass(frozen=True)
    class ServerStats:
        """Object ID and counts for a Server."""

        object_id: str
        counts: "AppStats.ServerCounts"

    @dataclass(frozen=True)
    class FunctionStatsGroup(Mapping[str, "AppStats.FunctionStats"]):
        """Totals across current Functions, with individual Function stats keyed by name."""

        total: "AppStats.FunctionCounts"
        by_name: dict[str, "AppStats.FunctionStats"]

        def __getitem__(self, name: str) -> "AppStats.FunctionStats":
            return self.by_name[name]

        def __iter__(self) -> Iterator[str]:
            return iter(self.by_name)

        def __len__(self) -> int:
            return len(self.by_name)

    @dataclass(frozen=True)
    class ServerStatsGroup(Mapping[str, "AppStats.ServerStats"]):
        """Totals across current Servers, with individual Server stats keyed by name."""

        total: "AppStats.ServerCounts"
        by_name: dict[str, "AppStats.ServerStats"]

        def __getitem__(self, name: str) -> "AppStats.ServerStats":
            return self.by_name[name]

        def __iter__(self) -> Iterator[str]:
            return iter(self.by_name)

        def __len__(self) -> int:
            return len(self.by_name)

    @dataclass(frozen=True)
    class SandboxCounts:
        """Sandboxes that finished in the window and those that are live as of the until cutoff.

        Total is finished + live.
        """

        total: int
        finished: int
        live: int

    since: datetime
    until: datetime
    functions: FunctionStatsGroup
    servers: ServerStatsGroup
    sandboxes: SandboxCounts
    lifecycle: AppLifecycle
    deployment_count: int | None

    @classmethod
    def _from_proto(cls, proto: api_pb2.AppGetTimeRangeStatsResponse) -> "AppStats":
        return cls(
            since=proto.since.ToDatetime(tzinfo=UTC),
            until=proto.until.ToDatetime(tzinfo=UTC),
            functions=cls.FunctionStatsGroup(
                total=cls.FunctionCounts._from_proto(proto.functions.total),
                by_name={
                    name: cls.FunctionStats(row.object_id, cls.FunctionCounts._from_proto(row.counts))
                    for name, row in proto.functions.by_name.items()
                },
            ),
            servers=cls.ServerStatsGroup(
                total=cls.ServerCounts._from_proto(proto.servers.total),
                by_name={
                    name: cls.ServerStats(row.object_id, cls.ServerCounts._from_proto(row.counts))
                    for name, row in proto.servers.by_name.items()
                },
            ),
            sandboxes=cls.SandboxCounts(proto.sandboxes.total, proto.sandboxes.finished, proto.sandboxes.live),
            lifecycle=AppLifecycle._from_proto(proto.lifecycle),
            deployment_count=proto.deployment_count if proto.HasField("deployment_count") else None,
        )
