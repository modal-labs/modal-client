# Copyright Modal Labs 2023
import asyncio
import copy
import dataclasses
import inspect
import time
import typing
import warnings
from collections import OrderedDict
from collections.abc import AsyncGenerator, Callable, Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Literal

import typing_extensions
from google.protobuf.message import Message
from grpclib import Status
from synchronicity.combined_types import MethodWithAio

from modal._utils.logger import logger
from modal_proto import api_pb2
from modal_proto.modal_api_grpc import ModalClientModal

from ._function_variants import _FunctionOptions, _make_function_variant
from ._image import _Image
from ._load_context import LoadContext
from ._logs import LogsFilters
from ._logs_manager import _FunctionCallLogsManager, _FunctionLogsManager
from ._metrics import _FunctionMetricsManager
from ._object import _Object, live_method, live_method_gen
from ._output.pty import get_pty_info
from ._output.status import FunctionCreationStatus
from ._resolver import Resolver
from ._resources import convert_fn_config_to_resources_config
from ._runtime.execution_context import current_input_id, is_local
from ._serialization import (
    get_callable_schema,
    serialize,
)
from ._supports_logs import _LogQueryData
from ._traceback import print_server_warnings
from ._utils.async_utils import (
    TaskContext,
    aclosing,
    async_merge,
    callable_to_agen,
    deprecate_aio_usage,
    synchronizer,
    warn_if_generator_is_not_consumed,
)
from ._utils.auth_token_manager import _AuthTokenManager
from ._utils.blob_utils import (
    MAX_ASYNC_OBJECT_SIZE_BYTES,
    MAX_OBJECT_SIZE_BYTES,
    FunctionBlobTarget,
)
from ._utils.deprecation import GENERATOR_DEPRECATION_GUIDANCE, deprecation_warning
from ._utils.function_utils import (
    ATTEMPT_TIMEOUT_GRACE_PERIOD,
    OUTPUTS_TIMEOUT,
    FunctionSourceInfo,
    _create_input,
    _parse_retries,
    _process_result,
    _stream_function_call_data,
    get_function_type,
    get_schedule_str,
    is_async,
    normalize_fractional_target_concurrency,
    parse_gpu_config,
    validate_target_concurrency,
)
from ._utils.grpc_utils import Retry, RetryWarningMessage, is_class_function_lookup_error
from ._utils.mount_utils import validate_volumes, validate_volumes_by_object_id
from .call_graph import InputInfo, _reconstruct_call_graph
from .client import _Client
from .cloud_bucket_mount import _CloudBucketMount, cloud_bucket_mounts_to_proto
from .config import config
from .exception import (
    ExecutionError,
    InvalidError,
    NotFoundError,
    OutputExpiredError,
)
from .mount import _get_client_mount, _Mount
from .output import OutputManager
from .parallel_map import (
    _experimental_spawn_map_async,
    _experimental_spawn_map_sync,
    _for_each_async,
    _for_each_sync,
    _map_async,
    _map_invocation,
    _map_invocation_inputplane,
    _map_sync,
    _spawn_map_async,
    _spawn_map_invocation,
    _spawn_map_sync,
    _starmap_async,
    _starmap_sync,
    _SynchronizedQueue,
)
from .proxy import _Proxy
from .retries import MAX_INTERNAL_FAILURE_COUNT, Retries, RetryManager
from .schedule import Schedule
from .secret import _Secret
from .types import (
    CloudBucketMountInfo,
    FunctionAutoscalerSettings,
    FunctionCurrentStats,
    FunctionInfo,
    FunctionStats,
    ServerAutoscalerSettings,
    VolumeMountInfo,
)
from .volume import _Volume, _volume_to_mount_proto

if TYPE_CHECKING:
    import modal.app
    import modal.cls
    import modal.functions

_OBSERVABILITY_ONLY_APIS = (
    ".name",
    ".logs",
    ".metrics",
    ".info()",
    ".stats()",
    ".get_current_stats()",
    ".get_web_url()",
    ".autoscaler",
    ".update_autoscaler()",
)
TERMINAL_STATUSES = (
    api_pb2.GenericResult.GENERIC_STATUS_SUCCESS,
    api_pb2.GenericResult.GENERIC_STATUS_TERMINATED,
)


class _Invocation:
    """Internal client representation of a single-input call to a Modal Function or Generator"""

    stub: ModalClientModal

    def __init__(
        self,
        stub: ModalClientModal,
        function_call_id: str,
        client: _Client,
    ):
        self.stub = stub
        self.client = client  # Used by the deserializer.
        self.function_call_id = function_call_id  # TODO: remove and use only input_id

    @staticmethod
    async def create(
        function: "_Function",
        args,
        kwargs,
        *,
        client: _Client,
        function_call_invocation_type: "api_pb2.FunctionCallInvocationType.ValueType",
        from_spawn_map: bool = False,
    ) -> "_Invocation":
        assert client._stub
        stub = client._stub

        function_id = function.object_id
        item = await _create_input(
            args,
            kwargs,
            stub,
            function=function,
            function_call_invocation_type=function_call_invocation_type,
        )

        request = api_pb2.FunctionMapRequest(
            function_id=function_id,
            parent_input_id=current_input_id() or "",
            function_call_type=api_pb2.FUNCTION_CALL_TYPE_UNARY,
            pipelined_inputs=[item],
            function_call_invocation_type=function_call_invocation_type,
        )

        if from_spawn_map:
            request.from_spawn_map = True
            response = await client._stub.FunctionMap(
                request,
                retry=Retry(
                    max_retries=None,
                    max_delay=30.0,
                    warning_message=RetryWarningMessage(
                        message="Warning: `.spawn_map(...)` for function `{self._function_name}` is waiting to create"
                        "more function calls. This may be due to hitting rate limits or function backlog limits.",
                        warning_interval=10,
                        errors_to_warn_for=[Status.RESOURCE_EXHAUSTED],
                    ),
                    additional_status_codes=[Status.RESOURCE_EXHAUSTED],
                ),
            )
        else:
            response = await client._stub.FunctionMap(request)

        function_call_id = response.function_call_id
        if response.pipelined_inputs:
            assert len(response.pipelined_inputs) == 1
            return _Invocation(stub, function_call_id, client)

        request_put = api_pb2.FunctionPutInputsRequest(
            function_id=function_id, inputs=[item], function_call_id=function_call_id
        )
        inputs_response: api_pb2.FunctionPutInputsResponse = await client._stub.FunctionPutInputs(request_put)
        processed_inputs = inputs_response.inputs
        if not processed_inputs:
            raise Exception("Could not create function call - the input queue seems to be full")
        return _Invocation(stub, function_call_id, client)

    async def pop_function_call_outputs(
        self,
        index: int = 0,
        timeout: float | None = None,
        clear_on_success: bool = False,
    ) -> api_pb2.FunctionGetOutputsResponse:
        t0 = time.time()
        if timeout is None:
            backend_timeout = OUTPUTS_TIMEOUT
        else:
            # refresh backend call every 55s
            backend_timeout = min(OUTPUTS_TIMEOUT, timeout)

        while True:
            # always execute at least one poll for results, regardless if timeout is 0
            request = api_pb2.FunctionGetOutputsRequest(
                function_call_id=self.function_call_id,
                timeout=backend_timeout,
                last_entry_id="0-0",
                clear_on_success=clear_on_success,
                requested_at=time.time(),
                start_idx=index,
                end_idx=index,
            )
            response: api_pb2.FunctionGetOutputsResponse = await self.stub.FunctionGetOutputs(
                request,
                retry=Retry(attempt_timeout=backend_timeout + ATTEMPT_TIMEOUT_GRACE_PERIOD),
            )

            if len(response.outputs) > 0:
                return response

            if timeout is not None:
                # update timeout in retry loop
                backend_timeout = min(OUTPUTS_TIMEOUT, t0 + timeout - time.time())
                if backend_timeout < 0:
                    # return the last response to check for state of num_unfinished_inputs
                    return response

    async def _get_single_output(self) -> api_pb2.FunctionGetOutputsItem:
        # waits indefinitely for a single result for the function, and clear the outputs buffer after
        item: api_pb2.FunctionGetOutputsItem = (
            await self.pop_function_call_outputs(
                index=0,
                timeout=None,
                clear_on_success=True,
            )
        ).outputs[0]
        return item

    async def run_function(self) -> Any:
        item = await self._get_single_output()
        return await _process_result(item.result, item.data_format, self.stub, self.client)

    async def poll_function(self, timeout: float | None = None, *, index: int = 0):
        """Waits up to timeout for a result from a function.

        If timeout is `None`, waits indefinitely. This function is not
        cancellation-safe.
        """
        response: api_pb2.FunctionGetOutputsResponse = await self.pop_function_call_outputs(
            index=index,
            timeout=timeout,
            clear_on_success=False,
        )
        if len(response.outputs) == 0 and response.num_unfinished_inputs == 0:
            # if no unfinished inputs and no outputs, then function expired
            raise OutputExpiredError()
        elif len(response.outputs) == 0:
            raise TimeoutError()

        return await _process_result(
            response.outputs[0].result, response.outputs[0].data_format, self.stub, self.client
        )

    async def run_generator(self):
        items_received = 0
        # populated when self.run_function() completes
        items_total: int | None = None
        async with aclosing(
            async_merge(
                _stream_function_call_data(self.client, None, self.function_call_id, variant="data_out"),
                callable_to_agen(self.run_function),
            )
        ) as streamer:
            async for item in streamer:
                if isinstance(item, api_pb2.GeneratorDone):
                    items_total = item.items_total
                else:
                    yield item
                    items_received += 1
                # The comparison avoids infinite loops if a non-deterministic generator is retried
                # and produces less data in the second run than what was already sent.
                if items_total is not None and items_received >= items_total:
                    break

    async def enumerate(self, start_index: int, end_index: int):
        """Iterate over the results of the function call in the range [start_index, end_index)."""
        limit = 49
        current_index = start_index
        while current_index < end_index:
            # batch_end_indx is inclusive, so we subtract 1 to get the last index in the batch.
            batch_end_index = min(current_index + limit, end_index) - 1
            request = api_pb2.FunctionGetOutputsRequest(
                function_call_id=self.function_call_id,
                timeout=0,
                last_entry_id="0-0",
                clear_on_success=False,
                requested_at=time.time(),
                start_idx=current_index,
                end_idx=batch_end_index,
            )
            response: api_pb2.FunctionGetOutputsResponse = await self.stub.FunctionGetOutputs(
                request, retry=Retry(attempt_timeout=ATTEMPT_TIMEOUT_GRACE_PERIOD)
            )

            outputs = list(response.outputs)
            outputs.sort(key=lambda x: x.idx)
            for output in outputs:
                if output.idx != current_index:
                    break
                result = await _process_result(output.result, output.data_format, self.stub, self.client)
                yield output.idx, result
                current_index += 1

            # We're missing current_index, so we need to poll the function for the next result
            if len(outputs) < (batch_end_index - current_index + 1):
                result = await self.poll_function(index=current_index)
                yield current_index, result
                current_index += 1


class _InputPlaneInvocation:
    """Internal client representation of a single-input call to a Modal Function using the input
    plane server API."""

    stub: ModalClientModal

    def __init__(
        self,
        stub: ModalClientModal,
        attempt_token: str,
        client: _Client,
        input_item: api_pb2.FunctionPutInputsItem,
        function_id: str,
        retry_policy: api_pb2.FunctionRetryPolicy,
        input_plane_region: str,
        blob_target: FunctionBlobTarget,
    ):
        self.stub = stub
        self.client = client  # Used by the deserializer.
        self.attempt_token = attempt_token
        self.input_item = input_item
        self.function_id = function_id
        self.retry_policy = retry_policy
        self.input_plane_region = input_plane_region
        self.blob_target = blob_target

    @staticmethod
    async def create(
        function: "_Function",
        args,
        kwargs,
        *,
        client: _Client,
        input_plane_url: str,
        input_plane_region: str,
        function_call_invocation_type: "api_pb2.FunctionCallInvocationType.ValueType",
    ) -> "_InputPlaneInvocation":
        stub = await client._get_stub(input_plane_url)

        function_id = function.object_id
        control_plane_stub = client._stub
        blob_target = function._function_blob_target()
        # Uploads still need the control plane stub when regional uploads are disabled or unavailable.
        input_item = await _create_input(
            args,
            kwargs,
            control_plane_stub,
            function=function,
            function_call_invocation_type=function_call_invocation_type,
            blob_target=blob_target,
        )

        request = api_pb2.AttemptStartRequest(
            function_id=function_id,
            parent_input_id=current_input_id() or "",
            input=input_item,
        )

        metadata = await client.get_input_plane_metadata(input_plane_region)
        response = await stub.AttemptStart(request, metadata=metadata)
        attempt_token = response.attempt_token

        return _InputPlaneInvocation(
            stub,
            attempt_token,
            client,
            input_item,
            function_id,
            response.retry_policy,
            input_plane_region,
            blob_target,
        )

    async def run_function(self) -> Any:
        # User errors including timeouts are managed by the user-specified retry policy.
        user_retry_manager = RetryManager(self.retry_policy)

        # This will retry when the server returns GENERIC_STATUS_INTERNAL_FAILURE, i.e. lost inputs or worker preemption
        internal_failure_count = 0
        while True:
            await_request = api_pb2.AttemptAwaitRequest(
                attempt_token=self.attempt_token,
                timeout_secs=OUTPUTS_TIMEOUT,
                requested_at=time.time(),
            )
            metadata = await self.client.get_input_plane_metadata(self.input_plane_region)
            await_response: api_pb2.AttemptAwaitResponse = await self.stub.AttemptAwait(
                await_request,
                retry=Retry(attempt_timeout=OUTPUTS_TIMEOUT + ATTEMPT_TIMEOUT_GRACE_PERIOD),
                metadata=metadata,
            )

            # Keep awaiting until we get an output.
            if not await_response.HasField("output"):
                continue

            # If we have a final output, return.
            if await_response.output.result.status in TERMINAL_STATUSES:
                return await _process_result(
                    await_response.output.result,
                    await_response.output.data_format,
                    self.client._stub,
                    self.client,
                    blob_target=self.blob_target,
                )

            # We have a failure (internal or application), so see if there are any retries left, and if so, retry.
            if await_response.output.result.status == api_pb2.GenericResult.GENERIC_STATUS_INTERNAL_FAILURE:
                internal_failure_count += 1
                # Limit the number of times we retry internal failures.
                if internal_failure_count < MAX_INTERNAL_FAILURE_COUNT:
                    # We immediately retry internal failures and the failure doesn't count towards the retry policy.
                    self.attempt_token = await self._retry_input(metadata)
                    continue
                result = await_response.output.result
                attempts = internal_failure_count + user_retry_manager.retry_count
                result.exception = f"Input failed after {attempts} attempts. {result.exception}".rstrip()
            elif (delay_ms := user_retry_manager.get_delay_ms()) is not None:
                # We still have user retries left, so sleep and retry.
                await asyncio.sleep(delay_ms / 1000)
                self.attempt_token = await self._retry_input(metadata)
                continue

            # No more retries left.
            return await _process_result(
                await_response.output.result,
                await_response.output.data_format,
                self.client._stub,
                self.client,
                blob_target=self.blob_target,
            )

    async def _retry_input(self, metadata: list[tuple[str, str]]) -> str:
        retry_request = api_pb2.AttemptRetryRequest(
            function_id=self.function_id,
            parent_input_id=current_input_id() or "",
            input=self.input_item,
            attempt_token=self.attempt_token,
        )
        retry_response = await self.stub.AttemptRetry(retry_request, metadata=metadata)
        return retry_response.attempt_token

    async def run_generator(self):
        items_received = 0
        # populated when self.run_function() completes
        items_total: int | None = None
        async with aclosing(
            async_merge(
                _stream_function_call_data(
                    self.client,
                    self.stub,
                    function_call_id=None,
                    variant="data_out",
                    attempt_token=self.attempt_token,
                    blob_target=self.blob_target,
                    input_plane_region=self.input_plane_region,
                ),
                callable_to_agen(self.run_function),
            )
        ) as streamer:
            async for item in streamer:
                if isinstance(item, api_pb2.GeneratorDone):
                    items_total = item.items_total
                else:
                    yield item
                    items_received += 1
                # The comparison avoids infinite loops if a non-deterministic generator is retried
                # and produces less data in the second run than what was already sent.
                if items_total is not None and items_received >= items_total:
                    break

    @staticmethod
    async def _get_metadata(input_plane_region: str, client: _Client) -> list[tuple[str, str]]:
        if not input_plane_region:
            return []
        assert client._auth_token_manager, "Client is not open"
        token = await client._auth_token_manager.get_token()
        return [("x-modal-input-plane-region", input_plane_region), ("x-modal-auth-token", token)]


@dataclass
class _FunctionSpec:
    """
    Stores information about a Function specification.
    This is used for `modal shell` to support running shells with
    the same configuration as a user-defined Function.
    """

    image: _Image | None
    mounts: Sequence[_Mount]
    secrets: Collection[_Secret]
    volumes: dict[str | PurePosixPath, _Volume | _CloudBucketMount]
    gpus: str | list[str] | None
    cloud: str | None
    cpu: float | tuple[float, float] | None
    memory: int | tuple[int, int] | None
    ephemeral_disk: int | None
    scheduler_placement: api_pb2.SchedulerPlacement | None
    proxy: _Proxy | None


def _get_supported_input_output_formats(
    is_web_endpoint: bool, is_generator: bool, restrict_output: bool, allow_pickle: bool = True
):
    if is_web_endpoint:
        supported_input_formats = [api_pb2.DATA_FORMAT_ASGI]
        supported_output_formats = [api_pb2.DATA_FORMAT_ASGI, api_pb2.DATA_FORMAT_GENERATOR_DONE]
    elif not allow_pickle:
        # Generators don't support `allow_pickle=False`, so these Functions never emit GENERATOR_DONE
        supported_input_formats = [api_pb2.DATA_FORMAT_CBOR]
        supported_output_formats = [api_pb2.DATA_FORMAT_CBOR]
    else:
        supported_input_formats = [api_pb2.DATA_FORMAT_PICKLE, api_pb2.DATA_FORMAT_CBOR]
        if restrict_output:
            supported_output_formats = [api_pb2.DATA_FORMAT_CBOR]
        else:
            supported_output_formats = [api_pb2.DATA_FORMAT_PICKLE, api_pb2.DATA_FORMAT_CBOR]
        if is_generator:
            supported_output_formats.append(api_pb2.DATA_FORMAT_GENERATOR_DONE)
    return supported_input_formats, supported_output_formats


P = typing_extensions.ParamSpec("P")
ReturnType = typing.TypeVar("ReturnType", covariant=True)
OriginalReturnType = typing.TypeVar(
    "OriginalReturnType", covariant=True
)  # differs from return type if ReturnType is coroutine
T = typing.TypeVar("T", covariant=True)


class _Function(typing.Generic[P, ReturnType, OriginalReturnType], _Object, type_prefixes=("fu",)):
    """Functions are the basic units of serverless execution on Modal.

    Generally, you will not construct a `Function` directly. Instead, use the
    `App.function()` decorator to register your Python functions with your App.
    """

    # TODO: more type annotations
    _source_info: FunctionSourceInfo | None
    _serve_mounts: frozenset[_Mount]  # set at load time, only by loader
    _app: "modal.app._App | None" = None
    # only set for InstanceServiceFunctions and bound instance methods
    _obj: "modal.cls._Obj | None" = None

    # this is set in definition scope, only locally
    _webhook_config: api_pb2.WebhookConfig | None = None
    _web_url: str | None  # this is set on hydration

    _function_name: str | None
    _is_method: bool
    _spec: _FunctionSpec | None = None
    _tag: str
    # this is set to None for a "class service [function]"
    _raw_f: Callable[..., Any] | None
    _build_args: dict

    _is_generator: bool | None = None

    # when this is the method of a class/object function, invocation of this function
    # should supply the method name in the FunctionInput:
    _use_method_name: str = ""

    _class_parameter_info: "api_pb2.ClassParameterInfo | None" = None
    _method_handle_metadata: dict[str, "api_pb2.FunctionHandleMetadata"] | None = (
        None  # set for 0.67+ class service functions
    )
    _metadata: api_pb2.FunctionHandleMetadata | None = None
    _options: _FunctionOptions
    _base_function: "_Function | None" = None
    _app_id: str | None = None
    _function_info: FunctionInfo | None = None
    _is_observability_only: bool = False

    async def _get_log_query_data(self) -> _LogQueryData:
        await self.hydrate()
        if not self._app_id:
            raise ExecutionError("app_id should have been set during function hydration")
        return _LogQueryData(
            self.client,
            self._app_id,
            LogsFilters(function_id=self.object_id),
            source_object_id=self.object_id,
        )

    @property
    def metrics(self) -> "_FunctionMetricsManager":
        """Access metric samples with `export()` and series definitions with `schema()`."""
        return _FunctionMetricsManager(self)

    @property
    def logs(self) -> _FunctionLogsManager:
        """Access logs for a `Function`.

        Use [`fetch()`](#logsfetch)
        to read logs from a UTC time range, [`tail()`](#logstail)
        to read the most recent logs, and [`stream()`](#logsstream)
        to follow new logs as they arrive.

        See also:
            - [`modal app logs`](https://modal.com/docs/cli/latest/app#modal-app-logs):
              CLI access to logs for an App.
        """
        return _FunctionLogsManager(self)

    @staticmethod
    def _from_local(
        info: FunctionSourceInfo,
        app: "modal.app._App | None",  # App here should only be None in case of Image.run_function
        image: _Image,
        env: dict[str, str | None] | None = None,
        secrets: Collection[_Secret] | None = None,
        schedule: Schedule | None = None,
        is_generator: bool = False,
        gpu: str | list[str] | None = None,
        volumes: dict[str | PurePosixPath, _Volume | _CloudBucketMount] = {},
        webhook_config: api_pb2.WebhookConfig | None = None,
        cpu: float | tuple[float, float] | None = None,
        memory: int | tuple[int, int] | None = None,
        proxy: _Proxy | None = None,
        retries: int | Retries | None = None,
        timeout: int = 300,
        startup_timeout: int | None = None,
        min_containers: int | None = None,
        max_containers: int | None = None,
        buffer_containers: int | None = None,
        scaleup_window: int | None = None,
        scaledown_window: int | None = None,
        max_concurrent_inputs: int | None = None,
        target_concurrent_inputs: float | None = None,
        batch_max_size: int | None = None,
        batch_wait_ms: int | None = None,
        cloud: str | None = None,
        region: str | Sequence[str] | None = None,
        routing_region: str | None = None,
        nonpreemptible: bool = False,
        is_builder_function: bool = False,
        is_auto_snapshot: bool = False,
        is_server: bool = False,
        is_sessioned: bool = False,
        enable_memory_snapshot: bool = False,
        block_network: bool = False,
        restrict_modal_access: bool = False,
        i6pn_enabled: bool = False,
        # Experimental: Clustered functions
        cluster_size: int | None = None,
        rdma: bool | None = None,
        fabric_size: int | None = None,
        single_use_containers: bool = False,
        ephemeral_disk: int | None = None,
        include_source: bool = True,
        experimental_options: dict[str, str] | None = None,
        localized: api_pb2.LocalizedConfig | None = None,
        restrict_output: bool = False,
        allow_pickle: bool = True,
        http_config: api_pb2.HTTPConfig | None = None,
        include_client_mounts: bool = True,
    ) -> "_Function":
        """mdmd:hidden

        Note: This is not intended to be public API.
        """
        # Needed to avoid circular imports
        from ._partial_function import _find_partial_methods_for_user_cls, _PartialFunctionFlags

        experimental_options = dict(experimental_options or {})
        if localized is not None and experimental_options.get("target_location"):
            raise InvalidError(
                "`@modal.experimental.localized()` cannot be combined with the `target_location` experimental option."
            )
        if info.user_cls and _find_partial_methods_for_user_cls(info.user_cls, _PartialFunctionFlags.LOCALIZED):
            raise InvalidError("Apply `@modal.experimental.localized()` to the class, not an individual method.")
        if "fabric_size" in experimental_options:
            if fabric_size is not None:
                raise InvalidError(
                    "Specify fabric_size only once, in experimental_options or the experimental decorator"
                )
            try:
                fabric_size = int(experimental_options.pop("fabric_size"))
            except ValueError:
                raise InvalidError("fabric_size must be a positive integer") from None
            if fabric_size <= 0:
                raise InvalidError("fabric_size must be a positive integer")
            if not cluster_size:
                raise InvalidError("fabric_size requires @modal.clustered")
            if cluster_size % fabric_size != 0:
                raise InvalidError(
                    f"fabric_size must evenly divide the cluster size ({cluster_size} % {fabric_size} != 0)"
                )

        tag = info.get_tag()

        if info.raw_f:
            raw_f = info.raw_f
            assert callable(raw_f)
            if schedule is not None and not info.is_nullary():
                raise InvalidError(
                    f"Function {raw_f} has a schedule, so it needs to support being called with no arguments"
                )
        else:
            assert info.user_cls
            assert not webhook_config
            assert not schedule

        entrypoint_mount = info.get_entrypoint_mount() if include_source else {}
        all_mounts = [
            *([_get_client_mount()] if include_client_mounts else []),
            *entrypoint_mount.values(),
        ]

        retry_policy = _parse_retries(
            retries,
            f"Function '{info.get_tag()}'" if info.raw_f else f"Class '{info.get_tag()}'",
        )

        if retry_policy is not None:
            if webhook_config is not None:
                raise InvalidError("Web Functions do not support retries.")
            if is_generator:
                raise InvalidError("Generator Functions do not support retries.")

        if timeout is None:  # type: ignore[unreachable]  # Help users who aren't using type checkers
            raise InvalidError("The `timeout` parameter cannot be set to None: https://modal.com/docs/guide/timeouts")

        secrets = secrets or []
        if env:
            secrets = [*secrets, _Secret.from_dict(env)]

        scheduler_placement: api_pb2.SchedulerPlacement | None = None
        if region or nonpreemptible:
            regions = [region] if isinstance(region, str) else (list(region) if region else None)
            scheduler_placement = api_pb2.SchedulerPlacement(regions=regions, nonpreemptible=nonpreemptible)

        function_spec = _FunctionSpec(
            mounts=all_mounts,
            secrets=secrets,
            gpus=gpu,
            volumes=volumes,
            image=image,
            cloud=cloud,
            cpu=cpu,
            memory=memory,
            ephemeral_disk=ephemeral_disk,
            scheduler_placement=scheduler_placement,
            proxy=proxy,
        )

        # Note that we also do these checks in FunctionCreate; could drop them here
        if min_containers is not None and not isinstance(min_containers, int):
            raise InvalidError(f"`min_containers` must be an int, not {type(min_containers).__name__}")
        if min_containers is not None and max_containers is not None and max_containers < min_containers:
            raise InvalidError(
                f"`min_containers` ({min_containers}) cannot be greater than `max_containers` ({max_containers})"
            )
        if scaledown_window is not None and not (2 <= scaledown_window <= 3600):
            raise InvalidError("`scaledown_window` must be between 2 and 3600 (inclusive)")

        autoscaler_settings = api_pb2.AutoscalerSettings(
            min_containers=min_containers,
            max_containers=max_containers,
            buffer_containers=buffer_containers,
            scaleup_window=scaleup_window,
            scaledown_window=scaledown_window,
        )

        target_concurrent_inputs_int = 0
        if target_concurrent_inputs is not None:
            if is_server:
                validate_target_concurrency(target_concurrent_inputs, "target_inputs", allow_fractional=True)
                autoscaler_settings.target_concurrency_float = normalize_fractional_target_concurrency(
                    target_concurrent_inputs
                )
            else:
                validate_target_concurrency(target_concurrent_inputs, "target_inputs", allow_fractional=False)
                target_concurrent_inputs_int = int(target_concurrent_inputs)

        if cluster_size and batch_max_size:
            raise InvalidError("Clustered Functions do not support dynamic batching.")

        # For clustered functions, container settings must be multiples of cluster_size
        if cluster_size is not None and cluster_size > 1:
            for field in ["min_containers", "max_containers", "buffer_containers"]:
                value = getattr(autoscaler_settings, field)
                if value and value % cluster_size != 0:
                    raise InvalidError(
                        f"`{field}` ({value}) must be a multiple of `cluster_size` ({cluster_size}) "
                        f"for clustered Functions"
                    )

        if not cloud and not is_builder_function:
            cloud = config.get("default_cloud")

        if is_generator and webhook_config:
            if webhook_config.type == api_pb2.WEBHOOK_TYPE_FUNCTION:
                raise InvalidError(
                    """Webhooks cannot be generators. If you want a streaming response, see https://modal.com/docs/guide/streaming-endpoints
                    """
                )
            else:
                raise InvalidError("Webhooks cannot be generators")

        if info.raw_f and batch_max_size:
            func_name = info.raw_f.__name__
            if is_generator:
                raise InvalidError(f"Modal batched function {func_name} cannot return generators")
            for arg in inspect.signature(info.raw_f).parameters.values():
                if arg.default is not inspect.Parameter.empty:
                    raise InvalidError(f"Modal batched function {func_name} does not accept default arguments.")

        # Validate volumes
        validated_volumes = validate_volumes(volumes)
        cloud_bucket_mounts = [(k, v) for k, v in validated_volumes if isinstance(v, _CloudBucketMount)]
        validated_volumes_no_cloud_buckets = [(k, v) for k, v in validated_volumes if isinstance(v, _Volume)]

        # Validate image
        if image is not None and not isinstance(image, _Image):  # type: ignore[unreachable]
            raise InvalidError(f"Expected modal.Image object. Got {type(image)}.")

        method_definitions: dict[str, api_pb2.MethodDefinition] | None = None

        if info.user_cls:
            method_definitions = {}
            interface_methods = _find_partial_methods_for_user_cls(
                info.user_cls, _PartialFunctionFlags.interface_flags()
            )
            if not allow_pickle:
                web_methods = [name for name, pf in interface_methods.items() if pf._is_web_endpoint()]
                if web_methods:
                    raise InvalidError(
                        f"Class '{info.user_cls.__name__}' has web methods ({', '.join(web_methods)}),"
                        " which don't support `allow_pickle=False`."
                    )
                generator_methods = [name for name, pf in interface_methods.items() if pf.params.is_generator]
                if generator_methods:
                    raise InvalidError(
                        f"Class '{info.user_cls.__name__}' has generator methods ({', '.join(generator_methods)}),"
                        " which don't support `allow_pickle=False`."
                    )
                if batch_max_size:
                    raise InvalidError(
                        f"Class '{info.user_cls.__name__}' has a batched method,"
                        " which doesn't support `allow_pickle=False`."
                    )
            for method_name, partial_function in interface_methods.items():
                function_type = get_function_type(partial_function.params.is_generator)
                function_name = f"{info.user_cls.__name__}.{method_name}"
                is_web_endpoint = partial_function._is_web_endpoint()
                method_schema = get_callable_schema(
                    partial_function._get_raw_f(),
                    is_web_endpoint=is_web_endpoint,
                    ignore_first_argument=True,
                )
                method_input_formats, method_output_formats = _get_supported_input_output_formats(
                    is_web_endpoint, partial_function.params.is_generator or False, restrict_output, allow_pickle
                )

                method_definition = api_pb2.MethodDefinition(
                    webhook_config=partial_function.params.webhook_config,
                    function_type=function_type,
                    function_name=function_name,
                    function_schema=method_schema,
                    supported_input_formats=method_input_formats,
                    supported_output_formats=method_output_formats,
                )
                method_definitions[method_name] = method_definition

        function_type = get_function_type(is_generator)

        def _deps(only_explicit_mounts=False) -> list[_Object]:
            deps: list[_Object] = list(secrets)
            if not only_explicit_mounts:
                deps += list(all_mounts)
            if proxy:
                deps.append(proxy)
            if image:
                deps.append(image)
            for _, vol in validated_volumes_no_cloud_buckets:
                deps.append(vol)
            for _, cloud_bucket_mount in cloud_bucket_mounts:
                if cloud_bucket_mount.secret:
                    deps.append(cloud_bucket_mount.secret)

            return deps

        if info.is_service_class():
            # classes don't have data formats themselves - input/output formats are set per method above
            supported_input_formats = []
            supported_output_formats = []
        else:
            is_web_endpoint = webhook_config is not None and webhook_config.type != api_pb2.WEBHOOK_TYPE_UNSPECIFIED
            if not allow_pickle and is_web_endpoint:
                raise InvalidError(f"Web function '{info.get_tag()}' doesn't support `allow_pickle=False`.")
            if not allow_pickle and is_generator:
                raise InvalidError(f"Generator function '{info.get_tag()}' doesn't support `allow_pickle=False`.")
            if not allow_pickle and batch_max_size:
                raise InvalidError(f"Batched function '{info.get_tag()}' doesn't support `allow_pickle=False`.")
            supported_input_formats, supported_output_formats = _get_supported_input_output_formats(
                is_web_endpoint, is_generator, restrict_output, allow_pickle
            )

        class_parameter_info = info.class_parameter_info(allow_pickle=allow_pickle)

        async def _preload(
            self: _Function, resolver: Resolver, load_context: LoadContext, existing_object_id: str | None
        ):
            assert load_context.app_id
            req = api_pb2.FunctionPrecreateRequest(
                app_id=load_context.app_id,
                function_name=info.function_name,
                function_type=function_type,
                existing_function_id=existing_object_id or "",
                function_schema=get_callable_schema(info.raw_f, is_web_endpoint=bool(webhook_config))
                if info.raw_f
                else None,
                supported_input_formats=supported_input_formats,
                supported_output_formats=supported_output_formats,
            )
            if method_definitions:
                for method_name, method_definition in method_definitions.items():
                    req.method_definitions[method_name].CopyFrom(method_definition)
            elif webhook_config:
                req.webhook_config.CopyFrom(webhook_config)

            response = await load_context.client._stub.FunctionPrecreate(req)
            self._hydrate(response.function_id, load_context.client, response.handle_metadata)

        async def _load(self: _Function, resolver: Resolver, load_context: LoadContext, existing_object_id: str | None):
            with FunctionCreationStatus("Server" if is_server else "Function", tag) as function_creation_status:
                timeout_secs = timeout

                if app and app._is_interactive_ and not is_builder_function:
                    pty_info = get_pty_info(shell=False)
                else:
                    pty_info = None

                if info.is_serialized():
                    # Use cloudpickle. Used when working w/ Jupyter notebooks.
                    # serialize at _load time, not function decoration time
                    # otherwise we can't capture a surrounding class for lifetime methods etc.
                    function_serialized = info.serialized_function()
                    class_serialized = serialize(info.user_cls) if info.user_cls is not None else None
                    # Ensure that large data in global variables does not blow up the gRPC payload,
                    # which has maximum size 100 MiB. We set the limit lower for performance reasons.
                    if len(function_serialized) > 16 << 20:  # 16 MiB
                        raise InvalidError(
                            f"Function {info.raw_f} has size {len(function_serialized)} bytes when packaged. "
                            "This is larger than the maximum limit of 16 MiB. "
                            "Try reducing the size of the closure by using parameters or mounts, "
                            "not large global variables."
                        )
                    elif len(function_serialized) > 256 << 10:  # 256 KiB
                        warnings.warn(
                            f"Function {info.raw_f} has size {len(function_serialized)} bytes when packaged. "
                            "This is larger than the recommended limit of 256 KiB. "
                            "Try reducing the size of the closure by using parameters or mounts, "
                            "not large global variables."
                        )
                else:
                    function_serialized = None
                    class_serialized = None

                app_name = ""
                if app and app.name:
                    app_name = app.name

                # TODO: client-side `mount_client_dependencies` can be removed after 2026-06-15
                #       Kept so that the function definition proto stays identical across deploys
                #       (removing it would change the proto, creating a new app version)
                mount_client_dependencies = False
                if image._metadata is not None:
                    mount_client_dependencies = image._metadata.image_builder_version > "2024.10"

                # Validate that the same volume (by object_id) isn't mounted at multiple paths
                # This validation happens here (at load time) because volumes need to be hydrated
                # to have their object_id set.
                validate_volumes_by_object_id(validated_volumes_no_cloud_buckets)

                # Relies on dicts being ordered (true as of Python 3.6).
                volume_mounts = [
                    _volume_to_mount_proto(path, volume) for path, volume in validated_volumes_no_cloud_buckets
                ]
                loaded_mount_ids = {m.object_id for m in all_mounts} | {m.object_id for m in image._mount_layers}

                # Get object dependencies
                object_dependencies = []
                for dep in _deps(only_explicit_mounts=True):
                    if not dep.object_id:
                        raise Exception(f"Dependency {dep} isn't hydrated")
                    object_dependencies.append(api_pb2.ObjectDependency(object_id=dep.object_id))

                function_data: api_pb2.FunctionData | None = None
                function_schema = (
                    get_callable_schema(info.raw_f, is_web_endpoint=bool(webhook_config)) if info.raw_f else None
                )

                # Create function remotely
                function_definition = api_pb2.Function(
                    module_name=info.module_name or "",
                    function_name=info.function_name,
                    implementation_name=info.implementation_name,
                    mount_ids=loaded_mount_ids,
                    secret_ids=[secret.object_id for secret in secrets],
                    image_id=(image.object_id if image else ""),
                    definition_type=info.get_definition_type(),
                    function_serialized=function_serialized or b"",
                    class_serialized=class_serialized or b"",
                    function_type=function_type,
                    webhook_config=webhook_config,
                    autoscaler_settings=autoscaler_settings,
                    method_definitions=method_definitions,
                    method_definitions_set=True,
                    volume_mounts=volume_mounts,
                    proxy_id=(proxy.object_id if proxy else None),
                    retry_policy=retry_policy,
                    timeout_secs=timeout_secs or 0,
                    startup_timeout_secs=startup_timeout or timeout_secs,
                    pty_info=pty_info,
                    cloud_provider_str=cloud if cloud else "",
                    runtime=config.get("function_runtime"),
                    runtime_debug=config.get("function_runtime_debug"),
                    runtime_perf_record=config.get("runtime_perf_record"),
                    app_name=app_name,
                    is_builder_function=is_builder_function,
                    max_concurrent_inputs=max_concurrent_inputs or 0,
                    target_concurrent_inputs=target_concurrent_inputs_int,
                    batch_max_size=batch_max_size or 0,
                    batch_linger_ms=batch_wait_ms or 0,
                    worker_id=config.get("worker_id"),
                    is_auto_snapshot=is_auto_snapshot,
                    is_method=bool(info.user_cls) and not info.is_service_class(),
                    checkpointing_enabled=enable_memory_snapshot,
                    object_dependencies=object_dependencies,
                    block_network=block_network,
                    untrusted=restrict_modal_access,
                    single_use_containers=single_use_containers,
                    max_inputs=int(single_use_containers),  # TODO(michael) remove after worker rollover
                    cloud_bucket_mounts=cloud_bucket_mounts_to_proto(cloud_bucket_mounts)[0],
                    scheduler_placement=scheduler_placement,
                    is_class=info.is_service_class(),
                    class_parameter_info=class_parameter_info,
                    i6pn_enabled=i6pn_enabled,
                    schedule=schedule.proto_message if schedule is not None else None,
                    snapshot_debug=config.get("snapshot_debug"),
                    experimental_options=experimental_options or {},
                    mount_client_dependencies=mount_client_dependencies,
                    # ---
                    _experimental_group_size=cluster_size or 0,  # Experimental: Clustered functions
                    _experimental_fabric_size=fabric_size or 0,  # Experimental: Clustered functions
                    _experimental_concurrent_cancellations=True,
                    # --- These are deprecated in favor of autoscaler_settings
                    warm_pool_size=min_containers or 0,
                    concurrency_limit=max_containers or 0,
                    _experimental_buffer_containers=buffer_containers or 0,
                    task_idle_timeout_secs=scaledown_window or 0,
                    # ---
                    function_schema=function_schema,
                    supported_input_formats=supported_input_formats,
                    supported_output_formats=supported_output_formats,
                    http_config=http_config,
                    localized_config=localized,
                    is_server=is_server,
                    is_sessioned=is_sessioned,
                    routing_region=routing_region or "",
                )
                if not allow_pickle:
                    # Left unset otherwise, so the definitions of Functions that allow pickle don't change
                    function_definition.allow_pickle = False

                if isinstance(gpu, list):
                    function_data = api_pb2.FunctionData(
                        module_name=function_definition.module_name,
                        function_name=function_definition.function_name,
                        implementation_name=function_definition.implementation_name,
                        function_type=function_definition.function_type,
                        warm_pool_size=function_definition.warm_pool_size,
                        concurrency_limit=function_definition.concurrency_limit,
                        task_idle_timeout_secs=function_definition.task_idle_timeout_secs,
                        autoscaler_settings=function_definition.autoscaler_settings,
                        worker_id=function_definition.worker_id,
                        timeout_secs=function_definition.timeout_secs,
                        startup_timeout_secs=function_definition.startup_timeout_secs,
                        web_url=function_definition.web_url,
                        web_url_info=function_definition.web_url_info,
                        webhook_config=function_definition.webhook_config,
                        custom_domain_info=function_definition.custom_domain_info,
                        schedule=schedule.proto_message if schedule is not None else None,
                        is_class=function_definition.is_class,
                        class_parameter_info=function_definition.class_parameter_info,
                        is_method=function_definition.is_method,
                        method_definitions=function_definition.method_definitions,
                        method_definitions_set=function_definition.method_definitions_set,
                        experimental_options=experimental_options or {},
                        _experimental_group_size=function_definition._experimental_group_size,
                        _experimental_fabric_size=function_definition._experimental_fabric_size,
                        _experimental_buffer_containers=function_definition._experimental_buffer_containers,
                        _experimental_custom_scaling=function_definition._experimental_custom_scaling,
                        snapshot_debug=function_definition.snapshot_debug,
                        runtime_perf_record=function_definition.runtime_perf_record,
                        function_schema=function_schema,
                        untrusted=function_definition.untrusted,
                        supported_input_formats=supported_input_formats,
                        supported_output_formats=supported_output_formats,
                        http_config=http_config,
                        localized_config=localized,
                        is_server=function_definition.is_server,
                        routing_region=function_definition.routing_region,
                        is_sessioned=function_definition.is_sessioned,
                    )

                    ranked_functions = []
                    for rank, _gpu in enumerate(gpu):
                        function_definition_copy = api_pb2.Function()
                        function_definition_copy.CopyFrom(function_definition)

                        function_definition_copy.resources.CopyFrom(
                            convert_fn_config_to_resources_config(
                                cpu=cpu, memory=memory, gpu=_gpu, ephemeral_disk=ephemeral_disk, rdma=rdma
                            ),
                        )
                        ranked_function = api_pb2.FunctionData.RankedFunction(
                            rank=rank,
                            function=function_definition_copy,
                        )
                        ranked_functions.append(ranked_function)
                    function_data.ranked_functions.extend(ranked_functions)
                    function_definition = None  # function_definition is not used in this case
                else:
                    function_definition.resources.CopyFrom(
                        convert_fn_config_to_resources_config(
                            cpu=cpu, memory=memory, gpu=gpu, ephemeral_disk=ephemeral_disk, rdma=rdma
                        ),
                    )

                assert load_context.app_id
                assert (function_definition is None) != (function_data is None)  # xor
                request = api_pb2.FunctionCreateRequest(
                    app_id=load_context.app_id,
                    function=function_definition,
                    function_data=function_data,
                    existing_function_id=existing_object_id or "",
                )
                try:
                    response: api_pb2.FunctionCreateResponse = await load_context.client._stub.FunctionCreate(request)
                except Exception as exc:
                    if "Received :status = '413'" in str(exc):
                        raise InvalidError(f"Function {info.function_name} is too large to deploy.")
                    raise
                function_creation_status.set_response(response)

            # needed for modal.serve file watching
            serve_mounts = {m for m in all_mounts if m.is_local()}
            serve_mounts |= image._serve_mounts
            obj._serve_mounts = frozenset(serve_mounts)
            obj._function_info = FunctionInfo._from_function_proto(response.function_data)

            self._hydrate(response.function_id, load_context.client, response.handle_metadata)

        rep = f"Function({tag})"
        # Pass a *reference* to the App's LoadContext - this is important since the App is
        # the only way to infer a LoadContext for an `@app.function`, and the App doesn't
        # get its client until *after* the Function is created.
        load_context = app._root_load_context if app else LoadContext.empty()
        obj: _Function = _Function._from_loader(
            _load, rep, preload=_preload, deps=_deps, load_context_overrides=load_context
        )

        obj._raw_f = info.raw_f
        obj._source_info = info
        obj._tag = tag
        obj._name = tag
        obj._app = app  # needed for CLI right now
        obj._obj = None
        obj._is_generator = is_generator
        obj._is_method = False
        obj._spec = function_spec  # needed for modal shell
        obj._webhook_config = webhook_config  # only set locally
        # Set locally so Cls instances created before the App is running bind their
        # parameters the same way as instances created afterwards
        obj._class_parameter_info = class_parameter_info

        # Used to check whether we should rebuild a modal.Image which uses `run_function`.
        gpus: list[str] = gpu if isinstance(gpu, list) else [gpu] if gpu else []
        obj._build_args = dict(
            secrets=repr(secrets),
            gpu_config=repr([parse_gpu_config(_gpu) for _gpu in gpus]),
            # network_file_systems is part of the Image hash of `Image.run_function` layers. If we remove it,
            # every `run_function` Image would be rebuilt after upgrading.
            network_file_systems="{}",
        )
        # these key are excluded if empty to avoid rebuilds on client upgrade
        if volumes:
            obj._build_args["volumes"] = repr(volumes)
        if cloud or scheduler_placement:
            obj._build_args["cloud"] = repr(cloud)
            obj._build_args["scheduler_placement"] = repr(scheduler_placement)

        obj._function_info = FunctionInfo(
            cpu=cpu,
            memory_mib=memory,
            gpus=[(parsed.gpu_type, parsed.count) for parsed in (parse_gpu_config(g) for g in gpus)],
            ephemeral_disk_mib=ephemeral_disk,
            timeout=timeout,
            max_retries=retry_policy.retries if retry_policy else None,
            nonpreemptible=nonpreemptible,
            regions=None if region is None else [region] if isinstance(region, str) else list(region),
            routing_region=routing_region,
            cloud=cloud,
            schedule=None if schedule is None else get_schedule_str(schedule.proto_message),
            restrict_modal_access=restrict_modal_access,
            block_network=block_network,
            single_use_containers=single_use_containers,
            volumes={
                mount_path: VolumeMountInfo(vol._name, vol._object_id, False, None)
                if vol._mount_options is None
                else VolumeMountInfo(
                    vol._name,
                    vol._object_id,
                    vol._mount_options.read_only,
                    vol._mount_options.sub_path,
                )
                for mount_path, vol in validated_volumes_no_cloud_buckets
            },
            cloud_bucket_mounts={
                cbm.mount_path: CloudBucketMountInfo._from_proto(cbm)
                for cbm in cloud_bucket_mounts_to_proto(cloud_bucket_mounts, include_secrets=False)[0]
            },
            # We don't have any secret IDs yet as we are dehydrated, so we return the reprs instead
            secrets=[repr(s) for s in secrets],
            startup_timeout=startup_timeout,
            _inner_server_info=FunctionInfo._InnerServerInfo(
                server_url="",
                port=http_config.port,
                unauthenticated=http_config.unauthenticated,
                h2_enabled=http_config.h2_enabled,
                routing_region=http_config.proxy_regions[0] if http_config.proxy_regions else None,
                sessioned=is_sessioned,
                startup_timeout=http_config.startup_timeout,
                exit_grace_period=http_config.exit_grace_period,
            )
            if http_config
            else None,
            web_info=FunctionInfo.WebInfo._from_proto("", webhook_config) if webhook_config else None,
            method_names=list(method_definitions.keys()) if method_definitions is not None else None,
            method_details={
                name: (FunctionInfo.WebInfo._from_proto(method_def.web_url, method_def.webhook_config))
                for name, method_def in method_definitions.items()
                if method_def.webhook_config.type != api_pb2.WEBHOOK_TYPE_UNSPECIFIED
            }
            if method_definitions is not None
            else None,
            # todo(ayush): For anonymous Images, it would be very nice for this to print a repr for
            # the image (e.g. Image.debian_slim().pip_install(...)) - this will require improvements
            # to how we handle Image reprs though.
            image_info=FunctionInfo.ImageInfo(image._name, image._object_id),
            cluster_info=FunctionInfo.ClusterInfo(size=cluster_size, rdma=rdma or False, fabric_size=fabric_size)
            if cluster_size
            else None,
            batching_info=FunctionInfo.BatchingInfo(max_batch_size=batch_max_size, wait_ms=batch_wait_ms)
            if batch_max_size is not None and batch_wait_ms is not None
            else None,
            concurrency_info=FunctionInfo.ConcurrencyInfo(
                max_inputs=max_concurrent_inputs,
                target_inputs=target_concurrent_inputs_int if target_concurrent_inputs is not None else None,
            )
            if max_concurrent_inputs is not None or target_concurrent_inputs is not None
            else None,
        )

        return obj

    async def _update_autoscaler(
        self,
        *,
        min_containers: int | None = None,
        max_containers: int | None = None,
        buffer_containers: int | None = None,
        scaledown_window: int | None = None,
    ) -> FunctionAutoscalerSettings:
        settings = api_pb2.AutoscalerSettings(
            min_containers=min_containers,
            max_containers=max_containers,
            buffer_containers=buffer_containers,
            scaledown_window=scaledown_window,
        )
        request = api_pb2.FunctionUpdateSchedulingParamsRequest(function_id=self.object_id, settings=settings)
        response = await self.client._stub.FunctionUpdateSchedulingParams(request)

        return FunctionAutoscalerSettings._from_proto(response.current_settings)

    async def _update_autoscaler_server(
        self,
        *,
        min_containers: int | None = None,
        max_containers: int | None = None,
        buffer_containers: int | None = None,
        scaleup_window: int | None = None,
        scaledown_window: int | None = None,
        target_concurrency: float | None = None,
    ) -> ServerAutoscalerSettings:
        settings = api_pb2.AutoscalerSettings(
            min_containers=min_containers,
            max_containers=max_containers,
            buffer_containers=buffer_containers,
            scaleup_window=scaleup_window,
            scaledown_window=scaledown_window,
        )
        if target_concurrency is not None:
            validate_target_concurrency(target_concurrency, "target_concurrency", allow_fractional=True)
            settings.target_concurrency_float = normalize_fractional_target_concurrency(target_concurrency)
        request = api_pb2.FunctionUpdateSchedulingParamsRequest(function_id=self.object_id, settings=settings)
        response = await self.client._stub.FunctionUpdateSchedulingParams(request)

        return ServerAutoscalerSettings._from_proto(response.current_settings)

    @live_method
    async def update_autoscaler(
        self,
        *,
        min_containers: int | None = None,
        max_containers: int | None = None,
        buffer_containers: int | None = None,
        scaledown_window: int | None = None,
    ) -> FunctionAutoscalerSettings:
        """Override the current autoscaler behavior for this Function.

        Unspecified parameters will retain their current value, i.e. either the static value
        from the function decorator, or an override value from a previous call to this method.

        Subsequent deployments of the App containing this Function will reset the autoscaler back to
        its static configuration.

        Args:
            min_containers: Minimum number of containers to keep running.
            max_containers: Maximum concurrent containers.
            buffer_containers: Extra containers to keep warm beyond current demand.
            scaledown_window: Seconds of recent demand considered when deciding whether to scale down containers.

        Returns:
            A `FunctionAutoscalerSettings` dataclass which contains the current autoscaler settings
            of this Function after the call.

        Examples:
            ```python notest
            f = modal.Function.from_name("my-app", "function")

            # Always have at least 2 containers running, with an extra buffer when the Function is active
            f.update_autoscaler(min_containers=2, buffer_containers=1)

            # Limit this Function to avoid spinning up more than 5 containers
            f.update_autoscaler(max_containers=5)

            # Consider a longer period of recent demand before scaling down containers
            f.update_autoscaler(scaledown_window=300)
            ```

        """

        deprecation_warning(
            (2026, 10, 16),
            "`Function.update_autoscaler()` is deprecated and will be removed in a future version "
            "of `modal`. Use `Function.autoscaler.update()` instead.",
        )

        # Assert .update_autoscaler() is not called on a method as opposed to the Object. Applicable for Cls only.
        if self._is_method:
            raise InvalidError("Cannot call .update_autoscaler() on a method. Call it on the class instance instead.")

        return await self._update_autoscaler(
            min_containers=min_containers,
            max_containers=max_containers,
            buffer_containers=buffer_containers,
            scaledown_window=scaledown_window,
        )

    @classmethod
    def _from_name(
        cls,
        app_name: str,
        name: str,
        *,
        version: int | None = None,
        load_context_overrides: LoadContext,
    ):
        # internal function lookup implementation that allows lookup of class "service functions"
        # in addition to non-class functions
        async def _load_remote(
            self: _Function, resolver: Resolver, load_context: LoadContext, existing_object_id: str | None
        ):
            request = api_pb2.FunctionGetRequest(
                app_name=app_name,
                object_tag=name,
                environment_name=load_context.environment_name,
                app_version=version or 0,
            )
            try:
                response = await load_context.client._stub.FunctionGet(request)
            except NotFoundError as exc:
                # refine the error message
                env_context = (
                    f" (in the '{load_context.environment_name}' environment)" if load_context.environment_name else ""
                )
                msg = f"Lookup failed for Function '{name}' from the '{app_name}' app{env_context}: {exc}."
                if is_class_function_lookup_error(exc):
                    msg = (
                        f"Function '{name}' from the '{app_name}' app{env_context} is a modal.Cls. "
                        f"Use `modal.Cls.from_name` instead."
                    )
                raise NotFoundError(msg) from None

            print_server_warnings(response.server_warnings)

            self._hydrate(response.function_id, load_context.client, response.handle_metadata)
            self._function_info = FunctionInfo._from_function_proto(response.function)

        environment_rep = (
            f", environment_name={load_context_overrides.environment_name!r}"
            if load_context_overrides._environment_name  # slightly ugly - checking if _environment_name is overridden
            else ""
        )
        rep = f"modal.Function.from_name('{app_name}', '{name}'{environment_rep})"
        return cls._from_loader(
            _load_remote,
            rep,
            skip_reload=True,
            hydrate_lazily=True,
            name=name,
            load_context_overrides=load_context_overrides,
        )

    @classmethod
    def _from_id(
        cls,
        function_id: str,
        *,
        load_context_overrides: LoadContext,
        called_from: Literal["Function", "Server"] = "Function",
    ):
        # internal function lookup implementation that allows lookup of class "service functions"
        # in addition to non-class functions
        async def _load_remote(
            self: _Function, resolver: Resolver, load_context: LoadContext, existing_object_id: str | None
        ):
            request = api_pb2.FunctionGetByIdRequest(function_id=function_id)
            try:
                response = await load_context.client._stub.FunctionGetById(request)
            except NotFoundError as exc:
                # refine the error message
                msg = f"Lookup failed for {called_from} '{function_id}': {exc}."
                raise NotFoundError(msg) from None
            if called_from == "Function" and response.function.is_server:
                raise InvalidError(f"{function_id} is a Server. Use \n ``modal.Server.from_id('{function_id}')``")
            if called_from == "Server" and not response.function.is_server:
                if response.function.is_class:
                    raise InvalidError(f"{function_id} is a Cls and cannot be loaded with Server.from_id().")
                raise InvalidError(f"{function_id} is a Function. Use \n ``modal.Function.from_id('{function_id}')``")
            self._hydrate(function_id, load_context.client, response.handle_metadata)
            self._function_info = FunctionInfo._from_function_proto(response.function)
            self._is_observability_only = called_from == "Function" and response.function.is_class

        rep = f"modal.Function.from_id('{function_id}')"
        return cls._from_loader(
            _load_remote, rep, skip_reload=True, hydrate_lazily=True, load_context_overrides=load_context_overrides
        )

    @classmethod
    def from_id(
        cls: type["_Function"],
        function_id: str,
        *,
        client: _Client | None = None,
    ):
        """Reference a Function from a deployed or running App by its ID.

        This is a lazy method that defers hydrating the local
        object with metadata from Modal servers until the first
        time it is actually used.

        If the ID belongs to a Cls, the Function only supports the following APIs:
        `.name`, `.logs`, `.metrics`, `.info()`, `.stats()`, `.get_current_stats()`,
        `.get_web_url()`, `.autoscaler` and `.update_autoscaler()`. Use `modal.Cls.from_name(...)`
        to invoke all other methods.

        Args:
            function_id: ID of the function.
            client: Modal client to use; defaults to `Client.from_env()` when omitted.

        Returns:
            A lazy `Function` handle.

        Examples:
            ```python
            f = modal.Function.from_id("fu-123")
            ```
        """
        return cls._from_id(
            function_id,
            load_context_overrides=LoadContext(client=client),
        )

    @classmethod
    def from_name(
        cls: type["_Function"],
        app_name: str,
        name: str,
        *,
        version: int | None = None,
        environment_name: str | None = None,
        client: _Client | None = None,
    ) -> "_Function":
        """Reference a Function from a deployed App by its name.

        This is a lazy method that defers hydrating the local
        object with metadata from Modal servers until the first
        time it is actually used.

        Args:
            app_name: Name of the deployed App.
            name: Name of the Function within that App. For class methods, use `Cls.from_name` instead.
            environment_name: Environment to look up the App in; defaults to the active environment.
            client: Modal client to use; defaults to `Client.from_env()` when omitted.

        Returns:
            A lazy `Function` handle.

        Examples:
            ```python
            f = modal.Function.from_name("other-app", "function")
            ```

            The `version` parameter allows you to invoke a version-pinned function:

            ```python
            f_v3 = modal.Function.from_name("other-app", "function", version=3)
            ```
        """
        if "." in name:
            raise InvalidError(
                f"Invalid Function name: {name!r}. "
                "If you are trying to look up a class method, use `modal.Cls.from_name` instead."
            )

        return cls._from_name(
            app_name,
            name,
            load_context_overrides=LoadContext(environment_name=environment_name, client=client),
            version=version,
        )

    @property
    def _tag_(self) -> str:
        assert self._tag
        return self._tag

    @property
    def app(self) -> "modal.app._App":
        """mdmd:hidden"""
        if self._app is None:
            raise ExecutionError("The app has not been assigned on the function at this point")

        return self._app

    async def info(self, *, refresh: bool = False) -> FunctionInfo:
        """Get an overview of a Function's resource requests, associated mounts, etc.

        This method performs a network request to populate this information if the Function handle is
        a remote lookup whose information has not yet been fetched (e.g. from `Function.from_name(...)`),
        or if `refresh=True`.

        Args:
            refresh: Always perform a network request. Pass `refresh=True` to ensure that this method
                returns the most up to date information.

        Returns:
            This returns a [`modal.types.FunctionInfo`](https://modal.com/docs/sdk/py/latest/types#FunctionInfo)
            dataclass.
        """

        if self._function_info is not None and not refresh:
            return self._function_info

        # For some constructors, e.g. Function.from_name(), hydration will set self._function_info
        if not self._is_hydrated:
            await self.hydrate()

        # Other constructors, such as `Function._new_hydrated()`, don't set self._function_info on
        # hydration, so we have to do an RPC to get that information
        if refresh or self._function_info is None:
            # Accessing `.client` or `.object_id` here can't throw since we only get to this branch on a
            # hydrated handle
            response = await self.client._stub.FunctionGetById(
                api_pb2.FunctionGetByIdRequest(
                    function_id=self.object_id,
                )
            )

            self._function_info = FunctionInfo._from_function_proto(response.function)

        assert self._function_info is not None
        return copy.deepcopy(self._function_info)

    @property
    def _source_info_(self) -> FunctionSourceInfo:
        assert self._source_info
        return self._source_info

    @property
    def _spec_(self) -> _FunctionSpec:
        assert self._spec
        return self._spec

    def _is_web_endpoint(self) -> bool:
        # only defined in definition scope/locally, and not for class methods at the moment
        return bool(self._webhook_config and self._webhook_config.type != api_pb2.WEBHOOK_TYPE_UNSPECIFIED)

    def _get_build_def(self) -> str:
        """mdmd:hidden"""
        # Plaintext source and arg definition for the function, so it's part of the image
        # hash. We can't use the cloudpickle hash because it's not very stable.
        assert hasattr(self, "_raw_f") and hasattr(self, "_build_args") and self._raw_f is not None
        return f"{inspect.getsource(self._raw_f)}\n{repr(self._build_args)}"

    # Live handle methods

    def _initialize_from_empty(self):
        # Overridden concrete implementation of base class method
        self._progress = None
        self._is_generator = None
        self._web_url = None
        self._function_name = None
        self._source_info = None
        self._serve_mounts = frozenset()
        self._metadata = None
        self._experimental_flash_urls = None
        self._flash_token_manager = None
        self._options = _FunctionOptions()
        self._base_function = None

        # An OrderedDict[bytes, bytes] LRU of FunctionBindParams responses for
        # variants derived from this base Function. Omitted from class-level annotations because
        # Synchronicity doesn't understand OrderedDict as a type hint.
        self._bind_params_cache = OrderedDict()

    @property
    def name(self) -> str | None:
        """Name of the Function object.

        For Functions referenced with `Function.from_id()`, this is None until the Function is hydrated.

        Examples:
            ```python
            f = modal.Function.from_name("my-app", "my-function")
            print(f.name)
            ```
        """
        return self._name

    def _hydrate_metadata(self, metadata: Message | None):
        # Overridden concrete implementation of base class method
        assert metadata and isinstance(metadata, api_pb2.FunctionHandleMetadata), (
            f"{type(metadata)} is not FunctionHandleMetadata"
        )
        self._metadata = metadata
        if self._name is None:
            self._name = metadata.function_name
        self._flash_token_manager = None
        # TODO: replace usage of all below with direct ._metadata access
        self._is_generator = metadata.function_type == api_pb2.Function.FUNCTION_TYPE_GENERATOR
        self._web_url = metadata.web_url
        self._function_name = metadata.function_name
        self._is_method = metadata.is_method
        self._use_method_name = metadata.use_method_name
        self._class_parameter_info = metadata.class_parameter_info
        self._method_handle_metadata = dict(metadata.method_handle_metadata)
        self._definition_id = metadata.definition_id
        self._input_plane_url = metadata.input_plane_url
        self._input_plane_region = metadata.input_plane_region
        self._regional_blobs_enabled = metadata.regional_blobs_enabled
        # The server may pass back a larger max object size for some input plane users. This applies to input plane
        # users only - anyone using the control plane will get the standard limit.
        # There are some cases like FunctionPrecreate where this value is not set at all. We expect that this field
        # will eventually be hydrated with the correct value, but just to be defensive, if the field is not set we use
        # MAX_OBJECT_SIZE_BYTES, otherwise it would get set to 0. Accidentally using 0 would cause us to blob upload
        # everything, so let's avoid that.
        self._max_object_size_bytes = (
            metadata.max_object_size_bytes if metadata.HasField("max_object_size_bytes") else MAX_OBJECT_SIZE_BYTES
        )
        self._max_async_object_size_bytes = (
            metadata.max_async_object_size_bytes
            if metadata.HasField("max_async_object_size_bytes")
            else MAX_ASYNC_OBJECT_SIZE_BYTES
        )
        self._experimental_flash_urls = metadata._experimental_flash_urls
        self._app_id = metadata.app_id or None

        # Invalidate the Function variant cache when we load new metadata, since the base Function handle
        # is now in sync with the server but any previously-cached variants may be stale.
        self._bind_params_cache.clear()

    def _get_metadata(self):
        # Overridden concrete implementation of base class method
        assert self._function_name, f"Function name must be set before metadata can be retrieved for {self}"
        return api_pb2.FunctionHandleMetadata(
            app_id=self._app_id or "",
            function_name=self._function_name,
            function_type=get_function_type(self._is_generator),
            web_url=self._web_url or "",
            use_method_name=self._use_method_name,
            is_method=self._is_method,
            class_parameter_info=self._class_parameter_info,
            definition_id=self._definition_id,
            method_handle_metadata=self._method_handle_metadata,
            function_schema=self._metadata.function_schema if self._metadata else None,
            input_plane_url=self._input_plane_url,
            input_plane_region=self._input_plane_region,
            max_object_size_bytes=self._max_object_size_bytes,
            max_async_object_size_bytes=self._max_async_object_size_bytes,
            _experimental_flash_urls=self._experimental_flash_urls,
            supported_input_formats=self._metadata.supported_input_formats if self._metadata else [],
            supported_output_formats=self._metadata.supported_output_formats if self._metadata else [],
            regional_blobs_enabled=self._regional_blobs_enabled,
        )

    def _function_blob_target(self) -> FunctionBlobTarget:
        return FunctionBlobTarget(
            self.object_id,
            self.client,
            self._input_plane_url,
            self._input_plane_region,
            upload_enabled=self._regional_blobs_enabled,
        )

    def _check_no_web_url(self, fn_name: str):
        if self._web_url:
            raise InvalidError(
                f"A webhook function cannot be invoked for remote execution with `.{fn_name}`. "
                f"Invoke this function via its web url '{self._web_url}' "
                + f"or call it locally: {self._function_name}.local()"
            )

    def _check_not_observability_only(self):
        if self._is_observability_only:
            assert self._function_name
            class_name = self._function_name.removesuffix(".*")
            apis = [f"`{name}`" for name in _OBSERVABILITY_ONLY_APIS]
            allowed_apis = ", ".join(apis[:-1]) + " and " + apis[-1]
            raise InvalidError(
                f"`{self.object_id}` belongs to the Cls `{class_name}`. A Function loaded with "
                f"`Function.from_id` only supports {allowed_apis}. "
                "Use `modal.Cls.from_name(...)` to invoke all other methods."
            )

    @live_method
    async def get_web_url(self) -> str | None:
        """URL for addressing a Web Function via HTTP.

        Returns:
            The HTTPS URL for the web endpoint, or `None` if this Function is not a web endpoint.
        """
        return self._web_url

    @live_method
    async def _experimental_get_flash_urls(self) -> list[str] | None:
        """URL of the flash service for the function.

        Returns:
            Flash service URLs when configured, or `None`.
        """
        return list(self._experimental_flash_urls) if self._experimental_flash_urls else None

    async def _fetch_flash_auth_token(self, retry: Retry) -> str:
        resp = await self.client._stub.FunctionGetFlashAuthToken(
            api_pb2.FunctionGetFlashAuthTokenRequest(function_id=self.object_id), retry=retry
        )
        return resp.token

    async def _get_flash_auth_token(self) -> str:
        if self._flash_token_manager is None:
            self._flash_token_manager = _AuthTokenManager(self._fetch_flash_auth_token)
        return await self._flash_token_manager.get_token()

    def _apply_dynamic_config(
        self,
        new_options: _FunctionOptions,
        config_method_name: str,
    ) -> "_Function[P, ReturnType, OriginalReturnType]":
        base_function = self._base_function or self
        base_function._check_not_observability_only()
        combined_options = self._options.merge_options(new_options)

        # For "True Functions" (i.e. not the Function inside a Cls), we will use
        # `parameter_schema=[]` when the Function is un-parameterized. Note that
        # `parameter_schema=Null` has different semantics that preserve Cls backwards compatibility.
        parameter_schema: Sequence[api_pb2.ClassParameterSpec] = []
        args = ()
        kwargs: dict[str, Any] = {}

        # The main reason to have two layers here (_apply_dynamic_config -> _make_function_variant)
        # is because the _make_function_variant logic is shared between a true Function and a
        # "class service function", but we need to propagate different instance metadata to the
        # new object in each case. There's likely a cleaner way to do this, and then we could just
        # collapse the dynamic configuration into a single layer.
        new_function = _make_function_variant(base_function, combined_options, parameter_schema, args, kwargs)

        new_function._options = combined_options
        new_function._base_function = base_function
        new_function._rep = f"{self._rep}.{config_method_name}(...)"

        new_function._app = self._app
        new_function._obj = self._obj
        new_function._name = self._name

        new_function._is_generator = self._is_generator
        new_function._webhook_config = self._webhook_config

        # Other fields not necessarily initialized
        if self._source_info is not None:
            new_function._build_args = self._build_args
            new_function._is_method = self._is_method
            new_function._raw_f = self._raw_f
            new_function._tag = self._tag

        return new_function

    def with_options(
        self,
        *,
        cpu: float | tuple[float, float] | None = None,
        memory: int | tuple[int, int] | None = None,
        gpu: str | None = None,
        env: dict[str, str | None] | None = None,
        secrets: Collection[_Secret] | None = None,
        volumes: dict[str | PurePosixPath, _Volume | _CloudBucketMount] = {},
        retries: int | Retries | None = None,
        max_containers: int | None = None,
        buffer_containers: int | None = None,
        scaledown_window: int | None = None,
        timeout: int | None = None,
        region: str | Sequence[str] | None = None,
        cloud: str | None = None,
        routing_region: str | None = None,
    ) -> "_Function[P, ReturnType, OriginalReturnType]":
        """Dynamically override the static Function configuration with invocation-specific values.

        This method returns a new Function instance with the dynamic configuration. Invocations of
        the new Function will run in a distinct container pool and autoscale independently from the
        base Function (and from other dynamic configurations).

        Note that options cannot be "unset" with this method (i.e., if a GPU is configured in the
        `@app.cls()` decorator, passing `gpu=None` here will not create a CPU-only instance).
        Additionally, container arguments like `volumes` and `secrets` will _replace_ the base
        configuration or any previous use of this method rather than extending it.

        **Usage:**

        You can use this method after looking up a deployed Function:

        ```python notest
        fn = modal.Function.from_name("my_app", "fn").with_options(gpu="H100")
        fn.remote()  # will run on a H100 GPU
        ```

        Or by referencing another Function defined in the same App:

        ```python notest
        @app.function()
        def fn():
            ...

        # From a local entrypoint or another Function
        fn.with_options(gpu="H100").remote()  # Uses an H100 GPU
        fn.remote()  # Uses the static configuration with no GPU
        ```

        """
        options = _FunctionOptions.new(
            cpu=cpu,
            memory=memory,
            gpu=gpu,
            env=env,
            secrets=secrets,
            volumes=volumes,
            retries=retries,
            max_containers=max_containers,
            buffer_containers=buffer_containers,
            scaledown_window=scaledown_window,
            timeout=timeout,
            region=region,
            cloud=cloud,
            routing_region=routing_region,
        )

        return self._apply_dynamic_config(options, "with_options")

    def with_concurrency(
        self,
        *,
        max_inputs: int,
        target_inputs: int | None = None,
    ) -> "_Function[P, ReturnType, OriginalReturnType]":
        """Override the static Function configuration with invocation-specific input concurrency.

        Returns a new Function instance that is dynamically configured to behave like a Function using
        the `@modal.concurrent` decorator. This instance will autoscale independently from the base Function.
        """
        options = _FunctionOptions.new(max_concurrent_inputs=max_inputs, target_concurrent_inputs=target_inputs)
        return self._apply_dynamic_config(options, "with_concurrency")

    def with_batching(
        self,
        *,
        max_batch_size: int,
        wait_ms: int,
    ) -> "_Function[P, ReturnType, OriginalReturnType]":
        """Override the static Function configuration with invocation-specific dynamic batching.

        Returns a new Function instance that is dynamically configured to behave like a Function using
        the `@modal.batched` decorator. This instance will autoscale independently from the base Function.
        """
        options = _FunctionOptions.new(batch_max_size=max_batch_size, batch_wait_ms=wait_ms)
        return self._apply_dynamic_config(options, "with_batching")

    @property
    async def _is_generator_(self) -> bool:
        # hacky: kind of like @live_method, but not hydrating if we have the value already from local source
        # TODO(michael) use a common / lightweight method for handling unhydrated metadata properties
        if self._is_generator is not None:
            # this is set if the function or class is local
            return self._is_generator

        # not set - this is a from_name lookup - hydrate
        await self.hydrate()
        assert self._is_generator is not None  # should be set now
        return self._is_generator

    @live_method_gen
    async def _map(
        self,
        input_queue: _SynchronizedQueue,
        order_outputs: bool,
        return_exceptions: bool,
    ) -> AsyncGenerator[Any, None]:
        """mdmd:hidden

        Synchronicity-wrapped map implementation. To be safe against invocations of user code in
        the synchronicity thread it doesn't accept an [async]iterator, and instead takes a
          _SynchronizedQueue instance that is fed by higher level functions like .map()

        _SynchronizedQueue is used instead of asyncio.Queue so that the main thread can put
        items in the queue safely.
        """
        self._check_not_observability_only()
        self._check_no_web_url("map")
        if self._is_generator:
            raise InvalidError("A generator function cannot be called with `.map(...)`.")

        assert self._function_name
        count_update_callback = OutputManager.get().function_progress_callback(self._function_name, total=None)

        if self._input_plane_url:
            async with aclosing(
                _map_invocation_inputplane(
                    self,
                    input_queue,
                    self.client,
                    order_outputs,
                    return_exceptions,
                    count_update_callback,
                )
            ) as stream:
                async for item in stream:
                    yield item
        else:
            async with aclosing(
                _map_invocation(
                    self,
                    input_queue,
                    self.client,
                    order_outputs,
                    return_exceptions,
                    count_update_callback,
                    api_pb2.FUNCTION_CALL_INVOCATION_TYPE_SYNC,
                )
            ) as stream:
                async for item in stream:
                    yield item

    @live_method
    async def _spawn_map(self, input_queue: _SynchronizedQueue) -> "_FunctionCall[ReturnType]":
        self._check_not_observability_only()
        self._check_no_web_url("spawn_map")
        if self._is_generator:
            raise InvalidError("A generator function cannot be called with `.spawn_map(...)`.")

        assert self._function_name
        function_call_id, num_inputs = await _spawn_map_invocation(
            self,
            input_queue,
            self.client,
        )
        fc: _FunctionCall[ReturnType] = _FunctionCall._new_hydrated(function_call_id, self.client, None)
        fc._num_inputs = num_inputs  # set the cached value of num_inputs
        fc._app_id = self._app_id
        fc._function_id = self.object_id
        return fc

    async def _call_function(self, args, kwargs) -> ReturnType:
        self._check_not_observability_only()
        invocation: _Invocation | _InputPlaneInvocation
        if self._input_plane_url:
            invocation = await _InputPlaneInvocation.create(
                self,
                args,
                kwargs,
                client=self.client,
                input_plane_url=self._input_plane_url,
                input_plane_region=self._input_plane_region,
                function_call_invocation_type=api_pb2.FUNCTION_CALL_INVOCATION_TYPE_SYNC,
            )
        else:
            invocation = await _Invocation.create(
                self,
                args,
                kwargs,
                client=self.client,
                function_call_invocation_type=api_pb2.FUNCTION_CALL_INVOCATION_TYPE_SYNC,
            )

        return await invocation.run_function()

    async def _call_function_nowait(
        self,
        args,
        kwargs,
        function_call_invocation_type: "api_pb2.FunctionCallInvocationType.ValueType",
        from_spawn_map: bool = False,
    ) -> _Invocation:
        self._check_not_observability_only()
        return await _Invocation.create(
            self,
            args,
            kwargs,
            client=self.client,
            function_call_invocation_type=function_call_invocation_type,
            from_spawn_map=from_spawn_map,
        )

    @warn_if_generator_is_not_consumed()
    @live_method_gen
    @synchronizer.no_input_translation
    async def _call_generator(self, args, kwargs):
        self._check_not_observability_only()
        invocation: _Invocation | _InputPlaneInvocation
        if self._input_plane_url:
            invocation = await _InputPlaneInvocation.create(
                self,
                args,
                kwargs,
                client=self.client,
                input_plane_url=self._input_plane_url,
                input_plane_region=self._input_plane_region,
                function_call_invocation_type=api_pb2.FUNCTION_CALL_INVOCATION_TYPE_SYNC_LEGACY,
            )
        else:
            invocation = await _Invocation.create(
                self,
                args,
                kwargs,
                client=self.client,
                function_call_invocation_type=api_pb2.FUNCTION_CALL_INVOCATION_TYPE_SYNC_LEGACY,
            )
        async for res in invocation.run_generator():
            yield res

    @synchronizer.no_io_translation
    @live_method
    async def remote(self, *args: P.args, **kwargs: P.kwargs) -> ReturnType:
        """Calls the function remotely, executing it with the given arguments and returning the execution's result.

        Args:
            *args: Positional arguments forwarded to the deployed function.
            **kwargs: Keyword arguments forwarded to the deployed function.

        Returns:
            The value returned by the remote function.
        """
        # TODO: Generics/TypeVars
        self._check_no_web_url("remote")
        if self._is_generator:
            raise InvalidError(
                "A generator function cannot be called with `.remote(...)`. Use `.remote_gen(...)` instead."
            )

        return await self._call_function(args, kwargs)

    @synchronizer.no_io_translation
    @live_method_gen
    async def remote_gen(self, *args, **kwargs) -> AsyncGenerator[Any, None]:
        """Deprecated; calls the generator remotely, executing it with the given arguments.

        See https://modal.com/docs/guide/migrate-generators.

        Args:
            *args: Positional arguments forwarded to the deployed generator function.
            **kwargs: Keyword arguments forwarded to the deployed generator function.

        Yields:
            Values produced by the remote generator.
        """
        # TODO: Generics/TypeVars
        self._check_not_observability_only()
        self._check_no_web_url("remote_gen")

        if not self._is_generator:
            raise InvalidError(
                "A non-generator function cannot be called with `.remote_gen(...)`. Use `.remote(...)` instead."
            )

        deprecation_warning(
            (2026, 12, 21),
            "`.remote_gen()` is deprecated and will be removed together with generator Functions in a future release."
            f" {GENERATOR_DEPRECATION_GUIDANCE}",
            show_source=False,
        )

        async for item in self._call_generator(args, kwargs):
            yield item

    def _is_local(self):
        return self._source_info is not None

    def _get_source_info(self) -> FunctionSourceInfo:
        if not self._source_info:
            raise ExecutionError("Can't get source info for a function that isn't locally defined")
        return self._source_info

    def _get_obj(self) -> "modal.cls._Obj | None":
        if not self._is_method:
            return None
        elif not self._obj:
            raise ExecutionError("Method has no local object")
        else:
            return self._obj

    @synchronizer.nowrap
    def local(self, *args: P.args, **kwargs: P.kwargs) -> OriginalReturnType:
        """Calls the function locally, executing it with the given arguments and returning the execution's result.

        The function will execute in the same environment as the caller, just like calling the underlying function
        directly in Python. In particular, only secrets available in the caller environment will be available
        through environment variables.

        Args:
            *args: Positional arguments passed to the underlying Python callable.
            **kwargs: Keyword arguments passed to the underlying Python callable.

        Returns:
            The return value of the local call (or a coroutine for async functions).
        """
        # TODO(erikbern): it would be nice to remove the nowrap thing, but right now that would cause
        # "user code" to run on the synchronicity thread, which seems bad
        if not self._is_local():
            msg = (
                "The definition for this Function is missing, so it is not possible to invoke it locally. "
                "If this function was retrieved via `Function.from_name`, "
                "you need to use one of the remote invocation methods instead."
            )
            raise ExecutionError(msg)

        info = self._get_source_info()
        if not info.raw_f:
            # Here if calling .local on a service function itself which should never happen
            # TODO: check if we end up here in a container for a serialized function?
            raise ExecutionError("Can't call .local on service function")

        if is_local() and self._spec_.volumes:
            warnings.warn(
                f"The {info.function_name} function is executing locally "
                + "and will not have access to the mounted Volume data"
            )

        obj: "modal.cls._Obj | None" = self._get_obj()

        if not obj:
            fun = info.raw_f
            return fun(*args, **kwargs)
        else:
            # This is a method on a class, so bind the self to the function
            user_cls_instance = obj._cached_user_cls_instance()
            fun = info.raw_f.__get__(user_cls_instance)

            # TODO: replace implicit local enter/exit with a context manager
            if is_async(info.raw_f):
                # We want to run __aenter__ and fun in the same coroutine
                async def coro():
                    await obj._aenter()
                    return await fun(*args, **kwargs)

                return coro()  # type: ignore
            else:
                obj._enter()
                return fun(*args, **kwargs)

    @synchronizer.no_input_translation
    @live_method
    async def _experimental_spawn(self, *args: P.args, **kwargs: P.kwargs) -> "_FunctionCall[ReturnType]":
        """[Experimental] Calls the function with the given arguments, without waiting for the results.

        This experimental version of the spawn method allows up to 1 million inputs to be spawned.

        Conceptually similar to `multiprocessing.pool.apply_async`, or a Future/Promise in other contexts.

        Args:
            *args: Positional arguments forwarded to the remote function.
            **kwargs: Keyword arguments forwarded to the remote function.

        Returns:
            A `modal.FunctionCall` handle; poll or await results with `.get(timeout=...)`.
        """
        self._check_no_web_url("_experimental_spawn")
        if self._is_generator:
            raise InvalidError("Cannot `spawn` a generator function.")
        else:
            invocation = await self._call_function_nowait(
                args, kwargs, function_call_invocation_type=api_pb2.FUNCTION_CALL_INVOCATION_TYPE_ASYNC
            )

        fc: _FunctionCall[ReturnType] = _FunctionCall._new_hydrated(
            invocation.function_call_id, invocation.client, None
        )
        fc._is_generator = self._is_generator if self._is_generator else False
        fc._app_id = self._app_id
        fc._function_id = self.object_id
        return fc

    @synchronizer.no_input_translation
    @live_method
    async def _spawn_map_inner(self, *args: P.args, **kwargs: P.kwargs) -> None:
        self._check_no_web_url("spawn_map")
        if self._is_generator:
            raise Exception("Cannot `spawn_map` over a generator function.")

        await self._call_function_nowait(args, kwargs, api_pb2.FUNCTION_CALL_INVOCATION_TYPE_ASYNC, from_spawn_map=True)

    @synchronizer.no_input_translation
    @live_method
    async def spawn(self, *args: P.args, **kwargs: P.kwargs) -> "_FunctionCall[ReturnType]":
        """Calls the function with the given arguments, without waiting for the results.

        Conceptually similar to `multiprocessing.pool.apply_async`, or a Future/Promise in other contexts.

        Args:
            *args: Positional arguments forwarded to the remote function.
            **kwargs: Keyword arguments forwarded to the remote function.

        Returns:
            A [`modal.FunctionCall`](https://modal.com/docs/sdk/py/latest/FunctionCall) object
            that can later be polled or waited for using
            [`.get(timeout=...)`](https://modal.com/docs/sdk/py/latest/FunctionCall#get).
        """
        self._check_no_web_url("spawn")
        if self._is_generator:
            raise InvalidError("Cannot `spawn` a generator function.")
        else:
            invocation = await self._call_function_nowait(args, kwargs, api_pb2.FUNCTION_CALL_INVOCATION_TYPE_ASYNC)

        fc: _FunctionCall[ReturnType] = _FunctionCall._new_hydrated(
            invocation.function_call_id, invocation.client, None
        )
        fc._app_id = self._app_id
        fc._function_id = self.object_id
        return fc

    @property
    def _raw_f_(self) -> Callable[..., Any]:
        assert self._raw_f is not None
        return self._raw_f

    @live_method
    async def get_current_stats(self) -> FunctionCurrentStats:
        """Return a snapshot of the Function's current input and container state.

        Returns:
            A `FunctionCurrentStats` object containing live input and container counts.
        """
        resp = await self.client._stub.FunctionGetCurrentStats(
            api_pb2.FunctionGetCurrentStatsRequest(function_id=self.object_id),
            retry=Retry(total_timeout=10.0),
        )
        return FunctionCurrentStats(
            backlog=resp.backlog,
            num_total_runners=resp.num_total_tasks,
            num_running_inputs=resp.num_running_inputs,
            input_headroom=resp.input_headroom,
        )

    @live_method
    async def stats(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        container: str | None = None,
        all_variants: bool = False,
    ) -> FunctionStats:
        """Return statistics for a modal Function.

        The default time range is the most recent hour. The maximum time range is 7 days.

        Args:
            since: The beginning of the time range, inclusive. If omitted, this defaults to an hour before `until`.
               Values without a timezone are interpeted as local time.
            until: The end of the time range, exclusive. If omitted, this defaults to current time.
                Values without a timezone are interpeted as local time.
            container: If passed in, the stats are computed for only this container. Default None.
            all_variants: If True, aggregate the base Function and its variants.

        Returns:
            A `FunctionStats` object
        """
        until = until or datetime.now(UTC)
        if until.tzinfo is None:
            until = until.astimezone()
        until = until.astimezone(UTC)

        since = since or until - timedelta(hours=1)
        if since.tzinfo is None:
            since = since.astimezone()
        since = since.astimezone(UTC)
        if since >= until:
            raise InvalidError("`since` must be before `until`.")

        request = api_pb2.FunctionGetTimeRangeStatsRequest(function_id=self.object_id, rollup=all_variants)
        request.since.FromDatetime(since)
        request.until.FromDatetime(until)
        if container:
            request.container_id = container
        stats = await self.client._stub.FunctionGetTimeRangeStats(request)
        return FunctionStats._from_proto(stats, all_variants=all_variants)

    @live_method
    async def _get_schema(self) -> api_pb2.FunctionSchema:
        """Returns recorded schema for function, internal use only for now"""
        assert self._metadata
        return self._metadata.function_schema

    @property
    def autoscaler(self) -> "_FunctionAutoscalerManager":
        """Namespace for Function autoscaler APIs."""
        return _FunctionAutoscalerManager(self)

    # A bit hacky - but the map-style functions need to not be synchronicity-wrapped
    # in order to not execute their input iterators on the synchronicity event loop.
    # We still need to wrap them using MethodWithAio to maintain a synchronicity-like
    # api with `.aio` and get working type-stubs and reference docs generation:
    map = MethodWithAio(_map_sync, _map_async, synchronizer)
    starmap = MethodWithAio(_starmap_sync, _starmap_async, synchronizer)
    for_each = MethodWithAio(_for_each_sync, _for_each_async, synchronizer)
    spawn_map = MethodWithAio(_spawn_map_sync, _spawn_map_async, synchronizer)
    experimental_spawn_map = MethodWithAio(_experimental_spawn_map_sync, _experimental_spawn_map_async, synchronizer)


class _FunctionCall(typing.Generic[ReturnType], _Object, type_prefixes=("fc",)):
    """A reference to an executed function call.

    Constructed using `.spawn(...)` on a Modal function with the same
    arguments that a function normally takes. Acts as a reference to
    an ongoing function call that can be passed around and used to
    poll or fetch function results at some later time.

    Conceptually similar to a Future/Promise/AsyncResult in other contexts and languages.
    """

    _is_generator: bool = False
    _num_inputs: int | None = None
    _app_id: str | None = None
    _function_id: str | None = None

    def _invocation(self):
        return _Invocation(self.client._stub, self.object_id, self.client)

    async def _hydrate_from_id_metadata(self) -> None:
        """Hydrate metadata only when needed for FunctionCall fields."""
        request = api_pb2.FunctionCallFromIdRequest(function_call_id=self.object_id)
        resp = await self.client._stub.FunctionCallFromId(request)
        self._hydrate_metadata(resp)

    async def _get_log_query_data(self) -> _LogQueryData:
        await self.hydrate()
        if not self._app_id:
            await self._hydrate_from_id_metadata()
        if not self._app_id:
            raise ExecutionError("app_id should have been set during function call hydration")
        return _LogQueryData(
            self.client,
            self._app_id,
            LogsFilters(function_call_id=self.object_id),
            source_object_id=self.object_id,
        )

    @property
    def logs(self) -> _FunctionCallLogsManager:
        """Access logs for a single `FunctionCall`.

        Use [`fetch()`](#logsfetch)
        to read logs from a UTC time range, [`tail()`](#logstail)
        to read the most recent logs, and [`stream()`](#logsstream)
        to follow new logs as they arrive.

        See also:
            - [`modal app logs`](https://modal.com/docs/cli/latest/app#modal-app-logs):
            CLI access to logs for an App.
        """
        return _FunctionCallLogsManager(self)

    @live_method
    async def num_inputs(self) -> int:
        """Get the number of inputs in the function call.

        Returns:
            How many inputs this function call includes (e.g. `1` for `.spawn()`, more for `.spawn_map()`).
        """
        if self._num_inputs is None:
            await self._hydrate_from_id_metadata()
        assert self._num_inputs is not None
        return self._num_inputs

    @live_method
    async def get(self, timeout: float | None = None, *, index: int = 0) -> ReturnType:
        """Get the result of the index-th input of the function call.

        `.spawn()` calls have a single output, so only specifying `index=0` is valid.
        A non-zero index is useful when your function has multiple outputs, like via `.spawn_map()`.

        This function waits indefinitely by default. It takes an optional
        `timeout` argument that specifies the maximum number of seconds to wait,
        which can be set to `0` to poll for an output immediately.

        The returned coroutine is not cancellation-safe.

        Args:
            timeout: Maximum seconds to wait for a result, or `None` to wait indefinitely.
            index: Which input's result to retrieve (typically `0` for `.spawn()`).

        Returns:
            The deserialized return value from that input.
        """
        return await self._invocation().poll_function(timeout=timeout, index=index)

    @live_method_gen
    async def iter(self, *, start: int = 0, end: int | None = None) -> AsyncGenerator[ReturnType, None]:
        """Iterate in-order over the results of the function call.

        Optionally, specify a range [start, end) to iterate over.

        If `end` is not provided, it will iterate over all results.

        Args:
            start: First input index to include (inclusive).
            end: One past the last index to include, or `None` for all remaining inputs.

        Yields:
            Each result value in index order.

        Examples:
            ```python
            @app.function()
            def my_func(a):
                return a ** 2


            @app.local_entrypoint()
            def main():
                fc = my_func.spawn_map([1, 2, 3, 4])
                assert list(fc.iter()) == [1, 4, 9, 16]
                assert list(fc.iter(start=1, end=3)) == [4, 9]
            ```
        """
        num_inputs = await self.num_inputs()
        if end is None:
            end = num_inputs
        if start < 0 or end > num_inputs:
            raise ValueError(f"Invalid index range: {start} to {end} for {num_inputs} inputs")
        async for _, item in self._invocation().enumerate(start_index=start, end_index=end):
            yield item

    @live_method
    async def get_call_graph(self) -> list[InputInfo]:
        """Fetch information about the graph of Inputs this FunctionCall is part of.

        Note: the call graph data is not populated in real-time, and its capture is best-effort.
        Large call graphs may be truncated. We do not recommend relying on this method
        for critical use cases.

        See the [`modal.types`](/docs/sdk/py/latest/types) reference for information
        on the return values.

        Returns:
            A list of `InputInfo` nodes describing the call graph.
        """
        assert self._client and self._client._stub
        request = api_pb2.FunctionGetCallGraphRequest(function_call_id=self.object_id)
        response = await self._client._stub.FunctionGetCallGraph(request)
        if response.truncated:
            logger.warning(
                f"Call graph for {self.object_id} was truncated; "
                f"returning the first {len(response.inputs)} inputs. The graph may be incomplete."
            )
        return _reconstruct_call_graph(response)

    @live_method
    async def cancel(self, terminate_containers: bool = False):
        """Cancel the FunctionCall and terminate its inputs without retrying.

        Args:
            terminate_containers: If True, terminate the containers running the cancelled
                inputs. Any other inputs running concurrently on those containers will be
                rescheduled.
        """
        request = api_pb2.FunctionCallCancelRequest(
            function_call_id=self.object_id, terminate_containers=terminate_containers
        )
        assert self._client and self._client._stub
        await self._client._stub.FunctionCallCancel(request)

    @deprecate_aio_usage((2025, 11, 14), "FunctionCall.from_id")
    @classmethod
    def from_id(
        cls, function_call_id: str, client: "modal.client.Client | None" = None
    ) -> "modal.functions.FunctionCall[Any]":
        """Instantiate a FunctionCall object from an existing ID.

        Note that it's only necessary to re-instantiate the `FunctionCall` with this method
        if you no longer have access to the original object returned from `Function.spawn`.

        Args:
            function_call_id: Object ID of an existing function call (e.g. from `FunctionCall.object_id`).
            client: Modal client to use; defaults to `Client.from_env()` when omitted.

        Returns:
            A `FunctionCall` handle for the given ID.

        Examples:
            ```python notest
            # Spawn a FunctionCall and keep track of its object ID
            fc = my_func.spawn()
            fc_id = fc.object_id

            # Later, use the ID to re-instantiate the FunctionCall object
            fc = FunctionCall.from_id(fc_id)
            result = fc.get()
            ```

        """
        _client = typing.cast(_Client, synchronizer._translate_in(client))

        async def _load(
            self: _FunctionCall, resolver: Resolver, load_context: LoadContext, existing_object_id: str | None
        ):
            # this loader doesn't do anything in practice, but it will get the client from the load_context
            self._hydrate(function_call_id, load_context.client, None)

        rep = f"FunctionCall.from_id({function_call_id!r})"
        impl_instance = _FunctionCall._from_loader(
            _load, rep, hydrate_lazily=True, load_context_overrides=LoadContext(client=_client)
        )
        return typing.cast("modal.functions.FunctionCall[Any]", synchronizer._translate_out(impl_instance))

    def _hydrate_metadata(self, metadata: Message | None):
        # Overridden concrete implementation of base class method
        if isinstance(metadata, api_pb2.FunctionCallFromIdResponse):
            self._num_inputs = metadata.num_inputs
            self._app_id = metadata.metadata.app_id or None
            self._function_id = metadata.metadata.function_id or None

    @staticmethod
    async def gather(*function_calls: "_FunctionCall[T]") -> typing.Sequence[T]:
        """Wait until all Modal FunctionCall objects have results before returning.

        Accepts a variable number of `FunctionCall` objects, as returned by `Function.spawn()`.

        Raises an exception from the first failing function call.

        Args:
            *function_calls: `FunctionCall` instances to wait on (same order as the returned sequence).

        Returns:
            Results in the same order as `function_calls` (like `asyncio.gather`).

        Examples:
            ```python notest
            fc1 = slow_func_1.spawn()
            fc2 = slow_func_2.spawn()

            result_1, result_2 = modal.FunctionCall.gather(fc1, fc2)
            ```

        *Added in v0.73.69*: This method replaces the deprecated `modal.functions.gather` function.
        """
        try:
            return await TaskContext.gather(*[fc.get() for fc in function_calls])
        except Exception as exc:
            # TODO: kill all running function calls
            raise exc


UNSET_PARAMETER = -1


class _FunctionAutoscalerManager:
    """mdmd:namespace"""

    def __init__(self, function: _Function):
        """mdmd:hidden"""
        self._function = function

    async def settings(self) -> FunctionAutoscalerSettings:
        """View the current Autoscaler settings for this Function.

        Returns:
            A `FunctionAutoscalerSettings` dataclass.

        Examples:

            ```python notest
            fn = modal.Function.from_name("my-app", "my_function")
            settings = fn.autoscaler.settings()
            ```
        """

        if not self._function._is_hydrated:
            await self._function.hydrate()

        response = await self._function.client._stub.FunctionGetSchedulingParams(
            api_pb2.FunctionGetSchedulingParamsRequest(function_id=self._function.object_id)
        )

        ret = FunctionAutoscalerSettings._from_proto(response.autoscaler_configuration.settings)
        if ret.max_containers == 0:
            ret = dataclasses.replace(ret, max_containers=None)

        return ret

    async def update(
        self,
        *,
        min_containers: int | None = UNSET_PARAMETER,
        max_containers: int | None = UNSET_PARAMETER,
        buffer_containers: int | None = UNSET_PARAMETER,
        scaledown_window: int = UNSET_PARAMETER,
    ) -> FunctionAutoscalerSettings:
        """Override the current Autoscaler settings for this Function.

        All parameters to this function are optional; not passing an argument for a given parameter
        will not update its value.

        Note that re-deploying the App containing this Function will wipe any overrides and revert
        its Autoscaler settings back to those defined on the Function at creation time.

        Args:
            min_containers: Minimum number of containers to keep running. Must be a nonnegative
                integer, or `None`. Passing `None` is equivalent to setting the minimum to 0.
            max_containers: Maximum concurrent containers. Must be a positive integer, or `None`.
                Passing `None` is equivalent to disabling the upper bound on container concurrency at
                the Function level (note that Environment and Workspace level container upper limits
                still apply.)
            buffer_containers: Extra containers to keep warm beyond current demand. Must be a
                nonnegative integer, or `None`. Passing `None` is equivalent to setting the buffer to
                0.
            scaledown_window: Seconds of recent demand considered when deciding whether to scale down containers.
                Must be a positive integer between 2 and 3600, inclusive.

        Returns:
            A `FunctionAutoscalerSettings` dataclass.

        Examples:

            Update `my_function` so that 2 containers are always active.

            ```python notest
            fn = modal.Function.from_name("my-app", "my_function")
            fn.autoscaler.update(min_containers=2)
            ```

            Update `my_function` so that there is no Function-level limit on `max_containers`:

            ```python notest
            fn = modal.Function.from_name("my-app", "my_function")
            fn.autoscaler.update(max_containers=None)
            ```
        """

        if not self._function._is_hydrated:
            await self._function.hydrate()

        settings: api_pb2.AutoscalerSettings = api_pb2.AutoscalerSettings()

        if min_containers != UNSET_PARAMETER:
            min_containers = min_containers if min_containers is not None else 0
            if min_containers < 0:
                raise InvalidError("Invalid argument: `min_containers` must be a nonnegative integer or `None`.")

            settings.min_containers = min_containers

        if buffer_containers != UNSET_PARAMETER:
            buffer_containers = buffer_containers if buffer_containers is not None else 0
            if buffer_containers < 0:
                raise InvalidError("Invalid argument: `buffer_containers` must be a nonnegative integer or `None`.")

            settings.buffer_containers = buffer_containers

        if max_containers != UNSET_PARAMETER:
            if max_containers is not None and max_containers <= 0:
                raise InvalidError("Invalid argument: `max_containers` must be a postive integer or `None`.")

            settings.max_containers = max_containers if max_containers is not None else 0

        if scaledown_window != UNSET_PARAMETER:
            if not (2 <= scaledown_window <= 3600):
                raise InvalidError("Invalid argument: `scaledown_window` must be between 2 and 3600 (inclusive)")

            settings.scaledown_window = scaledown_window

        request = api_pb2.FunctionUpdateSchedulingParamsRequest(function_id=self._function.object_id, settings=settings)
        response = await self._function.client._stub.FunctionUpdateSchedulingParams(request)

        ret = FunctionAutoscalerSettings._from_proto(response.current_settings)
        if ret.max_containers == 0:
            ret = dataclasses.replace(ret, max_containers=None)

        return ret
