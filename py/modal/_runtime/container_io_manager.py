# Copyright Modal Labs 2024
import asyncio
import inspect
import sys
import time
import traceback
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Generator
from contextlib import AsyncExitStack
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    cast,
)

from google.protobuf.empty_pb2 import Empty
from grpclib import Status
from synchronicity.async_wrap import asynccontextmanager

from modal._runtime.task_lifecycle_manager import (
    TaskLifecycleManager,
    UserException as UserException,
    _TaskLifecycleManager,
    check_fastapi_pydantic_compatibility,
)
from modal._serialization import (
    deserialize_data_format,
    input_formats_disallow_pickle,
    pickle_exception,
    pickle_traceback,
    serialize_data_format,
)
from modal._traceback import print_exception
from modal._utils.async_utils import TaskContext, aclosing, synchronize_api, synchronizer
from modal._utils.blob_utils import (
    MAX_ASYNC_OBJECT_SIZE_BYTES,
    MAX_OBJECT_SIZE_BYTES,
    FunctionBlobTarget,
    blob_download,
    blob_upload,
    format_blob_data,
)
from modal._utils.function_utils import _stream_function_call_data
from modal._utils.grpc_utils import Retry
from modal.client import HEARTBEAT_INTERVAL, HEARTBEAT_TIMEOUT, _Client
from modal.config import logger
from modal.exception import ClientClosed, InputCancellation, InvalidError
from modal_proto import api_pb2

if TYPE_CHECKING:
    import modal._runtime.user_code_imports


DYNAMIC_CONCURRENCY_INTERVAL_SECS = 3
DYNAMIC_CONCURRENCY_TIMEOUT_SECS = 10
MAX_OUTPUT_BATCH_SIZE: int = 49


class Sentinel:
    """Used to get type-stubs to work with this object."""


def _resolve_output_size_limits(container_args: api_pb2.ContainerArguments) -> tuple[int, int]:
    """Resolve the (sync, async) blob-upload thresholds for this function's outputs."""
    # The server only sends a limit when an override applies, so fall back to the same defaults
    # the input upload path uses.
    max_object_size_bytes = MAX_OBJECT_SIZE_BYTES
    max_async_object_size_bytes = MAX_ASYNC_OBJECT_SIZE_BYTES

    function_name = container_args.function_def.function_name
    function_ids = container_args.app_layout.function_ids
    function_id = function_ids[function_name] if function_name in function_ids else container_args.function_id

    for obj in container_args.app_layout.objects:
        if obj.object_id == function_id and obj.HasField("function_handle_metadata"):
            metadata = obj.function_handle_metadata
            if metadata.HasField("max_object_size_bytes"):
                max_object_size_bytes = metadata.max_object_size_bytes
            if metadata.HasField("max_async_object_size_bytes"):
                max_async_object_size_bytes = metadata.max_async_object_size_bytes
            break

    return max_object_size_bytes, max_async_object_size_bytes


class IOContext:
    """Context object for managing input, function calls, and function executions
    in a batched or single input context.
    """

    input_ids: list[str]
    retry_counts: list[int]
    function_call_ids: list[str]
    attempt_tokens: list[str]
    function_inputs: list[api_pb2.FunctionInput]
    function_call_invocation_types: list["api_pb2.FunctionCallInvocationType.ValueType"]
    output_blob_targets: list[FunctionBlobTarget | None]
    finalized_function: "modal._runtime.user_code_imports.FinalizedFunction"

    _cancel_issued: bool = False
    _cancel_callback: Callable[[], None] | None = None
    _exited: bool = False

    def __init__(
        self,
        input_ids: list[str],
        retry_counts: list[int],
        function_call_ids: list[str],
        attempt_tokens: list[str],
        finalized_function: "modal._runtime.user_code_imports.FinalizedFunction",
        function_inputs: list[api_pb2.FunctionInput],
        function_call_invocation_types: list["api_pb2.FunctionCallInvocationType.ValueType"],
        is_batched: bool,
        client: _Client,
        max_object_size_bytes: int,
        max_async_object_size_bytes: int,
        output_blob_targets: list[FunctionBlobTarget | None],
    ):
        self.input_ids = input_ids
        self.retry_counts = retry_counts
        self.function_call_ids = function_call_ids
        self.attempt_tokens = attempt_tokens
        self.finalized_function = finalized_function
        self.function_inputs = function_inputs
        self.function_call_invocation_types = function_call_invocation_types
        self._is_batched = is_batched
        self._client = client
        self._max_object_size_bytes = max_object_size_bytes
        self._max_async_object_size_bytes = max_async_object_size_bytes
        self.output_blob_targets = output_blob_targets

    def _output_size_limit(self, invocation_type: "api_pb2.FunctionCallInvocationType.ValueType") -> int:
        # Mirror `should_upload` on the input path, which offloads an async payload that exceeds
        # either threshold, so the effective async limit is the smaller of the two.
        if invocation_type == api_pb2.FUNCTION_CALL_INVOCATION_TYPE_ASYNC:
            return min(self._max_object_size_bytes, self._max_async_object_size_bytes)
        return self._max_object_size_bytes

    @classmethod
    async def create(
        cls,
        client: _Client,
        finalized_functions: dict[str, "modal._runtime.user_code_imports.FinalizedFunction"],
        inputs: list[
            tuple[str, int, str, str, api_pb2.FunctionInput, "api_pb2.FunctionCallInvocationType.ValueType", bool]
        ],
        is_batched: bool,
        max_object_size_bytes: int,
        max_async_object_size_bytes: int,
        function_blob_target: FunctionBlobTarget | None,
    ) -> "IOContext":
        assert len(inputs) >= 1 if is_batched else len(inputs) == 1
        (
            input_ids,
            retry_counts,
            function_call_ids,
            attempt_tokens,
            function_inputs,
            function_call_invocation_types,
            uses_regional_blobs,
        ) = zip(*inputs)

        async def _populate_input_blobs(client: _Client, input: api_pb2.FunctionInput) -> api_pb2.FunctionInput:
            # If we got a pointer to a blob, download it from S3.
            if input.WhichOneof("args_oneof") == "args_blob_id":
                args = await blob_download(input.args_blob_id, function_blob_target or client._stub)
                # Mutating
                input.ClearField("args_blob_id")
                input.args = args

            return input

        function_inputs = await asyncio.gather(*[_populate_input_blobs(client, input) for input in function_inputs])
        # check every input in batch executes the same function
        method_name = function_inputs[0].method_name
        assert all(method_name == input.method_name for input in function_inputs)
        finalized_function = finalized_functions[method_name]
        return cls(
            # Do explicit cast since type checker doesn't understand zip(*inputs)
            cast(list[str], input_ids),
            cast(list[int], retry_counts),
            cast(list[str], function_call_ids),
            cast(list[str], attempt_tokens),
            finalized_function,
            function_inputs,
            cast(list["api_pb2.FunctionCallInvocationType.ValueType"], function_call_invocation_types),
            is_batched,
            client,
            max_object_size_bytes,
            max_async_object_size_bytes,
            [function_blob_target if uses_regional else None for uses_regional in uses_regional_blobs],
        )

    def set_cancel_callback(self, cb: Callable[[], None]):
        self._cancel_callback = cb

    def cancel(self):
        # Ensure we only issue the cancellation once.
        if self._cancel_issued:
            return

        if self._cancel_callback:
            logger.warning(f"Received a cancellation signal while processing input {self.input_ids}")
            self._cancel_issued = True
            self._cancel_callback()
        else:
            # TODO (elias): This should not normally happen but there is a small chance of a race
            #  between creating a new task for an input and attaching the cancellation callback
            logger.warning("Unexpected: Could not cancel input")

    def _args_and_kwargs(self) -> tuple[tuple[Any, ...], dict[str, list[Any]]]:
        # deserializing here instead of the constructor
        # to make sure we handle user exceptions properly
        # and don't retry
        deserialized_args = []
        for input in self.function_inputs:
            if input.args:
                data_format = input.data_format
                if (
                    input_formats_disallow_pickle(self.finalized_function.supported_input_formats)
                    and data_format != api_pb2.DATA_FORMAT_CBOR
                ):
                    raise InvalidError(
                        "This Function was defined with `allow_pickle=False`, so it can't accept an input encoded"
                        f" as {api_pb2.DataFormat.Name(data_format)}."
                    )
                deserialized_args.append(deserialize_data_format(input.args, data_format, self._client))
            else:
                deserialized_args.append(((), {}))
        if not self._is_batched:
            return deserialized_args[0]

        func_name = self.finalized_function.callable.__name__

        param_names = []
        for param in inspect.signature(self.finalized_function.callable).parameters.values():
            param_names.append(param.name)

        # aggregate args and kwargs of all inputs into a kwarg dict
        kwargs_by_inputs: list[dict[str, Any]] = [{} for _ in range(len(self.input_ids))]

        for i, (args, kwargs) in enumerate(deserialized_args):
            # check that all batched inputs should have the same number of args and kwargs
            if (num_params := len(args) + len(kwargs)) != len(param_names):
                raise InvalidError(
                    f"Modal batched function {func_name} takes {len(param_names)} positional arguments, but one invocation in the batch has {num_params}."  # noqa
                )

            for j, arg in enumerate(args):
                kwargs_by_inputs[i][param_names[j]] = arg
            for k, v in kwargs.items():
                if k not in param_names:
                    raise InvalidError(
                        f"Modal batched function {func_name} got unexpected keyword argument {k} in one invocation in the batch."  # noqa
                    )
                if k in kwargs_by_inputs[i]:
                    raise InvalidError(
                        f"Modal batched function {func_name} got multiple values for argument {k} in one invocation in the batch."  # noqa
                    )
                kwargs_by_inputs[i][k] = v

        formatted_kwargs = {
            param_name: [kwargs[param_name] for kwargs in kwargs_by_inputs] for param_name in param_names
        }
        return (), formatted_kwargs

    def _generator_output_format(self) -> "api_pb2.DataFormat.ValueType":
        return self._determine_output_format(self.function_inputs[0].data_format)

    def _prepare_batch_output(self, data: Any) -> list[Any]:
        # validate that output is valid for batch
        if self._is_batched:
            # assert data is list etc.
            function_name = self.finalized_function.callable.__name__

            if not isinstance(data, list):
                raise InvalidError(f"Output of batched function {function_name} must be a list.")
            if len(data) != len(self.input_ids):
                raise InvalidError(
                    f"Output of batched function {function_name} must be a list of equal length as its inputs."
                )
            return data
        else:
            return [data]

    def call_function_sync(self) -> list[Any]:
        logger.debug(f"Starting input {self.input_ids}")
        args, kwargs = self._args_and_kwargs()
        expected_value_or_values = self.finalized_function.callable(*args, **kwargs)
        if (
            inspect.iscoroutine(expected_value_or_values)
            or inspect.isgenerator(expected_value_or_values)
            or inspect.isasyncgen(expected_value_or_values)
        ):
            raise InvalidError(
                f"Sync (non-generator) function return value of type {type(expected_value_or_values)}."
                " You might need to use @app.function(..., is_generator=True)."
            )
        logger.debug(f"Finished input {self.input_ids}")
        return self._prepare_batch_output(expected_value_or_values)

    async def call_function_async(self) -> list[Any]:
        logger.debug(f"Starting input {self.input_ids}")
        args, kwargs = self._args_and_kwargs()
        expected_coro = self.finalized_function.callable(*args, **kwargs)
        if (
            not inspect.iscoroutine(expected_coro)
            or inspect.isgenerator(expected_coro)
            or inspect.isasyncgen(expected_coro)
        ):
            raise InvalidError(
                f"Async (non-generator) function returned value of type {type(expected_coro)}"
                " You might need to use @app.function(..., is_generator=True)."
            )
        value = await expected_coro
        logger.debug(f"Finished input {self.input_ids}")
        return self._prepare_batch_output(value)

    def call_generator_sync(self) -> Generator[Any, None, None]:
        assert not self._is_batched
        logger.debug(f"Starting generator input {self.input_ids}")
        args, kwargs = self._args_and_kwargs()
        expected_gen = self.finalized_function.callable(*args, **kwargs)
        if not inspect.isgenerator(expected_gen):
            raise InvalidError(f"Generator function returned value of type {type(expected_gen)}")

        yield from expected_gen
        logger.debug(f"Finished generator input {self.input_ids}")

    async def call_generator_async(self) -> AsyncGenerator[Any, None]:
        assert not self._is_batched
        logger.debug(f"Starting generator input {self.input_ids}")
        args, kwargs = self._args_and_kwargs()
        expected_async_gen = self.finalized_function.callable(*args, **kwargs)
        if not inspect.isasyncgen(expected_async_gen):
            raise InvalidError(f"Async generator function returned value of type {type(expected_async_gen)}")

        async with aclosing(cast(AsyncGenerator[Any, None], expected_async_gen)) as gen:
            async for result in gen:
                yield result
        logger.debug(f"Finished generator input {self.input_ids}")

    async def output_items_cancellation(self, started_at: float):
        output_created_at = time.time()
        # Create terminated outputs for these inputs to signal that the cancellations have been completed.
        return [
            api_pb2.FunctionPutOutputsItem(
                input_id=input_id,
                input_started_at=started_at,
                output_created_at=output_created_at,
                result=api_pb2.GenericResult(status=api_pb2.GenericResult.GENERIC_STATUS_TERMINATED),
                retry_count=retry_count,
            )
            for input_id, retry_count in zip(self.input_ids, self.retry_counts)
        ]

    def _determine_output_format(self, input_format: "api_pb2.DataFormat.ValueType") -> "api_pb2.DataFormat.ValueType":
        if input_format in self.finalized_function.supported_output_formats:
            return input_format
        elif self.finalized_function.supported_output_formats:
            # This branch would normally be hit when calling a restricted_output function with Pickle input
            # but we enforce cbor output at function definition level. In the future we might send the intended
            # output format along with the input to make this disitinction in the calling client instead
            logger.debug(
                f"Got an input with format {input_format}, but can only produce output"
                f" using formats {self.finalized_function.supported_output_formats}"
            )
            return self.finalized_function.supported_output_formats[0]
        else:
            # This should never happen since self.finalized_function.supported_output_formats should be
            # populated with defaults in case it's empty, log a warning
            logger.warning(f"Got an input with format {input_format}, but the function has no defined output formats")
            return api_pb2.DATA_FORMAT_PICKLE

    async def output_items_exception(
        self, started_at: float, task_id: str, exc: BaseException
    ) -> list[api_pb2.FunctionPutOutputsItem]:
        # Note: we're not pickling the traceback since it contains
        # local references that means we can't unpickle it. We *are*
        # pickling the exception, which may have some issues (there
        # was an earlier note about it that it might not be possible
        # to unpickle it in some cases). Let's watch out for issues.

        # The same exception payload is sent for every input in the batch, so offload it using the
        # smallest applicable output threshold.
        exception_size_limit = min(
            self._output_size_limit(invocation_type) for invocation_type in self.function_call_invocation_types
        )

        repr_exc = repr(exc)
        if len(repr_exc) >= MAX_OBJECT_SIZE_BYTES:
            # We prevent large exception messages to avoid
            # unhandled exceptions causing inf loops
            # and just send backa trimmed version
            trimmed_bytes = len(repr_exc) - MAX_OBJECT_SIZE_BYTES - 1000
            repr_exc = repr_exc[: MAX_OBJECT_SIZE_BYTES - 1000]
            repr_exc = f"{repr_exc}...\nTrimmed {trimmed_bytes} bytes from original exception"

        output_formats = [self._determine_output_format(inp.data_format) for inp in self.function_inputs]
        # Pickled exception data is only produced when some input expects a pickled output.
        data_result_part: dict = {}
        serialized_tb, tb_line_cache = b"", b""
        if api_pb2.DATA_FORMAT_PICKLE in output_formats:
            data: bytes = pickle_exception(exc)
            # The batch shares one exception payload, so it is regional only if every caller can read one.
            blob_target = self.output_blob_targets[0] if all(self.output_blob_targets) else None
            data_result_part = await format_blob_data(data, blob_target or self._client._stub, exception_size_limit)
            serialized_tb, tb_line_cache = pickle_traceback(exc, task_id)

        # Failure outputs for when input exceptions occur
        def data_format_specific_output(output_format: "api_pb2.DataFormat.ValueType") -> dict:
            if output_format == api_pb2.DATA_FORMAT_PICKLE:
                return {
                    "data_format": output_format,
                    "result": api_pb2.GenericResult(
                        status=api_pb2.GenericResult.GENERIC_STATUS_FAILURE,
                        exception=repr_exc,
                        traceback=traceback.format_exc(),
                        serialized_tb=serialized_tb,
                        tb_line_cache=tb_line_cache,
                        **data_result_part,
                    ),
                }
            else:
                return {
                    "data_format": output_format,
                    "result": api_pb2.GenericResult(
                        status=api_pb2.GenericResult.GENERIC_STATUS_FAILURE,
                        exception=repr_exc,
                        traceback=traceback.format_exc(),
                    ),
                }

        # all inputs in the batch get the same failure:
        output_created_at = time.time()
        return [
            api_pb2.FunctionPutOutputsItem(
                input_id=input_id,
                input_started_at=started_at,
                output_created_at=output_created_at,
                retry_count=retry_count,
                **data_format_specific_output(output_format),
            )
            for input_id, retry_count, output_format in zip(self.input_ids, self.retry_counts, output_formats)
        ]

    def output_items_generator_done(self, started_at: float, items_total: int) -> list[api_pb2.FunctionPutOutputsItem]:
        assert not self._is_batched, "generators are not supported with batched inputs"
        assert len(self.function_inputs) == 1, "generators are expected to have 1 input"
        # Serialize and format the data
        serialized_bytes = serialize_data_format(
            api_pb2.GeneratorDone(items_total=items_total), data_format=api_pb2.DATA_FORMAT_GENERATOR_DONE
        )
        return [
            api_pb2.FunctionPutOutputsItem(
                input_id=self.input_ids[0],
                input_started_at=started_at,
                output_created_at=time.time(),
                result=api_pb2.GenericResult(
                    status=api_pb2.GenericResult.GENERIC_STATUS_SUCCESS,
                    data=serialized_bytes,
                ),
                data_format=api_pb2.DATA_FORMAT_GENERATOR_DONE,
                retry_count=self.retry_counts[0],
            )
        ]

    async def output_items(self, started_at: float, data: list[Any]) -> list[api_pb2.FunctionPutOutputsItem]:
        output_created_at = time.time()

        # Process all items concurrently and create output items directly
        async def package_output(
            item: Any,
            input_id: str,
            retry_count: int,
            input_format: "api_pb2.DataFormat.ValueType",
            invocation_type: "api_pb2.FunctionCallInvocationType.ValueType",
            blob_target: FunctionBlobTarget | None,
        ) -> api_pb2.FunctionPutOutputsItem:
            output_format = self._determine_output_format(input_format)

            serialized_bytes = serialize_data_format(item, data_format=output_format)
            formatted = await format_blob_data(
                serialized_bytes, blob_target or self._client._stub, self._output_size_limit(invocation_type)
            )
            # Create the result
            result = api_pb2.GenericResult(
                status=api_pb2.GenericResult.GENERIC_STATUS_SUCCESS,
                **formatted,
            )
            return api_pb2.FunctionPutOutputsItem(
                input_id=input_id,
                input_started_at=started_at,
                output_created_at=output_created_at,
                result=result,
                data_format=output_format,
                retry_count=retry_count,
            )

        # Process all items concurrently
        return await asyncio.gather(
            *[
                package_output(item, input_id, retry_count, function_input.data_format, invocation_type, blob_target)
                for item, input_id, retry_count, function_input, invocation_type, blob_target in zip(
                    data,
                    self.input_ids,
                    self.retry_counts,
                    self.function_inputs,
                    self.function_call_invocation_types,
                    self.output_blob_targets,
                )
            ]
        )


class InputSlots:
    """A semaphore that allows dynamically adjusting the concurrency."""

    active: int
    value: int
    waiter: asyncio.Future | None
    closed: bool

    def __init__(self, value: int) -> None:
        self.active = 0
        self.value = value
        self.waiter = None
        self.closed = False

    async def acquire(self) -> None:
        if self.active < self.value:
            self.active += 1
        elif self.waiter is None:
            self.waiter = asyncio.get_running_loop().create_future()
            await self.waiter
        else:
            raise RuntimeError("Concurrent waiters are not supported.")

    def _wake_waiter(self) -> None:
        if self.active < self.value and self.waiter is not None:
            if not self.waiter.cancelled():  # could have been cancelled during interpreter shutdown
                self.waiter.set_result(None)
            self.waiter = None
            self.active += 1

    def release(self) -> None:
        self.active -= 1
        self._wake_waiter()

    def set_value(self, value: int) -> None:
        if self.closed:
            return
        self.value = value
        self._wake_waiter()

    async def close(self) -> None:
        self.closed = True
        for _ in range(self.value):
            await self.acquire()


class _ContainerIOManager:
    """Synchronizes all RPC calls and network operations for a running container.

    TODO: maybe we shouldn't synchronize the whole class.
    Then we could potentially move a bunch of the global functions onto it.
    """

    app_id: str
    _task_lifecycle_manager: _TaskLifecycleManager
    input_plane_server_url: str | None

    current_input_id: str | None
    current_inputs: dict[str, IOContext]  # input_id -> IOContext
    current_input_started_at: float | None

    _input_concurrency_enabled: bool
    _target_concurrency: int
    _max_concurrency: int
    _concurrency_loop: asyncio.Task | None
    _input_slots: InputSlots

    _environment_name: str
    _heartbeat_loop: asyncio.Task | None
    _heartbeat_condition: asyncio.Condition | None
    _waiting_for_memory_snapshot: bool

    _is_interactivity_enabled: bool

    _singleton: ClassVar["_ContainerIOManager | None"] = None

    def _init(self, container_args: api_pb2.ContainerArguments, client: _Client):
        self.app_id = container_args.app_id

        assert isinstance(client, _Client)
        self._task_lifecycle_manager = _TaskLifecycleManager(
            task_id=container_args.task_id,
            function_id=container_args.function_id,
            function_def=container_args.function_def,
            checkpoint_id=container_args.checkpoint_id or None,
            client=client,
        )

        self.input_plane_server_url = container_args.input_plane_server_url

        self.current_input_id = None
        self.current_inputs = {}
        self.current_input_started_at = None

        if container_args.function_def.pty_info.pty_type == api_pb2.PTYInfo.PTY_TYPE_SHELL:
            max_concurrency = 1
            target_concurrency = 1
        else:
            max_concurrency = container_args.function_def.max_concurrent_inputs or 1
            target_concurrency = container_args.function_def.target_concurrent_inputs or max_concurrency

        self._max_concurrency = max_concurrency
        self._target_concurrency = target_concurrency
        self._concurrency_loop = None
        self._stop_concurrency_loop = False
        self._input_slots = InputSlots(target_concurrency)

        self._environment_name = container_args.environment_name
        self._heartbeat_loop = None
        self._heartbeat_condition = None
        self._waiting_for_memory_snapshot = False

        self._is_interactivity_enabled = False

        self._max_object_size_bytes, self._max_async_object_size_bytes = _resolve_output_size_limits(container_args)

    @property
    def heartbeat_condition(self) -> asyncio.Condition:
        # ensures that heartbeat condition isn't assigned to an event loop until it's used for the first time
        # (On Python 3.9 and below it would be assigned to the current thread's event loop on creation)
        if self._heartbeat_condition is None:
            self._heartbeat_condition = asyncio.Condition()
        return self._heartbeat_condition

    def __new__(cls, container_args: api_pb2.ContainerArguments, client: _Client) -> "_ContainerIOManager":
        cls._singleton = super().__new__(cls)
        cls._singleton._init(container_args, client)
        return cls._singleton

    @classmethod
    def _reset_singleton(cls):
        """Only used for tests."""
        cls._singleton = None

    def get_task_lifecycle_manager(self) -> TaskLifecycleManager:
        return cast(TaskLifecycleManager, synchronizer._translate_out(self._task_lifecycle_manager))

    @property
    def task_id(self) -> str:
        return self._task_lifecycle_manager.task_id

    @property
    def function_id(self) -> str:
        return self._task_lifecycle_manager.function_id

    @property
    def function_def(self) -> api_pb2.Function:
        return self._task_lifecycle_manager.function_def

    @property
    def _function_blob_target(self) -> FunctionBlobTarget | None:
        # Untrusted containers cannot fetch the auth token for direct function blob requests.
        if not self.input_plane_server_url or self.function_def.untrusted:
            return None
        return FunctionBlobTarget(self.function_id, self._client, self.input_plane_server_url)

    @property
    def checkpoint_id(self) -> str | None:
        return self._task_lifecycle_manager.checkpoint_id

    @property
    def _client(self) -> _Client:
        return self._task_lifecycle_manager._client

    async def hello(self):
        await self._client._stub.ContainerHello(Empty())

    async def _run_heartbeat_loop(self):
        t_last_success = time.monotonic()
        while 1:
            t0 = time.monotonic()
            try:
                got_cancellation = await self._heartbeat_handle_cancellations()
                t_last_success = time.monotonic()
                if got_cancellation:
                    # Got a cancellation event, so it is fine to start another heartbeat immediately
                    # since the cancellation queue should be empty on the worker server.
                    # However, we wait at least 1s to prevent short-circuiting the heartbeat loop
                    # in case there is ever a bug.
                    # This means it will take at least 1s between two subsequent cancellations on the
                    # same task at the moment.
                    await asyncio.sleep(1.0)
                    continue
            except ClientClosed:
                logger.info("Stopping heartbeat loop due to client shutdown")
                break
            except Exception as exc:
                # don't stop heartbeat loop if there are transient exceptions!
                attempt_dur = time.monotonic() - t0
                time_since_heartbeat_success = time.monotonic() - t_last_success
                error = exc
                logger.warning(
                    f"Modal Client → Modal Worker Heartbeat attempt failed "
                    f"({attempt_dur=:.2f}, {time_since_heartbeat_success=:.2f}, {error=})"
                )
                if time_since_heartbeat_success > HEARTBEAT_INTERVAL * 50:
                    trouble_mins = time_since_heartbeat_success / 60
                    logger.warning(
                        "Modal Client → Modal Worker heartbeat attempts have been failing for "
                        f"over {trouble_mins:.2f} minutes. "
                        "Container will eventually be marked unhealthy. "
                        "See https://modal.com/docs/guide/troubleshooting#heartbeat-timeout. "
                    )

            heartbeat_duration = time.monotonic() - t0
            time_until_next_heartbeat = max(0.0, HEARTBEAT_INTERVAL - heartbeat_duration)
            await asyncio.sleep(time_until_next_heartbeat)

    async def _heartbeat_handle_cancellations(self) -> bool:
        # Return True if a cancellation event was received, in that case
        # we shouldn't wait too long for another heartbeat
        async with self.heartbeat_condition:
            # Continuously wait until `waiting_for_memory_snapshot` is false.
            # TODO(matt): Verify that a `while` is necessary over an `if`. Spurious
            # wakeups could allow execution to continue despite `_waiting_for_memory_snapshot`
            # being true.
            while self._waiting_for_memory_snapshot:
                await self.heartbeat_condition.wait()

            request = api_pb2.ContainerHeartbeatRequest(canceled_inputs_return_outputs_v2=True)
            response = await self._client._stub.ContainerHeartbeat(
                request, retry=Retry(attempt_timeout=HEARTBEAT_TIMEOUT)
            )

        if response.HasField("cancel_input_event"):
            # response.cancel_input_event.terminate_containers is never set, the server gets the worker to handle it.
            input_ids_to_cancel = response.cancel_input_event.input_ids
            if input_ids_to_cancel:
                for input_id in input_ids_to_cancel:
                    if input_id in self.current_inputs:
                        self.current_inputs[input_id].cancel()
            return True
        return False

    @asynccontextmanager
    async def heartbeats(self, wait_for_mem_snap: bool) -> AsyncGenerator[None, None]:
        async with TaskContext() as tc:
            self._heartbeat_loop = t = tc.create_task(self._run_heartbeat_loop())
            t.set_name("heartbeat loop")
            self._waiting_for_memory_snapshot = wait_for_mem_snap
            try:
                yield
            finally:
                t.cancel()

    def stop_heartbeat(self):
        if self._heartbeat_loop:
            self._heartbeat_loop.cancel()

    @asynccontextmanager
    async def dynamic_concurrency_manager(self) -> AsyncGenerator[None, None]:
        async with TaskContext() as tc:
            self._concurrency_loop = t = tc.create_task(self._dynamic_concurrency_loop())
            t.set_name("dynamic concurrency loop")
            try:
                yield
            finally:
                t.cancel()

    async def _dynamic_concurrency_loop(self):
        logger.debug(f"Starting dynamic concurrency loop for task {self.task_id}")
        while not self._stop_concurrency_loop:
            try:
                request = api_pb2.FunctionGetDynamicConcurrencyRequest(
                    function_id=self.function_id,
                    target_concurrency=self._target_concurrency,
                    max_concurrency=self._max_concurrency,
                )
                resp = await self._client._stub.FunctionGetDynamicConcurrency(
                    request,
                    retry=Retry(attempt_timeout=DYNAMIC_CONCURRENCY_TIMEOUT_SECS),
                )
                if resp.concurrency != self._input_slots.value and not self._stop_concurrency_loop:
                    logger.debug(f"Dynamic concurrency set from {self._input_slots.value} to {resp.concurrency}")
                    self._input_slots.set_value(resp.concurrency)

            except Exception as exc:
                logger.debug(f"Failed to get dynamic concurrency for task {self.task_id}, {exc}")

            await asyncio.sleep(DYNAMIC_CONCURRENCY_INTERVAL_SECS)

    async def get_data_in(self, function_call_id: str, attempt_token: str | None) -> AsyncIterator[Any]:
        """Read from the `data_in` stream of a function call."""
        stub = self._client._stub
        if self.input_plane_server_url:
            stub = await self._client._get_stub(self.input_plane_server_url)

        async for data in _stream_function_call_data(
            self._client, stub, function_call_id, variant="data_in", attempt_token=attempt_token
        ):
            yield data

    async def put_data_out(
        self,
        function_call_id: str,
        attempt_token: str,
        start_index: int,
        data_format: "api_pb2.DataFormat.ValueType",
        serialized_messages: list[Any],
        blob_target: FunctionBlobTarget | None,
    ) -> None:
        """Put data onto the `data_out` stream of a function call.

        This is used for generator outputs, which includes Web Function responses.
        """
        data_chunks: list[api_pb2.DataChunk] = []
        for i, message_bytes in enumerate(serialized_messages):
            chunk = api_pb2.DataChunk(data_format=data_format, index=start_index + i)  # type: ignore
            if len(message_bytes) > self._max_object_size_bytes:
                chunk.data_blob_id = await blob_upload(message_bytes, blob_target or self._client._stub)
            else:
                chunk.data = message_bytes
            data_chunks.append(chunk)

        req = api_pb2.FunctionCallPutDataRequest(function_call_id=function_call_id, data_chunks=data_chunks)
        if attempt_token:
            req.attempt_token = attempt_token  # oneof clears function_call_id.

        if self.input_plane_server_url:
            stub = await self._client._get_stub(self.input_plane_server_url)
            await stub.FunctionCallPutDataOut(req)
        else:
            await self._client._stub.FunctionCallPutDataOut(req)

    @asynccontextmanager
    async def generator_output_sender(
        self,
        function_call_id: str,
        attempt_token: str,
        data_format: "api_pb2.DataFormat.ValueType",
        message_rx: asyncio.Queue,
        blob_target: FunctionBlobTarget | None,
    ) -> AsyncGenerator[None, None]:
        """Runs background task that feeds generator outputs into a function call's `data_out` stream."""
        GENERATOR_STOP_SENTINEL = Sentinel()

        async def generator_output_task():
            index = 1
            received_sentinel = False
            while not received_sentinel:
                message = await message_rx.get()
                if message is GENERATOR_STOP_SENTINEL:
                    break
                # ASGI 'http.response.start' and 'http.response.body' msgs are observed to be separated by 1ms.
                # If we don't sleep here for 1ms we end up with an extra call to .put_data_out().
                if index == 1:
                    await asyncio.sleep(0.001)
                serialized_messages = [serialize_data_format(message, data_format)]
                total_size = len(serialized_messages[0]) + 512
                while total_size < 16 * 1024 * 1024:  # 16 MiB, maximum size in a single message
                    try:
                        message = message_rx.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    if message is GENERATOR_STOP_SENTINEL:
                        received_sentinel = True
                        break
                    else:
                        serialized_messages.append(serialize_data_format(message, data_format))
                        total_size += len(serialized_messages[-1]) + 512  # 512 bytes for estimated framing overhead
                await self.put_data_out(
                    function_call_id, attempt_token, index, data_format, serialized_messages, blob_target
                )
                index += len(serialized_messages)

        task = asyncio.create_task(generator_output_task())
        try:
            yield
        finally:
            # gracefully stop the task after all current inputs have been sent
            await message_rx.put(GENERATOR_STOP_SENTINEL)
            await task

    async def _queue_create(self, size: int) -> asyncio.Queue:
        """Create a queue, on the synchronicity event loop (needed on Python 3.8 and 3.9)."""
        return asyncio.Queue(size)

    async def _queue_put(self, queue: asyncio.Queue, value: Any) -> None:
        """Put a value onto a queue, using the synchronicity event loop."""
        await queue.put(value)

    @synchronizer.no_io_translation
    async def _generate_inputs(
        self,
        batch_max_size: int,
        batch_wait_ms: int,
    ) -> AsyncIterator[
        list[tuple[str, int, str, str, api_pb2.FunctionInput, "api_pb2.FunctionCallInvocationType.ValueType", bool]]
    ]:
        request = api_pb2.FunctionGetInputsRequest(function_id=self.function_id)
        iteration = 0
        while True:
            await self._input_slots.acquire()

            request.input_concurrency = self.get_input_concurrency()
            request.batch_max_size, request.batch_linger_ms = batch_max_size, batch_wait_ms

            yielded = False
            try:
                # If number of active inputs is at max queue size, this will block.
                iteration += 1
                response: api_pb2.FunctionGetInputsResponse = await self._client._stub.FunctionGetInputs(request)

                if response.rate_limit_sleep_duration:
                    logger.info(
                        "Task exceeded rate limit, sleeping for %.2fs before trying again."
                        % response.rate_limit_sleep_duration
                    )
                    await asyncio.sleep(response.rate_limit_sleep_duration)
                elif response.inputs:
                    # for input cancellations and concurrency logic we currently assume
                    # that there is no input buffering in the container
                    assert 0 < len(response.inputs) <= max(1, request.batch_max_size)
                    inputs = []
                    final_input_received = False
                    for item in response.inputs:
                        if item.kill_switch:
                            logger.debug(f"Task {self.task_id} input kill signal input.")
                            return
                        live_io_context = self.current_inputs.get(item.input_id)
                        if live_io_context is not None and (
                            live_io_context.retry_counts[live_io_context.input_ids.index(item.input_id)]
                            == item.retry_count
                        ):
                            # An expired fetch lease redelivers a still-running attempt under the same
                            # input id and retry count; a retry of a failed attempt gets a new retry count.
                            logger.warning(f"Skipping duplicate delivery of input {item.input_id}")
                        else:
                            inputs.append(
                                (
                                    item.input_id,
                                    item.retry_count,
                                    item.function_call_id,
                                    item.attempt_token,
                                    item.input,
                                    item.function_call_invocation_type,
                                    item.uses_regional_blobs,
                                )
                            )
                        if item.input.final_input:
                            if request.batch_max_size > 0:
                                logger.debug(f"Task {self.task_id} Final input not expected in batch input stream")
                            final_input_received = True
                            break

                    if inputs:
                        # If yielded, allow input slots to be released via exit_context
                        yield inputs
                        yielded = True

                    # TODO(michael): Remove use of max_inputs after worker rollover
                    single_use_container = self.function_def.single_use_containers or self.function_def.max_inputs == 1
                    if final_input_received or single_use_container:
                        return
            finally:
                if not yielded:
                    self._input_slots.release()

    @synchronizer.no_io_translation
    async def run_inputs_outputs(
        self,
        finalized_functions: dict[str, "modal._runtime.user_code_imports.FinalizedFunction"],
        batch_max_size: int = 0,
        batch_wait_ms: int = 0,
    ) -> AsyncIterator[IOContext]:
        # Ensure we do not fetch new inputs when container is too busy.
        # Before trying to fetch an input, acquire an input slot:
        # - if no input is fetched, release the input slot.
        # - or, when the output for the fetched input is sent, release the input slot.
        dynamic_concurrency_manager = (
            self.dynamic_concurrency_manager() if self._max_concurrency > self._target_concurrency else AsyncExitStack()
        )
        async with dynamic_concurrency_manager:
            async for inputs in self._generate_inputs(batch_max_size, batch_wait_ms):
                io_context = await IOContext.create(
                    self._client,
                    finalized_functions,
                    inputs,
                    batch_max_size > 0,
                    self._max_object_size_bytes,
                    self._max_async_object_size_bytes,
                    self._function_blob_target,
                )
                for input_id in io_context.input_ids:
                    self.current_inputs[input_id] = io_context

                self.current_input_id, self.current_input_started_at = io_context.input_ids[0], time.time()
                yield io_context
                self.current_input_id, self.current_input_started_at = (None, None)
            # collect all active input slots, meaning all inputs have wrapped up.
            await self._input_slots.close()

    async def _send_outputs(self, io_context: IOContext, outputs: list[api_pb2.FunctionPutOutputsItem]) -> None:
        """Send pre-built output items with retry and chunking."""
        # There are multiple outputs for a single IOContext in the case of @modal.batched.
        # Limit the batch size to 20 to stay within message size limits and buffer size limits.
        output_batch_size = 20
        for i in range(0, len(outputs), output_batch_size):
            await self._client._stub.FunctionPutOutputs(
                api_pb2.FunctionPutOutputsRequest(outputs=outputs[i : i + output_batch_size]),
                retry=Retry(
                    additional_status_codes=[Status.RESOURCE_EXHAUSTED],
                    max_retries=None,  # Retry indefinitely, trying every 1s.
                ),
            )
        self.exit_context(io_context)

    @asynccontextmanager
    async def handle_input_exception(
        self,
        io_context: IOContext,
        started_at: float,
    ) -> AsyncGenerator[None, None]:
        """Handle an exception while processing a function input."""
        try:
            yield
        except (KeyboardInterrupt, GeneratorExit):
            # We need to explicitly reraise these BaseExceptions to not handle them in the catch-all:
            # 1. KeyboardInterrupt can end up here even though this runs on non-main thread, since the
            #    code block yielded to could be sending back a main thread exception
            # 2. GeneratorExit - raised if this (async) generator is garbage collected while waiting
            #    for the yield. Typically on event loop shutdown
            raise
        except (InputCancellation, asyncio.CancelledError):
            outputs = await io_context.output_items_cancellation(started_at)
            await self._send_outputs(io_context, outputs)
            logger.warning(f"Successfully canceled input {io_context.input_ids}")
            return
        except BaseException as exc:
            if isinstance(exc, ImportError):
                # Catches errors raised by imports from within function body
                check_fastapi_pydantic_compatibility(exc)

            # print exception so it's logged
            print_exception(*sys.exc_info())
            outputs = await io_context.output_items_exception(started_at, self.task_id, exc)
            await self._send_outputs(io_context, outputs)

    def exit_context(self, io_context: IOContext):
        # A cancellation can land after outputs were already sent, re-entering here for the same
        # context; exit at most once so the input slot is not released twice.
        if io_context._exited:
            return
        io_context._exited = True
        try:
            for input_id in io_context.input_ids:
                # A retry admitted before its predecessor finished exiting takes over the
                # tracking entry, so remove it only if this context still owns it.
                if self.current_inputs.get(input_id) is io_context:
                    self.current_inputs.pop(input_id)
                else:
                    logger.warning(f"Input {input_id} missing from active input tracking")
        finally:
            self._input_slots.release()

    # skip inspection of user-generated output_data for synchronicity input translation
    @synchronizer.no_io_translation
    async def push_outputs(
        self,
        io_context: IOContext,
        started_at: float,
        output_data: list[Any],  # one per output
    ) -> None:
        # The standard output encoding+sending method for successful function outputs
        outputs = await io_context.output_items(started_at, output_data)
        await self._send_outputs(io_context, outputs)

    @asynccontextmanager
    async def snapshot_context_manager(self) -> AsyncGenerator[None, None]:
        # Pause heartbeats since they keep the client connection open which causes the snapshotter to crash
        async with self.heartbeat_condition:
            # Notify the heartbeat loop that the snapshot phase has begun in order to
            # prevent it from sending heartbeat RPCs
            self._waiting_for_memory_snapshot = True
            self.heartbeat_condition.notify_all()
            try:
                yield
            finally:
                # Turn heartbeats back on. This is safe since the snapshot RPC
                # and the restore phase has finished.
                self._waiting_for_memory_snapshot = False
                self.heartbeat_condition.notify_all()
            # Reset current input state
            self.current_input_id = None
            self.current_inputs = {}
            self.current_input_started_at = None

    async def interact(self, from_breakpoint: bool = False):
        if self._is_interactivity_enabled:
            # Currently, interactivity is enabled forever
            return
        self._is_interactivity_enabled = True

        if not self.function_def.pty_info.pty_type:
            trigger = "breakpoint()" if from_breakpoint else "modal.interact()"
            raise InvalidError(f"Cannot use {trigger} without running Modal in interactive mode.")

        try:
            await self._client._stub.FunctionStartPtyShell(Empty())
        except Exception as e:
            logger.error("Failed to start PTY shell.")
            raise e

    def _install_breakpoint_hook(self) -> None:
        # sys.breakpointhook is synchronous, so call the blocking wrapper for async interact().
        container_io_manager: Any = synchronizer._translate_out(self)

        # Install hooks for interactive functions.
        def breakpoint_wrapper(*args: Any, **kwargs: Any) -> None:
            # note: it would be nice to not have breakpoint_wrapper() included in the backtrace
            container_io_manager.interact(from_breakpoint=True)
            import pdb  # noqa: T100

            current_frame = inspect.currentframe()
            if current_frame is not None:
                frame = current_frame.f_back
                pdb.Pdb().set_trace(frame)
            else:
                raise RuntimeError("No current frame found")

        sys.breakpointhook = breakpoint_wrapper

    @property
    def target_concurrency(self) -> int:
        return self._target_concurrency

    @property
    def max_concurrency(self) -> int:
        return self._max_concurrency

    @property
    def input_concurrency_enabled(self) -> int:
        return max(self._max_concurrency, self._target_concurrency) > 1

    @classmethod
    def get_input_concurrency(cls) -> int:
        """
        Returns the number of usable input slots.

        If concurrency is reduced, active slots can exceed allotted slots. Returns the larger value
        in this case.
        """

        io_manager = cls._singleton
        assert io_manager
        return max(io_manager._input_slots.active, io_manager._input_slots.value)

    @classmethod
    def set_input_concurrency(cls, concurrency: int):
        """
        Edit the number of input slots.

        This disables the background loop which automatically adjusts concurrency
        within [target_concurrency, max_concurrency].
        """
        io_manager = cls._singleton
        assert io_manager
        io_manager._stop_concurrency_loop = True
        concurrency = min(concurrency, io_manager._max_concurrency)
        io_manager._input_slots.set_value(concurrency)

    @classmethod
    async def stop_fetching_inputs(cls):
        io_manager = cls._singleton
        if not io_manager:
            raise RuntimeError("Must be called from within a Modal container.")
        request = api_pb2.ContainerStopRequest(task_id=io_manager.task_id, graceful=True)
        await io_manager._client._stub.ContainerStop(
            request,
            retry=Retry(total_timeout=5.0),
        )


ContainerIOManager = synchronize_api(_ContainerIOManager)
