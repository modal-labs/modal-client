# Copyright Modal Labs 2022

import asyncio
import gc
import json
import logging
import os
import pathlib
import pickle
import pytest
import signal
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from google.protobuf.empty_pb2 import Empty
from grpclib import Status
from grpclib.exceptions import GRPCError

import modal
from modal import Queue, Volume, is_local
from modal._runtime import asgi
from modal._runtime.container_io_manager import (
    ContainerIOManager,
    InputSlots,
    IOContext,
)
from modal._runtime.user_code_imports import FinalizedFunction
from modal._serialization import (
    deserialize,
    deserialize_data_format,
    serialize,
    serialize_data_format,
    serialize_proto_params,
)
from modal._utils import async_utils, grpc_utils
from modal._utils.async_utils import synchronize_api
from modal._utils.blob_utils import (
    MAX_ASYNC_OBJECT_SIZE_BYTES,
    MAX_OBJECT_SIZE_BYTES,
    FunctionBlobTarget,
    blob_download as _blob_download,
    blob_upload as _blob_upload,
)
from modal.exception import DeserializationError, InvalidError
from modal_proto import api_pb2

from . import conftest
from .container_test_helpers import (
    SLEEP_TIME,
    ContainerResult,
    _batch_function_test_helper,
    _batch_function_test_helper_auto,
    _communicate_or_dump_stacks,
    _flatten_outputs,
    _get_inputs,
    _get_inputs_batched_with_formats,
    _get_multi_inputs_with_methods,
    _get_web_inputs,
    _run_container,
    _run_container_auto,
    _run_container_process,
    _run_container_process_auto,
    _unwrap_asgi,
    _unwrap_blob_scalar,
    _unwrap_concurrent_input_outputs,
    _unwrap_exception,
    _unwrap_generator,
    _unwrap_scalar,
    deploy_app_externally,
    isolated_deploy,
)
from .supports.skip import skip_bazel, skip_github_non_linux

EXTRA_TOLERANCE_DELAY = 2.0 if sys.platform == "linux" else 5.0
FUNCTION_CALL_ID = "fc-123"
SLEEP_DELAY = 0.1

blob_upload = synchronize_api(_blob_upload)
blob_download = synchronize_api(_blob_download)
plane = conftest.servicer

DEFAULT_APP_LAYOUT_SENTINEL: Any = object()


def _deserialized_function_should_not_run(*args, **kwargs):
    raise AssertionError("deserialized function should not run")


class _DeserializedClassShouldNotRun:
    @modal.method()
    def method(self):
        raise AssertionError("deserialized class should not run")


def _run_app_while_deserializing(kind: str):
    from modal.app import _App

    nested_app = modal.App(include_source=False)
    try:
        with nested_app.run():
            pass
    finally:
        _App._all_apps.clear()

    if kind == "function":
        return _deserialized_function_should_not_run
    elif kind == "class":
        return _DeserializedClassShouldNotRun
    else:
        raise ValueError(kind)


class _RunAppWhileDeserializing:
    def __init__(self, kind: str):
        self.kind = kind

    def __reduce__(self):
        return (_run_app_while_deserializing, (self.kind,))


@pytest.fixture(scope="module")
def unload_support_modules():
    modules_to_unload = [n for n in sys.modules.keys() if "test.supports" in n]
    assert len(modules_to_unload) <= 1
    for mod in modules_to_unload:
        sys.modules.pop(mod)
    yield
    for mod in modules_to_unload:
        sys.modules.pop(mod)


@pytest.fixture(autouse=True)
def patch_python_path_with_test_supports(monkeypatch):
    # Running the container entrypoint references test/supports/functions.py by module name:
    # test.supports.functions. We place the Python client's root into the PYTHONPATH,
    # so the module can be found.
    support_function_path = str(Path(__file__).parent.parent)
    if current_python_path := os.getenv("PYTHONPATH"):
        new_python_path = f"{current_python_path}:{support_function_path}"
    else:
        new_python_path = support_function_path
    monkeypatch.setenv("PYTHONPATH", new_python_path)


@pytest.fixture(scope="package")
def deployed_support_function_definitions():
    return isolated_deploy("test.supports.functions", "app")


@pytest.fixture(scope="package")
def deployed_sibling_hydration_app():
    return isolated_deploy("test.supports.sibling_hydration_app", "app")


@skip_github_non_linux
def test_success(servicer, deployed_support_function_definitions):
    t0 = time.time()
    ret = _run_container_auto(servicer, "square", deployed_support_function_definitions)
    assert 0 <= time.time() - t0 < EXTRA_TOLERANCE_DELAY
    assert _unwrap_scalar(ret) == 42**2


@skip_github_non_linux
def test_success_auto(servicer, deployed_support_function_definitions):
    """Test the new _run_container_auto utility function."""
    t0 = time.time()
    ret = _run_container_auto(servicer, "square", deployed_support_function_definitions)
    assert 0 <= time.time() - t0 < EXTRA_TOLERANCE_DELAY
    assert _unwrap_scalar(ret) == 42**2


@skip_github_non_linux
def test_function_name(servicer, deployed_support_function_definitions):
    ret = _run_container_auto(
        servicer, "function_names", deployed_support_function_definitions, inputs=_get_inputs(((), {}))
    )
    assert _unwrap_scalar(ret) == ("function_names", "square")


@skip_github_non_linux
@pytest.mark.timeout(5)
@pytest.mark.parametrize("data_format", [api_pb2.DATA_FORMAT_PICKLE, api_pb2.DATA_FORMAT_CBOR])
def test_generator_success(servicer, data_format, deployed_support_function_definitions):
    ret = _run_container_auto(
        servicer,
        "gen_n",
        deployed_support_function_definitions,
        inputs=_get_inputs(data_format=data_format),
    )
    items, exc = _unwrap_generator(ret, assert_data_format=data_format)
    assert items == [i**2 for i in range(42)]
    assert exc is None


@skip_github_non_linux
@pytest.mark.parametrize("data_format", [api_pb2.DATA_FORMAT_PICKLE, api_pb2.DATA_FORMAT_CBOR])
def test_generator_failure(servicer, capsys, data_format, deployed_support_function_definitions):
    inputs = _get_inputs(((10, 5), {}), data_format=data_format)
    ret = _run_container_auto(
        servicer,
        "gen_n_fail_on_m",
        deployed_support_function_definitions,
        inputs=inputs,
    )

    items, exc = _unwrap_generator(ret, assert_data_format=data_format)
    assert items == [i**2 for i in range(5)]
    if data_format == api_pb2.DATA_FORMAT_PICKLE:
        assert isinstance(exc, Exception)
        assert exc.args == ("bad",)
    # exception log should still be there regardless of data format
    assert 'raise Exception("bad")' in capsys.readouterr().err


@skip_github_non_linux
@pytest.mark.usefixtures("server_url_env")
def test_generator_failure_async_cleanup(servicer, tmp_path, client):
    with _run_container_process(
        servicer,
        tmp_path,
        "test.supports.functions",
        "async_gen_n_fail_on_m",
        function_type=api_pb2.Function.FUNCTION_TYPE_GENERATOR,
        inputs=[("", (10, 5), {})],
    ) as p:
        stdout, stderr = p.communicate()
        chunks = servicer.get_data_chunks("fc-123")  # hard coded ugly function call id...
        assert len(chunks) == 5
        container_stderr = stderr.decode("utf8")
        print(container_stderr)
        results = ContainerResult(
            client,
            items=_flatten_outputs(servicer.container_outputs),
            data_chunks=chunks,
            task_result=servicer.task_result,
        )
        items, exc = _unwrap_generator(results)
        assert items == [i**2 for i in range(5)]
        assert isinstance(exc, Exception)
        assert exc.args == ("bad",)
        # There shouldn't be additional garbage in the container output due to resource leaks, e.g.
        # "Task was destroyed but it is pending!"
        assert 'raise Exception("bad")' in container_stderr
        assert container_stderr.strip().endswith("Exception: bad")
        assert "Task was destroyed but it is pending" not in container_stderr


@skip_github_non_linux
def test_async(servicer, deployed_support_function_definitions):
    t0 = time.time()
    ret = _run_container_auto(servicer, "square_async", deployed_support_function_definitions)
    assert SLEEP_DELAY <= time.time() - t0 < SLEEP_DELAY + EXTRA_TOLERANCE_DELAY
    assert _unwrap_scalar(ret) == 42**2


@skip_github_non_linux
def test_failure(servicer, deployed_support_function_definitions, capsys):
    ret = _run_container_auto(servicer, "raises", deployed_support_function_definitions)
    exc = _unwrap_exception(ret)
    assert isinstance(exc, Exception)
    assert repr(exc) == "Exception('Failure!')"
    assert 'raise Exception("Failure!")' in capsys.readouterr().err  # traceback
    assert ret.items[0].output_created_at > 0.0


@skip_github_non_linux
def test_raises_base_exception(servicer, deployed_support_function_definitions, capsys):
    ret = _run_container_auto(servicer, "raises_sysexit", deployed_support_function_definitions)
    exc = _unwrap_exception(ret)
    assert isinstance(exc, SystemExit)
    assert repr(exc) == "SystemExit(1)"
    assert "raise SystemExit(1)" in capsys.readouterr().err  # traceback


@skip_github_non_linux
def test_keyboardinterrupt(servicer, deployed_support_function_definitions):
    with pytest.raises(KeyboardInterrupt):
        _run_container_auto(servicer, "raises_keyboardinterrupt", deployed_support_function_definitions)


@skip_github_non_linux
def test_rate_limited(servicer, deployed_support_function_definitions):
    t0 = time.time()
    servicer.rate_limit_sleep_duration = 0.25
    ret = _run_container_auto(servicer, "square", deployed_support_function_definitions)
    assert 0.25 <= time.time() - t0 < 0.25 + EXTRA_TOLERANCE_DELAY
    assert _unwrap_scalar(ret) == 42**2


@skip_github_non_linux
def test_grpc_failure(servicer, deployed_support_function_definitions):
    # An error in "Modal code" should cause the entire container to fail
    servicer.fail_get_inputs = True
    with pytest.raises(GRPCError):
        _run_container_auto(
            servicer,
            "square",
            deployed_support_function_definitions,
        )

    # assert servicer.task_result.status == api_pb2.GenericResult.GENERIC_STATUS_FAILURE
    # assert "GRPCError" in servicer.task_result.exception


@skip_github_non_linux
def test_run_from_global_scope(servicer, capsys):
    _run_container(servicer, "test.supports.missing_main_conditional", "square")
    output = capsys.readouterr()
    assert "`App.run()` cannot be called in global scope" in output.err
    assert servicer.task_result.status == api_pb2.GenericResult.GENERIC_STATUS_FAILURE
    exc = deserialize(servicer.task_result.data, None)
    assert isinstance(exc, InvalidError)


@skip_github_non_linux
def test_run_from_within_function(servicer, capsys):
    with servicer.intercept() as ctx:
        _run_container(servicer, "test.supports.modal_run_from_function", "run_other_app", inputs=_get_inputs(((), {})))

    inner_app_create: api_pb2.AppCreateRequest
    (inner_app_create,) = ctx.get_requests("AppCreate")
    assert inner_app_create.description == "app2"
    inner_function_call: api_pb2.FunctionMapRequest
    (inner_function_call,) = ctx.get_requests("FunctionMap")
    assert servicer.app_functions[inner_function_call.function_id].function_name == "foo"


@skip_github_non_linux
def test_startup_failure(servicer, capsys):
    _run_container(servicer, "test.supports.startup_failure", "f")

    assert servicer.task_result.status == api_pb2.GenericResult.GENERIC_STATUS_FAILURE

    exc = deserialize(servicer.task_result.data, None)
    assert isinstance(exc, ImportError)
    assert "ModuleNotFoundError: No module named 'nonexistent_package'" in capsys.readouterr().err


@skip_github_non_linux
def test_startup_failure_allow_pickle_false(servicer, capsys):
    # A Function defined with `allow_pickle=False` reports startup failures without pickled data
    _run_container(
        servicer,
        "test.supports.startup_failure",
        "f",
        supported_input_formats=[api_pb2.DATA_FORMAT_CBOR],
        supported_output_formats=[api_pb2.DATA_FORMAT_CBOR],
        allow_pickle=False,
    )

    assert servicer.task_result.status == api_pb2.GenericResult.GENERIC_STATUS_FAILURE
    assert "No module named 'nonexistent_package'" in servicer.task_result.exception
    assert "ModuleNotFoundError" in servicer.task_result.traceback
    assert servicer.task_result.data == b""
    assert not servicer.task_result.data_blob_id
    assert servicer.task_result.serialized_tb == b""
    assert servicer.task_result.tb_line_cache == b""
    assert "ModuleNotFoundError: No module named 'nonexistent_package'" in capsys.readouterr().err


@skip_github_non_linux
@pytest.mark.parametrize("allow_pickle", [False, None])
def test_startup_failure_allow_pickle_false_cls(servicer, allow_pickle):
    # A class defined with `allow_pickle=False` reports startup failures without pickled data. Methods that only
    # accept CBOR inputs don't change that on their own.
    cbor_only = [api_pb2.DATA_FORMAT_CBOR]
    _run_container(
        servicer,
        "test.supports.startup_failure",
        "Cls.*",
        is_class=True,
        method_definitions={
            "f": api_pb2.MethodDefinition(
                function_name="f", supported_input_formats=cbor_only, supported_output_formats=cbor_only
            )
        },
        allow_pickle=allow_pickle,
    )

    assert servicer.task_result.status == api_pb2.GenericResult.GENERIC_STATUS_FAILURE
    assert "No module named 'nonexistent_package'" in servicer.task_result.exception
    if allow_pickle is False:
        assert servicer.task_result.data == b""
        assert not servicer.task_result.data_blob_id
        assert servicer.task_result.serialized_tb == b""
        assert servicer.task_result.tb_line_cache == b""
    else:
        assert servicer.task_result.data or servicer.task_result.data_blob_id
        assert servicer.task_result.serialized_tb


@skip_github_non_linux
def test_startup_failure_big_exception(servicer, capsys):
    _run_container(servicer, "test.supports.startup_failure_bigexception", "f")

    assert servicer.task_result.status == api_pb2.GenericResult.GENERIC_STATUS_FAILURE

    assert servicer.task_result.data == b""
    assert servicer.task_result.data_blob_id
    blob_data = servicer.blobs[servicer.task_result.data_blob_id]
    exc = deserialize(blob_data, None)
    assert len(exc.full_message) == 5_000_000
    assert "BigException: aaaaaaaaaa" in capsys.readouterr().err


@skip_github_non_linux
def test_from_local_python_packages_inside_container(servicer):
    """`from_local_python_packages` shouldn't actually collect modules inside the container, because it's possible
    that there are modules that were present locally for the user that didn't get mounted into
    all the containers."""
    ret = _run_container(servicer, "test.supports.package_mount", "dummy")
    assert _unwrap_scalar(ret) == 0


# needs to be synchronized so the asyncio.Queue gets used from the same event loop as the servicer
@async_utils.synchronize_api
async def _put_web_body(servicer, body: bytes):
    asgi = {"type": "http.request", "body": body, "more_body": False}
    data = serialize_data_format(asgi, api_pb2.DATA_FORMAT_ASGI)

    q = servicer.fc_data_in.setdefault("fc-123", asyncio.Queue())
    q.put_nowait(api_pb2.DataChunk(data_format=api_pb2.DATA_FORMAT_ASGI, data=data, index=1))


@skip_github_non_linux
def test_webhook(servicer, deployed_support_function_definitions):
    inputs = _get_web_inputs()
    _put_web_body(servicer, b"")
    ret = _run_container_auto(
        servicer,
        "webhook",
        deployed_support_function_definitions,
        inputs=inputs,
    )
    items = _unwrap_asgi(ret)

    # There should be one message for the header, one for the body, one for the EOF
    first_message, second_message = items  # _unwrap_asgi ignores the eof

    # Check the headers
    assert first_message["status"] == 200
    headers = dict(first_message["headers"])
    assert headers[b"content-type"] == b"application/json"

    # Check body
    assert json.loads(second_message["body"]) == {"hello": "space"}


@skip_github_non_linux
def test_webhook_setup_failure(servicer, deployed_support_function_definitions):
    inputs = _get_web_inputs()
    _put_web_body(servicer, b"")
    with servicer.intercept() as ctx:
        ret = _run_container_auto(
            servicer,
            "error_in_asgi_setup",
            deployed_support_function_definitions,
            inputs=inputs,
        )

    task_result_request: api_pb2.TaskResultRequest
    (task_result_request,) = ctx.get_requests("TaskResult")
    assert task_result_request.result.status == api_pb2.GenericResult.GENERIC_STATUS_FAILURE
    assert "Error while setting up asgi app" in ret.task_result.exception
    assert ret.items == []
    # TODO: We should send some kind of 500 error back to modal-http here when the container can't start up


@skip_github_non_linux
def test_serialized_function(servicer, deployed_support_function_definitions):
    ret = _run_container_auto(
        servicer,
        "serialized_triple",
        deployed_support_function_definitions,
    )
    assert _unwrap_scalar(ret) == 3 * 42


@skip_github_non_linux
@pytest.mark.parametrize(
    ("is_class", "function_name", "serialized_kwargs"),
    [
        (False, "serialized_bad_payload", {"function_serialized": b"not a pickle"}),
        (True, "SerializedBadPayload.*", {"class_serialized": b"not a pickle"}),
    ],
)
def test_serialized_deserialization_failure_is_task_result(servicer, is_class, function_name, serialized_kwargs):
    ret = _run_container(
        servicer,
        "test.supports.functions",
        function_name,
        definition_type=api_pb2.Function.DEFINITION_TYPE_SERIALIZED,
        is_class=is_class,
        **serialized_kwargs,
    )

    assert ret.task_result.status == api_pb2.GenericResult.GENERIC_STATUS_FAILURE
    assert ret.items == []
    exc = deserialize(ret.task_result.data, None)
    assert isinstance(exc, DeserializationError)
    assert "Encountered an error when deserializing an object in the remote environment" in str(exc)


@skip_github_non_linux
@pytest.mark.parametrize(
    ("is_class", "function_name", "serialized_kwargs"),
    [
        (
            False,
            "serialized_app_run",
            {"function_serialized": pickle.dumps(_RunAppWhileDeserializing("function"))},
        ),
        (
            True,
            "SerializedAppRun.*",
            {"class_serialized": pickle.dumps(_RunAppWhileDeserializing("class"))},
        ),
    ],
)
def test_serialized_loading_rejects_app_run(servicer, is_class, function_name, serialized_kwargs):
    ret = _run_container(
        servicer,
        "test.supports.functions",
        function_name,
        definition_type=api_pb2.Function.DEFINITION_TYPE_SERIALIZED,
        is_class=is_class,
        **serialized_kwargs,
    )

    assert ret.task_result.status == api_pb2.GenericResult.GENERIC_STATUS_FAILURE
    assert ret.items == []
    exc = deserialize(ret.task_result.data, None)
    assert isinstance(exc, DeserializationError)
    assert "`App.run()` cannot be called in global scope" in str(exc)


@skip_github_non_linux
def test_serialized_class_with_parameters(servicer, deployed_support_function_definitions):
    # TODO: expand this test to check that self.other_method.remote() can be called
    #  this would require feeding the servicer with more information about the function
    #  since it would re-bind parameters to the class service function etc.
    ret = _run_container_auto(
        servicer,
        "SerializedClassWithParams.*",
        deployed_support_function_definitions,
        inputs=_get_inputs(((), {}), method_name="method"),
        serialized_params=serialize_proto_params({"p": 10}),
    )
    assert _unwrap_scalar(ret) == "hello"


@skip_github_non_linux
def test_webhook_serialized(servicer, deployed_support_function_definitions):
    inputs = _get_web_inputs()
    _put_web_body(servicer, b"")

    ret = _run_container_auto(
        servicer,
        "webhook_serialized",
        deployed_support_function_definitions,
        inputs=inputs,
    )

    _, second_message = _unwrap_asgi(ret)
    assert second_message["body"] == b'"Hello, space"'  # Note: JSON-encoded


@skip_github_non_linux
def test_function_returning_generator(servicer, deployed_support_function_definitions):
    ret = _run_container_auto(
        servicer,
        "fun_returning_gen",
        deployed_support_function_definitions,
    )
    items, exc = _unwrap_generator(ret)
    assert len(items) == 42
    assert not exc


@skip_github_non_linux
def test_asgi(servicer, deployed_support_function_definitions):
    inputs = _get_web_inputs(path="/foo")
    _put_web_body(servicer, b"")
    ret = _run_container_auto(
        servicer,
        "fastapi_app",
        deployed_support_function_definitions,
        inputs=inputs,
    )

    # There should be one message for the header, and one for the body
    first_message, second_message = _unwrap_asgi(ret)

    # Check the headers
    assert first_message["status"] == 200
    headers = dict(first_message["headers"])
    assert headers[b"content-type"] == b"application/json"

    # Check body
    assert json.loads(second_message["body"]) == {"hello": "space"}


@skip_github_non_linux
def test_non_blocking_web_server(servicer, monkeypatch, deployed_support_function_definitions):
    get_ip_address = MagicMock(wraps=asgi.get_ip_address)
    get_ip_address.return_value = "127.0.0.1"
    monkeypatch.setattr(asgi, "get_ip_address", get_ip_address)

    inputs = _get_web_inputs(path="/")
    _put_web_body(servicer, b"")
    ret = _run_container_auto(
        servicer,
        "non_blocking_web_server",
        deployed_support_function_definitions,
        inputs=inputs,
    )
    first_message, second_message, _ = _unwrap_asgi(ret)

    # Check the headers
    assert first_message["status"] == 200
    headers = dict(first_message["headers"])
    assert headers[b"Content-Type"] == b"text/html; charset=utf-8"

    assert b"Directory listing" in second_message["body"]


@skip_github_non_linux
def test_asgi_lifespan(servicer, deployed_support_function_definitions):
    inputs = _get_web_inputs(path="/")

    _put_web_body(servicer, b"")
    ret = _run_container_auto(
        servicer,
        "fastapi_app_with_lifespan",
        deployed_support_function_definitions,
        inputs=inputs,
    )

    # There should be one message for the header, and one for the body
    first_message, second_message = _unwrap_asgi(ret)

    # Check the headers
    assert first_message["status"] == 200
    headers = dict(first_message["headers"])
    assert headers[b"content-type"] == b"application/json"

    # Check body
    assert json.loads(second_message["body"]) == "this was set from state"

    from test.supports import functions

    assert ["enter", "foo", "exit"] == functions.lifespan_global_asgi_app_func


@skip_github_non_linux
def test_asgi_lifespan_startup_failure(servicer, deployed_support_function_definitions):
    inputs = _get_web_inputs(path="/")

    _put_web_body(servicer, b"")
    ret = _run_container_auto(
        servicer,
        "fastapi_app_with_lifespan_failing_startup",
        deployed_support_function_definitions,
        inputs=inputs,
    )
    assert ret.task_result.status == api_pb2.GenericResult.GENERIC_STATUS_FAILURE
    assert "ASGI lifespan startup failed" in ret.task_result.exception


@skip_github_non_linux
def test_asgi_lifespan_shutdown_failure(servicer, deployed_support_function_definitions):
    inputs = _get_web_inputs(path="/")

    _put_web_body(servicer, b"")
    ret = _run_container_auto(
        servicer,
        "fastapi_app_with_lifespan_failing_shutdown",
        deployed_support_function_definitions,
        inputs=inputs,
    )
    assert ret.task_result.status == api_pb2.GenericResult.GENERIC_STATUS_FAILURE
    assert "ASGI lifespan shutdown failed" in ret.task_result.exception


@skip_github_non_linux
def test_cls_web_asgi_with_lifespan(servicer, deployed_support_function_definitions):
    inputs = _get_web_inputs(method_name="my_app1")
    ret = _run_container_auto(
        servicer,
        "fastapi_class_multiple_asgi_apps_lifespans.*",
        deployed_support_function_definitions,
        inputs=inputs,
    )

    # There should be one message for the header, and one for the body
    first_message, second_message = _unwrap_asgi(ret)

    # Check the headers
    assert first_message["status"] == 200
    headers = dict(first_message["headers"])
    assert headers[b"content-type"] == b"application/json"

    # Check body
    assert json.loads(second_message["body"]) == "foo1"

    from test.supports import functions

    assert functions.lifespan_global_asgi_app_cls == ["enter1", "enter2", "foo1", "exit1", "exit2", "exit"]


@skip_github_non_linux
@pytest.mark.flaky(max_runs=3)
@pytest.mark.filterwarnings("error")
@pytest.mark.filterwarnings("ignore::ResourceWarning")  # Python 3.14+ triggers ResourceWarnings during cleanup
def test_app_with_slow_lifespan_wind_down(servicer, caplog, deployed_support_function_definitions):
    inputs = _get_web_inputs()
    with caplog.at_level(logging.WARNING):
        ret = _run_container_auto(
            servicer,
            "asgi_app_with_slow_lifespan_wind_down",
            deployed_support_function_definitions,
            inputs=inputs,
        )
        asyncio.get_event_loop()
        # There should be one message for the header, and one for the body
        first_message, second_message = _unwrap_asgi(ret)
        # Check the headers
        assert first_message["status"] == 200
        # Check body
        assert json.loads(second_message["body"]) == {"some_result": "foo"}
        # Python 3.14+ issues a resource warning when calling gc.collect
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ResourceWarning)
            gc.collect()  # trigger potential "Task was destroyed but it is pending"

    for m in caplog.messages:
        assert "Task was destroyed" not in m


@skip_github_non_linux
def test_cls_web_asgi_with_lifespan_failure(servicer, deployed_support_function_definitions):
    inputs = _get_web_inputs(method_name="my_app1")
    ret = _run_container_auto(
        servicer,
        "fastapi_class_lifespan_shutdown_failure.*",
        deployed_support_function_definitions,
        inputs=inputs,
    )

    # There should be one message for the header, and one for the body
    first_message, second_message = _unwrap_asgi(ret)

    # Check the headers
    assert first_message["status"] == 200
    headers = dict(first_message["headers"])
    assert headers[b"content-type"] == b"application/json"

    # Check body
    assert json.loads(second_message["body"]) == "foo"

    from test.supports import functions

    assert ["enter", "foo", "lifecycle exit"] == functions.lifespan_global_asgi_app_cls_fail


@skip_github_non_linux
def test_non_lifespan_asgi(servicer, deployed_support_function_definitions):
    inputs = _get_web_inputs(path="/")
    ret = _run_container_auto(
        servicer,
        "non_lifespan_asgi",
        deployed_support_function_definitions,
        inputs=inputs,
    )

    # There should be one message for the header, and one for the body
    first_message, second_message = _unwrap_asgi(ret)

    # Check the headers
    assert first_message["status"] == 200
    headers = dict(first_message["headers"])
    assert headers[b"content-type"] == b"application/json"

    # Check body
    assert json.loads(second_message["body"]) == "foo"


@skip_github_non_linux
def test_wsgi(servicer, deployed_support_function_definitions):
    inputs = _get_web_inputs(path="/")
    _put_web_body(servicer, b"my wsgi body")
    ret = _run_container_auto(
        servicer,
        "basic_wsgi_app",
        deployed_support_function_definitions,
        inputs=inputs,
    )

    # There should be one message for headers, one for the body, and one for the end-of-body.
    first_message, second_message, third_message = _unwrap_asgi(ret)

    # Check the headers
    assert first_message["status"] == 200
    headers = dict(first_message["headers"])
    assert headers[b"content-type"] == b"text/plain; charset=utf-8"

    # Check body
    assert second_message["body"] == b"got body: my wsgi body"
    assert second_message.get("more_body", False) is True
    assert third_message["body"] == b""
    assert third_message.get("more_body", False) is False


@skip_github_non_linux
def test_webhook_streaming_sync(servicer, deployed_support_function_definitions):
    inputs = _get_web_inputs()
    _put_web_body(servicer, b"")
    ret = _run_container_auto(
        servicer,
        "webhook_streaming",
        deployed_support_function_definitions,
        inputs=inputs,
    )
    data = _unwrap_asgi(ret)
    bodies = [d["body"].decode() for d in data if d.get("body")]
    assert bodies == [f"{i}..." for i in range(10)]


@skip_github_non_linux
def test_webhook_streaming_async(servicer, deployed_support_function_definitions):
    inputs = _get_web_inputs()
    _put_web_body(servicer, b"")
    ret = _run_container_auto(
        servicer,
        "webhook_streaming_async",
        deployed_support_function_definitions,
        inputs=inputs,
    )

    data = _unwrap_asgi(ret)
    bodies = [d["body"].decode() for d in data if d.get("body")]
    assert bodies == [f"{i}..." for i in range(10)]


@skip_github_non_linux
def test_cls_function(servicer, deployed_sibling_hydration_app):
    ret = _run_container_auto(
        servicer,
        "NonParamCls.*",
        deployed_sibling_hydration_app,
        inputs=_get_inputs(method_name="f"),
    )
    assert _unwrap_scalar(ret) == 42 * 111


@skip_github_non_linux
def test_lifecycle_enter_sync(servicer, deployed_support_function_definitions):
    ret = _run_container_auto(
        servicer,
        "LifecycleCls.*",
        deployed_support_function_definitions,
        inputs=_get_inputs(((), {}), method_name="f_sync"),
    )
    assert _unwrap_scalar(ret) == ["enter_sync", "enter_async", "f_sync", "local"]


@skip_github_non_linux
def test_lifecycle_enter_async(servicer, deployed_support_function_definitions):
    ret = _run_container_auto(
        servicer,
        "LifecycleCls.*",
        deployed_support_function_definitions,
        inputs=_get_inputs(((), {}), method_name="f_async"),
    )
    assert _unwrap_scalar(ret) == ["enter_sync", "enter_async", "f_async", "local"]


@skip_github_non_linux
def test_param_cls_function_strict_params(servicer, deployed_sibling_hydration_app):
    serialized_params = modal._serialization.serialize_proto_params({"x": 111, "y": "foo"})
    ret = _run_container_auto(
        servicer,
        "ParamCls.*",
        deployed_sibling_hydration_app,
        serialized_params=serialized_params,
        inputs=_get_inputs(method_name="f"),
    )
    assert _unwrap_scalar(ret) == "111 foo 42"


@skip_github_non_linux
def test_cls_web_endpoint(servicer, deployed_sibling_hydration_app):
    inputs = _get_web_inputs(method_name="web")
    ret = _run_container_auto(
        servicer,
        "NonParamCls.*",
        deployed_sibling_hydration_app,
        inputs=inputs,
    )

    _, second_message = _unwrap_asgi(ret)
    assert json.loads(second_message["body"]) == {"ret": "space" * 111}


@skip_github_non_linux
def test_cls_web_asgi_construction(servicer, deployed_sibling_hydration_app):
    inputs = _get_web_inputs(method_name="asgi_web")
    ret = _run_container_auto(
        servicer,
        "NonParamCls.*",
        deployed_sibling_hydration_app,
        inputs=inputs,
    )

    _, second_message = _unwrap_asgi(ret)
    return_dict = json.loads(second_message["body"])
    assert return_dict == {
        "arg": "space",
        "at_construction": 111,  # @enter should have run when the asgi app constructor is called
        "at_runtime": 111,
        "other_hydrated": True,
    }


@skip_github_non_linux
def test_serialized_cls(servicer, deployed_support_function_definitions):
    ret = _run_container_auto(
        servicer,
        "SerializedCls.*",
        deployed_support_function_definitions,
        inputs=_get_inputs(method_name="method"),
    )
    assert _unwrap_scalar(ret) == 42**5


@skip_github_non_linux
def test_cls_generator(servicer, deployed_sibling_hydration_app):
    ret = _run_container_auto(
        servicer,
        "NonParamCls.*",
        deployed_sibling_hydration_app,
        inputs=_get_inputs(method_name="generator"),
    )
    items, exc = _unwrap_generator(ret)
    assert items == [42**3]
    assert exc is None


@skip_github_non_linux
def test_checkpointing_cls_function(servicer, deployed_support_function_definitions):
    ret = _run_container_auto(
        servicer,
        "SnapshottingCls.*",
        deployed_support_function_definitions,
        inputs=_get_inputs((("D",), {}), method_name="f"),
        is_checkpointing_function=True,
    )
    assert any(isinstance(request, api_pb2.ContainerCheckpointRequest) for request in servicer.requests)
    for request in servicer.requests:
        if isinstance(request, api_pb2.ContainerCheckpointRequest):
            assert request.checkpoint_id
    assert _unwrap_scalar(ret) == "ABCD"


@skip_github_non_linux
def test_cls_enter_uses_event_loop(servicer, deployed_support_function_definitions):
    ret = _run_container_auto(
        servicer,
        "EventLoopCls.*",
        deployed_support_function_definitions,
        inputs=_get_inputs(((), {}), method_name="f"),
    )
    assert _unwrap_scalar(ret) == True


def _assert_snapshot_auth_tokens(events, rpc_names, post_rpc_names=None):
    checkpoint = next(i for i, (name, _) in enumerate(events) if name == "ContainerCheckpoint")
    before, after = events[:checkpoint], events[checkpoint + 1 :]
    old_tokens = {token for name, token in before if name == "AuthTokenGet"}
    new_tokens = {token for name, token in after if name == "AuthTokenGet"}
    assert len(old_tokens) == 1
    assert new_tokens, "No auth token fetched after checkpoint"
    assert old_tokens.isdisjoint(new_tokens)
    before_tokens = [token for name, token in before if name in rpc_names]
    after_tokens = [token for name, token in after if name in (post_rpc_names or rpc_names)]
    assert before_tokens and after_tokens
    assert all(token in old_tokens for token in before_tokens)
    assert all(token in new_tokens for token in after_tokens), "RPC reused a pre-checkpoint token"


@skip_github_non_linux
@pytest.mark.parametrize("handle_kind", ["name", "id"])
@pytest.mark.parametrize("call_kind", ["remote", "map"])
def test_snapshot_input_plane_handle(servicer, credentials, client, tmp_path, handle_kind, call_kind):
    servicer.auth_token_per_request = True
    deploy_app_externally(
        servicer,
        credentials,
        "test.supports.functions",
        "snapshot_input_plane_app",
        deployment_name="snapshot-input-plane",
    )
    definitions = {definition.function_name: (fid, definition) for fid, definition in servicer.app_functions.items()}
    deployed = definitions, servicer.app_get_layout("ap-1")
    definitions["SnapshotInputPlaneCls.*"][1].is_checkpointing_function = True
    restore_state_path = tmp_path / "restore-state.json"
    restore_state_path.write_text(json.dumps({"task_id": "ta-restored", "function_id": "fu-restored"}))
    servicer.function_body(lambda x: x * x)

    with servicer.intercept() as ctx:
        process = _run_container_process_auto(
            servicer,
            tmp_path,
            "SnapshotInputPlaneCls.*",
            deployed,
            inputs=[("invoke", (handle_kind, call_kind), {})],
            env={
                "MODAL_SERVER_URL": servicer.container_addr,
                "MODAL_RESTORE_STATE_PATH": str(restore_state_path),
                "MODAL_ENABLE_SNAP_RESTORE": "1",
            },
        )
        _, stderr = _communicate_or_dump_stacks(process, timeout=15)

    assert process.returncode == 0, stderr.decode()
    ret = ContainerResult(client, _flatten_outputs(servicer.container_outputs), [], servicer.task_result)
    assert _unwrap_scalar(ret) == (9 if call_kind == "remote" else [9, 16])
    calls = [name for name, _ in ctx.calls]
    checkpoint = calls.index("ContainerCheckpoint")
    assert calls[:checkpoint].count("AttemptStart") == 2
    assert ("AttemptStart" if call_kind == "remote" else "MapStartOrContinue") in calls[checkpoint + 1 :]
    _assert_snapshot_auth_tokens(
        servicer.snapshot_auth_events,
        {"AttemptStart"},
        {"AttemptStart" if call_kind == "remote" else "MapStartOrContinue"},
    )


@skip_github_non_linux
def test_snapshot_client_refs(servicer, credentials, client, tmp_path):
    servicer.auth_token_per_request = True
    deploy_app_externally(
        servicer,
        credentials,
        "test.supports.functions",
        "snapshot_input_plane_app",
        deployment_name="snapshot-input-plane",
    )
    definitions = {definition.function_name: (fid, definition) for fid, definition in servicer.app_functions.items()}
    deployed = definitions, servicer.app_get_layout("ap-1")
    definitions["SnapshotClientRefsCls.*"][1].is_checkpointing_function = True
    assert not definitions["snapshot_plain_square"][1].routing_region
    restore_state_path = tmp_path / "restore-state.json"
    restore_state_path.write_text(json.dumps({"task_id": "ta-restored", "function_id": "fu-restored"}))
    servicer.function_body(lambda x: x * x)

    with servicer.intercept() as ctx, servicer.task_command_router.intercept() as router_ctx:

        async def capture_checkpoint(servicer, stream):
            await stream.recv_message()
            assert [list(req.command_args) for req in router_ctx.get_requests("TaskExecStart")] == [["echo", "before"]]
            await stream.send_message(Empty())

        async def sandbox_wait(servicer, stream):
            await stream.recv_message()
            await stream.send_message(api_pb2.SandboxWaitResponse())

        ctx.set_responder("ContainerCheckpoint", capture_checkpoint)
        ctx.set_responder("SandboxWaitV2", sandbox_wait)
        process = _run_container_process_auto(
            servicer,
            tmp_path,
            "SnapshotClientRefsCls.*",
            deployed,
            inputs=[("check", (), {})],
            env={
                "MODAL_SANDBOX_V2": "1",
                "MODAL_SERVER_URL": servicer.client_addr,
                "MODAL_RESTORE_STATE_PATH": str(restore_state_path),
                "MODAL_ENABLE_SNAP_RESTORE": "1",
            },
        )
        _, stderr = _communicate_or_dump_stacks(process, timeout=15)

    assert process.returncode == 0, stderr.decode()
    ret = ContainerResult(client, _flatten_outputs(servicer.container_outputs), [], servicer.task_result)
    if ret.task_result:
        assert ret.task_result.status == api_pb2.GenericResult.GENERIC_STATUS_SUCCESS, ret.task_result
    assert _unwrap_scalar(ret) == "ok"
    assert [list(req.command_args) for req in router_ctx.get_requests("TaskExecStart")] == [
        ["echo", "before"],
        ["echo", "after"],
        ["echo", "fresh"],
    ]
    calls = [name for name, _ in ctx.calls]
    checkpoint = calls.index("ContainerCheckpoint")
    before, after = calls[:checkpoint], calls[checkpoint + 1 :]
    for name in ("FunctionMap", "DictUpdate", "SandboxCreateV2", "SandboxWaitV2", "ClientHello"):
        assert name in before
        assert name in after
    for name in ("FunctionGet", "DictGetOrCreate", "DictGet", "SandboxTerminateV2"):
        assert name in after
    assert after.count("FunctionMap") == 2
    assert after.count("DictGet") == 2
    assert after.count("ClientHello") >= 2
    _assert_snapshot_auth_tokens(servicer.snapshot_auth_events, {"SandboxWaitV2", "SandboxCreateV2"})


@skip_github_non_linux
def test_snapshot_sandbox_handle(servicer, credentials, client, tmp_path):
    servicer.auth_token_per_request = True
    deploy_app_externally(
        servicer,
        credentials,
        "test.supports.functions",
        "snapshot_input_plane_app",
        deployment_name="snapshot-input-plane",
    )
    definitions = {definition.function_name: (fid, definition) for fid, definition in servicer.app_functions.items()}
    deployed = definitions, servicer.app_get_layout("ap-1")
    definitions["SnapshotSandboxCls.*"][1].is_checkpointing_function = True
    restore_state_path = tmp_path / "restore-state.json"
    restore_state_path.write_text(json.dumps({"task_id": "ta-restored", "function_id": "fu-restored"}))

    with servicer.intercept() as ctx:

        async def sandbox_wait(servicer, stream):
            await stream.recv_message()
            result = (
                api_pb2.GenericResult(status=api_pb2.GenericResult.GENERIC_STATUS_SUCCESS)
                if ctx.get_requests("ContainerCheckpoint")
                else None
            )
            await stream.send_message(api_pb2.SandboxWaitResponse(result=result))

        ctx.set_responder("SandboxWaitV2", sandbox_wait)
        process = _run_container_process_auto(
            servicer,
            tmp_path,
            "SnapshotSandboxCls.*",
            deployed,
            inputs=[("poll_sandbox", (), {})],
            env={
                "MODAL_SANDBOX_V2": "1",
                "MODAL_SERVER_URL": servicer.container_addr,
                "MODAL_RESTORE_STATE_PATH": str(restore_state_path),
                "MODAL_ENABLE_SNAP_RESTORE": "1",
            },
        )
        _, stderr = _communicate_or_dump_stacks(process, timeout=15)

    assert process.returncode == 0, stderr.decode()
    ret = ContainerResult(client, _flatten_outputs(servicer.container_outputs), [], servicer.task_result)
    assert _unwrap_scalar(ret) == 0
    calls = [name for name, _ in ctx.calls]
    checkpoint = calls.index("ContainerCheckpoint")
    assert "SandboxCreateV2" in calls[:checkpoint]
    assert "SandboxWaitV2" in calls[:checkpoint]
    assert "SandboxWaitV2" in calls[checkpoint + 1 :]
    _assert_snapshot_auth_tokens(servicer.snapshot_auth_events, {"SandboxWaitV2"})


@skip_github_non_linux
def test_cls_with_image(servicer, deployed_support_function_definitions):
    deployed_app = isolated_deploy("test.supports.class_with_image")
    ret = _run_container_auto(
        servicer,
        "ClassWithImage.*",
        deployed_app,
        inputs=_get_inputs(((), {}), method_name="image_is_hydrated"),
    )
    assert _unwrap_scalar(ret) == True


@skip_github_non_linux
def test_container_heartbeats(servicer, deployed_support_function_definitions):
    _run_container_auto(servicer, "square", deployed_support_function_definitions)
    assert any(isinstance(request, api_pb2.ContainerHeartbeatRequest) for request in servicer.requests)

    _run_container_auto(servicer, "snapshotting_square", deployed_support_function_definitions)
    assert any(isinstance(request, api_pb2.ContainerHeartbeatRequest) for request in servicer.requests)


@skip_github_non_linux
def test_cli(servicer, tmp_path, credentials):
    # This tests the container being invoked as a subprocess (the if __name__ == "__main__" block)

    # Build up payload we pass through sys args
    function_def = api_pb2.Function(
        module_name="test.supports.functions",
        function_name="square",
        implementation_name="square",
        function_type=api_pb2.Function.FUNCTION_TYPE_FUNCTION,
        definition_type=api_pb2.Function.DEFINITION_TYPE_FILE,
        object_dependencies=[api_pb2.ObjectDependency(object_id="im-123")],
    )
    container_args = api_pb2.ContainerArguments(
        task_id="ta-123",
        function_id="fu-123",
        app_id="ap-123",
        function_def=function_def,
        app_layout=api_pb2.AppLayout(
            objects=[
                api_pb2.Object(object_id="im-123"),
            ],
        ),
    )
    container_args_path = tmp_path / "container-args.bin"
    with container_args_path.open("wb") as f:
        f.write(container_args.SerializeToString())

    # Inputs that will be consumed by the container
    servicer.container_inputs = _get_inputs()

    # Launch subprocess
    token_id, token_secret = credentials
    pythonpath = {"PYTHONPATH": os.environ["PYTHONPATH"]} if "PYTHONPATH" in os.environ else {}
    env = {
        **pythonpath,
        "MODAL_SERVER_URL": servicer.container_addr,
        "MODAL_TOKEN_ID": token_id,
        "MODAL_TOKEN_SECRET": token_secret,
        "MODAL_CONTAINER_ARGUMENTS_PATH": str(container_args_path),
    }
    lib_dir = pathlib.Path(__file__).parent.parent
    args: list[str] = [sys.executable, "-m", "modal._container_entrypoint"]
    ret = subprocess.run(args, cwd=lib_dir, env=env, capture_output=True)
    stdout = ret.stdout.decode()
    stderr = ret.stderr.decode()
    if ret.returncode != 0:
        raise Exception(f"Failed with {ret.returncode} stdout: {stdout} stderr: {stderr}")
    assert stdout == ""
    assert stderr == ""


@skip_github_non_linux
def test_function_sibling_hydration(servicer, credentials, deployed_sibling_hydration_app):
    ret = _run_container_auto(servicer, "check_sibling_hydration", deployed_sibling_hydration_app)
    assert _unwrap_scalar(ret) is None


@skip_github_non_linux
def test_multiapp(servicer, caplog):
    # TODO: this tests side effects of creating apps, needs to run in pristine interpreter
    deployed_multiapp = isolated_deploy("test.supports.multiapp", "a")
    ret = _run_container_auto(servicer, "a_func", deployed_multiapp)
    assert _unwrap_scalar(ret) is None
    assert not [r for r in caplog.records if r.name.startswith("modal")]
    # Note that the app can be inferred from the function, even though there are multiple
    # apps present in the file


@skip_github_non_linux
def test_multiapp_privately_decorated(servicer, caplog):
    # function handle does not override the original function, so we can't find the app
    # and the two apps are not named
    deployed_multiapp = isolated_deploy("test.supports.multiapp_privately_decorated")
    # TODO: this tests side effects of creating apps, needs to run in pristine interpreter
    ret = _run_container_auto(servicer, "foo", deployed_multiapp)
    assert _unwrap_scalar(ret) == 1
    assert "You have more than one unnamed app." in caplog.text


@skip_github_non_linux
def test_multiapp_privately_decorated_named_app(servicer, caplog):
    # function handle does not override the original function, so we can't find the app
    # but we can use the names of the apps to determine the active app
    deployed_multiapp = isolated_deploy("test.supports.multiapp_privately_decorated_named_app")
    # TODO: this tests side effects of creating apps, needs to run in pristine interpreter
    assert deployed_multiapp[0]["foo"][1].app_name == "dummy"
    ret = _run_container_auto(servicer, "foo", deployed_multiapp)
    assert _unwrap_scalar(ret) == 1
    assert not [r for r in caplog.records if r.name.startswith("modal")]  # no warnings, since target app is named


@skip_github_non_linux
def test_multiapp_same_name_warning(servicer, caplog, capsys):
    # function handle does not override the original function, so we can't find the app
    # two apps with the same name - warn since we won't know which one to hydrate
    # TODO: this tests side effects of creating apps, needs to run in pristine interpreter
    deployed_multiapp = isolated_deploy("test.supports.multiapp_same_name")
    ret = _run_container_auto(servicer, "foo", deployed_multiapp)
    assert _unwrap_scalar(ret) == 1
    assert "You have more than one app with the same name ('dummy')" in caplog.text
    capsys.readouterr()


@skip_github_non_linux
@pytest.mark.skip("this tests side effects of creating apps, needs to run in pristine interpreter")
def test_multiapp_serialized_func(servicer, caplog):
    # serialized functions shouldn't warn about multiple/not finding apps, since
    # they shouldn't load the module to begin with
    deployed_multiapp = isolated_deploy("test.supports.multiapp_serialized_func")
    ret = _run_container_auto(servicer, "foo", deployed_multiapp)
    assert _unwrap_scalar(ret) == 42
    assert caplog.messages == []


@skip_github_non_linux
def test_image_run_function_no_warn(servicer, caplog):
    # builder functions currently aren't tied to any modal app,
    # so they shouldn't need to warn if they can't determine which app to use
    image_run_function_app = isolated_deploy("test.supports.image_run_function")
    ret = _run_container_auto(
        servicer,
        "builder_function",
        image_run_function_app,
        inputs=_get_inputs(((), {})),
    )
    assert _unwrap_scalar(ret) is None
    assert not [r for r in caplog.records if r.name.startswith("modal")]


@skip_github_non_linux
@pytest.mark.timeout(5)
def test_concurrent_inputs_sync_function(servicer, deployed_support_function_definitions):
    n_inputs = 18
    n_parallel = 6  # matched by the concurrent decorator

    t0 = time.time()
    ret = _run_container_auto(
        servicer,
        "sleep_100_sync",
        deployed_support_function_definitions,
        inputs=_get_inputs(n=n_inputs),
    )

    expected_execution = n_inputs / n_parallel * SLEEP_TIME
    assert expected_execution <= time.time() - t0 < expected_execution + EXTRA_TOLERANCE_DELAY
    outputs = _unwrap_concurrent_input_outputs(n_inputs, n_parallel, ret)
    for i, (squared, input_id, function_call_id) in enumerate(outputs):
        assert squared == 42**2
        assert input_id and input_id != outputs[i - 1][1]
        assert function_call_id and function_call_id == outputs[i - 1][2]


@skip_github_non_linux
def test_concurrent_inputs_async_function(servicer, deployed_support_function_definitions):
    n_inputs = 18
    n_parallel = 6

    t0 = time.time()
    ret = _run_container_auto(
        servicer,
        "sleep_100_async",
        deployed_support_function_definitions,
        inputs=_get_inputs(n=n_inputs),
    )

    expected_execution = n_inputs / n_parallel * SLEEP_TIME
    assert expected_execution <= time.time() - t0 < expected_execution + EXTRA_TOLERANCE_DELAY
    outputs = _unwrap_concurrent_input_outputs(n_inputs, n_parallel, ret)
    for i, (squared, input_id, function_call_id) in enumerate(outputs):
        assert squared == 42**2
        assert input_id and input_id != outputs[i - 1][1]
        assert function_call_id and function_call_id == outputs[i - 1][2]


@skip_github_non_linux
def test_batch_sync_function_full_batched(servicer, deployed_support_function_definitions):
    inputs: list[tuple[tuple[Any, ...], dict[str, Any]]] = [((10, 5), {}) for _ in range(4)]
    expected_outputs = [2] * 4
    _batch_function_test_helper_auto(
        "batch_function_sync", servicer, deployed_support_function_definitions, inputs, expected_outputs
    )


@skip_github_non_linux
def test_batch_sync_function_partial_batched(servicer, deployed_support_function_definitions):
    inputs: list[tuple[tuple[Any, ...], dict[str, Any]]] = [((10, 5), {}) for _ in range(2)]
    expected_outputs = [2] * 2
    _batch_function_test_helper_auto(
        "batch_function_sync", servicer, deployed_support_function_definitions, inputs, expected_outputs
    )


@skip_github_non_linux
def test_batch_sync_function_keyword_args(servicer):
    inputs: list[tuple[tuple[Any, ...], dict[str, Any]]] = [((10,), {"y": 5}) for _ in range(4)]
    expected_outputs = [2] * 4
    _batch_function_test_helper("batch_function_sync", servicer, inputs, expected_outputs)


@skip_github_non_linux
def test_batch_sync_function_arg_len_error(servicer):
    inputs: list[tuple[tuple[Any, ...], dict[str, Any]]] = [((10, 5), {}), ((10, 5, 1), {})]
    _batch_function_test_helper(
        "batch_function_sync",
        servicer,
        inputs,
        [
            "InvalidError('Modal batched function batch_function_sync takes 2 positional arguments, but one invocation in the batch has 3.')"  # noqa
        ]
        * 2,
        expected_status="failure",
    )


@skip_github_non_linux
def test_batch_sync_function_keyword_arg_error(servicer):
    inputs: list[tuple[tuple[Any, ...], dict[str, Any]]] = [((10, 5), {}), ((10,), {"z": 5})]
    _batch_function_test_helper(
        "batch_function_sync",
        servicer,
        inputs,
        [
            "InvalidError('Modal batched function batch_function_sync got unexpected keyword argument z in one invocation in the batch.')"  # noqa
        ]
        * 2,
        expected_status="failure",
    )


@skip_github_non_linux
def test_batch_sync_function_multiple_args_error(servicer):
    inputs: list[tuple[tuple[Any, ...], dict[str, Any]]] = [((10, 5), {}), ((10,), {"x": 1})]
    _batch_function_test_helper(
        "batch_function_sync",
        servicer,
        inputs,
        [
            "InvalidError('Modal batched function batch_function_sync got multiple values for argument x in one invocation in the batch.')"  # noqa
        ]
        * 2,
        expected_status="failure",
    )


@skip_github_non_linux
def test_batch_sync_function_large_batch(servicer):
    inputs: list[tuple[tuple[Any, ...], dict[str, Any]]] = [((10, 5), {}) for _ in range(500)]
    expected_outputs = [2] * 500
    _batch_function_test_helper(
        "batch_function_sync_large_batch",
        servicer,
        inputs,
        expected_outputs,
        batch_max_size=500,
    )

    # Ensure that the outputs are pushed in small batches.
    for req in servicer.container_outputs:
        assert len(req.outputs) <= 20


@skip_github_non_linux
def test_batch_sync_function_outputs_list_error(servicer):
    inputs: list[tuple[tuple[Any, ...], dict[str, Any]]] = [((10, 5), {})]
    _batch_function_test_helper(
        "batch_function_outputs_not_list",
        servicer,
        inputs,
        ["InvalidError('Output of batched function batch_function_outputs_not_list must be a list.')"] * 1,
        expected_status="failure",
    )


@skip_github_non_linux
def test_batch_sync_function_outputs_len_error(servicer):
    inputs: list[tuple[tuple[Any, ...], dict[str, Any]]] = [((10, 5), {})]
    _batch_function_test_helper(
        "batch_function_outputs_wrong_len",
        servicer,
        inputs,
        [
            "InvalidError('Output of batched function batch_function_outputs_wrong_len must be a list of equal length as its inputs.')"  # noqa
        ]
        * 1,
        expected_status="failure",
    )


@skip_github_non_linux
def test_batch_sync_function_generic_error(servicer):
    inputs: list[tuple[tuple[Any, ...], dict[str, Any]]] = [((10, 0), {}) for _ in range(4)]
    expected_ouputs = ["ZeroDivisionError('division by zero')"] * 4
    _batch_function_test_helper("batch_function_sync", servicer, inputs, expected_ouputs, expected_status="failure")


@skip_github_non_linux
def test_batch_async_function(servicer):
    inputs: list[tuple[tuple[Any, ...], dict[str, Any]]] = [((10, 5), {}) for _ in range(4)]
    expected_outputs = [2] * 4
    _batch_function_test_helper("batch_function_async", servicer, inputs, expected_outputs)


@skip_github_non_linux
def test_unassociated_function(servicer):
    # tests a function where the function decorator is not part of the global scope
    # because of this, we can't use the _run_container_auto helper, since that relies
    # on being able to deploy the function using the definition + decorators
    ret = _run_container(servicer, "test.supports.functions", "unassociated_function")
    assert _unwrap_scalar(ret) == 58


@skip_github_non_linux
def test_param_cls_function_calling_local(servicer):
    serialized_params = pickle.dumps(((), {"x": 111, "y": "foo"}))
    ret = _run_container(
        servicer,
        "test.supports.sibling_hydration_app",
        "ParamCls.*",
        serialized_params=serialized_params,
        inputs=_get_inputs(method_name="g"),
        is_class=True,
    )
    assert _unwrap_scalar(ret) == "111 foo 42"


@skip_github_non_linux
def test_derived_cls(servicer, deployed_support_function_definitions):
    ret = _run_container_auto(
        servicer,
        "DerivedCls.*",
        deployed_support_function_definitions,
        inputs=_get_inputs(((3,), {}), method_name="run"),
    )
    assert _unwrap_scalar(ret) == 6


@skip_github_non_linux
def test_call_function_that_calls_function(servicer, deployed_support_function_definitions):
    ret = _run_container_auto(
        servicer,
        "cube",
        deployed_support_function_definitions,
        inputs=_get_inputs(((42,), {})),
    )
    assert _unwrap_scalar(ret) == 42**3


@skip_github_non_linux
def test_call_function_that_calls_method(servicer, credentials):
    deploy_app_externally(servicer, credentials, "test.supports.sibling_hydration_app", "app")
    app_layout = servicer.app_get_layout("ap-1")
    ret = _run_container(
        servicer,
        "test.supports.sibling_hydration_app",
        "function_calling_method",
        inputs=_get_inputs(((42, "abc", 123), {})),
        app_layout=app_layout,
    )
    assert _unwrap_scalar(ret) == 123**2  # servicer's implementation of function calling


@skip_github_non_linux
def test_checkpoint_and_restore_success(servicer, deployed_support_function_definitions):
    """Functions send a checkpointing request and continue to execute normally,
    simulating a restore operation."""
    ret = _run_container_auto(
        servicer,
        "square",
        deployed_support_function_definitions,
        is_checkpointing_function=True,
    )
    assert any(isinstance(request, api_pb2.ContainerCheckpointRequest) for request in servicer.requests)
    for request in servicer.requests:
        if isinstance(request, api_pb2.ContainerCheckpointRequest):
            assert request.checkpoint_id

    assert _unwrap_scalar(ret) == 42**2


@skip_github_non_linux
def test_volume_commit_on_exit(servicer, deployed_support_function_definitions):
    ret = _run_container_auto(
        servicer,
        "function_with_volumes",
        deployed_support_function_definitions,
        inputs=_get_inputs(((False,), {})),
    )
    volume_commit_rpcs = [r for r in servicer.requests if isinstance(r, api_pb2.VolumeCommitRequest)]
    assert volume_commit_rpcs
    assert {"vo-0", "vo-1"} == {r.volume_id for r in volume_commit_rpcs}
    assert _unwrap_scalar(ret) == "success"


@skip_github_non_linux
def test_volume_commit_on_error(servicer, capsys, deployed_support_function_definitions):
    ret = _run_container_auto(
        servicer,
        "function_with_volumes",
        deployed_support_function_definitions,
        inputs=_get_inputs(((True,), {})),
    )
    volume_commit_rpcs = [r for r in servicer.requests if isinstance(r, api_pb2.VolumeCommitRequest)]
    assert volume_commit_rpcs
    assert {"vo-0", "vo-1"} == {r.volume_id for r in volume_commit_rpcs}
    assert ret.items[0].result.status == api_pb2.GenericResult.GENERIC_STATUS_FAILURE
    assert 'raise Exception("Failure!")' in capsys.readouterr().err


@skip_github_non_linux
def test_volume_commit_on_exit_doesnt_fail_container(servicer, deployed_support_function_definitions):
    with servicer.intercept() as ctx:
        num_rpcs = 0

        def responder(servicer, stream):
            nonlocal num_rpcs
            num_rpcs += 1
            # non retryable error
            raise GRPCError(Status.PERMISSION_DENIED, "Failure in service")

        ctx.set_responder("VolumeCommit", responder)
        ret = _run_container_auto(
            servicer,
            "function_with_volumes",
            deployed_support_function_definitions,
            inputs=_get_inputs(((False,), {})),
        )

    assert num_rpcs == 2
    assert _unwrap_scalar(ret) == "success"


@skip_github_non_linux
@pytest.mark.timeout(10.0)
def test_function_io_doesnt_inspect_args_or_return_values(monkeypatch, servicer, deployed_support_function_definitions):
    synchronizer = async_utils.synchronizer

    # set up spys to track synchronicity calls to _translate_scalar_in/out
    translate_in_spy = MagicMock(wraps=synchronizer._translate_scalar_in)
    monkeypatch.setattr(synchronizer, "_translate_scalar_in", translate_in_spy)
    translate_out_spy = MagicMock(wraps=synchronizer._translate_scalar_out)
    monkeypatch.setattr(synchronizer, "_translate_scalar_out", translate_out_spy)

    # don't do blobbing for this test
    monkeypatch.setattr("modal._runtime.container_io_manager.MAX_OBJECT_SIZE_BYTES", 1e100)

    large_data_list = list(range(int(1e6)))  # large data set

    t0 = time.perf_counter()
    # pr = cProfile.Profile()
    # pr.enable()
    _run_container_auto(
        servicer,
        "ident",
        deployed_support_function_definitions,
        inputs=_get_inputs(((large_data_list,), {})),
    )
    # pr.disable()
    # pr.print_stats()
    duration = time.perf_counter() - t0
    assert duration < 5.0  # TODO (elias): might be able to get this down significantly more by improving serialization

    # function_io_manager.serialize(large_data_list)
    in_translations = []
    out_translations = []
    for call in translate_in_spy.call_args_list:
        in_translations += list(call.args)
    for call in translate_out_spy.call_args_list:
        out_translations += list(call.args)

    assert len(in_translations) < 2000  # typically ~400 or something
    assert len(out_translations) < 2000


@skip_github_non_linux
@pytest.mark.usefixtures("server_url_env")
@pytest.mark.parametrize(
    ["function_name", "input_args", "cancelled_input_ids", "expected_container_output", "live_cancellations"],
    [
        # We use None to indicate that we expect a terminated output.
        # the 10 second inputs here are to be cancelled:
        ("delay", [0.01, 20, 0.02], ["in-001"], [0.01, None, 0.02], 1),  # cancel second input
        ("delay_async", [0.01, 20, 0.02], ["in-001"], [0.01, None, 0.02], 1),  # async variant
        # cancel first input, but it has already been processed, so all three should come through:
        ("delay", [0.01, 0.5, 0.03], ["in-000"], [0.01, 0.5, 0.03], 0),
        ("delay_async", [0.01, 0.5, 0.03], ["in-000"], [0.01, 0.5, 0.03], 0),
    ],
)
def test_cancellation_aborts_current_input_on_match(
    tmp_path, servicer, function_name, input_args, cancelled_input_ids, expected_container_output, live_cancellations
):
    # NOTE: for a cancellation to actually happen in this test, it needs to be
    #    triggered while the relevant input is being processed. A future input
    #    would not be cancelled, since those are expected to be handled by
    #    the backend
    with servicer.input_lockstep() as input_lock:
        container_process = _run_container_process(
            servicer,
            tmp_path,
            "test.supports.functions",
            function_name,
            inputs=[("", (arg,), {}) for arg in input_args],
        )
        time.sleep(0.2)
        input_lock.wait()
        input_lock.wait()
        # second input has been sent to container here
    time.sleep(0.05)  # give it a little time to start processing

    # now let container receive container heartbeat indicating there is a cancellation
    t0 = time.monotonic()
    num_prior_outputs = len(_flatten_outputs(servicer.container_outputs))
    assert num_prior_outputs == 1  # the second input shouldn't have completed yet

    servicer.container_heartbeat_return_now(
        api_pb2.ContainerHeartbeatResponse(cancel_input_event=api_pb2.CancelInputEvent(input_ids=cancelled_input_ids))
    )
    stdout, stderr = container_process.communicate()
    stderr_str = stderr.decode()
    assert stderr_str.count("Successfully canceled input") == live_cancellations
    assert "Traceback" not in stderr_str
    assert container_process.returncode == 0  # wait for container to exit
    duration = time.monotonic() - t0  # time from heartbeat to container exit

    items = _flatten_outputs(servicer.container_outputs)
    assert len(items) == len(expected_container_output)
    for i, item in enumerate(items):
        if item.result.status == api_pb2.GenericResult.GENERIC_STATUS_TERMINATED:
            assert not expected_container_output[i]
        else:
            data = deserialize(item.result.data, client=None)
            assert data == expected_container_output[i]

    # should never run for ~20s, which is what the input would take if the sleep isn't interrupted
    assert duration < 10  # should typically be < 1s, but for some reason in gh actions, it takes a really long time!


@skip_github_non_linux
@pytest.mark.usefixtures("server_url_env")
def test_cancellation_stops_subset_of_async_concurrent_inputs(servicer, tmp_path):
    num_inputs = 2
    with servicer.input_lockstep() as input_lock:
        container_process = _run_container_process(
            servicer,
            tmp_path,
            "test.supports.functions",
            "delay_async",
            inputs=[("", (1,), {})] * num_inputs,
            max_concurrent_inputs=num_inputs,
        )
        input_lock.wait()
        input_lock.wait()

    time.sleep(0.05)  # let the container get and start processing the input
    servicer.container_heartbeat_return_now(
        api_pb2.ContainerHeartbeatResponse(cancel_input_event=api_pb2.CancelInputEvent(input_ids=["in-001"]))
    )
    # container should exit soon!
    exit_code = container_process.wait(5)
    items = _flatten_outputs(servicer.container_outputs)
    assert len(items) == num_inputs  # should not fail the outputs, as they would have been cancelled in backend already
    assert items[0].result.status == api_pb2.GenericResult.GENERIC_STATUS_TERMINATED
    assert deserialize(items[1].result.data, client=None) == 1

    container_stderr = container_process.stderr.read().decode("utf8")
    assert "Traceback" not in container_stderr
    assert exit_code == 0  # container should exit gracefully


@skip_github_non_linux
@pytest.mark.usefixtures("server_url_env")
def test_sigint_concurrent_async_cancel_doesnt_reraise(servicer, tmp_path):
    with servicer.input_lockstep() as input_lock:
        container_process = _run_container_process(
            servicer,
            tmp_path,
            "test.supports.functions",
            "async_cancel_doesnt_reraise",
            inputs=[("", (1,), {})] * 2,  # two inputs
            max_concurrent_inputs=2,
        )
        input_lock.wait()
        input_lock.wait()

    time.sleep(0.05)  # let the container get and start processing the input
    container_process.send_signal(signal.SIGINT)
    # container should exit soon!
    exit_code = container_process.wait(5)
    container_stderr = container_process.stderr.read().decode("utf8")
    assert "Traceback" not in container_stderr
    # TODO (elias): Make some assertions regarding what kind of output is recorded (if any) is recorded for these inputs
    assert exit_code == 0  # container should exit gracefully


@skip_github_non_linux
@pytest.mark.usefixtures("server_url_env")
def test_cancellation_stops_task_with_concurrent_inputs(servicer, tmp_path):
    with servicer.input_lockstep() as input_lock:
        container_process = _run_container_process(
            servicer,
            tmp_path,
            "test.supports.functions",
            "delay",
            inputs=[("", (20,), {})] * 2,  # two inputs
            max_concurrent_inputs=2,
        )
        input_lock.wait()
        input_lock.wait()

    time.sleep(0.05)  # let the container get and start processing the input
    servicer.container_heartbeat_return_now(
        api_pb2.ContainerHeartbeatResponse(cancel_input_event=api_pb2.CancelInputEvent(input_ids=["in-001"]))
    )
    # container should exit immediately, stopping execution of both inputs
    exit_code = container_process.wait(5)
    assert not servicer.container_outputs  # No terminated outputs as task should be killed by server anyway.

    container_stderr = container_process.stderr.read().decode("utf8")
    assert "Traceback" not in container_stderr
    assert exit_code == 0  # container should exit gracefully


@skip_github_non_linux
@pytest.mark.parametrize("case", ["legacy", "regional", "old caller", "untrusted", "bound", "no input plane"])
def test_inputs_outputs_with_blob_id(servicer, plane, client, monkeypatch, deployed_support_function_definitions, case):
    direct = case in ("regional", "old caller", "bound")
    regional_output = case in ("regional", "bound")
    # Force all outputs to be blob-uploaded by resolving a zero size threshold for this function.
    monkeypatch.setattr(
        "modal._runtime.container_io_manager._resolve_output_size_limits",
        lambda container_args: (0, 0),
    )
    functions_dict, app_layout = deployed_support_function_definitions
    deployed_id, function_def = functions_dict["ident"]
    function_id = "fu-bound" if case == "bound" else deployed_id
    function_def = api_pb2.Function.FromString(function_def.SerializeToString())
    function_def.untrusted = case == "untrusted"
    defs = ({**functions_dict, "ident": (function_id, function_def)}, app_layout)
    url = "" if case == "no input plane" else plane.client_addr
    blob_id = "bl-0123456789abcdefghijkl" if case == "legacy" else "fp-0123456789abcdefghijkl:0"
    servicer.blobs[blob_id] = serialize(((42,), {}))
    if case in ("untrusted", "no input plane"):
        with servicer.intercept() as worker, pytest.raises(InvalidError, match="Function blobs"):
            _run_container_auto(servicer, "ident", defs, inputs=_get_inputs(args_blob_id=blob_id), input_plane_url=url)
        assert [req.blob_id for req in worker.get_requests("BlobGet")] == [blob_id]
        blob_id = None
    inputs = _get_inputs(args_blob_id=blob_id)
    inputs[0].inputs[0].uses_regional_blobs = case not in ("legacy", "old caller")
    with servicer.intercept() as worker, plane.intercept() as regional:
        ret = _run_container_auto(servicer, "ident", defs, inputs=inputs, input_plane_url=url)
    assert ret.items[0].result.data_blob_id.startswith("fp-" if regional_output else "bl-")
    gets = regional.get_requests("FunctionBlobGet") if direct else worker.get_requests("BlobGet")
    expected = [(blob_id, function_id if direct else "")] if blob_id else []
    assert [(req.blob_id, req.function_id) for req in gets] == expected
    creates = regional.get_requests("FunctionBlobCreate") if regional_output else worker.get_requests("BlobCreate")
    assert [req.function_id for req in creates] == [function_id if regional_output else ""]
    if direct:
        assert plane.function_blob_get_metadata["x-modal-auth-token"] == servicer.auth_token
        assert "x-modal-input-plane-region" not in plane.function_blob_get_metadata
    if regional_output:
        assert plane.function_blob_create_metadata["x-modal-auth-token"] == servicer.auth_token
        assert "x-modal-input-plane-region" not in plane.function_blob_create_metadata
    target = FunctionBlobTarget(function_id, async_utils.synchronizer._translate_in(client), plane.client_addr)
    assert _unwrap_blob_scalar(ret, client, target) == 42


@skip_github_non_linux
@pytest.mark.parametrize(
    "case",
    [
        ("gen_n", [(1,)], [True], [], ["fp-"], [""], True, None),
        ("gen_n", [(3,)], [True], [], ["bl-"] * 3, [""], True, Status.UNIMPLEMENTED),
        ("async_gen_n_fail_on_m", [(2, 1)], [True], [], ["fp-"], ["fp-"], False, None),
        ("batch_function_cbor_tester", [(("a",),), (("b",),)], [True, False], [], [], ["fp-", "bl-"], True, None),
        ("batch_function_cbor_tester", [(("a",),), (("error",),)], [True, False], [], [], ["bl-", "bl-"], False, None),
        ("batch_function_cbor_tester", [(("a",),), (("error",),)], [True, True], [], [], ["fp-", "fp-"], False, None),
        ("batch_function_cbor_tester", [(("a",),), (("error",),)], [True, False], [1], [], ["bl-", ""], False, None),
    ],
)
def test_regional_blob_outputs(servicer, monkeypatch, deployed_support_function_definitions, case):
    fn, args, regional_flags, cbor_inputs, chunks, outputs, success, servicer.fail_function_blob_create = case
    monkeypatch.setattr("modal._runtime.container_io_manager._resolve_output_size_limits", lambda _: (0, 0))
    formats = [api_pb2.DATA_FORMAT_CBOR if i in cbor_inputs else api_pb2.DATA_FORMAT_PICKLE for i in range(len(args))]
    inputs = _get_inputs_batched_with_formats([(arg, {}) for arg in args], formats, batch_max_size=len(args))
    for item, uses_regional in zip(inputs[0].inputs, regional_flags):
        item.uses_regional_blobs = uses_regional
    with servicer.intercept() as ctx:
        ret = _run_container_auto(
            servicer, fn, deployed_support_function_definitions, inputs=inputs, input_plane_url=servicer.container_addr
        )
    status = api_pb2.GenericResult.GENERIC_STATUS_SUCCESS if success else api_pb2.GenericResult.GENERIC_STATUS_FAILURE
    assert [item.result.status for item in ret.items] == [status] * len(args)
    assert [chunk.data_blob_id[:3] for chunk in ret.data_chunks] == chunks
    assert [item.result.data_blob_id[:3] for item in ret.items] == outputs
    if servicer.fail_function_blob_create is not None:
        assert len(ctx.get_requests("FunctionBlobCreate")) == len(chunks)


def test_resolve_output_size_limits():
    from modal._runtime.container_io_manager import _resolve_output_size_limits

    def make_args(function_handle_metadata: api_pb2.FunctionHandleMetadata) -> api_pb2.ContainerArguments:
        return api_pb2.ContainerArguments(
            function_id="fu-123",
            function_def=api_pb2.Function(function_name="fn"),
            app_layout=api_pb2.AppLayout(
                function_ids={"fn": "fu-123"},
                objects=[api_pb2.Object(object_id="fu-123", function_handle_metadata=function_handle_metadata)],
            ),
        )

    # Both override fields set
    assert _resolve_output_size_limits(
        make_args(
            api_pb2.FunctionHandleMetadata(
                function_name="fn", max_object_size_bytes=123, max_async_object_size_bytes=45
            )
        )
    ) == (123, 45)

    # Only the sync limit is set -> async stays at its default; the two limits are independent.
    assert _resolve_output_size_limits(
        make_args(api_pb2.FunctionHandleMetadata(function_name="fn", max_object_size_bytes=123))
    ) == (123, MAX_ASYNC_OBJECT_SIZE_BYTES)

    # Fields unset -> both fall back to the defaults used by the input upload path.
    assert _resolve_output_size_limits(make_args(api_pb2.FunctionHandleMetadata(function_name="fn"))) == (
        MAX_OBJECT_SIZE_BYTES,
        MAX_ASYNC_OBJECT_SIZE_BYTES,
    )

    # No matching object in the layout -> defaults for both.
    assert _resolve_output_size_limits(
        api_pb2.ContainerArguments(
            function_id="fu-999",
            function_def=api_pb2.Function(function_name="fn"),
            app_layout=api_pb2.AppLayout(),
        )
    ) == (MAX_OBJECT_SIZE_BYTES, MAX_ASYNC_OBJECT_SIZE_BYTES)


@skip_github_non_linux
@pytest.mark.usefixtures("server_url_env")
def test_lifecycle_full(servicer, tmp_path):
    # Sync and async container lifecycle methods on a sync function.
    container_process = _run_container_process(
        servicer,
        tmp_path,
        "test.supports.functions",
        "LifecycleCls.*",
        inputs=[("f_sync", (), {})],
        cls_params=((), {"print_at_exit": 1}),
        is_class=True,
    )
    stdout, _ = _communicate_or_dump_stacks(container_process, timeout=5)
    assert container_process.returncode == 0
    assert "[events:enter_sync,enter_async,f_sync,local,exit_sync,exit_async]" in stdout.decode()

    # Sync and async container lifecycle methods on an async function.
    container_process = _run_container_process(
        servicer,
        tmp_path,
        "test.supports.functions",
        "LifecycleCls.*",
        inputs=[("f_async", (), {})],
        cls_params=((), {"print_at_exit": 1}),
        is_class=True,
    )
    stdout, _ = _communicate_or_dump_stacks(container_process, timeout=5)
    assert container_process.returncode == 0
    assert "[events:enter_sync,enter_async,f_async,local,exit_sync,exit_async]" in stdout.decode()


@skip_github_non_linux
@pytest.mark.usefixtures("server_url_env")
def test_full_lifecycle_order_signals_disabled_before_asgi_exit(servicer, tmp_path):
    """
    Test that verifies signals are disabled BEFORE ASGI exit functions run.

    This confirms the complete order of lifecycle operations:
    1. modal.enter(snap=True) - pre-snapshot enter
    2. modal.enter(snap=False) - post-snapshot enter
    3. ASGI lifespan startup
    4. function call
    5. signals disabled
    6. ASGI lifespan shutdown (signals should be disabled here!)
    7. modal.exit (runs with signals disabled)
    8. volume commit
    9. signals re-enabled
    """
    volume_mounts = [
        api_pb2.VolumeMount(volume_id="vo-test", allow_background_commits=True),
    ]
    container_process = _run_container_process(
        servicer,
        tmp_path,
        "test.supports.functions",
        "FullLifecycleCls.*",
        inputs=[("run_method", (), {})],
        cls_params=((), {"print_at_exit": 1}),
        is_class=True,
        volume_mounts=volume_mounts,
    )
    stdout, stderr = _communicate_or_dump_stacks(container_process, timeout=10)
    assert container_process.returncode == 0, f"Container failed: {stderr.decode()}"

    # Verify the order of lifecycle events - particularly that signals are disabled during ASGI shutdown
    # Expected order:
    # 1. enter_pre_snapshot (before checkpoint)
    # 2. enter_post_snapshot (after checkpoint, before ASGI)
    # 3. asgi_startup (ASGI lifespan startup)
    # 4. method_call (actual function execution)
    # 5. asgi_shutdown_signals_disabled (ASGI shutdown happens with signals DISABLED)
    # 6. exit_signals_disabled (modal.exit runs with signals disabled)
    # 7. modal_exit (modal.exit handler)
    expected_events = (
        "enter_pre_snapshot,"
        "enter_post_snapshot,"
        "asgi_startup,"
        "method_call,"
        "asgi_shutdown_signals_disabled,"  # KEY: Confirms signals are disabled during ASGI shutdown
        "exit_signals_disabled,"
        "modal_exit"
    )
    assert f"[lifecycle_events:{expected_events}]" in stdout.decode(), f"stdout: {stdout.decode()}"

    # Verify volume commit happened
    volume_commit_rpcs = [r for r in servicer.requests if isinstance(r, api_pb2.VolumeCommitRequest)]
    assert volume_commit_rpcs, "Volume commit should have been called"
    assert volume_commit_rpcs[0].volume_id == "vo-test"


@skip_github_non_linux
@pytest.mark.timeout(10)
def test_stop_fetching_inputs(servicer, deployed_support_function_definitions):
    ret = _run_container_auto(
        servicer,
        "StopFetching.*",
        deployed_support_function_definitions,
        inputs=_get_inputs(((42,), {}), n=4, kill_switch=False, method_name="after_two"),
    )

    assert len(ret.items) == 2
    assert ret.items[0].result.status == api_pb2.GenericResult.GENERIC_STATUS_SUCCESS
    assert [(req.task_id, req.graceful) for req in servicer.container_stop_requests] == [("ta-123", True)]


@skip_github_non_linux
def test_container_heartbeat_survives_grpc_deadlines(
    servicer, caplog, monkeypatch, deployed_support_function_definitions
):
    monkeypatch.setattr("modal._runtime.container_io_manager.HEARTBEAT_INTERVAL", 0.01)
    # Retry backoff would otherwise decide how many heartbeat attempts fit into the container's lifetime.
    monkeypatch.setattr(grpc_utils, "uniform", lambda a, b: 0.0)
    num_heartbeats = 0

    async def heartbeat_responder(servicer, stream):
        nonlocal num_heartbeats
        num_heartbeats += 1
        await stream.recv_message()
        raise GRPCError(Status.DEADLINE_EXCEEDED)

    with servicer.intercept() as ctx:
        ctx.set_responder("ContainerHeartbeat", heartbeat_responder)
        ret = _run_container_auto(
            servicer,
            "delay",
            deployed_support_function_definitions,
            inputs=_get_inputs(((2,), {})),
        )
        assert ret.task_result is None  # should not cause a failure result
    loop_iteration_failures = caplog.text.count("Heartbeat attempt failed")
    assert "Traceback" not in caplog.text  # should not print a full traceback - don't scare users!
    assert (
        loop_iteration_failures > 1
    )  # one occurence per failing `retry_transient_errors()`, so fewer than the number of failing requests!
    assert loop_iteration_failures < num_heartbeats
    assert num_heartbeats > grpc_utils.DEFAULT_MAX_RETRIES + 1


@skip_github_non_linux
def test_container_heartbeat_survives_local_exceptions(
    servicer, caplog, monkeypatch, deployed_support_function_definitions
):
    numcalls = 0

    async def custom_heartbeater(self):
        nonlocal numcalls
        numcalls += 1
        raise Exception("oops")

    monkeypatch.setattr("modal._runtime.container_io_manager.HEARTBEAT_INTERVAL", 0.01)
    monkeypatch.setattr(
        "modal._runtime.container_io_manager._ContainerIOManager._heartbeat_handle_cancellations", custom_heartbeater
    )

    ret = _run_container_auto(
        servicer,
        "delay",
        deployed_support_function_definitions,
        inputs=_get_inputs(((0.5,), {})),
    )
    assert ret.task_result is None  # should not cause a failure result
    loop_iteration_failures = caplog.text.count("Heartbeat attempt failed")
    assert loop_iteration_failures > 5
    assert "error=Exception('oops')" in caplog.text
    assert "Traceback" not in caplog.text  # should not print a full traceback - don't scare users!


@skip_github_non_linux
@pytest.mark.usefixtures("server_url_env")
def test_container_doesnt_send_large_exceptions(servicer, deployed_support_function_definitions):
    # Tests that large exception messages (>2mb are trimmed)
    ret = _run_container_auto(
        servicer,
        "raise_large_unicode_exception",
        deployed_support_function_definitions,
        inputs=_get_inputs(((), {})),
    )

    assert len(ret.items) == 1
    assert len(ret.items[0].SerializeToString()) < MAX_OBJECT_SIZE_BYTES * 1.5
    assert ret.items[0].result.status == api_pb2.GenericResult.GENERIC_STATUS_FAILURE
    assert "UnicodeDecodeError" in ret.items[0].result.exception
    assert servicer.task_result is None  # should not cause a failure result


@skip_github_non_linux
@pytest.mark.usefixtures("server_url_env")
def test_container_doesnt_pickle_exceptions_for_cbor_outputs(servicer, deployed_support_function_definitions):
    # A failure reported in CBOR format carries only the exception's text, so the large
    # exception is neither pickled into the result nor uploaded as a blob
    ret = _run_container_auto(
        servicer,
        "raise_large_unicode_exception",
        deployed_support_function_definitions,
        inputs=_get_inputs(((), {}), data_format=api_pb2.DATA_FORMAT_CBOR),
    )

    assert len(ret.items) == 1
    item = ret.items[0]
    assert item.data_format == api_pb2.DATA_FORMAT_CBOR
    assert item.result.status == api_pb2.GenericResult.GENERIC_STATUS_FAILURE
    assert "UnicodeDecodeError" in item.result.exception
    assert item.result.data == b""
    assert not item.result.data_blob_id
    assert servicer.blobs == {}


@skip_github_non_linux
@pytest.mark.usefixtures("server_url_env")
def test_sigint_termination_input_concurrent(servicer, tmp_path):
    # Sync and async container lifecycle methods on a sync function.
    with servicer.input_lockstep() as input_barrier:
        container_process = _run_container_process(
            servicer,
            tmp_path,
            "test.supports.functions",
            "LifecycleCls.*",
            inputs=[("delay", (10,), {})] * 3,
            cls_params=((), {"print_at_exit": 1}),
            max_concurrent_inputs=2,
            is_class=True,
        )
        input_barrier.wait()  # get one input
        input_barrier.wait()  # get one input
        time.sleep(0.5)
        # container won't be able to fetch next input
        signal_time = time.monotonic()
        os.kill(container_process.pid, signal.SIGINT)

    stdout, stderr = _communicate_or_dump_stacks(container_process, timeout=5)
    stop_duration = time.monotonic() - signal_time
    assert len(servicer.container_outputs) == 0
    assert (
        container_process.returncode == 0
    )  # container should catch and indicate successful termination by exiting cleanly when possible
    assert "[events:enter_sync,enter_async,delay,delay,exit_sync,exit_async]" in stdout.decode()
    assert "Traceback" not in stderr.decode()
    assert "Traceback" not in stdout.decode()
    assert stop_duration < 2.0  # if this would be ~4.5s, then the input isn't getting terminated
    assert servicer.task_result is None


@skip_github_non_linux
@pytest.mark.usefixtures("server_url_env")
@pytest.mark.parametrize("method", ["delay", "delay_async"])
def test_sigint_termination_input(servicer, tmp_path, method):
    # Sync and async container lifecycle methods on a sync function.
    with servicer.input_lockstep() as input_barrier:
        container_process = _run_container_process(
            servicer,
            tmp_path,
            "test.supports.functions",
            "LifecycleCls.*",
            inputs=[(method, (5,), {})],
            cls_params=((), {"print_at_exit": 1}),
            is_class=True,
        )
        input_barrier.wait()  # get input
        time.sleep(0.5)
        signal_time = time.monotonic()
        os.kill(container_process.pid, signal.SIGINT)

    stdout, stderr = _communicate_or_dump_stacks(container_process, timeout=5)
    stop_duration = time.monotonic() - signal_time

    if method == "delay":
        assert len(servicer.container_outputs) == 0
    else:
        # We end up returning a terminated output for async task cancels, which is ignored by the worker anyway.
        items = _flatten_outputs(servicer.container_outputs)
        assert len(items) == 1
        assert items[0].result.status == api_pb2.GenericResult.GENERIC_STATUS_TERMINATED
        assert items[0].output_created_at > 0.0

    assert (
        container_process.returncode == 0
    )  # container should catch and indicate successful termination by exiting cleanly when possible
    assert f"[events:enter_sync,enter_async,{method},exit_sync,exit_async]" in stdout.decode()
    assert "Traceback" not in stderr.decode()
    assert stop_duration < 2.0  # if this would be ~4.5s, then the input isn't getting terminated
    assert servicer.task_result is None


@skip_github_non_linux
@pytest.mark.usefixtures("server_url_env")
@pytest.mark.parametrize("enter_type", ["sync_enter", "async_enter"])
@pytest.mark.parametrize("method", ["delay", "delay_async"])
def test_sigint_termination_enter_handler(servicer, tmp_path, method, enter_type):
    # Sync and async container lifecycle methods on a sync function.
    container_process = _run_container_process(
        servicer,
        tmp_path,
        "test.supports.functions",
        "LifecycleCls.*",
        inputs=[(method, (5,), {})],
        cls_params=((), {"print_at_exit": 1, f"{enter_type}_duration": 10}),
        is_class=True,
    )
    # Wait for the container to connect before sleeping, eliminating the uncertainty
    # of Python interpreter startup time which varies on loaded CI machines.
    assert servicer.container_hello_event.wait(timeout=30), "Container never connected to servicer"
    time.sleep(1)  # allow module imports to complete so SIGINT arrives during the enter handler
    signal_time = time.monotonic()
    os.kill(container_process.pid, signal.SIGINT)
    stdout, stderr = _communicate_or_dump_stacks(container_process, timeout=5)
    stop_duration = time.monotonic() - signal_time
    assert len(servicer.container_outputs) == 0
    assert container_process.returncode == 0
    if enter_type == "sync_enter":
        assert "[events:enter_sync]" in stdout.decode()
    else:
        # enter_sync should run in 0s, and then we interrupt during the async enter
        assert "[events:enter_sync,enter_async]" in stdout.decode()

    assert "Traceback" not in stderr.decode()
    assert stop_duration < 2.0  # if this would be ~4.5s, then the task isn't being terminated timely
    assert servicer.task_result is None


@skip_github_non_linux
@pytest.mark.usefixtures("server_url_env")
@pytest.mark.parametrize("exit_type", ["sync_exit", "async_exit"])
def test_sigint_termination_exit_handler(servicer, tmp_path, exit_type):
    # Sync and async container lifecycle methods on a sync function.
    with servicer.output_lockstep() as outputs:
        container_process = _run_container_process(
            servicer,
            tmp_path,
            "test.supports.functions",
            "LifecycleCls.*",
            inputs=[("delay", (0,), {})],
            cls_params=((), {"print_at_exit": 1, f"{exit_type}_duration": 0.5}),
            is_class=True,
        )
        outputs.wait()  # wait for first output to be emitted
    time.sleep(0.25)  # give some time for container to end up in the exit handler
    os.kill(container_process.pid, signal.SIGINT)

    stdout, stderr = _communicate_or_dump_stacks(container_process, timeout=5)

    assert len(servicer.container_outputs) == 1
    assert container_process.returncode == 0
    assert "[events:enter_sync,enter_async,delay,exit_sync,exit_async]" in stdout.decode()
    assert "Traceback" not in stderr.decode()
    assert servicer.task_result is None


@skip_github_non_linux
def test_sandbox(servicer, deployed_support_function_definitions):
    ret = _run_container_auto(servicer, "sandbox_f", deployed_support_function_definitions)
    assert _unwrap_scalar(ret) == "sb-v2-123"


@skip_github_non_linux
def test_is_local(servicer, deployed_support_function_definitions):
    assert is_local() == True

    ret = _run_container_auto(servicer, "is_local_f", deployed_support_function_definitions)
    assert _unwrap_scalar(ret) == False


@skip_github_non_linux
def test_class_as_service_serialized(servicer, deployed_support_function_definitions):
    result = _run_container_auto(
        servicer,
        "Foo.*",
        deployed_support_function_definitions,
        inputs=_get_multi_inputs_with_methods([("method_a", ("x",), {}), ("method_b", ("y",), {})]),
        serialized_params=serialize_proto_params({"x": "s"}),
    )
    assert len(result.items) == 2
    res_0 = result.items[0].result
    res_1 = result.items[1].result
    assert res_0.status == api_pb2.GenericResult.GENERIC_STATUS_SUCCESS
    assert res_1.status == api_pb2.GenericResult.GENERIC_STATUS_SUCCESS
    assert deserialize(res_0.data, result.client) == "s_enter_a_x"
    assert deserialize(res_1.data, result.client) == "s_enter_b_y"


@skip_github_non_linux
def test_function_lazy_hydration(servicer, credentials, client):
    # Deploy some global objects
    Volume.from_name("my-vol", create_if_missing=True, client=client).hydrate()
    Queue.from_name("my-queue", create_if_missing=True, client=client).hydrate()

    # Run container
    deploy_app_externally(servicer, credentials, "test.supports.lazy_hydration", "app", capture_output=False)
    app_layout = servicer.app_get_layout("ap-1")
    ret = _run_container(servicer, "test.supports.lazy_hydration", "f", deps=["im-2", "vo-0"], app_layout=app_layout)
    assert _unwrap_scalar(ret) is None


@skip_github_non_linux
def test_no_warn_on_remote_local_volume_mount(client, servicer, recwarn):
    _run_container(
        servicer,
        "test.supports.volume_local",
        "volume_func_outer",
        inputs=_get_inputs(((), {})),
    )

    warnings = len(recwarn)
    for w in range(warnings):
        warning = str(recwarn.pop().message)
        assert "and will not have access to the mounted Volume data" not in warning
    assert len(recwarn) == 0


@pytest.mark.parametrize("concurrency", [1, 2])
def test_container_io_manager_concurrency_tracking(client, servicer, concurrency):
    dummy_container_args = api_pb2.ContainerArguments(
        function_id="fu-123", function_def=api_pb2.Function(target_concurrent_inputs=concurrency)
    )
    from modal._utils.async_utils import synchronizer

    io_manager = ContainerIOManager(dummy_container_args, client)
    _io_manager = synchronizer._translate_in(io_manager)

    async def _func(x):
        await asyncio.sleep(x)

    fin_func = FinalizedFunction(
        _func, is_async=True, is_generator=False, supported_output_formats=[api_pb2.DATA_FORMAT_PICKLE]
    )

    total_inputs = 5
    servicer.container_inputs = _get_inputs(((42,), {}), n=total_inputs)
    active_inputs: list[IOContext] = []
    active_input_ids = set()
    processed_inputs = 0
    triggered_assertions = []
    peak_inputs = 0
    for io_context in io_manager.run_inputs_outputs(
        finalized_functions={"": fin_func},
    ):
        assert len(io_context.input_ids) == 1  # no batching in this test
        assert _io_manager.current_input_id == io_context.input_ids[0]
        active_inputs += [io_context]
        peak_inputs = max(peak_inputs, len(active_inputs))
        active_input_ids |= set(io_context.input_ids)
        processed_inputs += len(io_context.input_ids)

        while active_inputs and (len(active_inputs) == concurrency or processed_inputs == total_inputs):
            input_to_process = active_inputs.pop(0)
            send_failure = processed_inputs % 2 == 1
            # return values for inputs
            with io_manager.handle_input_exception(input_to_process, time.time()):
                try:
                    # can't raise assertions in here, since they are caught and forwarded as input exceptions
                    assert set(_io_manager.current_inputs.keys()) == set(active_input_ids)
                except AssertionError as assertion:
                    triggered_assertions.append(assertion)
                    raise

                active_input_ids -= set(input_to_process.input_ids)

                if send_failure:
                    # trigger some errors
                    raise Exception("Blah")
                else:
                    # and some successes
                    io_manager.push_outputs(input_to_process, started_at=0.0, output_data=[None])
    assert not triggered_assertions


def test_container_io_manager_drops_duplicate_input_delivery(client, servicer):
    dummy_container_args = api_pb2.ContainerArguments(
        function_id="fu-123", function_def=api_pb2.Function(target_concurrent_inputs=2)
    )
    from modal._utils.async_utils import synchronizer

    io_manager = ContainerIOManager(dummy_container_args, client)
    _io_manager = synchronizer._translate_in(io_manager)

    async def _func(x):
        await asyncio.sleep(x)

    fin_func = FinalizedFunction(
        _func, is_async=True, is_generator=False, supported_output_formats=[api_pb2.DATA_FORMAT_PICKLE]
    )

    duplicate_input_id = "in-xyz0"
    servicer.container_inputs = _get_inputs(((42,), {}), n=4)
    servicer.container_inputs[1].inputs[0].input_id = duplicate_input_id  # duplicate of a running input
    servicer.container_inputs[2].inputs[0].input_id = duplicate_input_id  # retry of the running input
    servicer.container_inputs[2].inputs[0].retry_count = 1
    servicer.container_inputs[3].inputs[0].input_id = duplicate_input_id  # redelivery after completion
    yielded: list[IOContext] = []

    for io_context in io_manager.run_inputs_outputs(finalized_functions={"": fin_func}):
        yielded.append(io_context)
        if len(yielded) == 2:
            # The same-id same-retry-count duplicate was dropped and its slot freed, while the
            # same-id delivery with a new retry count is a genuine retry and runs.
            assert yielded[0].input_ids == (duplicate_input_id,)
            assert yielded[0].retry_counts == (0,)
            assert yielded[1].input_ids == (duplicate_input_id,)
            assert yielded[1].retry_counts == (1,)
            io_manager.push_outputs(yielded[0], started_at=0.0, output_data=[None])
            # The predecessor's exit must not evict the retry's tracking entry (cancel routing).
            assert _io_manager.current_inputs == {duplicate_input_id: yielded[1]}
            io_manager.push_outputs(yielded[1], started_at=0.0, output_data=[None])
            assert duplicate_input_id not in _io_manager.current_inputs
        elif len(yielded) == 3:
            # Once the first copy completed, a redelivery of the same input id runs again.
            assert io_context.input_ids == (duplicate_input_id,)
            assert io_context.retry_counts == (0,)
            io_manager.push_outputs(yielded[2], started_at=0.0, output_data=[None])
            # A repeated exit for an already-exited context must not release its slot twice.
            active_after = _io_manager._input_slots.active
            io_manager.exit_context(yielded[2])
            assert _io_manager._input_slots.active == active_after

    assert len(yielded) == 3
    assert not _io_manager.current_inputs


@pytest.mark.asyncio
async def test_input_slots():
    slots = InputSlots(10)

    release1 = asyncio.Event()
    release2 = asyncio.Event()

    async def acquire_and_wait(cm, release_event, acquired_event):
        await cm.acquire()
        acquired_event.set()
        await release_event.wait()
        cm.release()

    acquired1 = [asyncio.Event() for _ in range(4)]
    acquired2 = [asyncio.Event() for _ in range(4)]
    tasks1 = asyncio.gather(*[acquire_and_wait(slots, release1, e) for e in acquired1])
    tasks2 = asyncio.gather(*[acquire_and_wait(slots, release2, e) for e in acquired2])
    await asyncio.gather(*[e.wait() for e in acquired1 + acquired2])

    slots.set_value(1)
    assert slots.value == 1
    assert slots.active == 8

    release1.set()
    await tasks1
    assert slots.active == 4

    slots.set_value(2)
    assert slots.active == 4

    slots.set_value(10)
    release2.set()
    await tasks2
    assert slots.active == 0

    await slots.close()
    assert slots.active == 10
    assert slots.value == 10


@skip_github_non_linux
def test_max_concurrency(servicer, deployed_support_function_definitions):
    n_inputs = 5

    ret = _run_container_auto(
        servicer,
        "get_input_concurrency",
        deployed_support_function_definitions,
        inputs=_get_inputs(((0.1,), {}), n=n_inputs),
    )

    outputs = [deserialize(item.result.data, ret.client) for item in ret.items]
    assert n_inputs in outputs


@skip_github_non_linux
def test_set_local_input_concurrency(servicer, deployed_support_function_definitions):
    n_inputs = 6

    now = time.time()
    ret = _run_container_auto(
        servicer,
        "set_input_concurrency",
        deployed_support_function_definitions,
        inputs=_get_inputs(((now,), {}), n=n_inputs),
    )

    outputs = [deserialize(item.result.data, ret.client) for item in ret.items]
    # With local concurrency set to 3 and a 0.2s sleep per input, the 6 inputs run in
    # two batches of 3: the second batch finishes ~0.2s after the first. Normalize
    # against the earliest finish so the assertion checks this relative spacing rather
    # than absolute latency, which includes variable container startup and input
    # dispatch overhead and is the source of flakiness.
    baseline = min(outputs)
    normalized = sorted(o - baseline for o in outputs)
    first_batch, second_batch = normalized[:3], normalized[3:]
    assert first_batch == pytest.approx([0.0] * 3, abs=0.1)
    assert all(0.1 <= t <= 0.5 for t in second_batch), normalized


@skip_github_non_linux
def test_sandbox_infers_app(servicer):
    _run_container(servicer, "test.supports.sandbox", "spawn_sandbox")
    assert servicer.sandbox_app_id == "ap-1"


@skip_github_non_linux
def test_deserialization_error_returns_exception(servicer, client, deployed_support_function_definitions):
    inputs = [
        api_pb2.FunctionGetInputsResponse(
            inputs=[
                api_pb2.FunctionGetInputsItem(
                    input_id="in-xyz0",
                    function_call_id="fc-123",
                    input=api_pb2.FunctionInput(
                        args=b"\x80\x04\x95(\x00\x00\x00\x00\x00\x00\x00\x8c\x17",
                        data_format=api_pb2.DATA_FORMAT_PICKLE,
                        method_name="",
                    ),
                ),
            ]
        ),
        *_get_inputs(((2,), {})),
    ]
    ret = _run_container_auto(
        servicer,
        "square",
        deployed_support_function_definitions,
        inputs=inputs,
    )
    assert len(ret.items) == 2
    assert ret.items[0].result.status == api_pb2.GenericResult.GENERIC_STATUS_FAILURE
    assert "DeserializationError" in ret.items[0].result.exception

    assert ret.items[1].result.status == api_pb2.GenericResult.GENERIC_STATUS_SUCCESS
    assert int(deserialize(ret.items[1].result.data, ret.client)) == 4


@skip_github_non_linux
@pytest.mark.parametrize("data_format", [api_pb2.DATA_FORMAT_CBOR, api_pb2.DATA_FORMAT_PICKLE])
def test_mirrored_input_payload_simple_function(servicer, data_format, deployed_support_function_definitions):
    # Construct a single CBOR-encoded input to call test.supports.functions.square(2) -> 4
    cbor_args = serialize_data_format(
        ((2,), {}),
        data_format,
    )
    inputs = [
        api_pb2.FunctionGetInputsResponse(
            inputs=[
                api_pb2.FunctionGetInputsItem(
                    input_id="in-cbor0",
                    function_call_id="fc-cbor",
                    input=api_pb2.FunctionInput(
                        args=cbor_args,
                        data_format=data_format,
                        method_name="",
                    ),
                )
            ]
        ),
        api_pb2.FunctionGetInputsResponse(inputs=[api_pb2.FunctionGetInputsItem(kill_switch=True)]),
    ]

    ret = _run_container_auto(
        servicer,
        "square",
        deployed_support_function_definitions,
        inputs=inputs,
    )

    assert len(ret.items) == 1
    item = ret.items[0]
    assert item.result.status == api_pb2.GenericResult.GENERIC_STATUS_SUCCESS
    assert item.data_format == data_format  # output format should match input format
    value = deserialize_data_format(item.result.data, item.data_format, ret.client)
    assert int(value) == 4


@skip_github_non_linux
@pytest.mark.parametrize("data_format", [api_pb2.DATA_FORMAT_CBOR, api_pb2.DATA_FORMAT_PICKLE])
def test_mirrored_input_payload_simple_cls_method(servicer, data_format, deployed_support_function_definitions):
    cbor_args = serialize_data_format(((2,), {}), data_format)
    inputs = [
        api_pb2.FunctionGetInputsResponse(
            inputs=[
                api_pb2.FunctionGetInputsItem(
                    input_id="in-cbor0",
                    function_call_id="fc-cbor",
                    input=api_pb2.FunctionInput(
                        args=cbor_args,
                        data_format=data_format,
                        method_name="square",
                    ),
                )
            ]
        ),
        api_pb2.FunctionGetInputsResponse(inputs=[api_pb2.FunctionGetInputsItem(kill_switch=True)]),
    ]

    ret = _run_container_auto(
        servicer,
        "SimpleCls.*",
        deployed_support_function_definitions,
        inputs=inputs,
    )

    assert len(ret.items) == 1
    item = ret.items[0]
    assert item.result.status == api_pb2.GenericResult.GENERIC_STATUS_SUCCESS
    assert item.data_format == data_format
    value = deserialize_data_format(item.result.data, item.data_format, ret.client)
    assert int(value) == 4


@skip_github_non_linux
def test_pickle_input_forced_cbor_output_simple_cls_method(servicer, deployed_support_function_definitions):
    inputs = _get_inputs(args=((2,), {}), method_name="square")

    ret = _run_container_auto(
        servicer,
        "SimpleCbor.*",
        deployed_support_function_definitions,
        inputs=inputs,
    )

    assert len(ret.items) == 1
    item = ret.items[0]
    assert item.result.status == api_pb2.GenericResult.GENERIC_STATUS_SUCCESS
    assert item.data_format == api_pb2.DATA_FORMAT_CBOR
    value = deserialize_data_format(item.result.data, item.data_format, ret.client)
    assert int(value) == 4


@skip_github_non_linux
def test_cbor_limited_output_simple_function(servicer, deployed_support_function_definitions):
    # send input as pickle, but function definition limits the output to cbor
    serialized_input = serialize_data_format(((2,), {}), api_pb2.DATA_FORMAT_PICKLE)
    inputs = [
        api_pb2.FunctionGetInputsResponse(
            inputs=[
                api_pb2.FunctionGetInputsItem(
                    input_id="in-cbor0",
                    function_call_id="fc-cbor",
                    input=api_pb2.FunctionInput(args=serialized_input, data_format=api_pb2.DATA_FORMAT_PICKLE),
                )
            ]
        ),
        api_pb2.FunctionGetInputsResponse(inputs=[api_pb2.FunctionGetInputsItem(kill_switch=True)]),
    ]

    ret = _run_container_auto(
        servicer,
        "square_restrict_output",
        deployed_support_function_definitions,
        inputs=inputs,
    )

    # We can use cbor input with our function, but still get Pickle output
    assert len(ret.items) == 1
    item = ret.items[0]
    assert item.result.status == api_pb2.GenericResult.GENERIC_STATUS_SUCCESS
    assert item.data_format == api_pb2.DATA_FORMAT_CBOR  # expect cbor output
    value = deserialize_data_format(item.result.data, item.data_format, ret.client)
    assert int(value) == 4


@skip_github_non_linux
def test_cbor_incompatible_output(servicer, deployed_support_function_definitions):
    serialized_input = serialize_data_format(((2,), {}), api_pb2.DATA_FORMAT_PICKLE)
    inputs = [
        api_pb2.FunctionGetInputsResponse(
            inputs=[
                api_pb2.FunctionGetInputsItem(
                    input_id="in-cbor0",
                    function_call_id="fc-cbor",
                    input=api_pb2.FunctionInput(args=serialized_input, data_format=api_pb2.DATA_FORMAT_PICKLE),
                )
            ]
        ),
        api_pb2.FunctionGetInputsResponse(inputs=[api_pb2.FunctionGetInputsItem(kill_switch=True)]),
    ]

    ret = _run_container_auto(
        servicer,
        "cbor_incompatible_output",
        deployed_support_function_definitions,
        inputs=inputs,
    )

    # We can use cbor input with our function, but still get Pickle output
    assert len(ret.items) == 1
    item = ret.items[0]
    assert item.result.status == api_pb2.GenericResult.GENERIC_STATUS_FAILURE
    assert item.data_format == api_pb2.DATA_FORMAT_CBOR  # expect cbor output
    assert "SerializationError" in item.result.exception
    assert "CBOR payload serialization failed: cannot encode type" in item.result.exception
    assert "modal.queue.Queue" in item.result.exception
    assert item.result.data == b""


@skip_github_non_linux
def test_allow_pickle_false_function_accepts_cbor(servicer, deployed_support_function_definitions):
    ret = _run_container_auto(
        servicer,
        "square_allow_pickle_false",
        deployed_support_function_definitions,
        inputs=_get_inputs(((3,), {}), data_format=api_pb2.DATA_FORMAT_CBOR),
    )
    assert len(ret.items) == 1
    item = ret.items[0]
    assert item.result.status == api_pb2.GenericResult.GENERIC_STATUS_SUCCESS
    assert item.data_format == api_pb2.DATA_FORMAT_CBOR
    assert deserialize_data_format(item.result.data, item.data_format, ret.client) == 9


@skip_github_non_linux
def test_allow_pickle_false_function_rejects_pickle(servicer, deployed_support_function_definitions):
    ret = _run_container_auto(
        servicer,
        "square_allow_pickle_false",
        deployed_support_function_definitions,
        inputs=_get_inputs(((3,), {}), data_format=api_pb2.DATA_FORMAT_PICKLE),
    )
    assert len(ret.items) == 1
    item = ret.items[0]
    assert item.result.status == api_pb2.GenericResult.GENERIC_STATUS_FAILURE
    assert "allow_pickle=False" in item.result.exception
    assert "DATA_FORMAT_PICKLE" in item.result.exception
    # The failure is reported without a pickled exception
    assert item.data_format == api_pb2.DATA_FORMAT_CBOR
    assert item.result.data == b""


@skip_github_non_linux
@pytest.mark.parametrize("env_value", [None, "1"])
def test_allow_pickle_false_function_calls_are_pickle_free(
    servicer, deployed_support_function_definitions, monkeypatch, env_value
):
    # The Function's code can't unpickle data, even if the container's environment (e.g. a Secret) turns pickle
    # back on, since the worker's `MODAL_ALLOW_PICKLE=0` takes precedence
    if env_value is None:
        monkeypatch.delenv("MODAL_ALLOW_PICKLE", raising=False)
    else:
        monkeypatch.setenv("MODAL_ALLOW_PICKLE", env_value)
    ret = _run_container_auto(
        servicer,
        "dict_get_allow_pickle_false",
        deployed_support_function_definitions,
        inputs=_get_inputs(((3,), {}), data_format=api_pb2.DATA_FORMAT_CBOR),
    )
    result = deserialize_data_format(ret.items[0].result.data, api_pb2.DATA_FORMAT_CBOR, None)
    assert "Dict.get" in result
    assert "allow_pickle" in result


@skip_github_non_linux
@pytest.mark.parametrize(
    "allow_pickle,supported_input_formats",
    [
        # Accepting only CBOR inputs doesn't stop the Function's own code from using pickle
        (None, [api_pb2.DATA_FORMAT_CBOR]),
        (True, [api_pb2.DATA_FORMAT_CBOR]),
        # `allow_pickle=False` does, whatever the input formats
        (False, [api_pb2.DATA_FORMAT_CBOR]),
        (False, [api_pb2.DATA_FORMAT_PICKLE, api_pb2.DATA_FORMAT_CBOR]),
    ],
)
def test_function_calls_follow_allow_pickle(servicer, monkeypatch, allow_pickle, supported_input_formats):
    monkeypatch.delenv("MODAL_ALLOW_PICKLE", raising=False)
    ret = _run_container(
        servicer,
        "test.supports.functions",
        "dict_get",
        inputs=_get_inputs(((3,), {}), data_format=api_pb2.DATA_FORMAT_CBOR),
        supported_input_formats=supported_input_formats,
        supported_output_formats=[api_pb2.DATA_FORMAT_CBOR],
        allow_pickle=allow_pickle,
    )
    result = deserialize_data_format(ret.items[0].result.data, api_pb2.DATA_FORMAT_CBOR, None)
    if allow_pickle is False:
        assert "Dict.get" in result
        assert "allow_pickle" in result
    else:
        assert result == "fetched"


@skip_github_non_linux
def test_regular_function_calls_can_pickle(servicer, deployed_support_function_definitions, monkeypatch):
    monkeypatch.delenv("MODAL_ALLOW_PICKLE", raising=False)
    ret = _run_container_auto(servicer, "dict_get", deployed_support_function_definitions)
    assert _unwrap_scalar(ret) == "fetched"


@skip_github_non_linux
def test_allow_pickle_false_function_exception_is_not_pickled(servicer, deployed_support_function_definitions):
    ret = _run_container_auto(
        servicer,
        "raise_allow_pickle_false",
        deployed_support_function_definitions,
        inputs=_get_inputs(((3,), {}), data_format=api_pb2.DATA_FORMAT_CBOR),
    )
    assert len(ret.items) == 1
    item = ret.items[0]
    assert item.result.status == api_pb2.GenericResult.GENERIC_STATUS_FAILURE
    assert "bad value 3" in item.result.exception
    assert item.data_format == api_pb2.DATA_FORMAT_CBOR
    assert item.result.data == b""
    assert item.result.serialized_tb == b""


@skip_github_non_linux
def test_allow_pickle_false_function_accepts_empty_args(servicer, deployed_support_function_definitions):
    # Scheduled runs send inputs with no arguments and no data format
    inputs = [
        api_pb2.FunctionGetInputsResponse(
            inputs=[
                api_pb2.FunctionGetInputsItem(
                    input_id="in-scheduled",
                    function_call_id="fc-scheduled",
                    input=api_pb2.FunctionInput(),
                )
            ]
        ),
        api_pb2.FunctionGetInputsResponse(inputs=[api_pb2.FunctionGetInputsItem(kill_switch=True)]),
    ]
    ret = _run_container_auto(
        servicer,
        "no_args_allow_pickle_false",
        deployed_support_function_definitions,
        inputs=inputs,
    )
    assert len(ret.items) == 1
    item = ret.items[0]
    assert item.result.status == api_pb2.GenericResult.GENERIC_STATUS_SUCCESS
    assert item.data_format == api_pb2.DATA_FORMAT_CBOR
    assert deserialize_data_format(item.result.data, item.data_format, ret.client) == 123


@skip_github_non_linux
@pytest.mark.parametrize(
    "data_format,expected_status",
    [
        (api_pb2.DATA_FORMAT_CBOR, api_pb2.GenericResult.GENERIC_STATUS_SUCCESS),
        (api_pb2.DATA_FORMAT_PICKLE, api_pb2.GenericResult.GENERIC_STATUS_FAILURE),
    ],
)
def test_allow_pickle_false_cls_method_input_formats(
    servicer, deployed_support_function_definitions, data_format, expected_status
):
    ret = _run_container_auto(
        servicer,
        "NoPicklePayloadsCls.*",
        deployed_support_function_definitions,
        inputs=_get_inputs(((5,), {}), method_name="square", data_format=data_format),
    )
    assert len(ret.items) == 1
    item = ret.items[0]
    assert item.result.status == expected_status
    assert item.data_format == api_pb2.DATA_FORMAT_CBOR
    if expected_status == api_pb2.GenericResult.GENERIC_STATUS_SUCCESS:
        assert deserialize_data_format(item.result.data, item.data_format, ret.client) == 25
    else:
        assert "allow_pickle=False" in item.result.exception
        assert item.result.data == b""


@skip_github_non_linux
def test_allow_pickle_false_cls_calls_are_pickle_free(servicer, deployed_support_function_definitions, monkeypatch):
    monkeypatch.delenv("MODAL_ALLOW_PICKLE", raising=False)
    ret = _run_container_auto(
        servicer,
        "NoPicklePayloadsCls.*",
        deployed_support_function_definitions,
        inputs=_get_inputs(((3,), {}), method_name="dict_get", data_format=api_pb2.DATA_FORMAT_CBOR),
    )
    result = deserialize_data_format(ret.items[0].result.data, api_pb2.DATA_FORMAT_CBOR, None)
    assert "Dict.get" in result
    assert "allow_pickle" in result


@skip_github_non_linux
def test_allow_pickle_false_cls_proto_params(servicer, deployed_support_function_definitions):
    ret = _run_container_auto(
        servicer,
        "NoPicklePayloadsParamCls.*",
        deployed_support_function_definitions,
        inputs=_get_inputs(((4,), {}), method_name="mul", data_format=api_pb2.DATA_FORMAT_CBOR),
        serialized_params=serialize_proto_params({"p": 3}),
    )
    assert len(ret.items) == 1
    item = ret.items[0]
    assert item.result.status == api_pb2.GenericResult.GENERIC_STATUS_SUCCESS
    assert deserialize_data_format(item.result.data, item.data_format, ret.client) == 12


@skip_github_non_linux
def test_allow_pickle_false_cls_rejects_pickled_params(servicer, deployed_support_function_definitions):
    # Pickled parameters fail to decode as proto, and are not unpickled as a fallback
    ret = _run_container_auto(
        servicer,
        "NoPicklePayloadsParamCls.*",
        deployed_support_function_definitions,
        inputs=_get_inputs(((4,), {}), method_name="mul", data_format=api_pb2.DATA_FORMAT_CBOR),
        serialized_params=serialize(((), {"p": 3})),
    )
    assert ret.items == []
    assert servicer.task_result.status == api_pb2.GenericResult.GENERIC_STATUS_FAILURE
    assert "DecodeError" in servicer.task_result.exception


@skip_github_non_linux
def test_cls_self_doesnt_call_bind(servicer, credentials):
    # first populate app objects, so they can be fetched by AppGetObjects
    deploy_app_externally(servicer, credentials, "test.supports.user_code_import_samples.cls")
    app_layout = servicer.app_get_layout("ap-1")

    with servicer.intercept() as ctx:
        ret = _run_container(
            servicer,
            "test.supports.user_code_import_samples.cls",
            "C.*",
            is_class=True,
            inputs=_get_inputs(args=((3,), {}), method_name="calls_f_remote"),
            app_layout=app_layout,
        )
        assert _unwrap_scalar(ret) == 9  # implies successful container run (.remote will use dummy servicer function)

        # Using self should never have to call function bind params, since the object
        # is already specified and the instance servicer function should already be
        # hydrated:
        assert not ctx.get_requests("FunctionBindParams")


@skip_github_non_linux
@pytest.mark.usefixtures("server_url_env")
def test_container_app_zero_matching(servicer, tmp_path):
    with _run_container_process(
        servicer,
        tmp_path,
        "test.supports.function_without_app",
        "f",
        inputs=[("", (10,), {})],
    ) as p:
        assert p.wait() == 0

    assert servicer.container_outputs[0].outputs[0].result == api_pb2.GenericResult(
        status=api_pb2.GenericResult.GENERIC_STATUS_SUCCESS, data=serialize_data_format(123, api_pb2.DATA_FORMAT_PICKLE)
    )


@skip_github_non_linux
def test_container_app_one_matching(servicer, deployed_support_function_definitions):
    _run_container_auto(servicer, "check_container_app", deployed_support_function_definitions)


@skip_github_non_linux
def test_no_event_loop(servicer, deployed_support_function_definitions):
    ret = _run_container_auto(servicer, "get_running_loop", deployed_support_function_definitions)
    exc = _unwrap_exception(ret)
    assert isinstance(exc, RuntimeError)
    assert repr(exc) == "RuntimeError('no running event loop')"


@skip_github_non_linux
def test_is_main_thread_sync(servicer, deployed_support_function_definitions):
    ret = _run_container_auto(servicer, "is_main_thread_sync", deployed_support_function_definitions)
    assert _unwrap_scalar(ret) is True


@skip_github_non_linux
def test_is_main_thread_async(servicer, deployed_support_function_definitions):
    ret = _run_container_auto(servicer, "is_main_thread_async", deployed_support_function_definitions)
    assert _unwrap_scalar(ret) is True


@skip_github_non_linux
def test_import_thread_is_main_thread(servicer, deployed_support_function_definitions):
    ret = _run_container_auto(servicer, "import_thread_is_main_thread", deployed_support_function_definitions)
    assert _unwrap_scalar(ret) is True


@skip_github_non_linux
def test_custom_exception(servicer, capsys, deployed_support_function_definitions):
    ret = _run_container_auto(servicer, "raises_custom_exception", deployed_support_function_definitions)
    exc = _unwrap_exception(ret)
    assert isinstance(exc, Exception)
    assert repr(exc) == "CustomException('Failure!')"


@skip_github_non_linux
def test_batch_sync_function_mixed_input_data_formats(servicer, deployed_support_function_definitions):
    """Test that batch mode correctly handles different serialization formats per input item."""
    # Create inputs with different data formats
    args_list: list[tuple[tuple, dict]] = [
        ((("a",),), {}),
        ((("b",),), {}),
        ((("c",),), {}),
    ]
    data_formats = [
        api_pb2.DATA_FORMAT_PICKLE,
        api_pb2.DATA_FORMAT_CBOR,
        api_pb2.DATA_FORMAT_PICKLE,
    ]
    expected_outputs = [
        ("tuple",),
        [
            "list",
        ],
        ("tuple",),
    ]
    inputs = _get_inputs_batched_with_formats(args_list, data_formats, batch_max_size=4)

    ret = _run_container_auto(
        servicer,
        "batch_function_cbor_tester",
        deployed_support_function_definitions,
        inputs=inputs,
    )
    assert len(ret.items) == len(expected_outputs)
    # Check that each output has the correct data format and value
    for i, (item, expected_output, expected_data_format) in enumerate(zip(ret.items, expected_outputs, data_formats)):
        assert item.result.status == api_pb2.GenericResult.GENERIC_STATUS_SUCCESS
        assert item.data_format == expected_data_format
        value = deserialize_data_format(item.result.data, item.data_format, ret.client)
        assert value == expected_output, f"Item {i}: expected {expected_output}, got {value}"


@skip_github_non_linux
def test_batch_sync_function_mixed_input_data_formats_exceptions(servicer, deployed_support_function_definitions):
    """Test that batch mode correctly handles different serialization formats per input item."""
    # Create inputs with different data formats
    args_list: list[tuple[tuple, dict]] = [
        ((("a",),), {}),
        ((("b",),), {}),
        ((("error",),), {}),
    ]
    data_formats = [
        api_pb2.DATA_FORMAT_PICKLE,
        api_pb2.DATA_FORMAT_CBOR,
        api_pb2.DATA_FORMAT_PICKLE,
    ]
    inputs = _get_inputs_batched_with_formats(args_list, data_formats, batch_max_size=4)

    ret = _run_container_auto(
        servicer,
        "batch_function_cbor_tester",
        deployed_support_function_definitions,
        inputs=inputs,
    )
    assert len(ret.items) == 3
    # Check that each output has the correct data format and value
    for item, expected_data_format in zip(ret.items, data_formats):
        assert item.result.status == api_pb2.GenericResult.GENERIC_STATUS_FAILURE
        assert item.data_format == expected_data_format

        if expected_data_format == api_pb2.DATA_FORMAT_PICKLE:
            # Deserialize using the correct format and verify the result
            value = deserialize_data_format(item.result.data, item.data_format, ret.client)
            assert isinstance(value, Exception)
            assert item.result.serialized_tb
            assert item.result.tb_line_cache
            assert item.result.exception == "Exception('custom error!')"
        else:
            # cbor will not add pickled metadata about the exception
            assert item.result.serialized_tb == b""
            assert item.result.data == b""
            assert item.result.tb_line_cache == b""
            assert item.result.exception == "Exception('custom error!')"


@skip_github_non_linux
def test_custom_name(servicer, deployed_support_function_definitions):
    ret = _run_container_auto(servicer, "custom_name", deployed_support_function_definitions)
    assert _unwrap_scalar(ret) == 42**2


@skip_github_non_linux
@skip_bazel("container entrypoint subprocess hangs in Bazel sandbox")
@pytest.mark.usefixtures("server_url_env")
def test_server_container_entry_lifecycle(servicer, tmp_path):
    """
    End-to-end server lifecycle using deployed metadata and a subprocess container.

    Deploy happens in an isolated process; container entrypoint runs in a separate
    subprocess using the deployed function definition and app layout. Server tasks
    leave Flash registration and deregistration to the worker-side HTTP relay.
    """
    deployed_server_support_definitions = isolated_deploy("test.supports.functions", "server_app")

    container_process = _run_container_process_auto(
        servicer,
        tmp_path,
        "ServerWithEnter",
        deployed_server_support_definitions,
        inputs=[],  # No method inputs - just an HTTP Server
    )
    stdout, stderr = _communicate_or_dump_stacks(container_process, timeout=3)
    assert container_process.returncode == 0, f"Container failed: {stderr.decode()}"

    # TODO(claudia): refactor to use servicer.intercept()

    expected_events = "enter,enter_post_snapshot"
    assert f"[server_lifecycle_events:{expected_events}]" in stdout.decode(), f"stdout: {stdout.decode()}"
    assert "[server_is_local:False]" in stdout.decode(), f"stdout: {stdout.decode()}"

    assert servicer.container_server_lifecycle_ready_count == 1
    assert servicer.flash_rpc_calls == []


@skip_github_non_linux
@skip_bazel("container entrypoint subprocess hangs in Bazel sandbox")
@pytest.mark.timeout(10)
@pytest.mark.usefixtures("server_url_env")
def test_server_isolated_deploy_isolated_container(servicer, credentials, tmp_path):
    # deploy_app_externally + _run_container_process
    deploy_app_externally(servicer, credentials, "test.supports.functions", "server_app", capture_output=False)
    http_config = api_pb2.HTTPConfig(port=8002, proxy_regions=["us-east"], startup_timeout=30, exit_grace_period=0)
    container_process = _run_container_process(
        servicer,
        tmp_path,
        "test.supports.functions",
        "ServerWithEnter",
        inputs=[],
        is_server=True,
        http_config=http_config,
    )
    stdout, stderr = _communicate_or_dump_stacks(container_process, timeout=5)
    assert container_process.returncode == 0, f"Container failed: {stderr.decode()}"
    expected_events = "enter,enter_post_snapshot"
    assert f"[server_lifecycle_events:{expected_events}]" in stdout.decode(), f"stdout: {stdout.decode()}"


@skip_github_non_linux
@skip_bazel("container entrypoint subprocess hangs in Bazel sandbox")
@pytest.mark.timeout(10)
@pytest.mark.usefixtures("server_url_env")
def test_serialized_server_isolated_deploy_isolated_container(servicer, credentials, tmp_path):
    # deploy_app_externally + _run_container_process
    deploy_app_externally(servicer, credentials, "test.supports.functions", "server_app", capture_output=False)
    http_config = api_pb2.HTTPConfig(port=8002, proxy_regions=["us-east"], startup_timeout=30, exit_grace_period=0)
    container_process = _run_container_process(
        servicer,
        tmp_path,
        "test.supports.functions",
        "SerializedServerWithEnter",
        inputs=[],
        is_server=True,
        http_config=http_config,
    )
    stdout, stderr = _communicate_or_dump_stacks(container_process, timeout=5)
    assert container_process.returncode == 0, f"Container failed: {stderr.decode()}"
    expected_events = "enter,enter_post_snapshot"
    assert f"[server_lifecycle_events:{expected_events}]" in stdout.decode(), f"stdout: {stdout.decode()}"


@skip_github_non_linux
@skip_bazel("container entrypoint subprocess hangs in Bazel sandbox")
@pytest.mark.usefixtures("server_url_env")
def test_server_lifecycle_signals_correctly_registered(servicer, tmp_path):
    """
    Test that verifies signals are disabled BEFORE Server exit functions run.

    This confirms the complete order of lifecycle operations:
    """
    deployed_server_support_definitions = isolated_deploy("test.supports.functions", "server_app")

    container_process = _run_container_process_auto(
        servicer,
        tmp_path,
        "ServerWithExitSignals",
        deployed_server_support_definitions,
        inputs=[],  # No method inputs - just an HTTP Server
    )
    stdout, stderr = _communicate_or_dump_stacks(container_process, timeout=5)
    assert container_process.returncode == 0, f"Container failed: {stderr.decode()}"

    expected_events = "enter,enter_post_snapshot,exit_signals_disabled"
    assert f"[server_signal_events:{expected_events}]" in stdout.decode(), f"stdout: {stdout.decode()}"
