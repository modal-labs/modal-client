# Copyright Modal Labs 2026
import pickle
import pytest

import modal
import modal._serialization
from modal import App, Dict, Function, Queue
from modal._serialization import deserialize_data_format, deserialize_proto_params, serialize_data_format
from modal.exception import (
    DeprecationError,
    DeserializationError,
    FunctionCallError,
    InvalidError,
    RemoteError,
    SerializationError,
)
from modal.runner import deploy_app
from modal_proto import api_pb2


@pytest.fixture
def allow_pickle_off(monkeypatch):
    monkeypatch.setenv("MODAL_ALLOW_PICKLE", "0")


def _deploy_square_function(client):
    app = App("allow-pickle-false-app", include_source=False)

    @app.function(serialized=True)
    def square(x):
        return x * x

    deploy_app(app, client=client)
    return square


def _submitted_input_formats(ctx) -> list[int]:
    formats = []
    for request in ctx.get_requests("FunctionMap"):
        formats += [item.input.data_format for item in request.pipelined_inputs]
    for request in ctx.get_requests("FunctionPutInputs"):
        formats += [item.input.data_format for item in request.inputs]
    return formats


def test_remote_sends_cbor_and_decodes_cbor_result(client, servicer, allow_pickle_off):
    square = _deploy_square_function(client)

    with servicer.intercept() as ctx:
        assert square.remote(7) == 49

    assert _submitted_input_formats(ctx) == [api_pb2.DATA_FORMAT_CBOR]
    (request,) = ctx.get_requests("FunctionMap")
    assert deserialize_data_format(request.pipelined_inputs[0].input.args, api_pb2.DATA_FORMAT_CBOR, client) == [
        [7],
        {},
    ]


def test_spawn_sends_cbor(client, servicer, allow_pickle_off):
    square = _deploy_square_function(client)

    with servicer.intercept() as ctx:
        assert square.spawn(3).get() == 9

    assert _submitted_input_formats(ctx) == [api_pb2.DATA_FORMAT_CBOR]


def test_map_sends_cbor(client, servicer, allow_pickle_off):
    square = _deploy_square_function(client)

    with servicer.intercept() as ctx:
        assert sorted(square.map([1, 2, 3])) == [1, 4, 9]

    formats = _submitted_input_formats(ctx)
    assert len(formats) == 3
    assert set(formats) == {api_pb2.DATA_FORMAT_CBOR}


def test_allow_pickle_off_takes_precedence_over_payload_format(client, servicer, allow_pickle_off, monkeypatch):
    monkeypatch.setenv("MODAL_PAYLOAD_FORMAT", "pickle")
    square = _deploy_square_function(client)

    with servicer.intercept() as ctx:
        assert square.remote(7) == 49

    assert _submitted_input_formats(ctx) == [api_pb2.DATA_FORMAT_CBOR]


def test_payload_format_is_deprecated(client, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_PAYLOAD_FORMAT", "cbor")
    square = _deploy_square_function(client)

    with servicer.intercept() as ctx:
        with pytest.warns(DeprecationError, match="MODAL_PAYLOAD_FORMAT .*`allow_pickle` setting"):
            assert square.remote(7) == 49

    # The setting still selects CBOR while it's deprecated
    assert _submitted_input_formats(ctx) == [api_pb2.DATA_FORMAT_CBOR]


def test_restrict_output_is_deprecated():
    app = App("restrict-output", include_source=False)

    with pytest.warns(DeprecationError, match="_experimental_restrict_output.*allow_pickle=False"):

        @app.function(serialized=True, _experimental_restrict_output=True)
        def f(x): ...

    with pytest.warns(DeprecationError, match="_experimental_restrict_output.*allow_pickle=False"):

        @app.cls(serialized=True, _experimental_restrict_output=True)
        class C:
            @modal.method()
            def f(self, x): ...


def test_allow_pickle_default_sends_pickle(client, servicer):
    square = _deploy_square_function(client)

    with servicer.intercept() as ctx:
        assert square.remote(7) == 49

    assert _submitted_input_formats(ctx) == [api_pb2.DATA_FORMAT_PICKLE]


@pytest.mark.parametrize(
    "supported_input_formats",
    [[], [api_pb2.DATA_FORMAT_PICKLE]],
    ids=["unspecified", "pickle-only"],
)
def test_function_without_cbor_input_raises(client, servicer, allow_pickle_off, supported_input_formats):
    _deploy_square_function(client)
    f = Function.from_name("allow-pickle-false-app", "square", client=client)

    with servicer.intercept() as ctx:
        ctx.add_response(
            "FunctionGet",
            api_pb2.FunctionGetResponse(
                function_id="fu-pickle-only",
                handle_metadata=api_pb2.FunctionHandleMetadata(
                    function_name="square",
                    function_type=api_pb2.Function.FUNCTION_TYPE_FUNCTION,
                    supported_input_formats=supported_input_formats,
                ),
                function=api_pb2.FunctionData(
                    ranked_functions=[api_pb2.FunctionData.RankedFunction(rank=1, function=api_pb2.Function())]
                ),
            ),
        )
        with pytest.raises(InvalidError, match="can't accept inputs without pickle"):
            f.remote(7)

    assert _submitted_input_formats(ctx) == []


def test_unencodable_argument_raises(client, servicer, allow_pickle_off):
    square = _deploy_square_function(client)

    class Custom:
        pass

    with pytest.raises(SerializationError, match="CBOR payload serialization failed"):
        square.remote(Custom())


def test_remote_exception_is_not_unpickled(client, servicer, allow_pickle_off):
    square = _deploy_square_function(client)

    @servicer.function_body
    def failing(x):
        raise ValueError("boom")

    with pytest.raises(FunctionCallError) as exc_info:
        square.remote(1)

    exc = exc_info.value
    assert exc.exception_repr == "ValueError('boom')"
    assert "ValueError: boom" in exc.remote_traceback
    assert "boom" in str(exc)


def test_function_call_error_from_spawn_get(client, servicer, allow_pickle_off):
    square = _deploy_square_function(client)

    @servicer.function_body
    def failing(x):
        raise KeyError("missing")

    function_call = square.spawn(1)
    with pytest.raises(FunctionCallError) as exc_info:
        function_call.get()

    assert exc_info.value.exception_repr == "KeyError('missing')"
    assert "KeyError: 'missing'" in exc_info.value.remote_traceback


def test_function_call_error_survives_pickling():
    exc = FunctionCallError("ValueError('boom')", "Traceback ...")

    restored = pickle.loads(pickle.dumps(exc))

    assert isinstance(restored, FunctionCallError)
    assert restored.exception_repr == "ValueError('boom')"
    assert restored.remote_traceback == "Traceback ..."
    assert str(restored) == str(exc)


def _output_response(
    result: api_pb2.GenericResult, data_format: "api_pb2.DataFormat.ValueType"
) -> api_pb2.FunctionGetOutputsResponse:
    return api_pb2.FunctionGetOutputsResponse(
        outputs=[api_pb2.FunctionGetOutputsItem(input_id="in-x", idx=0, result=result, data_format=data_format)]
    )


@pytest.mark.parametrize(
    "data_format",
    [api_pb2.DATA_FORMAT_PICKLE, api_pb2.DATA_FORMAT_UNSPECIFIED],
    ids=["pickle", "unspecified"],
)
def test_pickled_failure_data_is_ignored(client, servicer, allow_pickle_off, data_format):
    square = _deploy_square_function(client)
    failure = api_pb2.GenericResult(
        status=api_pb2.GenericResult.GENERIC_STATUS_FAILURE,
        exception="ValueError('boom')",
        # Not a valid pickle: unpickling it would surface a deserialization error instead of RemoteError
        data=b"not a pickle",
    )

    with servicer.intercept() as ctx:
        ctx.add_response("FunctionGetOutputs", _output_response(failure, data_format))
        with pytest.raises(FunctionCallError, match="boom") as exc_info:
            square.remote(1)

    assert exc_info.value.exception_repr == "ValueError('boom')"


def test_container_startup_exception_raises_function_call_error(client, servicer, allow_pickle_off):
    square = _deploy_square_function(client)
    # User code raised while the container started (e.g. in `@enter`), which failed the pending input
    failure = api_pb2.GenericResult(
        status=api_pb2.GenericResult.GENERIC_STATUS_FAILURE,
        exception="RuntimeError('enter failed')",
        traceback="Traceback (most recent call last):\nRuntimeError: enter failed\n",
        data=b"not a pickle",
        propagation_reason="failure on runner ta-123",
    )

    with servicer.intercept() as ctx:
        ctx.add_response("FunctionGetOutputs", _output_response(failure, api_pb2.DATA_FORMAT_UNSPECIFIED))
        with pytest.raises(FunctionCallError, match="enter failed") as exc_info:
            square.remote(1)

    assert exc_info.value.exception_repr == "RuntimeError('enter failed')"
    assert exc_info.value.remote_traceback == failure.traceback


def test_container_crash_raises_remote_error(client, servicer, allow_pickle_off):
    square = _deploy_square_function(client)
    # A container that crashed without user code raising, which failed the pending input
    failure = api_pb2.GenericResult(
        status=api_pb2.GenericResult.GENERIC_STATUS_FAILURE,
        exception="RuntimeError('startup failed')",
        propagation_reason="failure on runner ta-123",
    )

    with servicer.intercept() as ctx:
        ctx.add_response("FunctionGetOutputs", _output_response(failure, api_pb2.DATA_FORMAT_UNSPECIFIED))
        with pytest.raises(RemoteError, match="startup failed") as exc_info:
            square.remote(1)

    # FunctionCallError subclasses RemoteError, so check the exact type
    assert type(exc_info.value) is RemoteError


def test_pickled_result_raises(client, servicer, allow_pickle_off):
    square = _deploy_square_function(client)
    success = api_pb2.GenericResult(
        status=api_pb2.GenericResult.GENERIC_STATUS_SUCCESS,
        data=serialize_data_format(49, api_pb2.DATA_FORMAT_PICKLE),
    )

    with servicer.intercept() as ctx:
        ctx.add_response("FunctionGetOutputs", _output_response(success, api_pb2.DATA_FORMAT_PICKLE))
        with pytest.raises(DeserializationError, match="allow_pickle"):
            square.remote(7)


def test_function_call_from_id_with_pickled_result_raises(client, servicer, monkeypatch):
    square = _deploy_square_function(client)
    # Spawned with pickle allowed, so the input and its result are pickled
    function_call = square.spawn(7)

    monkeypatch.setenv("MODAL_ALLOW_PICKLE", "0")
    with pytest.raises(DeserializationError, match="allow_pickle"):
        modal.FunctionCall.from_id(function_call.object_id, client=client).get()


def test_generator_items_are_cbor(client, servicer, allow_pickle_off):
    app = App("allow-pickle-false-gen-app", include_source=False)

    @app.function(serialized=True)
    def gen(n):
        yield from range(n)

    deploy_app(app, client=client)

    @servicer.function_body
    def body(n):
        yield from range(n)

    with servicer.intercept() as ctx:
        assert list(gen.remote_gen(3)) == [0, 1, 2]

    assert _submitted_input_formats(ctx) == [api_pb2.DATA_FORMAT_CBOR]


def test_cls_with_modal_parameters_sends_cbor(client, servicer, allow_pickle_off):
    app = App("allow-pickle-false-cls-app", include_source=False)

    @app.cls(serialized=True)
    class C:
        x: int = modal.parameter()

        @modal.method()
        def f(self, y):
            return y

    deploy_app(app, client=client)

    with servicer.intercept() as ctx:
        assert C(x=1).f.remote(5) == 25  # type: ignore[call-arg]  # The test servicer squares the argument

    assert _submitted_input_formats(ctx) == [api_pb2.DATA_FORMAT_CBOR]


def test_cls_constructor_args_are_not_pickled(client, servicer, allow_pickle_off, monkeypatch):
    def fail_dump(self, obj):
        raise AssertionError("constructor arguments must not be pickled")

    monkeypatch.setattr(modal._serialization.ClsConstructorPickler, "dump", fail_dump)
    app = App("allow-pickle-false-cls-app", include_source=False)

    @app.cls(serialized=True)
    class C:
        x: int = modal.parameter()

        @modal.method()
        def f(self, y):
            return y

    deploy_app(app, client=client)

    assert C(x=1).f.remote(5) == 25  # type: ignore[call-arg]


def _deploy_class_without_parameters(client):
    app = App("allow-pickle-false-cls-app", include_source=False)

    @app.cls(serialized=True)
    class NoParams:
        @modal.method()
        def f(self, y):
            return y

    deploy_app(app, client=client)
    return NoParams


@pytest.mark.parametrize(
    "configure",
    [
        lambda cls: cls.with_options(cpu=2),
        lambda cls: cls.with_concurrency(max_inputs=2),
        lambda cls: cls.with_batching(max_batch_size=2, wait_ms=10),
    ],
)
@pytest.mark.parametrize("allow_pickle", [True, False])
def test_cls_without_parameters_binds_options(client, servicer, monkeypatch, configure, allow_pickle):
    monkeypatch.setenv("MODAL_ALLOW_PICKLE", "1" if allow_pickle else "0")
    NoParams = _deploy_class_without_parameters(client)

    with servicer.intercept() as ctx:
        assert configure(NoParams)().f.remote(5) == 25  # type: ignore

    (bind_request,) = ctx.get_requests("FunctionBindParams")
    if allow_pickle:
        assert bind_request.serialized_params == pickle.dumps(((), {}), protocol=4)
    else:
        # The server binds empty parameters to the same variant as pickled empty args/kwargs
        assert bind_request.serialized_params == b""
        assert _submitted_input_formats(ctx) == [api_pb2.DATA_FORMAT_CBOR]


def test_cls_without_parameters_rejects_constructor_arguments(client, servicer, allow_pickle_off):
    NoParams = _deploy_class_without_parameters(client)

    with servicer.intercept() as ctx:
        with pytest.raises(InvalidError, match="no `modal.parameter\\(\\)` fields"):
            NoParams(1).f.remote(5)  # type: ignore

    assert ctx.get_requests("FunctionBindParams") == []
    assert _submitted_input_formats(ctx) == []


_DICT_OPERATIONS = {
    "Dict.get": lambda d: d.get("k"),
    "Dict.pop": lambda d: d.pop("k"),
    "Dict.keys": lambda d: list(d.keys()),
    "Dict.values": lambda d: list(d.values()),
    "Dict.items": lambda d: list(d.items()),
    "Dict.get ": lambda d: d["k"],  # __getitem__
    "Dict.pop ": lambda d: d.__delitem__("k"),  # __delitem__
}


@pytest.mark.parametrize("operation", list(_DICT_OPERATIONS), ids=lambda op: op.strip())
def test_dict_value_operations_raise(client, servicer, monkeypatch, operation):
    with Dict.ephemeral(client=client) as d:
        d["k"] = 1  # Set up a value before blocking pickle
        monkeypatch.setenv("MODAL_ALLOW_PICKLE", "0")
        with servicer.intercept() as ctx:
            with pytest.raises(InvalidError, match=f"`{operation.strip()}` returns pickled data"):
                _DICT_OPERATIONS[operation](d)
        # No request carrying keys or values was sent
        assert [call[0] for call in ctx.calls if call[0].startswith("Dict")] == []


_QUEUE_OPERATIONS = {
    "Queue.get": lambda q: q.get(block=False),
    "Queue.get_many": lambda q: q.get_many(2, block=False),
    "Queue.iterate": lambda q: list(q.iterate()),
}


@pytest.mark.parametrize("operation", list(_QUEUE_OPERATIONS))
def test_queue_value_operations_raise(client, servicer, monkeypatch, operation):
    with Queue.ephemeral(client=client) as q:
        q.put(1)
        monkeypatch.setenv("MODAL_ALLOW_PICKLE", "0")
        with servicer.intercept() as ctx:
            with pytest.raises(InvalidError, match=f"`{operation}` returns pickled data"):
                _QUEUE_OPERATIONS[operation](q)
        # Nothing was sent, so Queue.get didn't remove the item
        assert [call[0] for call in ctx.calls if call[0].startswith("Queue")] == []
        monkeypatch.delenv("MODAL_ALLOW_PICKLE")
        assert q.len() == 1


def test_dict_and_queue_operations_that_store_or_look_up_values_work(client, servicer, monkeypatch):
    with Dict.ephemeral(client=client) as d, Queue.ephemeral(client=client) as q:
        monkeypatch.setenv("MODAL_ALLOW_PICKLE", "0")
        d.put("a", 1)
        d["b"] = 2
        d.update({"c": 3}, d=4)
        assert d.put("a", 5, skip_if_exists=True) is False
        assert d.contains("a")
        assert "b" in d
        assert not d.contains("missing")
        assert d.len() == 4
        q.put(1)
        q.put_many([2, 3])
        assert q.len() == 3

        # The stored values are readable by a process that allows pickle
        monkeypatch.delenv("MODAL_ALLOW_PICKLE")
        assert dict(d.items()) == {"a": 1, "b": 2, "c": 3, "d": 4}
        assert [q.get() for _ in range(3)] == [1, 2, 3]


def test_dict_and_queue_operations_without_values_work(client, servicer, allow_pickle_off):
    with Dict.ephemeral(client=client) as d:
        assert d.len() == 0
        d.clear()
    with Queue.ephemeral(client=client) as q:
        assert q.len() == 0
        q.clear()


def test_allow_pickle_false_function_formats(client, servicer):
    app = App("allow-pickle-false-def-app", include_source=False)

    @app.function(serialized=True, allow_pickle=False)
    def f(x): ...

    deploy_app(app, client=client)
    f_metadata = f._get_metadata()
    assert list(f_metadata.supported_input_formats) == [api_pb2.DATA_FORMAT_CBOR]
    assert list(f_metadata.supported_output_formats) == [api_pb2.DATA_FORMAT_CBOR]


def _sync_generator(x):
    yield x


async def _async_generator(x):
    yield x


def _not_a_generator(x):
    return x


@pytest.mark.parametrize(
    "func, is_generator",
    [(_sync_generator, None), (_async_generator, None), (_not_a_generator, True)],
    ids=["sync", "async", "explicit"],
)
def test_allow_pickle_false_function_rejects_generators(func, is_generator):
    app = App("allow-pickle-false-gen-def-app", include_source=False)

    with pytest.raises(InvalidError, match=r"Generator function .* doesn't support `allow_pickle=False`"):
        app.function(serialized=True, allow_pickle=False, is_generator=is_generator)(func)


def test_allow_pickle_false_function_rejects_batched():
    app = App("allow-pickle-false-batched-app", include_source=False)

    def batched_f(xs: list[int]) -> list[int]:
        return xs

    with pytest.raises(InvalidError, match=r"Batched function .* doesn't support `allow_pickle=False`"):
        app.function(serialized=True, allow_pickle=False)(modal.batched(max_batch_size=2, wait_ms=10)(batched_f))


def test_allow_pickle_false_function_rejects_with_batching(client, servicer):
    app = App("allow-pickle-false-with-batching-app", include_source=False)

    @app.function(serialized=True, allow_pickle=False)
    def no_pickle(x): ...

    @app.function(serialized=True)
    def default(x): ...

    deploy_app(app, client=client)
    with pytest.raises(InvalidError, match=r"`allow_pickle=False` don't support `with_batching`"):
        no_pickle.with_batching(max_batch_size=2, wait_ms=10).hydrate(client)
    default.with_batching(max_batch_size=2, wait_ms=10).hydrate(client)


def test_allow_pickle_is_recorded_on_the_function_definition(client, servicer):
    app = App("allow-pickle-def-app", include_source=False)

    @app.function(serialized=True, allow_pickle=False)
    def no_pickle(x): ...

    @app.function(serialized=True)
    def default(x): ...

    @app.function(serialized=True, gpu=["A10G", "T4"], allow_pickle=False)
    def no_pickle_gpu_fallback(x): ...

    deploy_app(app, client=client)
    no_pickle_def = servicer.app_functions[no_pickle.object_id]
    assert no_pickle_def.HasField("allow_pickle") and not no_pickle_def.allow_pickle
    # Functions that allow pickle leave it unset
    assert not servicer.app_functions[default.object_id].HasField("allow_pickle")
    # Each GPU fallback carries its own copy of the Function
    gpu_fallback_data = servicer.app_functions[no_pickle_gpu_fallback.object_id]
    assert len(gpu_fallback_data.ranked_functions) == 2
    for ranked_function in gpu_fallback_data.ranked_functions:
        assert ranked_function.function.HasField("allow_pickle") and not ranked_function.function.allow_pickle


@pytest.mark.parametrize(
    "web_decorator",
    [
        modal.fastapi_endpoint(),
        modal.asgi_app(),
        modal.wsgi_app(),
        modal.web_server(8000),
    ],
    ids=["fastapi_endpoint", "asgi_app", "wsgi_app", "web_server"],
)
def test_allow_pickle_false_function_rejects_web_endpoints(web_decorator):
    app = App("allow-pickle-false-web-app", include_source=False)

    def web():
        return {}

    with pytest.raises(InvalidError, match=r"Web function .* doesn't support `allow_pickle=False`"):
        app.function(serialized=True, allow_pickle=False)(web_decorator(web))


def test_default_caller_sends_cbor_to_allow_pickle_false_function(client, servicer):
    app = App("allow-pickle-false-def-app", include_source=False)

    @app.function(serialized=True, allow_pickle=False)
    def square(x):
        return x * x

    deploy_app(app, client=client)

    # The caller doesn't turn off the `allow_pickle` setting, but CBOR is the only format the Function accepts
    with servicer.intercept() as ctx:
        assert square.remote(4) == 16

    assert _submitted_input_formats(ctx) == [api_pb2.DATA_FORMAT_CBOR]


def test_function_call_error_without_caller_setting(client, servicer):
    app = App("allow-pickle-false-error-app", include_source=False)

    @app.function(serialized=True, allow_pickle=False)
    def square(x):
        return x * x

    deploy_app(app, client=client)

    class QuotaError(Exception):
        pass

    @servicer.function_body
    def failing(x):
        raise QuotaError("over quota")

    # The caller doesn't turn off the `allow_pickle` setting, but the CBOR-only Function never sends a pickled exception
    with pytest.raises(FunctionCallError) as exc_info:
        square.remote(1)

    assert exc_info.value.exception_repr == "QuotaError('over quota')"
    assert "over quota" in exc_info.value.remote_traceback


def _deploy_allow_pickle_false_classes(client):
    app = App("allow-pickle-false-cls-def-app", include_source=False)

    @app.cls(serialized=True, allow_pickle=False)
    class NoParams:
        @modal.method()
        def f(self, x):
            return x

    @app.cls(serialized=True, allow_pickle=False)
    class WithParams:
        p: int = modal.parameter()

        @modal.method()
        def f(self, x):
            return x

    deploy_app(app, client=client)
    return NoParams, WithParams


def test_allow_pickle_false_cls_formats(client, servicer):
    NoParams, WithParams = _deploy_allow_pickle_false_classes(client)

    service_function = NoParams._get_class_service_function()
    metadata = service_function._get_metadata()
    assert list(metadata.method_handle_metadata["f"].supported_input_formats) == [api_pb2.DATA_FORMAT_CBOR]
    assert list(metadata.method_handle_metadata["f"].supported_output_formats) == [api_pb2.DATA_FORMAT_CBOR]

    # Classes without parameters still use the proto format, with an empty schema
    no_params_info = metadata.class_parameter_info
    assert no_params_info.format == api_pb2.ClassParameterInfo.PARAM_SERIALIZATION_FORMAT_PROTO
    assert list(no_params_info.schema) == []

    with_params_info = WithParams._get_class_service_function()._get_metadata().class_parameter_info
    assert with_params_info.format == api_pb2.ClassParameterInfo.PARAM_SERIALIZATION_FORMAT_PROTO
    assert [spec.name for spec in with_params_info.schema] == ["p"]

    service_function_def = servicer.app_functions[service_function.object_id]
    assert service_function_def.HasField("allow_pickle") and not service_function_def.allow_pickle


def test_allow_pickle_false_cls_rejects_web_methods():
    app = App("allow-pickle-false-cls-web-app", include_source=False)

    class WithWeb:
        @modal.method()
        def f(self, x):
            return x

        @modal.fastapi_endpoint()
        def web(self):
            return {}

    with pytest.raises(InvalidError, match=r"has web methods \(web\)"):
        app.cls(serialized=True, allow_pickle=False)(WithWeb)


def test_allow_pickle_false_cls_rejects_generator_methods():
    app = App("allow-pickle-false-cls-gen-app", include_source=False)

    class WithGenerators:
        @modal.method()
        def f(self, x):
            return x

        @modal.method()
        def sync_gen(self, x):
            yield x

        @modal.method()
        async def async_gen(self, x):
            yield x

        @modal.method(is_generator=True)
        def explicit_gen(self, x):
            return x

    with pytest.raises(InvalidError, match=r"has generator methods \(sync_gen, async_gen, explicit_gen\)"):
        app.cls(serialized=True, allow_pickle=False)(WithGenerators)


def test_allow_pickle_false_cls_rejects_batched_methods():
    app = App("allow-pickle-false-cls-batched-app", include_source=False)

    class WithBatched:
        @modal.batched(max_batch_size=2, wait_ms=10)
        def f(self, xs: list[int]) -> list[int]:
            return xs

    with pytest.raises(InvalidError, match=r"has a batched method, which doesn't support `allow_pickle=False`"):
        app.cls(serialized=True, allow_pickle=False)(WithBatched)


def test_allow_pickle_false_cls_rejects_with_batching(client, servicer):
    NoParams, _ = _deploy_allow_pickle_false_classes(client)

    with pytest.raises(InvalidError, match=r"`allow_pickle=False` don't support `with_batching`"):
        NoParams.with_batching(max_batch_size=2, wait_ms=10)().f.remote(3)  # type: ignore


def test_allow_pickle_false_cls_without_methods(client, servicer):
    app = App("allow-pickle-false-cls-no-methods-app", include_source=False)

    @app.cls(serialized=True, allow_pickle=False)
    class NoMethods:
        @modal.enter()
        def setup(self):
            pass

    deploy_app(app, client=client)
    service_function_def = servicer.app_functions[NoMethods._get_class_service_function().object_id]  # type: ignore[attr-defined]
    assert service_function_def.HasField("allow_pickle") and not service_function_def.allow_pickle


@pytest.mark.parametrize("caller_allow_pickle_off", [False, True])
def test_allow_pickle_false_cls_method_captured_before_app_run(client, servicer, monkeypatch, caller_allow_pickle_off):
    if caller_allow_pickle_off:
        monkeypatch.setenv("MODAL_ALLOW_PICKLE", "0")
    app = App("allow-pickle-false-cls-early-bound-app", include_source=False)

    @app.cls(serialized=True, allow_pickle=False)
    class NoParams:
        @modal.method()
        def f(self, x):
            return x**2

    # The method is bound before the App is running
    method = NoParams.with_options(cpu=2)().f  # type: ignore
    with app.run(client=client):
        with servicer.intercept() as ctx:
            assert method.remote(3) == 9  # The test servicer squares the argument

    # The empty parameters are proto-encoded, not pickled
    (bind_params,) = ctx.get_requests("FunctionBindParams")
    assert bind_params.serialized_params == b""
    assert _submitted_input_formats(ctx) == [api_pb2.DATA_FORMAT_CBOR]


@pytest.mark.parametrize("caller_allow_pickle_off", [False, True])
def test_allow_pickle_false_cls_without_params_uses_base_function(
    client, servicer, monkeypatch, caller_allow_pickle_off
):
    if caller_allow_pickle_off:
        monkeypatch.setenv("MODAL_ALLOW_PICKLE", "0")
    NoParams, _ = _deploy_allow_pickle_false_classes(client)

    with servicer.intercept() as ctx:
        assert NoParams().f.remote(3) == 9  # The test servicer squares the argument

    assert ctx.get_requests("FunctionBindParams") == []
    (function_map,) = ctx.get_requests("FunctionMap")
    assert function_map.function_id == NoParams._get_class_service_function().object_id
    assert _submitted_input_formats(ctx) == [api_pb2.DATA_FORMAT_CBOR]


@pytest.mark.parametrize("caller_allow_pickle_off", [False, True])
def test_allow_pickle_false_cls_without_params_with_options(client, servicer, monkeypatch, caller_allow_pickle_off):
    if caller_allow_pickle_off:
        monkeypatch.setenv("MODAL_ALLOW_PICKLE", "0")
    NoParams, _ = _deploy_allow_pickle_false_classes(client)

    with servicer.intercept() as ctx:
        assert NoParams.with_options(cpu=2)().f.remote(3) == 9  # type: ignore

    # The empty parameters are proto-encoded, not pickled
    (bind_params,) = ctx.get_requests("FunctionBindParams")
    assert bind_params.serialized_params == b""
    assert _submitted_input_formats(ctx) == [api_pb2.DATA_FORMAT_CBOR]


def test_allow_pickle_false_cls_with_params(client, servicer):
    _, WithParams = _deploy_allow_pickle_false_classes(client)

    with servicer.intercept() as ctx:
        assert WithParams(p=2).f.remote(3) == 9  # type: ignore[call-arg]

    (bind_params,) = ctx.get_requests("FunctionBindParams")
    assert deserialize_proto_params(bind_params.serialized_params) == {"p": 2}
    assert _submitted_input_formats(ctx) == [api_pb2.DATA_FORMAT_CBOR]
