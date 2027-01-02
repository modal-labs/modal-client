# Copyright Modal Labs 2022
import asyncio
import dataclasses
import inspect
import logging
import os
import pytest
import threading
import time
import typing
import warnings
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import jwt
from grpclib import GRPCError, Status

import modal
from modal import App, Image, Proxy, asgi_app, batched, fastapi_endpoint
from modal._function_variants import _FunctionOptionsInfo, _list_function_variants
from modal._functions import MAX_INTERNAL_FAILURE_COUNT
from modal._partial_function import MAX_MAX_BATCH_SIZE
from modal._serialization import deserialize, serialize, serialize_data_format
from modal._utils.async_utils import synchronize_api, synchronizer
from modal._vendor import cloudpickle
from modal.client import Client
from modal.cloud_bucket_mount import CloudBucketMount
from modal.exception import (
    DeprecationError,
    ExecutionError,
    FunctionTimeoutError,
    InternalFailure,
    InvalidError,
    NotFoundError,
    RemoteError,
    SerializationError,
)
from modal.functions import Function, FunctionCall
from modal.runner import deploy_app
from modal.types import CloudBucketMountInfo, FunctionInfo, VolumeMountInfo
from modal_proto import api_pb2
from test.conftest import GrpcErrorAndCount, MockClientServicer, servicer_factory
from test.helpers import deploy_app_externally

app = App(include_source=False)


@app.function()
def foo(p, q):
    return p + q + 11  # not actually used in test (servicer returns sum of square of all args)


@app.function()
async def async_foo(p, q):
    return p + q + 12


def dummy():
    pass  # not actually used in test (servicer returns sum of square of all args)


def plain_function_for_volume_test():
    """Plain function (not decorated) for testing volume mounts."""
    return "test"


@app.function(routing_region="us-east")
def input_plane_func():
    return "DEADBEEF"


@app.function(routing_region="us-east", retries=modal.Retries(max_retries=1))
def input_plane_failing_func_with_retry():
    raise ValueError()


@app.function(
    routing_region="us-east",
    retries=modal.Retries(max_retries=1, initial_delay=0, backoff_coefficient=1.0),
)
def input_plane_func_with_immediate_retry():
    raise ValueError()


# Set the timeout and sleep to more than the outputs_timeout_override of the
# "long running" test_remote_input_plane() test case.
@app.function(timeout=2, routing_region="us-east")
def input_plane_func_long_running():
    time.sleep(2)
    return "DEADBEEF"


def test_run_function(client, servicer):
    assert len(servicer.cleared_function_calls) == 0
    with app.run(client=client):
        assert foo.remote(2, 4) == 20
        assert len(servicer.cleared_function_calls) == 1


@pytest.mark.asyncio
async def test_flash_auth_token_is_cached(client, servicer):
    token = jwt.encode(
        {"exp": int(time.time()) + 300},
        "your-super-flexible-and-long-shared-secret-key",
        algorithm="HS256",
    )
    calls = 0

    async def get_flash_auth_token(self, stream):
        nonlocal calls
        await stream.recv_message()
        calls += 1
        await stream.send_message(api_pb2.FunctionGetFlashAuthTokenResponse(token=token))

    with servicer.intercept() as ctx:
        ctx.set_responder("FunctionGetFlashAuthToken", get_flash_auth_token)
        async with app.run(client=client):
            assert await foo._get_flash_auth_token.aio() == token
            assert await foo._get_flash_auth_token.aio() == token

    assert calls == 1


@pytest.mark.asyncio
async def test_flash_auth_token_refetched_on_rehydrate(client, servicer):
    seen_function_ids = []

    async def get_flash_auth_token(self, stream):
        req = await stream.recv_message()
        seen_function_ids.append(req.function_id)
        token = jwt.encode(
            {"exp": int(time.time()) + 300, "sub": req.function_id},
            "your-super-flexible-and-long-shared-secret-key",
            algorithm="HS256",
        )
        await stream.send_message(api_pb2.FunctionGetFlashAuthTokenResponse(token=token))

    with servicer.intercept() as ctx:
        ctx.set_responder("FunctionGetFlashAuthToken", get_flash_auth_token)
        async with app.run(client=client):
            first_id = foo.object_id
            await foo._get_flash_auth_token.aio()
        async with app.run(client=client):
            second_id = foo.object_id
            await foo._get_flash_auth_token.aio()

    assert first_id != second_id
    assert seen_function_ids == [first_id, second_id]


def test_function_with_options(client, servicer):
    unhydrated_volume = modal.Volume.from_name("some_volume", create_if_missing=True)
    unhydrated_secret = modal.Secret.from_dict({"foo": "bar"})
    optioned = foo.with_options(
        cpu=8,
        memory=2048,
        max_containers=10,
        buffer_containers=2,
        volumes={"/vol": unhydrated_volume},
        secrets=[unhydrated_secret],
        region="us-east-1",
        cloud="aws",
        routing_region="us-east",
    )
    assert optioned is not foo

    with servicer.intercept() as ctx, app.run(client=client):
        assert len(ctx.get_requests("FunctionBindParams")) == 0

        assert optioned.remote(2, 4) == 20

        (bind_req,) = ctx.get_requests("FunctionBindParams")
        assert bind_req.function_id == foo.object_id
        assert bind_req.function_options.resources.milli_cpu == 8000
        assert bind_req.function_options.resources.memory_mb == 2048
        assert bind_req.function_options.concurrency_limit == 10
        assert bind_req.function_options.buffer_containers == 2
        assert bind_req.function_options.replace_volume_mounts
        assert bind_req.function_options.volume_mounts[0].mount_path == "/vol"
        assert bind_req.function_options.volume_mounts[0].volume_id == unhydrated_volume.object_id
        assert bind_req.function_options.replace_secret_ids
        assert bind_req.function_options.secret_ids == [unhydrated_secret.object_id]
        assert bind_req.function_options.scheduler_placement.regions == ["us-east-1"]
        assert bind_req.function_options.cloud_provider_str == "aws"
        assert bind_req.function_options.routing_region == "us-east"

        assert foo.remote(2, 4) == 20
        assert optioned.remote(2, 4) == 20
        assert len(ctx.get_requests("FunctionBindParams")) == 1


def test_function_multiple_with_options_calls(client, servicer):
    optioned = foo.with_options(cpu=4, max_containers=5).with_options(memory=2048, max_containers=10)

    with servicer.intercept() as ctx, app.run(client=client):
        assert optioned.remote(2, 4) == 20

        (bind_req,) = ctx.get_requests("FunctionBindParams")
        assert bind_req.function_id == foo.object_id
        assert bind_req.function_options.resources.milli_cpu == 4000
        assert bind_req.function_options.resources.memory_mb == 2048
        assert bind_req.function_options.concurrency_limit == 10


def test_function_multiple_dynamic_config_methods(client, servicer):
    optioned = (
        foo.with_options(max_containers=1)
        .with_batching(max_batch_size=10, wait_ms=20)
        .with_concurrency(max_inputs=100, target_inputs=50)
    )

    with servicer.intercept() as ctx, app.run(client=client):
        assert optioned.remote(2, 4) == 20

        (bind_req,) = ctx.get_requests("FunctionBindParams")
        assert bind_req.function_id == foo.object_id
        assert bind_req.function_options.concurrency_limit == 1
        assert bind_req.function_options.batch_max_size == 10
        assert bind_req.function_options.batch_linger_ms == 20
        assert bind_req.function_options.max_concurrent_inputs == 100
        assert bind_req.function_options.target_concurrent_inputs == 50


def test_function_dynamic_config_bind_params_cached(client, servicer):
    optioned_1 = foo.with_options(cpu=4)
    optioned_2 = foo.with_options(cpu=4)

    with servicer.intercept() as ctx, app.run(client=client):
        assert optioned_1.remote(2, 4) == 20
        assert optioned_2.remote(2, 4) == 20

        assert len(ctx.get_requests("FunctionBindParams")) == 1


def test_function_dynamic_config_bind_params_cache_key_includes_options(client, servicer):
    optioned_1 = foo.with_options(cpu=4)
    optioned_2 = foo.with_options(cpu=8)

    with servicer.intercept() as ctx, app.run(client=client):
        assert optioned_1.remote(2, 4) == 20
        assert optioned_2.remote(2, 4) == 20

        bind_reqs = ctx.get_requests("FunctionBindParams")
        assert len(bind_reqs) == 2
        assert bind_reqs[0].function_options.resources.milli_cpu == 4000
        assert bind_reqs[1].function_options.resources.milli_cpu == 8000


def test_function_dynamic_config_bind_params_cache_cleared_by_rehydration(client, servicer):
    with servicer.intercept() as ctx, app.run(client=client):
        assert foo.with_options(cpu=4).remote(2, 4) == 20
        assert len(ctx.get_requests("FunctionBindParams")) == 1

    with servicer.intercept() as ctx, app.run(client=client):
        assert foo.with_options(cpu=4).remote(2, 4) == 20
        assert len(ctx.get_requests("FunctionBindParams")) == 1


_list_variants = synchronize_api(_list_function_variants)


def test_list_function_variants(client, servicer):
    with app.run(client=client):
        assert _list_variants(client, foo.object_id).variants == []

        foo.with_options(cpu=4, max_containers=10).hydrate()
        foo.with_options(memory=2048, region=["us-east-1", "us-west-2"]).hydrate()

        variants = _list_variants(client, foo.object_id).variants

    # Newest variant first.
    assert [variant.options for variant in variants] == [
        _FunctionOptionsInfo(memory=2048, region=["us-east-1", "us-west-2"]),
        _FunctionOptionsInfo(cpu=4.0, max_containers=10),
    ]
    # Variants of a plain Function are not parameterized
    assert [variant.parameters for variant in variants] == [{}, {}]


def test_list_function_variants_cloud_bucket_mounts(client, servicer):
    with app.run(client=client):
        foo.with_options(
            volumes={"/bucket": CloudBucketMount("my-bucket", key_prefix="logs/", read_only=True)}
        ).hydrate()

        (variant,) = _list_variants(client, foo.object_id).variants

    assert variant.options.cloud_bucket_mounts == {
        "/bucket": CloudBucketMountInfo(bucket_name="my-bucket", bucket_type="s3", read_only=True, key_prefix="logs/")
    }


def test_list_function_variants_dynamic_config(client, servicer):
    with app.run(client=client):
        foo.with_concurrency(max_inputs=100, target_inputs=50).hydrate()
        foo.with_batching(max_batch_size=10, wait_ms=20).hydrate()

        variants = _list_variants(client, foo.object_id).variants

    assert [variant.options for variant in variants] == [
        _FunctionOptionsInfo(max_batch_size=10, wait_ms=20),
        _FunctionOptionsInfo(max_inputs=100, target_inputs=50),
    ]


def test_list_function_variants_paginates(client, servicer):
    servicer.function_variants_page_size = 1

    with servicer.intercept() as ctx, app.run(client=client):
        for cpu in [2, 4, 6]:
            foo.with_options(cpu=cpu).hydrate()

        listing = _list_variants(client, foo.object_id)
        assert len(ctx.get_requests("FunctionListVariants")) == 3

    assert [variant.options.cpu for variant in listing.variants] == [6.0, 4.0, 2.0]
    # Paged listings run newest first, and say so on every page.
    assert not listing.ordered_by_task_count


def test_list_function_variants_busiest_first(client, servicer):
    """A limit asks for the variants running the most containers, busiest first."""
    with app.run(client=client):
        variant_ids = [foo.with_options(cpu=cpu).hydrate().object_id for cpu in [2, 4, 6]]
        servicer.function_variant_task_counts = {variant_ids[0]: 1, variant_ids[1]: 7, variant_ids[2]: 3}

        listing = _list_variants(client, foo.object_id, limit=10)

    assert [variant.function_id for variant in listing.variants] == [variant_ids[1], variant_ids[2], variant_ids[0]]
    assert listing.ordered_by_task_count


def test_list_function_variants_ranked_limit_takes_one_request(client, servicer):
    """A limit small enough to rank is answered in a single response, with no paging."""
    servicer.function_variants_page_size = 1

    with servicer.intercept() as ctx, app.run(client=client):
        for cpu in [2, 4, 6]:
            foo.with_options(cpu=cpu).hydrate()

        listing = _list_variants(client, foo.object_id, limit=2)
        requests = ctx.get_requests("FunctionListVariants")

    assert len(listing.variants) == 2
    assert [request.limit for request in requests] == [2]


def test_list_function_variants_limit_truncates_paged_results(client, servicer, monkeypatch):
    """A limit too large to rank still caps the result, so it means the same thing whichever way
    the variants come back. Lowering the ranking threshold stands in for the hundreds of variants
    it would otherwise take to page past the limit."""
    monkeypatch.setattr("test.conftest.MAX_SORTED_FUNCTION_VARIANTS_LIMIT", 1)
    servicer.function_variants_page_size = 1

    with servicer.intercept() as ctx, app.run(client=client):
        for cpu in [2, 4, 6]:
            foo.with_options(cpu=cpu).hydrate()

        listing = _list_variants(client, foo.object_id, limit=2)
        requests = ctx.get_requests("FunctionListVariants")

    assert len(listing.variants) == 2
    # Two single-variant pages, then truncation rather than a third request for the last variant.
    assert len(requests) == 2
    # Truncating a paged listing does not make it a ranked one.
    assert not listing.ordered_by_task_count


def test_list_function_variants_no_limit_sends_none(client, servicer):
    """Asking for every variant sends no limit, which is what an older client also sends."""
    with servicer.intercept() as ctx, app.run(client=client):
        foo.with_options(cpu=2).hydrate()

        _list_variants(client, foo.object_id)
        (request,) = ctx.get_requests("FunctionListVariants")

    assert request.limit == 0


def test_function_dynamic_config_validation():
    with pytest.raises(InvalidError, match="CPU limit lower than request"):
        foo.with_options(cpu=(2, 1))

    with pytest.raises(InvalidError, match="target_inputs.*max_inputs"):
        foo.with_concurrency(max_inputs=10, target_inputs=11)

    with pytest.raises(InvalidError, match=f"max_batch_size cannot be greater than {MAX_MAX_BATCH_SIZE}"):
        foo.with_batching(max_batch_size=MAX_MAX_BATCH_SIZE + 1, wait_ms=1)


def test_function_callsite_config_from_name_is_lazy(client, servicer):
    deploy_app(app, "my-function-app", client=client)

    with servicer.intercept() as ctx:
        function = Function.from_name("my-function-app", "foo", client=client)
        optioned = (
            function.with_options(cpu=2).with_concurrency(max_inputs=10).with_batching(max_batch_size=4, wait_ms=5)
        )

        assert len(ctx.calls) == 0

        optioned.hydrate()

        (function_get_req,) = ctx.get_requests("FunctionGet")
        assert function_get_req.app_name == "my-function-app"
        assert function_get_req.object_tag == "foo"

        (bind_req,) = ctx.get_requests("FunctionBindParams")
        assert bind_req.function_options.resources.milli_cpu == 2000
        assert bind_req.function_options.max_concurrent_inputs == 10
        assert bind_req.function_options.batch_max_size == 4
        assert bind_req.function_options.batch_linger_ms == 5


def _attempt_await_response(status: "api_pb2.GenericResult.GenericStatus.ValueType"):
    """Helper function to create an AttemptAwaitResponse with a given GenericResult status."""
    return api_pb2.AttemptAwaitResponse(
        output=api_pb2.FunctionGetOutputsItem(result=api_pb2.GenericResult(status=status))
    )


@pytest.mark.parametrize(
    "func, attempt_await_responses, outputs_timeout_override, expectation, attempt_await_count, function_call_count",
    [
        # If the function runs successfully the first time, the client should call the
        # AttemptAwait RPC once and the user's function should be called once.
        pytest.param(input_plane_func, [], None, nullcontext("DEADBEEF"), 1, 1, id="success"),
        # The client should call the AttemptAwait RPC until it receives an AttemptAwaitResponse
        # with an output attribute and then return a successful AttemptAwaitResponse.
        pytest.param(
            input_plane_func,
            [api_pb2.AttemptAwaitResponse()] * 2,
            None,
            nullcontext("DEADBEEF"),
            3,
            1,
            id="no output",
        ),
        # The client should raise a RemoteError if the AttemptAwaitResponse has a GENERIC_STATUS_TERMINATED status.
        pytest.param(
            input_plane_func,
            [_attempt_await_response(api_pb2.GenericResult.GENERIC_STATUS_TERMINATED)],
            None,
            pytest.raises(RemoteError),
            1,
            0,
            id="terminated",
        ),
        # The client should retry up to a MAX_INTERNAL_FAILURE_COUNT number of times when it receives an
        # internal failure status.
        pytest.param(
            input_plane_func,
            [_attempt_await_response(api_pb2.GenericResult.GENERIC_STATUS_INTERNAL_FAILURE)]
            * (MAX_INTERNAL_FAILURE_COUNT - 1),
            None,
            nullcontext("DEADBEEF"),
            MAX_INTERNAL_FAILURE_COUNT,
            1,
            id="internal failure",
        ),
        # The client should raise an InternalFailure if it receives more than MAX_INTERNAL_FAILURE_COUNT
        # internal failure statuses.
        pytest.param(
            input_plane_func,
            [_attempt_await_response(api_pb2.GenericResult.GENERIC_STATUS_INTERNAL_FAILURE)]
            * MAX_INTERNAL_FAILURE_COUNT,
            None,
            pytest.raises(InternalFailure, match=f"^Input failed after {MAX_INTERNAL_FAILURE_COUNT} attempts\\.$"),
            MAX_INTERNAL_FAILURE_COUNT,
            0,
            id="internal failure max",
        ),
        # The attempt count in the final InternalFailure includes attempts retried under the user's retry policy.
        pytest.param(
            input_plane_func_with_immediate_retry,
            [_attempt_await_response(api_pb2.GenericResult.GENERIC_STATUS_FAILURE)]
            + [_attempt_await_response(api_pb2.GenericResult.GENERIC_STATUS_INTERNAL_FAILURE)]
            * MAX_INTERNAL_FAILURE_COUNT,
            None,
            pytest.raises(InternalFailure, match=f"^Input failed after {MAX_INTERNAL_FAILURE_COUNT + 1} attempts\\.$"),
            MAX_INTERNAL_FAILURE_COUNT + 1,
            0,
            id="internal failure max after a user retry",
        ),
        # The client should raise a RemoteError and not retry when it receives a GENERIC_STATUS_UNSPECIFIED status.
        pytest.param(
            input_plane_func,
            [_attempt_await_response(api_pb2.GenericResult.GENERIC_STATUS_UNSPECIFIED)],
            None,
            pytest.raises(RemoteError),
            1,
            0,
            id="unspecified",
        ),
        # The client should raise a RemoteError and not retry when it receives a GENERIC_STATUS_FAILURE status.
        pytest.param(
            input_plane_func,
            [_attempt_await_response(api_pb2.GenericResult.GENERIC_STATUS_FAILURE)],
            None,
            pytest.raises(RemoteError),
            1,
            0,
            id="failure",
        ),
        # The client should raise a FunctionTimeoutError and not retry when it receives a GENERIC_STATUS_TIMEOUT status.
        pytest.param(
            input_plane_func,
            [_attempt_await_response(api_pb2.GenericResult.GENERIC_STATUS_TIMEOUT)],
            None,
            pytest.raises(FunctionTimeoutError),
            1,
            0,
            id="timeout",
        ),
        # The client should raise a RemoteError and not retry when it receives a GENERIC_STATUS_INIT_FAILURE status.
        pytest.param(
            input_plane_func,
            [_attempt_await_response(api_pb2.GenericResult.GENERIC_STATUS_INIT_FAILURE)],
            None,
            pytest.raises(RemoteError),
            1,
            0,
            id="init failure",
        ),
        # The client should raise a RemoteError and not retry when it receives a GENERIC_STATUS_IDLE_TIMEOUT status.
        pytest.param(
            input_plane_func,
            [_attempt_await_response(api_pb2.GenericResult.GENERIC_STATUS_IDLE_TIMEOUT)],
            None,
            pytest.raises(RemoteError),
            1,
            0,
            id="idle timeout",
        ),
        # The client should retry up to user-specified number of retries when the user's function raises an exception.
        pytest.param(
            input_plane_failing_func_with_retry, [], None, pytest.raises(ValueError), 2, 2, id="honor user retry policy"
        ),
        # Internal failure retries shouldn't use up user-specified retries.
        pytest.param(
            input_plane_failing_func_with_retry,
            [_attempt_await_response(api_pb2.GenericResult.GENERIC_STATUS_INTERNAL_FAILURE)]
            * (MAX_INTERNAL_FAILURE_COUNT - 1),
            None,
            pytest.raises(ValueError),
            MAX_INTERNAL_FAILURE_COUNT + 1,
            2,
            id="internal failure does not use up user retries",
        ),
        # The client should retry when the retry policy has an initial delay of 0 seconds.
        pytest.param(
            input_plane_func_with_immediate_retry, [], None, pytest.raises(ValueError), 2, 2, id="immediate retry"
        ),
        # The client should call AttemptAwait multiple times when a function call lasts longer than
        # function_utils.OUTPUTS_TIMEOUT, but the client should not retry the function call itself.
        pytest.param(
            input_plane_func_long_running,
            [],
            1,
            # Currently MockClientServicer returns this string instead of the function return value
            # when the function call takes longer than function_utils.OUTPUTS_TIMEOUT to run.
            nullcontext("DEADBEEF"),
            2,
            1,
            id="long running",
        ),
    ],
)
def test_remote_input_plane(
    client: Client,
    servicer: MockClientServicer,
    monkeypatch: pytest.MonkeyPatch,
    func: Function,
    attempt_await_responses: list[api_pb2.AttemptAwaitResponse],
    outputs_timeout_override: int | None,
    expectation: typing.Any,
    attempt_await_count: int,
    function_call_count: int,
):
    if outputs_timeout_override is not None:
        monkeypatch.setattr(modal._functions, "OUTPUTS_TIMEOUT", outputs_timeout_override)
        monkeypatch.setattr(modal._functions, "ATTEMPT_TIMEOUT_GRACE_PERIOD", 0)

    servicer.attempt_await_responses = attempt_await_responses
    servicer.function_body(func._raw_f_)
    with app.run(client=client), expectation as e:
        assert func.remote() == e
    assert servicer.attempt_await_count == attempt_await_count
    assert servicer.function_call_count == function_call_count


def test_single_input_function_call_uses_single_rpc(client, servicer):
    with app.run(client=client):
        with servicer.intercept() as ctx:
            assert foo.remote(2, 4) == 20
        assert len(ctx.calls) == 2
        (msg1_type, msg1), (msg2_type, msg2) = ctx.calls
        assert msg1_type == "FunctionMap"
        assert msg2_type == "FunctionGetOutputs"


@pytest.mark.asyncio
async def test_call_function_locally(client, servicer):
    assert foo.local(22, 44) == 77  # call it locally
    assert await async_foo.local(22, 44) == 78

    async with app.run(client=client):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert foo.remote(2, 4) == 20
            assert async_foo.remote(2, 4) == 20
        assert await async_foo.remote.aio(2, 4) == 20


@pytest.mark.parametrize("slow_put_inputs", [False, True])
@pytest.mark.timeout(120)
def test_map(client, servicer, slow_put_inputs):
    servicer.slow_put_inputs = slow_put_inputs

    app = App(include_source=False)
    dummy_modal = app.function()(dummy)

    assert len(servicer.cleared_function_calls) == 0
    with app.run(client=client):
        assert list(dummy_modal.map([5, 2], [4, 3])) == [41, 13]
        assert len(servicer.cleared_function_calls) == 1
        assert set(dummy_modal.map([5, 2], [4, 3], order_outputs=False)) == {13, 41}
        assert len(servicer.cleared_function_calls) == 2


@pytest.mark.parametrize("slow_put_inputs", [False, True])
@pytest.mark.timeout(120)
def test_map_input_plane(client, servicer, slow_put_inputs):
    servicer.slow_put_inputs = slow_put_inputs

    app = App(include_source=False)
    dummy_modal = app.function(routing_region="us-east")(dummy)

    assert len(servicer.cleared_function_calls) == 0
    with app.run(client=client):
        assert list(dummy_modal.map([5, 2], [4, 3])) == [41, 13]
        assert set(dummy_modal.map([5, 2], [4, 3], order_outputs=False)) == {13, 41}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call, upload_enabled, regional_outputs, rpcs",
    [
        ("remote", True, False, [["FunctionBlobCreate"], ["BlobGet"]]),
        ("deserialized", True, True, [["FunctionBlobCreate", "FunctionBlobGet"], []]),
        ("error", False, True, [["FunctionBlobGet"], ["BlobCreate"]]),
        ("map", True, False, [["FunctionBlobCreate"], ["BlobGet"]]),
        ("map", True, True, [["FunctionBlobCreate", "FunctionBlobGet"], []]),
        ("map", False, True, [["FunctionBlobGet"], ["BlobCreate"]]),
        ("spawn", True, False, [[], ["BlobCreate", "BlobGet"]]),
    ],
)
async def test_input_plane_function_blobs(
    client, servicer, blob_server, credentials, monkeypatch, call, upload_enabled, regional_outputs, rpcs
):
    servicer.regional_blobs_enabled = upload_enabled
    servicer.max_object_size_bytes = 1
    app = App(include_source=False)
    dummy_modal = app.function(routing_region="us-east")(_pow2)
    async with servicer_factory(blob_server, credentials) as input_plane:
        monkeypatch.setattr(servicer, "client_addr", input_plane.client_addr)  # Advertised in function metadata.
        servicer.use_blob_outputs = input_plane.use_blob_outputs = True
        input_plane.regional_blob_outputs = regional_outputs
        async with app.run.aio(client=client):
            with servicer.intercept() as control_plane_ctx, input_plane.intercept() as input_plane_ctx:
                if call == "map":
                    assert [result async for result in dummy_modal.map.aio([3])] == [9]
                elif call == "spawn":
                    assert await (await dummy_modal.spawn.aio(3)).get.aio() == 9
                elif call == "error":
                    input_plane.function_body(lambda x: 1 / 0)
                    with pytest.raises(ZeroDivisionError):
                        await dummy_modal.remote.aio(3)
                else:
                    function = deserialize(serialize(dummy_modal), client) if call == "deserialized" else dummy_modal
                    assert await function.remote.aio(3) == 9

    names = ["FunctionBlobCreate", "FunctionBlobGet", "BlobCreate", "BlobGet"]
    assert [[n for n in names for _ in c.get_requests(n)] for c in (input_plane_ctx, control_plane_ctx)] == rpcs


def test_nested_map(client):
    app = App(include_source=False)
    dummy_modal = app.function()(dummy)

    with app.run(client=client):
        res1 = dummy_modal.map([1, 2])
        final_results = list(dummy_modal.map(res1))
        assert final_results == [1, 16]


def test_nested_map_input_plane(client):
    app = App(include_source=False)
    dummy_modal = app.function(routing_region="us-east")(dummy)

    with app.run(client=client):
        res1 = dummy_modal.map([1, 2])
        final_results = list(dummy_modal.map(res1))
        assert final_results == [1, 16]


@pytest.mark.parametrize("map_type", ["map", "starmap", "spawn_map"])
def test_exception_in_input_iterator(client, map_type):
    class CustomException(Exception):
        pass

    def input_gen():
        yield 1
        raise CustomException()

    app = App(include_source=False)
    dummy_modal = app.function()(dummy)

    with app.run(client=client):
        with pytest.raises(CustomException):
            if map_type == "map":
                list(dummy_modal.map(input_gen()))
            elif map_type == "starmap":
                list(dummy_modal.starmap(input_gen()))
            elif map_type == "spawn_map":
                dummy_modal.spawn_map(input_gen())


@pytest.mark.parametrize("map_type", ["map", "starmap"])
def test_exception_in_input_iterator_input_plane(client, map_type):
    class CustomException(Exception):
        pass

    def input_gen():
        yield 1
        raise CustomException()

    app = App(include_source=False)
    dummy_modal = app.function(routing_region="us-east")(dummy)

    with app.run(client=client):
        with pytest.raises(CustomException):
            if map_type == "map":
                list(dummy_modal.map(input_gen()))
            elif map_type == "starmap":
                list(dummy_modal.starmap(input_gen()))


@pytest.mark.asyncio
async def test_map_async_generator(client):
    app = App(include_source=False)
    dummy_modal = app.function()(dummy)

    async def gen_num():
        yield 2
        yield 3

    async with app.run(client=client):
        res = [num async for num in dummy_modal.map.aio(gen_num())]
        assert res == [4, 9]


@pytest.mark.asyncio
async def test_map_async_generator_input_plane(client):
    app = App(include_source=False)
    dummy_modal = app.function(routing_region="us-east")(dummy)

    async def gen_num():
        yield 2
        yield 3

    async with app.run(client=client):
        res = [num async for num in dummy_modal.map.aio(gen_num())]
        assert res == [4, 9]


def _pow2(x: int):
    return x**2


async def _get_synchronicity_event_loop_thread_id() -> int:
    return threading.get_ident()


_get_synchronicity_event_loop_thread_id_sync = synchronize_api(_get_synchronicity_event_loop_thread_id)


@pytest.mark.timeout(5)
@pytest.mark.parametrize("routing_region", [None, "us-east"])
def test_map_empty_input(client, routing_region):
    app = App(include_source=False)

    @app.function(serialized=True, routing_region=routing_region)
    def f():
        pass

    with app.run(client=client):
        l = list(f.starmap(() for _ in range(0)))
        print(l)
        assert l == []


def test_map_blocking_iterator_blocking_synchronicity_loop(client):
    # Verify the blocking iterator is consumed off the event loop thread,
    # so that blocking calls in the iterator don't stall the event loop.
    app = App(include_source=False)
    synchronicity_event_loop_thread_id = _get_synchronicity_event_loop_thread_id_sync()  # type: ignore
    iterator_thread_ids = []

    def blocking_iter():
        iterator_thread_ids.append(threading.get_ident())
        yield 1
        iterator_thread_ids.append(threading.get_ident())
        yield 2

    pow2 = app.function()(_pow2)

    with app.run(client=client):
        for _ in pow2.map(blocking_iter()):
            pass

    assert len(iterator_thread_ids) == 2
    assert all(tid != synchronicity_event_loop_thread_id for tid in iterator_thread_ids)


@pytest.mark.asyncio
async def test_map_blocking_iterator_blocking_synchronicity_loop_async(client):
    # Verify the blocking iterator is consumed off the event loop thread,
    # so that blocking calls in the iterator don't stall the event loop.
    app = App(include_source=False)
    synchronicity_event_loop_thread_id = await _get_synchronicity_event_loop_thread_id_sync.aio()  # type: ignore
    iterator_thread_ids = []

    def blocking_iter():
        iterator_thread_ids.append(threading.get_ident())
        yield 1
        iterator_thread_ids.append(threading.get_ident())
        yield 2

    pow2 = app.function()(_pow2)

    async with app.run(client=client):
        async for _ in pow2.map.aio(blocking_iter()):
            pass

    assert len(iterator_thread_ids) == 2
    assert all(tid != synchronicity_event_loop_thread_id for tid in iterator_thread_ids)


_side_effect_count = 0


def side_effect(_):
    global _side_effect_count
    _side_effect_count += 1


def test_for_each(client, servicer):
    app = App(include_source=False)
    servicer.function_body(side_effect)
    side_effect_modal = app.function()(side_effect)
    assert _side_effect_count == 0
    with app.run(client=client):
        side_effect_modal.for_each(range(10))

    assert _side_effect_count == 10


def custom_function(x):
    if x % 2 == 0:
        return x


def test_map_none_values(client, servicer):
    app = App(include_source=False)
    servicer.function_body(custom_function)
    custom_function_modal = app.function()(custom_function)

    with app.run(client=client):
        assert list(custom_function_modal.map(range(4))) == [0, None, 2, None]


def test_map_none_values_input_plane(client, servicer):
    app = App(include_source=False)
    servicer.function_body(custom_function)
    custom_function_modal = app.function(routing_region="us-east")(custom_function)

    with app.run(client=client):
        assert list(custom_function_modal.map(range(4))) == [0, None, 2, None]


def test_starmap(client):
    app = App(include_source=False)

    dummy_modal = app.function()(dummy)
    with app.run(client=client):
        assert list(dummy_modal.starmap([[5, 2], [4, 3]])) == [29, 25]


def test_function_memory_request(client):
    app = App(include_source=False)
    app.function(memory=2048)(dummy)


def test_function_memory_limit(client):
    app = App(include_source=False)
    f = app.function(memory=(2048, 4096))(dummy)

    with app.run(client=client):
        f.remote()

    g = app.function(memory=(2048, 2048 - 1))(custom_function)
    with pytest.raises(InvalidError), app.run(client=client):
        g.remote(0)


def test_function_cpu_request(client, servicer):
    app = App(include_source=False)
    f = app.function(cpu=2.0)(dummy)

    with app.run(client=client):
        f.remote()
        assert servicer.app_functions["fu-1"].resources.milli_cpu == 2000
        assert servicer.app_functions["fu-1"].resources.milli_cpu_max == 0
    assert f._spec_.cpu == 2.0

    app = App(include_source=False)
    g = app.function(cpu=7)(dummy)

    with app.run(client=client):
        g.remote()
        assert servicer.app_functions["fu-2"].resources.milli_cpu == 7000
        assert servicer.app_functions["fu-2"].resources.milli_cpu_max == 0
    assert g._spec_.cpu == 7


def test_function_cpu_limit(client, servicer):
    app = App(include_source=False)
    f = app.function(cpu=(1, 3))(dummy)
    assert f._spec_.cpu == (1, 3)

    with app.run(client=client):
        f.remote()
        assert servicer.app_functions["fu-1"].resources.milli_cpu == 1000
        assert servicer.app_functions["fu-1"].resources.milli_cpu_max == 3000

    g = app.function(cpu=(1, 0.5))(custom_function)
    with pytest.raises(InvalidError), app.run(client=client):
        g.remote(0)


def test_function_disk_request(client):
    app = App(include_source=False)
    app.function(ephemeral_disk=1_000_000)(dummy)


@pytest.mark.parametrize("scaledown_window", [0, 1])
def test_scaledown_window_below_minimum(scaledown_window):
    app = App(include_source=False)
    with pytest.raises(InvalidError, match="must be between 2 and 3600"):
        app.function(scaledown_window=scaledown_window)(dummy)


def test_scaledown_window_above_maximum():
    app = App(include_source=False)
    with pytest.raises(InvalidError, match="must be between 2 and 3600"):
        app.function(scaledown_window=3601)(dummy)


def test_scaleup_window_accepted_as_experimental_option():
    app = App(include_source=False)
    app.function(experimental_options={"flash": True, "scaleup_window": 5})(dummy)


def test_autoscaler_settings_are_multiples_of_cluster_size():
    app = App(include_source=False)

    with pytest.raises(InvalidError, match=r"`min_containers` \(7\) must be a multiple of `cluster_size` \(3\)"):

        @app.function(serialized=True, min_containers=7)
        @modal.clustered(size=3)
        def f1():
            pass

    with pytest.raises(InvalidError, match=r"`max_containers` \(5\) must be a multiple of `cluster_size` \(2\)"):

        @app.function(serialized=True, max_containers=5)
        @modal.clustered(size=2)
        def f2():
            pass

    with pytest.raises(InvalidError, match=r"`buffer_containers` \(6\) must be a multiple of `cluster_size` \(4\)"):

        @app.function(serialized=True, buffer_containers=6)
        @modal.clustered(size=4)
        def f3():
            pass

    # all settings are multiples of cluster_size (no error)
    @app.function(serialized=True, min_containers=4, max_containers=6, buffer_containers=0)
    @modal.clustered(size=2)
    def f4():
        pass


def later():
    return "hello"


def test_function_spawn(client, servicer):
    app = App(include_source=False)

    servicer.function_body(later)
    later_modal = app.function()(later)
    with app.run(client=client):
        function_call = later_modal.spawn()
        assert isinstance(function_call, FunctionCall)

        servicer.function_is_running = True
        assert function_call.object_id == "fc-1"

        with pytest.raises(TimeoutError):
            function_call.get(0.01)

        servicer.function_is_running = False
        assert function_call.get(0.01) == "hello"
        assert function_call.object_id not in servicer.cleared_function_calls

        function_call = later_modal.spawn()

        servicer.function_is_running = True
        assert function_call.object_id == "fc-2"

        function_call.cancel()
        assert "fc-2" in servicer.cancelled_calls

        assert function_call.object_id not in servicer.cleared_function_calls


def test_function_hydrates_app_id(client, servicer):
    app = App(include_source=False)

    @app.function(name="f", serialized=True)
    def f():
        pass

    running_app = deploy_app(app, "function-app-id-test", client=client)

    remote_f = Function.from_name("function-app-id-test", "f", client=client)
    remote_f.hydrate()

    assert synchronizer._translate_in(remote_f)._app_id == running_app.app_id  # type: ignore[attr-defined]


def test_function_call_hydrates_app_id_and_function_id(client, servicer):
    app = App(include_source=False)

    @app.function(serialized=True)
    def f():
        pass

    with app.run(client=client):
        function_id = f.object_id
        app_id = servicer.function_id_to_app_id[function_id]
        function_call = f.spawn()
        function_call_id = function_call.object_id

    function_call_impl = synchronizer._translate_in(function_call)
    assert function_call_impl._app_id == app_id
    assert function_call_impl._function_id == function_id

    hydrated_function_call = FunctionCall.from_id(function_call_id, client=client)
    assert hydrated_function_call.num_inputs() == 1

    hydrated_function_call_impl = synchronizer._translate_in(hydrated_function_call)
    assert hydrated_function_call_impl._app_id == app_id
    assert hydrated_function_call_impl._function_id == function_id


@pytest.mark.asyncio
async def test_function_future_async(client, servicer):
    app = App(include_source=False)

    servicer.function_body(later)
    later_modal = app.function()(later)

    async with app.run(client=client):
        future = await later_modal.spawn.aio()
        servicer.function_is_running = True

        with pytest.raises(TimeoutError):
            await future.get.aio(0.01)

        servicer.function_is_running = False
        assert await future.get.aio(0.01) == "hello"
        assert future.object_id not in servicer.cleared_function_calls  # keep results around a bit longer for futures
        fc2 = modal.FunctionCall.from_id(future.object_id, client=client)
        assert await fc2.get.aio() == "hello"


def later_gen():
    yield "foo"


async def async_later_gen():
    yield "foo"


def test_generator(client, servicer):
    app = App(include_source=False)

    with pytest.warns(DeprecationError, match="Generator Functions are deprecated.*migrate-generators"):
        later_gen_modal = app.function()(later_gen)
    with pytest.warns(DeprecationError, match="Generator methods are deprecated.*migrate-generators") as method_warns:

        @app.cls(serialized=True)
        class C:
            @modal.method()
            def method_gen(self):
                yield 1

    assert len(method_warns) == 1

    def dummy():
        yield "bar"
        yield "baz"
        yield "boo"

    servicer.function_body(dummy)

    assert len(servicer.cleared_function_calls) == 0
    with app.run(client=client):
        assert later_gen_modal._is_generator_
        with pytest.warns(
            DeprecationError, match="`\\.remote_gen\\(\\)` is deprecated.*migrate-generators"
        ) as gen_warns:
            res: typing.Generator = later_gen_modal.remote_gen()
            assert next(res) == "bar"
        assert gen_warns[0].filename == "<unknown>"
        # Generators fulfil the *iterator protocol*, which requires both these methods.
        # https://docs.python.org/3/library/stdtypes.html#typeiter
        assert hasattr(res, "__iter__")  # strangely inspect.isgenerator returns false
        assert hasattr(res, "__next__")
        assert list(res) == ["baz", "boo"]
        assert len(servicer.cleared_function_calls) == 1
        modal._utils.deprecation._warning_registry.clear()
        with warnings.catch_warnings(record=True) as repeat_warns:
            warnings.simplefilter("default", DeprecationError)
            assert list(later_gen_modal.remote_gen()) == ["bar", "baz", "boo"]
            assert list(later_gen_modal.remote_gen()) == ["bar", "baz", "boo"]
        assert len(repeat_warns) == 1
        with warnings.catch_warnings(), pytest.raises(DeprecationError):
            warnings.simplefilter("error", DeprecationError)
            list(later_gen_modal.remote_gen())


@pytest.mark.parametrize("routing_region", [None, "us-east"])
def test_generator_data_out_metadata(client, servicer, routing_region):
    app = App(include_source=False)
    generator = app.function(routing_region=routing_region)(later_gen)
    servicer.function_body(lambda: api_pb2.GeneratorDone(items_total=1))
    headers = []

    async def get_data_out(self, stream):
        await stream.recv_message()
        headers.append((stream.metadata.get("x-modal-input-plane-region"), stream.metadata.get("x-modal-auth-token")))
        if len(headers) == 1:
            raise GRPCError(Status.UNAVAILABLE, "retry")
        await stream.send_message(
            api_pb2.DataChunk(index=1, data_format=api_pb2.DATA_FORMAT_PICKLE, data=cloudpickle.dumps("foo"))
        )

    with app.run(client=client), servicer.intercept() as ctx:
        ctx.set_responder("FunctionCallGetDataOut", get_data_out)
        assert list(generator.remote_gen()) == ["foo"]

    assert set(headers) == {(routing_region, servicer.auth_token if routing_region else None)}


def test_generator_map_invalid(client, servicer):
    app = App(include_source=False)

    later_gen_modal = app.function()(later_gen)

    def dummy(x):
        yield x

    servicer.function_body(dummy)

    with app.run(client=client):
        with pytest.raises(InvalidError, match="A generator function cannot be called with"):
            # Support for .map() on generators was removed in version 0.57
            for _ in later_gen_modal.map([1, 2, 3]):
                pass

        with pytest.raises(InvalidError, match="A generator function cannot be called with"):
            later_gen_modal.for_each([1, 2, 3])


# This test is somewhat redundant, but it's good to have when we remove the old python server.
def test_generator_map_invalid_input_plane(client, servicer):
    app = App(include_source=False)

    later_gen_modal = app.function(routing_region="us-east")(later_gen)

    def dummy(x):
        yield x

    servicer.function_body(dummy)

    with app.run(client=client):
        with pytest.raises(InvalidError, match="A generator function cannot be called with"):
            # Support for .map() on generators was removed in version 0.57
            for _ in later_gen_modal.map([1, 2, 3]):
                pass

        with pytest.raises(InvalidError, match="A generator function cannot be called with"):
            later_gen_modal.for_each([1, 2, 3])


def test_generator_input_plane_function_blob_chunk(client, servicer):
    app = App(include_source=False)
    later_gen_modal = app.function(routing_region="us-east")(later_gen)
    servicer.blobs["fp-chunk:0"] = serialize_data_format("foo", api_pb2.DATA_FORMAT_PICKLE)
    servicer.fc_data_out["bogus_attempt_token"].put_nowait(
        api_pb2.DataChunk(data_format=api_pb2.DATA_FORMAT_PICKLE, data_blob_id="fp-chunk:0", index=1)
    )
    done = serialize_data_format(api_pb2.GeneratorDone(items_total=1), api_pb2.DATA_FORMAT_GENERATOR_DONE)
    result = api_pb2.GenericResult(status=api_pb2.GenericResult.GENERIC_STATUS_SUCCESS, data=done)
    output = api_pb2.FunctionGetOutputsItem(result=result, data_format=api_pb2.DATA_FORMAT_GENERATOR_DONE)
    servicer.attempt_await_responses = [api_pb2.AttemptAwaitResponse(output=output)]

    with app.run(client=client), servicer.intercept() as ctx:
        assert list(later_gen_modal.remote_gen()) == ["foo"]
        assert [req.function_id for req in ctx.get_requests("FunctionBlobGet")] == [later_gen_modal.object_id]


@pytest.mark.asyncio
async def test_generator_async(client, servicer):
    app = App(include_source=False)

    later_gen_modal = app.function()(async_later_gen)

    async def async_dummy():
        yield "bar"
        yield "baz"

    servicer.function_body(async_dummy)

    assert len(servicer.cleared_function_calls) == 0
    async with app.run(client=client):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # ignore that the following runs sync stuff in async code
            assert later_gen_modal._is_generator_
        res = later_gen_modal.remote_gen.aio()
        # Async generators fulfil the *asynchronous iterator protocol*, which requires both these methods.
        # https://peps.python.org/pep-0525/#support-for-asynchronous-iteration-protocol
        assert hasattr(res, "__aiter__")
        assert hasattr(res, "__anext__")
        # TODO(Jonathon): This works outside of testing, but here gives:
        # `TypeError: cannot pickle 'async_generator' object`
        # await res.__anext__() == "bar"
        # assert len(servicer.cleared_function_calls) == 1


@pytest.mark.asyncio
async def test_generator_spawn(client, servicer):
    app = App(include_source=False)

    servicer.function_body(later_gen)
    later_modal = app.function()(later_gen)
    async with app.run(client=client):
        with pytest.raises(InvalidError, match="Cannot `spawn` a generator function."):
            await later_modal.spawn.aio()


class _ParallelismGate:
    in_flight = 0
    both_in_flight: asyncio.Event


_parallelism_gate = _ParallelismGate()


async def gated_parallelism_body(x):
    _parallelism_gate.in_flight += 1
    if _parallelism_gate.in_flight >= 2:
        _parallelism_gate.both_in_flight.set()
    await _parallelism_gate.both_in_flight.wait()
    return x


@pytest.mark.timeout(10)  # a serialization regression deadlocks below → fails fast rather than flaking
def test_sync_parallelism(client, servicer):
    app = App(include_source=False)

    _parallelism_gate.in_flight = 0
    _parallelism_gate.both_in_flight = asyncio.Event()

    servicer.function_body(gated_parallelism_body)
    gated_modal = app.function()(gated_parallelism_body)
    with app.run(client=client):
        res = FunctionCall.gather(gated_modal.spawn(0.31), gated_modal.spawn(0.3))
        assert res == [0.31, 0.3]  # results should be ordered as inputs, not by completion time


def test_proxy(client, servicer):
    app = App(include_source=False)

    app.function(proxy=Proxy.from_name("my-proxy"))(dummy)
    with app.run(client=client):
        pass


class CustomException(Exception):
    pass


def failure():
    raise CustomException("foo!")


def test_function_exception(client, servicer):
    app = App(include_source=False)

    servicer.function_body(failure)
    failure_modal = app.function()(failure)
    with app.run(client=client):
        with pytest.raises(CustomException) as excinfo:
            failure_modal.remote()
        assert "foo!" in str(excinfo.value)


@pytest.mark.asyncio
async def test_function_exception_async(client, servicer):
    app = App(include_source=False)

    servicer.function_body(failure)
    failure_modal = app.function()(failure)
    async with app.run(client=client):
        with pytest.raises(CustomException) as excinfo:
            coro = failure_modal.remote.aio()
            # mostly for mypy, since output could technically be an async generator which
            # isn't awaitable in the same sense
            assert inspect.isawaitable(coro)
            await coro
        assert "foo!" in str(excinfo.value)


def custom_exception_function(x):
    if x == 4:
        raise CustomException("bad")
    return x * x


def only_deprecations(recorded):
    """The DeprecationErrors among the warnings `pytest.warns` recorded.

    Inside a `pytest.warns` block pytest installs an `always` filter, which
    suspends the `filterwarnings` entries in `client/py/pyproject.toml`. Every
    warning raised in the block is therefore recorded, including ones the suite
    normally ignores, so a bare `len(recorded)` counts whatever unrelated
    once-per-process warning happens to fire there first.
    """
    return [w for w in recorded if issubclass(w.category, DeprecationError)]


def test_map_exceptions(client, servicer):
    app = App(include_source=False)

    servicer.function_body(custom_exception_function)
    custom_function_modal = app.function()(custom_exception_function)

    with app.run(client=client):
        assert list(custom_function_modal.map(range(4))) == [0, 1, 4, 9]

        with pytest.raises(CustomException) as excinfo:
            list(custom_function_modal.map(range(6)))
        assert "bad" in str(excinfo.value)

        # Default behavior: return_exceptions returns unwrapped exceptions
        res = list(custom_function_modal.map(range(6), return_exceptions=True))
        assert res[:4] == [0, 1, 4, 9] and res[5] == 25
        assert type(res[4]) is CustomException and "bad" in str(res[4])

        # Explicitly passing wrap_returned_exceptions warns about deprecation but is a no-op
        for value in (True, False):
            with pytest.warns(DeprecationError) as warnings:
                res = list(custom_function_modal.map(range(6), return_exceptions=True, wrap_returned_exceptions=value))
                deprecations = only_deprecations(warnings)
                assert len(deprecations) == 1
                assert "wrap_returned_exceptions" in str(deprecations[0].message)
            assert res[:4] == [0, 1, 4, 9] and res[5] == 25
            assert type(res[4]) is CustomException and "bad" in str(res[4])


def test_map_exceptions_input_plane(client, servicer):
    app = App(include_source=False)

    servicer.function_body(custom_exception_function)
    custom_function_modal = app.function(routing_region="us-east")(custom_exception_function)

    with app.run(client=client):
        assert list(custom_function_modal.map(range(4))) == [0, 1, 4, 9]

        with pytest.raises(CustomException) as excinfo:
            list(custom_function_modal.map(range(6)))
        assert "bad" in str(excinfo.value)

        # Default behavior: return_exceptions returns unwrapped exceptions
        res = list(custom_function_modal.map(range(6), return_exceptions=True))
        assert res[:4] == [0, 1, 4, 9] and res[5] == 25
        assert type(res[4]) is CustomException and "bad" in str(res[4])

        # Explicitly passing wrap_returned_exceptions warns about deprecation but is a no-op
        for value in (True, False):
            with pytest.warns(DeprecationError) as warnings:
                res = list(custom_function_modal.map(range(6), return_exceptions=True, wrap_returned_exceptions=value))
                deprecations = only_deprecations(warnings)
                assert len(deprecations) == 1
                assert "wrap_returned_exceptions" in str(deprecations[0].message)
            assert res[:4] == [0, 1, 4, 9] and res[5] == 25
            assert type(res[4]) is CustomException and "bad" in str(res[4])


@pytest.mark.asyncio
async def test_async_map_wrap_exceptions_deprecation_warning(client, servicer):
    app = App(include_source=False)

    servicer.function_body(custom_exception_function)
    custom_function_modal = app.function()(custom_exception_function)

    async with app.run(client=client):
        # No warning when wrap_returned_exceptions is not passed
        async for _ in custom_function_modal.map.aio(range(6), return_exceptions=True):
            pass

        # Warning when explicitly passing wrap_returned_exceptions
        with pytest.warns(DeprecationError) as warnings:
            async for _ in custom_function_modal.map.aio(
                range(6), return_exceptions=True, wrap_returned_exceptions=False
            ):
                pass
            deprecations = only_deprecations(warnings)
            assert len(deprecations) == 1
            assert "wrap_returned_exceptions" in str(deprecations[0].message)


@pytest.mark.asyncio
async def test_async_map_wrap_exceptions_deprecation_warning_input_plane(client, servicer):
    app = App(include_source=False)

    servicer.function_body(custom_exception_function)
    custom_function_modal = app.function(routing_region="us-east")(custom_exception_function)

    async with app.run(client=client):
        # No warning when wrap_returned_exceptions is not passed
        async for _ in custom_function_modal.map.aio(range(6), return_exceptions=True):
            pass

        # Warning when explicitly passing wrap_returned_exceptions
        with pytest.warns(DeprecationError) as warnings:
            async for _ in custom_function_modal.map.aio(
                range(6), return_exceptions=True, wrap_returned_exceptions=False
            ):
                pass
            deprecations = only_deprecations(warnings)
            assert len(deprecations) == 1
            assert "wrap_returned_exceptions" in str(deprecations[0].message)


def import_failure():
    raise ImportError("attempted relative import with no known parent package")


def test_function_relative_import_hint(client, servicer):
    app = App(include_source=False)

    servicer.function_body(import_failure)
    import_failure_modal = app.function()(import_failure)

    with app.run(client=client):
        with pytest.raises(ImportError) as excinfo:
            import_failure_modal.remote()
        assert "HINT" in str(excinfo.value)


def test_nonglobal_function():
    app = App(include_source=False)

    with pytest.raises(InvalidError) as excinfo:

        @app.function()
        def f():
            pass

    assert "global scope" in str(excinfo.value)


def test_non_global_serialized_function():
    app = App(include_source=False)

    @app.function(serialized=True)
    def f():
        pass


def test_closure_valued_serialized_function(client, servicer):
    app = App(include_source=False)

    def make_function(s):
        @app.function(name=f"ret_{s}", serialized=True)
        def returner():
            return s

    for s in ["foo", "bar"]:
        make_function(s)

    with app.run(client=client):
        pass

    functions = {}
    for func in servicer.app_functions.values():
        functions[func.function_name] = cloudpickle.loads(func.function_serialized)

    assert len(functions) == 2
    assert functions["ret_foo"]() == "foo"
    assert functions["ret_bar"]() == "bar"


def test_custom_function_name(client, servicer):
    app = App(include_source=False)
    f = app.function(name="smarty")(dummy)
    assert f.name == "smarty"
    assert f.with_options(cpu=2).name == "smarty"

    with servicer.intercept() as ctx, app.run(client=client):
        assert f.name == "smarty"
        request = ctx.pop_request("FunctionCreate")
        assert request.function.function_name == "smarty"
        assert request.function.implementation_name == "dummy"
    assert f.name == "smarty"


def test_function_name(client, servicer):
    app = App(include_source=False)
    f = app.function()(dummy)
    assert f.name == "dummy"
    assert f.with_options(cpu=2).name == "dummy"
    with pytest.raises(AttributeError):
        setattr(f, "name", "other")

    deploy_app(app, "function-name-test", client=client)
    remote_f = Function.from_name("function-name-test", "dummy", client=client)
    assert remote_f.name == "dummy"
    assert remote_f.with_options(cpu=2).name == "dummy"
    remote_f.hydrate()
    assert remote_f.name == "dummy"

    by_id = Function.from_id(f.object_id, client=client)
    assert by_id.name is None
    assert by_id.with_options(cpu=2).name is None
    by_id.hydrate()
    assert by_id.name == "dummy"
    assert by_id.with_options(cpu=2).name == "dummy"


def test_new_hydrated_internal(client, servicer):
    obj: FunctionCall[typing.Any] = FunctionCall._new_hydrated("fc-123", client, None)
    assert obj.object_id == "fc-123"


def test_from_id_custom_client(client, servicer):
    app = App(include_source=False)

    @app.function(serialized=True)
    def foo():
        return 42

    deploy_app(app, "dummy", client=client)

    function_call = foo.spawn()
    fc_id = function_call.object_id
    assert fc_id

    servicer.function_body(lambda: 42)
    with servicer.intercept() as ctx:
        fc2 = FunctionCall.from_id(fc_id, client=client)
        assert fc2.get() == 42
        assert fc2.object_id == fc_id
        # Also test cancel
        fc2.cancel()

    req = ctx.pop_request("FunctionCallCancel")
    assert req.function_call_id == fc_id


def test_from_id_env_client(servicer, set_env_client):
    # FunctionCall.from_id is weird since it has two different hydration modes
    # depending on which methods are being used. It will be partially hydrated
    # already on initialization, but some methods will require "additional" hydration
    # metadata from the server

    app = App()

    @app.function(serialized=True)
    def foo():
        return 42

    deploy_app(app, "dummy")

    function_call = foo.spawn(10)
    fc_id = function_call.object_id
    assert fc_id

    with servicer.intercept() as ctx:
        fc2 = FunctionCall.from_id(fc_id)  # intentionally no client passed in
        assert fc2.get() == 100
        assert len(ctx.calls) == 1
        ctx.pop_request("FunctionGetOutputs")  # get outputs should be the only request at this point
        assert fc2.object_id == fc_id
        assert len(ctx.calls) == 0
        # Also test cancel
        fc2.cancel()
        assert len(ctx.calls) == 1
        ctx.pop_request("FunctionCallCancel")


def test_local_execution_on_web_endpoint(client, servicer):
    app = App(include_source=False)

    @app.function(serialized=True)
    @fastapi_endpoint()
    def foo(x: str):
        return f"{x}!"

    deploy_app(app, "dummy", client=client)

    function_id = foo.object_id
    assert function_id
    assert foo.get_web_url()

    res = foo.local("hello")
    assert res == "hello!"


def test_local_execution_on_asgi_app(client, servicer):
    from fastapi import FastAPI

    app = App(include_source=False)

    @app.function(serialized=True)
    @asgi_app()
    def foo():
        from fastapi import FastAPI

        web_app = FastAPI()

        @web_app.get("/bar")
        def bar(arg="world"):
            return {"hello": arg}

        return web_app

    deploy_app(app, "dummy", client=client)

    function_id = foo.object_id
    assert function_id
    assert foo.get_web_url()

    res = foo.local()
    assert type(res) is FastAPI


@pytest.mark.parametrize("remote_executor", ["remote", "remote_gen", "spawn"])
def test_invalid_remote_executor_on_web_endpoint(client, servicer, remote_executor):
    app = App(include_source=False)

    @app.function(serialized=True)
    @fastapi_endpoint()
    def foo():
        pass

    deploy_app(app, "dummy", client=client)

    function_id = foo.object_id
    assert function_id
    assert foo.get_web_url()

    with pytest.raises(InvalidError) as excinfo:
        f = getattr(foo, remote_executor)
        res = f()
        if inspect.isgenerator(res):
            next(res)

    assert "webhook" in str(excinfo.value) and remote_executor in str(excinfo.value)


@pytest.mark.parametrize("remote_executor", ["remote", "remote_gen", "spawn"])
def test_invalid_remote_executor_on_asgi_app(client, servicer, remote_executor):
    app = App(include_source=False)

    @app.function(serialized=True)
    @asgi_app()
    def foo():
        from fastapi import FastAPI

        web_app = FastAPI()

        @web_app.get("/foo")
        def foo(arg="world"):
            return {"hello": arg}

        return web_app

    deploy_app(app, "dummy", client=client)

    function_id = foo.object_id
    assert function_id
    assert foo.get_web_url()

    with pytest.raises(InvalidError) as excinfo:
        f = getattr(foo, remote_executor)
        res = f()
        if inspect.isgenerator(res):
            next(res)

    assert "webhook" in str(excinfo.value) and remote_executor in str(excinfo.value)


lc_app = App(include_source=False)


@lc_app.function()
def f(x):
    return x**2


def test_serialize_deserialize_function_handle(servicer, client):
    from modal._serialization import deserialize, serialize

    app = App(include_source=False)

    @app.function(serialized=True)
    @fastapi_endpoint()
    def my_handle():
        pass

    with pytest.raises(InvalidError, match="hasn't been hydrated"):
        serialize(my_handle)  # handle is not "live" yet! should not be serializable yet

    with app.run(client=client):
        blob = serialize(my_handle)

        rehydrated_function_handle = deserialize(blob, client)
        assert rehydrated_function_handle.object_id == my_handle.object_id
        assert isinstance(rehydrated_function_handle, Function)
        assert rehydrated_function_handle.get_web_url() == "http://xyz.internal"


def test_default_cloud_provider(client, servicer, monkeypatch):
    app = App(include_source=False)

    monkeypatch.setenv("MODAL_DEFAULT_CLOUD", "xyz")
    with pytest.warns(DeprecationError, match="MODAL_DEFAULT_CLOUD"):
        app.function()(dummy)
    with app.run(client=client):
        object_id: str = app._local_state.functions["dummy"].object_id
        f = servicer.app_functions[object_id]

    assert f.cloud_provider == api_pb2.CLOUD_PROVIDER_UNSPECIFIED
    assert f.cloud_provider_str == "xyz"


def test_autoscaler_settings(client, servicer):
    app = App(include_source=False)

    kwargs: dict[str, typing.Any] = dict(  # No idea why we need that type hint
        min_containers=2,
        max_containers=10,
        scaledown_window=60,
    )
    f = app.function(**kwargs)(dummy)

    with app.run(client=client):
        defn = servicer.app_functions[f.object_id]
        # Test both backwards and forwards compatibility
        settings = defn.autoscaler_settings
        assert settings.min_containers == defn.warm_pool_size == kwargs["min_containers"]
        assert settings.max_containers == defn.concurrency_limit == kwargs["max_containers"]
        assert settings.scaledown_window == defn.task_idle_timeout_secs == kwargs["scaledown_window"]


def test_scaleup_window_in_experimental_options(client, servicer):
    app = App(include_source=False)

    f = app.function(
        experimental_options={"flash": True, "scaleup_window": 5},
    )(dummy)

    with app.run(client=client):
        defn = servicer.app_functions[f.object_id]
        assert defn.experimental_options["scaleup_window"] == "5"


@pytest.mark.parametrize(
    "new,old",
    [
        ("min_containers", "keep_warm"),
        ("max_containers", "concurrency_limit"),
        ("scaledown_window", "container_idle_timeout"),
    ],
)
def test_autoscaler_settings_deprecations(new, old):
    app = App(include_source=False)

    with pytest.raises(DeprecationError, match=f"'{old}' parameter has been renamed to '{new}'"):
        app.function(**{old: 10})(dummy)  # type: ignore


def test_update_autoscaler_deprecated(client):
    app = App()

    @app.function(serialized=True)
    def noop(): ...

    with app.run(client=client):
        with pytest.raises(DeprecationError, match=r"`Function.update_autoscaler\(\)` is deprecated"):
            noop.update_autoscaler()


def test_autoscaler_never_sends_0(client):
    app = App()

    @app.function(serialized=True)
    def noop(): ...

    with app.run(client=client):
        settings = noop.autoscaler.settings()
        assert settings.max_containers is None

        settings = noop.autoscaler.update(max_containers=10)
        assert settings.max_containers == 10

        settings = noop.autoscaler.update(max_containers=None)
        assert settings.max_containers is None

        settings = noop.autoscaler.settings()
        assert settings.max_containers is None


def test_timeout(servicer, client):
    app = App(include_source=False)

    with pytest.raises(InvalidError, match="cannot be set to None"):

        @app.function(serialized=True, timeout=None)
        def f():
            pass

    @app.function(serialized=True)
    def g():
        pass

    with servicer.intercept() as ctx:
        with app.run(client=client):
            pass

    req = ctx.pop_request("FunctionCreate")
    assert req.function.timeout_secs == 300


def test_not_hydrated():
    with pytest.raises(ExecutionError):
        assert foo.remote(2, 4) == 20


def test_invalid_large_serialization(client):
    big_data = b"1" * 500000

    def f():
        return big_data

    with pytest.warns(UserWarning, match="larger than the recommended limit"):
        app = App(include_source=False)
        app.function(serialized=True)(f)
        with app.run(client=client):
            pass

    bigger_data = b"1" * 50000000

    def g():
        return bigger_data

    with pytest.raises(InvalidError):
        app = App(include_source=False)
        app.function(serialized=True)(g)
        with app.run(client=client):
            pass


def test_call_unhydrated_function():
    with pytest.raises(ExecutionError, match="hydrated"):
        foo.remote(123, 456)


def test_deps_explicit(client, servicer):
    app = App(include_source=False)

    image = Image.debian_slim()
    vol_1 = modal.Volume.from_name("vol-1", create_if_missing=True)
    vol_2 = modal.Volume.from_name("vol-2", create_if_missing=True)

    app.function(image=image, volumes={"/vol_1": vol_1, "/vol_2": vol_2})(dummy)

    with app.run(client=client):
        object_id: str = app._local_state.functions["dummy"].object_id
        f = servicer.app_functions[object_id]

    dep_object_ids = {d.object_id for d in f.object_dependencies}
    assert dep_object_ids == {image.object_id, vol_1.object_id, vol_2.object_id}


def assert_is_wrapped_dict(some_arg):
    assert type(some_arg) is modal.Dict  # this should not be a modal._Dict unwrapped instance!
    return some_arg


def test_calls_should_not_unwrap_modal_objects(servicer, client):
    app = App(include_source=False)
    foo = app.function()(assert_is_wrapped_dict)
    servicer.function_body(assert_is_wrapped_dict)

    # make sure the serialized object is an actual Dict and not a _Dict in all user code contexts
    with app.run(client=client), modal.Dict.ephemeral(client=client) as some_modal_object:
        assert type(foo.remote(some_modal_object)) is modal.Dict
        fc = foo.spawn(some_modal_object)
        assert type(fc.get()) is modal.Dict
        for ret in foo.map([some_modal_object]):
            assert type(ret) is modal.Dict
        for ret in foo.starmap([[some_modal_object]]):
            assert type(ret) is modal.Dict
        foo.for_each([some_modal_object])

    assert len(servicer.function_call_inputs) == 5


def assert_is_wrapped_dict_gen(some_arg):
    assert type(some_arg) is modal.Dict  # this should not be a modal._Dict unwrapped instance!
    yield some_arg


def test_calls_should_not_unwrap_modal_objects_gen(servicer, client):
    app = App(include_source=False)
    foo = app.function()(assert_is_wrapped_dict_gen)
    servicer.function_body(assert_is_wrapped_dict_gen)

    # make sure the serialized object is an actual Dict and not a _Dict in all user code contexts
    with app.run(client=client), modal.Dict.ephemeral(client=client) as some_modal_object:
        assert type(next(foo.remote_gen(some_modal_object))) is modal.Dict
        with pytest.raises(InvalidError, match="Cannot `spawn` a generator function."):
            foo.spawn(some_modal_object)

    assert len(servicer.function_call_inputs) == 1


def test_function_deps_have_ids(client, servicer, monkeypatch, test_dir):
    monkeypatch.syspath_prepend(test_dir / "supports")
    app = App()
    app.function(
        image=modal.Image.debian_slim().add_local_python_source("pkg_a"),
        volumes={"/vol": modal.Volume.from_name("vol", create_if_missing=True)},
        secrets=[modal.Secret.from_dict({"foo": "bar"})],
    )(dummy)

    with servicer.intercept() as ctx:
        with app.run(client=client):
            pass

    function_create = ctx.pop_request("FunctionCreate")
    assert len(function_create.function.mount_ids) == 3  # client mount, explicit mount, entrypoint mount
    for mount_id in function_create.function.mount_ids:
        assert mount_id

    for dep in function_create.function.object_dependencies:
        assert dep.object_id


def test_no_state_reuse(client, servicer, supports_dir):
    # two separate instances of the same mount content - triggers deduplication logic

    img = (
        Image.debian_slim()
        .add_local_file(supports_dir / "pyproject.toml", "/root/")
        .add_local_file(supports_dir / "pyproject.toml", "/root/")
    )
    app = App("reuse-mount-app", include_source=False)
    app.function(image=img)(dummy)

    with servicer.intercept() as ctx:
        deploy_app(app, client=client)
        func_create = ctx.pop_request("FunctionCreate")
        first_deploy_mounts = set(func_create.function.mount_ids)
        assert len(first_deploy_mounts) == 2  # client mount & explicit mount

    with servicer.intercept() as ctx:
        deploy_app(app, client=client)
        func_create = ctx.pop_request("FunctionCreate")
        second_deploy_mounts = set(func_create.function.mount_ids)
        assert len(second_deploy_mounts) == 2  # client mount & explicit mount

    # mount ids should not overlap between first and second deploy, except for client mount
    assert first_deploy_mounts & second_deploy_mounts == {servicer.default_published_client_mount}


@pytest.mark.asyncio
async def test_map_large_inputs(client, servicer, monkeypatch, blob_server):
    # TODO: tests making use of mock blob server currently have to be async, since the
    #  blob server runs as an async pytest fixture which will have its event loop blocked
    #  by the test itself otherwise... Should move to its own thread.
    servicer.use_blob_outputs = True
    servicer.max_object_size_bytes = 1
    app = App(include_source=False)
    dummy_modal = app.function()(dummy)

    _, blobs, _, _ = blob_server
    async with app.run.aio(client=client):
        assert len(blobs) == 0
        assert [a async for a in dummy_modal.map.aio(range(100))] == [i**2 for i in range(100)]
        assert len(servicer.cleared_function_calls) == 1

    assert len(blobs) == 200  # inputs + outputs


@pytest.mark.asyncio
async def test_non_aio_map_in_async_caller_error(client):
    dummy_function = app.function()(dummy)

    async with app.run(client=client):
        with pytest.raises(InvalidError, match=".map.aio"):
            for _ in dummy_function.map([1, 2, 3]):
                pass

        # using .aio should be ok:
        res = [r async for r in dummy_function.map.aio([1, 2, 3])]
        assert res == [1, 4, 9]

        # we might want to deprecate this syntax (async for ... in map without .aio),
        # but we support it for backwards compatibility for now:
        res = [r async for r in dummy_function.map([1, 2, 4])]
        assert res == [1, 4, 16]


# This test is somewhat redundant, but it's good to have when we remove the old python server.
@pytest.mark.asyncio
async def test_non_aio_map_in_async_caller_error_input_plane(client):
    dummy_function = app.function(routing_region="us-east")(dummy)

    async with app.run(client=client):
        with pytest.raises(InvalidError, match=".map.aio"):
            for _ in dummy_function.map([1, 2, 3]):
                pass

        # using .aio should be ok:
        res = [r async for r in dummy_function.map.aio([1, 2, 3])]
        assert res == [1, 4, 9]

        # we might want to deprecate this syntax (async for ... in map without .aio),
        # but we support it for backwards compatibility for now:
        res = [r async for r in dummy_function.map([1, 2, 4])]
        assert res == [1, 4, 16]


@pytest.mark.asyncio
async def test_spawn_map_async(client):
    dummy_function = app.function()(dummy)

    async with app.run.aio(client=client):
        await dummy_function.spawn_map.aio([1, 2, 3])


def test_spawn_map_sync(client, servicer):
    dummy_function = app.function()(dummy)

    with servicer.intercept() as ctx:
        with app.run(client=client):
            dummy_function.spawn_map([1, 2, 3])

        function_map = ctx.pop_request("FunctionMap")
        assert function_map.function_call_invocation_type == api_pb2.FUNCTION_CALL_INVOCATION_TYPE_ASYNC

        from modal._serialization import deserialize

        assert deserialize(function_map.pipelined_inputs[0].input.args, client) == ((1,), {})


def test_experimental_spawn_map_sync(client, servicer):
    dummy_function = app.function()(dummy)
    with servicer.intercept() as ctx:
        with app.run(client=client):
            fc1 = dummy_function.experimental_spawn_map([1, 2, 3])

        # for now, we can avoid FunctionCallFromId since we all it adds is num_inputs, which we have:
        assert ctx.get_requests("FunctionCallFromId") is not None
        # Verify the correct invocation type was used
        function_put_inputs = ctx.pop_request("FunctionPutInputs")
        assert function_put_inputs is not None
        assert type(fc1) is modal.FunctionCall
        ctx.calls.clear()
        assert fc1.num_inputs() == 3
        assert len(ctx.calls) == 0  # no more rpcs

        ctx.calls.clear()
        fc2 = FunctionCall.from_id(fc1.object_id, client=client)
        assert len(ctx.calls) == 0
        assert fc2.num_inputs() == 3
        # a looked up function call should still do FunctionCallFromId to get num_inputs
        assert len(ctx.calls) == 1 and ctx.get_requests("FunctionCallFromId") is not None

        # The server squares the inputs.
        assert fc1.get(index=0) == 1
        assert fc1.get(index=1) == 4
        assert fc1.get(index=2) == 9


def test_warn_on_local_volume_mount(client, servicer):
    vol = modal.Volume.from_name("my-vol")
    dummy_function = app.function(volumes={"/foo": vol})(dummy)

    assert modal.is_local()
    with pytest.warns(match="local"):
        dummy_function.local()


class X:
    def f(self): ...


def test_function_decorator_on_method():
    app = modal.App()

    with pytest.raises(InvalidError, match="@app.cls"):
        app.function()(X.f)


def test_batch_function_invalid_error():
    app = App(include_source=False)

    with pytest.raises(InvalidError, match="must be a positive integer"):
        app.function()(batched(max_batch_size=0, wait_ms=1)(dummy))

    with pytest.raises(InvalidError, match="must be a non-negative integer"):
        app.function()(batched(max_batch_size=1, wait_ms=-1)(dummy))

    with pytest.raises(InvalidError, match="cannot be greater than"):
        app.function()(batched(max_batch_size=1000 + 1, wait_ms=1)(dummy))

    with pytest.raises(InvalidError, match="cannot be greater than"):
        app.function()(batched(max_batch_size=1, wait_ms=10 * 60 * 1000 + 1)(dummy))

    with pytest.raises(InvalidError, match="cannot return generators"):

        @app.function(serialized=True)
        @batched(max_batch_size=1, wait_ms=1)
        def f(x):
            yield [x_i**2 for x_i in x]

    with pytest.raises(InvalidError, match="does not accept default arguments"):

        @app.function(serialized=True)
        @batched(max_batch_size=1, wait_ms=1)
        def g(x=1):
            return [x_i**2 for x_i in x]


def test_experimental_spawn(client, servicer):
    app = App(include_source=False)
    dummy_modal = app.function()(dummy)

    with servicer.intercept() as ctx:
        with app.run(client=client):
            dummy_modal._experimental_spawn(1, 2)

    # Verify the correct invocation type is set
    function_map = ctx.pop_request("FunctionMap")
    assert function_map.function_call_invocation_type == api_pb2.FUNCTION_CALL_INVOCATION_TYPE_ASYNC


def test_from_name_web_url(servicer, client):
    f = Function.from_name("dummy-app", "func", client=client)

    with servicer.intercept() as ctx:
        ctx.add_response(
            "FunctionGet",
            api_pb2.FunctionGetResponse(
                function_id="fu-1",
                handle_metadata=api_pb2.FunctionHandleMetadata(web_url="test.internal"),
                function=api_pb2.FunctionData(
                    ranked_functions=[api_pb2.FunctionData.RankedFunction(rank=1, function=api_pb2.Function())]
                ),
            ),
        )
        assert f.get_web_url() == "test.internal"


@pytest.mark.parametrize(
    ["app_constructor_value", "function_decorator_value", "expected_mounts"],
    [
        ("True", None, 1),
        ("False", None, 0),
        ("False", "False", 0),
        ("False", "True", 1),
        ("True", "False", 0),
        ("True", "True", 1),
    ],
)
def test_include_source_mode(
    app_constructor_value,
    function_decorator_value,
    expected_mounts,
    servicer,
    credentials,
    tmp_path,
):
    # a little messy since it tests the "end to end" mounting behavior for the app
    app_constructor_value = "None" if app_constructor_value is None else app_constructor_value
    function_decorator_value = "None" if function_decorator_value is None else function_decorator_value
    src = f"""
import modal
import mod  # mod.py needs to be added for this file to load, so it needs to be included as source

app = modal.App(include_source={app_constructor_value})

@app.function(include_source={function_decorator_value})
def f():
    pass
"""
    entrypoint_file = tmp_path / "main.py"
    (tmp_path / "mod.py").touch()  # some file
    entrypoint_file.write_text(src)

    output = deploy_app_externally(servicer, credentials, str(entrypoint_file), env={**os.environ})
    print(output)
    mounts = servicer.mounts_excluding_published_client()

    assert len(mounts) == expected_mounts


def test_map_retry_with_internal_error(client, servicer, monkeypatch, caplog):
    """
    This test forces pump_inputs to fail with INTERNAL for 10 times, and then succeed. This tests that the error
    is caught and retried error, and does not propagate up. It also tests that we don't log the warning
    intended for RESOURCE_EXHAUSTED only. The warning is logged every 8 attempts, which is why we retry 10 times.
    """
    monkeypatch.setattr("modal.parallel_map.PUMP_INPUTS_MAX_RETRY_DELAY", 0.0001)
    app = App(include_source=False)
    pow2 = app.function()(_pow2)
    servicer.function_body(_pow2)
    servicer.fail_put_inputs_with_grpc_error = GrpcErrorAndCount(Status.INTERNAL, 10)
    with app.run(client=client):
        for _ in pow2.map(range(1)):
            pass
    # Verify there are zero attempts remaining
    assert servicer.fail_put_inputs_with_grpc_error.count == 0
    # Verify we don't log the warning that is intended for RESOURCE_EXHAUSTED only
    assert not [r for r in caplog.records if r.levelno == logging.WARNING and r.name == "modal-utils"]


def test_map_retry_with_resource_exhausted(client, servicer, monkeypatch, caplog):
    """
    This test forces pump_inputs to fail with RESOURCE_EXHAUSTED for 10 times, and then succeed. This tests that
    the error is caught and retried error, and does not propagate up. It also tests that we don't log the warning
    intended for RESOURCE_EXHAUSTED only. The warning is logged every 8 attempts, which is why we retry 10 times.
    """
    monkeypatch.setattr("modal.parallel_map.PUMP_INPUTS_MAX_RETRY_DELAY", 0.0001)
    app = App(include_source=False)
    pow2 = app.function()(_pow2)
    servicer.function_body(_pow2)
    servicer.fail_put_inputs_with_grpc_error = GrpcErrorAndCount(Status.RESOURCE_EXHAUSTED, 10)
    with app.run(client=client):
        for _ in pow2.map(range(1), order_outputs=False):
            pass
    # Verify there are zero attempts remaining
    assert servicer.fail_put_inputs_with_grpc_error.count == 0
    # Verify we log the warning for RESOURCE_EXHAUSTED
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING and r.name == "modal-utils"]
    assert len(warnings) == 1


def test_map_retry_with_stream_terminated_error(client, servicer, monkeypatch, caplog):
    """
    This test forces pump_inputs to fail with StreamTerminatedError for 10 times, and then succeed. This tests that
    the error is caught and retried error, and does not propagate up. It also tests that we don't log the warning
    intended for RESOURCE_EXHAUSTED only. The warning is logged every 8 attempts, which is why we retry 10 times.
    """
    monkeypatch.setattr("modal.parallel_map.PUMP_INPUTS_MAX_RETRY_DELAY", 0.0001)
    app = App(include_source=False)
    pow2 = app.function()(_pow2)
    servicer.function_body(_pow2)
    servicer.fail_put_inputs_with_stream_terminated_error = 10
    with app.run(client=client):
        for _ in pow2.map(range(1), order_outputs=False):
            pass
    # Verify there are zero attempts remaining
    assert servicer.fail_put_inputs_with_stream_terminated_error == 0
    # Verify we don't log the warning that is intended for RESOURCE_EXHAUSTED only
    assert not [r for r in caplog.records if r.levelno == logging.WARNING and r.name == "modal-utils"]


def test_batching_config(client, servicer):
    from test.supports.batching_config import CONFIG_VALS, app

    with servicer.intercept() as ctx:
        with app.run(client=client):
            pass

    function_create_requests = ctx.get_requests("FunctionCreate")
    for request in function_create_requests:
        if request.function.function_name in {"has_batch_config", "HasBatchConfig.*"}:
            assert request.function.batch_max_size == CONFIG_VALS["MAX_SIZE"]
            assert request.function.batch_linger_ms == CONFIG_VALS["WAIT_MS"]
        else:
            raise RuntimeError(f"Unexpected function name: {request.function.function_name}")


def test_concurrency_config(client, servicer):
    from test.supports.concurrency_config import CONFIG_VALS, app

    with servicer.intercept() as ctx:
        with app.run(client=client):
            pass

    function_create_requests = ctx.get_requests("FunctionCreate")
    for request in function_create_requests:
        if request.function.function_name in {
            "has_concurrent_config",
            "HasConcurrentConfig.*",
            "has_concurrent_config_and_fastapi_endpoint",
            "has_fastapi_endpoint_and_concurrent_config",
            "HasConcurrentConfigAndFastapiEndpoint.*",
        }:
            assert request.function.max_concurrent_inputs == CONFIG_VALS["MAX"]
            assert request.function.target_concurrent_inputs == CONFIG_VALS["TARGET"]
            assert request.function.webhook_config is not None
        elif request.function.function_name in {"has_no_config", "HasNoConfig.*"}:
            assert request.function.max_concurrent_inputs == 0
            assert request.function.target_concurrent_inputs == 0
        else:
            raise RuntimeError(f"Unexpected function name: {request.function.function_name}")

    with pytest.raises(InvalidError, match="`target_inputs` parameter cannot be greater than `max_inputs`"):

        @app.function()
        @modal.concurrent(max_inputs=CONFIG_VALS["MAX"], target_inputs=CONFIG_VALS["MAX"] + 1)
        def has_target_inputs_greater_than_max_inputs_config():
            pass

    with pytest.raises(DeprecationError, match="@modal.concurrent"):

        @app.function(allow_concurrent_inputs=CONFIG_VALS["MAX"])  # type: ignore
        def has_allow_concurrent_inputs_config():
            pass


def test_function_schema_recording(client, servicer):
    app = App("app", include_source=False)

    @app.function(name="f", serialized=True)
    def f(a: int) -> list[str]: ...

    deploy_app(app, client=client)
    expected_schema = api_pb2.FunctionSchema(
        schema_type=api_pb2.FunctionSchema.FUNCTION_SCHEMA_V1,
        arguments=[
            api_pb2.ClassParameterSpec(
                name="a",
                full_type=api_pb2.GenericPayloadType(
                    base_type=api_pb2.PARAM_TYPE_INT,
                ),
            )
        ],
        return_type=api_pb2.GenericPayloadType(
            base_type=api_pb2.PARAM_TYPE_LIST,
            sub_types=[
                api_pb2.GenericPayloadType(
                    base_type=api_pb2.PARAM_TYPE_STRING,
                )
            ],
        ),
    )
    assert f._get_schema() == expected_schema
    # test lazy lookup
    assert Function.from_name("app", "f", client=client)._get_schema() == expected_schema


def test_function_supported_input_formats(client, servicer):
    app = App("app", include_source=False)

    @app.function(serialized=True)
    def f(a): ...

    @app.function(serialized=True, is_generator=True)
    def g(a): ...

    @app.function(serialized=True)
    @modal.fastapi_endpoint()
    def web_f(): ...

    with pytest.warns(DeprecationError, match="_experimental_restrict_output.*allow_pickle=False"):

        @app.function(serialized=True, _experimental_restrict_output=True)
        def cbor_f(a): ...

    @app.cls(serialized=True)
    class A:
        @modal.method()
        def f(self): ...

        @modal.web_server(8080)
        def web_f(self): ...

        @modal.method()
        def g(self):
            yield 1

    deploy_app(app, client=client)
    f_metadata = f._get_metadata()
    assert set(f_metadata.supported_input_formats) == {api_pb2.DATA_FORMAT_PICKLE, api_pb2.DATA_FORMAT_CBOR}
    assert set(f_metadata.supported_output_formats) == {api_pb2.DATA_FORMAT_PICKLE, api_pb2.DATA_FORMAT_CBOR}
    g_metadata = g._get_metadata()
    assert set(g_metadata.supported_input_formats) == {api_pb2.DATA_FORMAT_PICKLE, api_pb2.DATA_FORMAT_CBOR}
    assert set(g_metadata.supported_output_formats) == {
        api_pb2.DATA_FORMAT_PICKLE,
        api_pb2.DATA_FORMAT_CBOR,
        api_pb2.DATA_FORMAT_GENERATOR_DONE,
    }
    web_f_metadata = web_f._get_metadata()
    assert set(web_f_metadata.supported_input_formats) == {api_pb2.DATA_FORMAT_ASGI}
    assert web_f_metadata.supported_output_formats == [api_pb2.DATA_FORMAT_ASGI, api_pb2.DATA_FORMAT_GENERATOR_DONE]
    cbor_f_metadata = cbor_f._get_metadata()
    assert set(cbor_f_metadata.supported_input_formats) == {api_pb2.DATA_FORMAT_PICKLE, api_pb2.DATA_FORMAT_CBOR}
    assert set(cbor_f_metadata.supported_output_formats) == {api_pb2.DATA_FORMAT_CBOR}

    cls_metadata = typing.cast(modal.Cls, A)._get_class_service_function()._get_metadata()
    assert set(cls_metadata.method_handle_metadata["f"].supported_input_formats) == {
        api_pb2.DATA_FORMAT_PICKLE,
        api_pb2.DATA_FORMAT_CBOR,
    }
    assert set(cls_metadata.method_handle_metadata["f"].supported_output_formats) == {
        api_pb2.DATA_FORMAT_PICKLE,
        api_pb2.DATA_FORMAT_CBOR,
    }
    assert cls_metadata.method_handle_metadata["web_f"].supported_input_formats == [api_pb2.DATA_FORMAT_ASGI]
    assert cls_metadata.method_handle_metadata["web_f"].supported_output_formats == [
        api_pb2.DATA_FORMAT_ASGI,
        api_pb2.DATA_FORMAT_GENERATOR_DONE,
    ]
    assert set(cls_metadata.method_handle_metadata["g"].supported_input_formats) == {
        api_pb2.DATA_FORMAT_PICKLE,
        api_pb2.DATA_FORMAT_CBOR,
    }
    assert set(cls_metadata.method_handle_metadata["g"].supported_output_formats) == {
        api_pb2.DATA_FORMAT_PICKLE,
        api_pb2.DATA_FORMAT_CBOR,
        api_pb2.DATA_FORMAT_GENERATOR_DONE,
    }


def test_function_schema_excludes_web_functions(client, servicer):
    # for now we exclude Web Functions since they don't use straight-forward arguments
    # in the same way as regular modal functions
    app = App("app", include_source=False)

    @app.function(name="f", serialized=True)
    @modal.fastapi_endpoint()
    def webbie(query_param: int): ...

    deploy_app(app, client=client)
    schema = webbie._get_schema()
    assert schema.schema_type == api_pb2.FunctionSchema.FUNCTION_SCHEMA_UNSPECIFIED


def test_cbor_output_complex_data_types(client, servicer):
    """Test that a received cbor payload is decoded as such, even if the submitted input is pickle"""
    app = App("app", include_source=False)

    @app.function(serialized=True)
    def complex_cbor_function(data: list) -> dict:
        return {"processed": True, "data": data}

    deploy_app(app, client=client)

    # Test with complex nested data structures
    complex_result = {
        "processed": True,
        "data": [1, 2.5, "string", {"nested": True, "values": [None, False, True]}],
        "metadata": {
            "timestamp": 1234567890,
            "tags": ("test", "cbor", "serialization"),
            "config": {"enabled": True, "count": 42},
        },
    }
    expected_decoded_output = {
        "processed": True,
        "data": [1, 2.5, "string", {"nested": True, "values": [None, False, True]}],
        "metadata": {
            "timestamp": 1234567890,
            "tags": ["test", "cbor", "serialization"],  # same but tuple converted to list since cbor doesnt distinguish
            "config": {"enabled": True, "count": 42},
        },
    }

    with servicer.intercept() as ctx:
        from modal._serialization import serialize_data_format

        # Create CBOR-encoded complex data
        cbor_encoded_data = serialize_data_format(complex_result, api_pb2.DATA_FORMAT_CBOR)

        # Inject FunctionGetOutputs response with complex CBOR data
        ctx.add_response(
            "FunctionGetOutputs",
            api_pb2.FunctionGetOutputsResponse(
                outputs=[
                    api_pb2.FunctionGetOutputsItem(
                        input_id="complex-test-id",
                        idx=0,
                        result=api_pb2.GenericResult(
                            status=api_pb2.GenericResult.GENERIC_STATUS_SUCCESS, data=cbor_encoded_data
                        ),
                        data_format=api_pb2.DATA_FORMAT_CBOR,
                        retry_count=0,
                    )
                ]
            ),
        )

        # Call the function remotely
        result = complex_cbor_function.remote(["doesnt_matter"])

        # Verify that the input was submitted as pickle format (default)
        function_map_requests = ctx.get_requests("FunctionMap")
        assert len(function_map_requests) == 1
        function_map_request = function_map_requests[0]
        assert function_map_request.pipelined_inputs[0].input.data_format == api_pb2.DATA_FORMAT_PICKLE

        # Verify complex data structure is properly decoded
        assert result == expected_decoded_output


def test_cbor_output_failed_result_handling(client, servicer):
    """Test that CBOR output format is handled correctly even when the result failed"""
    app = App("app", include_source=False)

    @app.function(serialized=True)
    def failing_cbor_function(x: int) -> int:
        return x * 2

    deploy_app(app, client=client)

    with servicer.intercept() as ctx:
        # Inject a failed FunctionGetOutputs response with CBOR data format
        # but no data field set (only exception text)
        ctx.add_response(
            "FunctionGetOutputs",
            api_pb2.FunctionGetOutputsResponse(
                outputs=[
                    api_pb2.FunctionGetOutputsItem(
                        input_id="failed-test-id",
                        idx=0,
                        # simulate that the function was cbor only and had an exception
                        result=api_pb2.GenericResult(
                            status=api_pb2.GenericResult.GENERIC_STATUS_FAILURE,
                            exception="ValueError: Something went wrong in the function",
                            traceback=(
                                "Traceback (most recent call last):\n"
                                '  File "test.py", line 1, in <module>\n'
                                "ValueError: Something went wrong in the function\n"
                            ),
                        ),
                        data_format=api_pb2.DATA_FORMAT_CBOR,
                        retry_count=0,
                    )
                ]
            ),
        )

        # Call the function remotely and expect it to raise the exception
        with pytest.raises(RemoteError, match="Something went wrong in the function"):
            failing_cbor_function.remote(42)

        # Verify that the input was submitted as pickle format (default)
        function_map_requests = ctx.get_requests("FunctionMap")
        assert len(function_map_requests) == 1
        function_map_request = function_map_requests[0]
        assert function_map_request.pipelined_inputs[0].input.data_format == api_pb2.DATA_FORMAT_PICKLE


def test_cbor_input_only_function_uses_cbor_input(client, servicer):
    """Test that if a Function has supported_input_formats set to CBOR only in its handle metadata,
    the client will use CBOR encoded FunctionMap when calling it."""

    # Use an existing function from a previous test
    cbor_only_function = Function.from_name("app", "f", client=client)

    with servicer.intercept() as ctx:
        # Mock the FunctionGet response to return metadata with CBOR-only input format
        ctx.add_response(
            "FunctionGet",
            api_pb2.FunctionGetResponse(
                function_id="fu-test-function-id",
                handle_metadata=api_pb2.FunctionHandleMetadata(
                    function_name="f",
                    function_type=api_pb2.Function.FUNCTION_TYPE_FUNCTION,
                    supported_input_formats=[api_pb2.DATA_FORMAT_CBOR],
                    supported_output_formats=[api_pb2.DATA_FORMAT_PICKLE, api_pb2.DATA_FORMAT_CBOR],
                ),
                function=api_pb2.FunctionData(
                    ranked_functions=[api_pb2.FunctionData.RankedFunction(rank=1, function=api_pb2.Function())]
                ),
            ),
        )

        # Call the function remotely
        cbor_only_function.remote(42)

        # Verify that the input was submitted as CBOR format
        function_map_requests = ctx.get_requests("FunctionMap")
        assert len(function_map_requests) == 1
        function_map_request = function_map_requests[0]

        # The client should use CBOR encoding when the function only supports CBOR input
        assert function_map_request.pipelined_inputs[0].input.data_format == api_pb2.DATA_FORMAT_CBOR

        # Verify the CBOR-encoded data can be properly decoded
        cbor_encoded_args = function_map_request.pipelined_inputs[0].input.args
        from modal._serialization import deserialize_data_format

        decoded_args = deserialize_data_format(cbor_encoded_args, api_pb2.DATA_FORMAT_CBOR, client)
        expected_args = [
            [
                42,
            ],
            {},
        ]  # (args, kwargs) tuple
        assert decoded_args == expected_args


@dataclasses.dataclass
class _CustomCborArg:
    x: int


def test_cbor_input_serialization_error_names_offending_type(client, servicer, monkeypatch):
    monkeypatch.setenv("MODAL_ALLOW_PICKLE", "0")
    app = App()

    @app.function(serialized=True)
    def f(arg): ...

    with app.run(client=client):
        with pytest.raises(SerializationError, match="CBOR payload serialization failed: .*_CustomCborArg"):
            f.remote(_CustomCborArg(1))


def test_class_schema_recording(client, servicer):
    app = App("app", include_source=False)

    @app.cls(serialized=True)
    class F:
        b: str = modal.parameter()

        @modal.method()
        def f(self, a: int) -> list[str]: ...

    expected_method_schema = api_pb2.FunctionSchema(
        schema_type=api_pb2.FunctionSchema.FUNCTION_SCHEMA_V1,
        arguments=[
            api_pb2.ClassParameterSpec(
                name="a",
                full_type=api_pb2.GenericPayloadType(
                    base_type=api_pb2.PARAM_TYPE_INT,
                ),
            )
        ],
        return_type=api_pb2.GenericPayloadType(
            base_type=api_pb2.PARAM_TYPE_LIST,
            sub_types=[
                api_pb2.GenericPayloadType(
                    base_type=api_pb2.PARAM_TYPE_STRING,
                )
            ],
        ),
    )

    deploy_app(app, client=client)
    (constructor_arg,) = modal.cls._get_constructor_args(typing.cast(modal.Cls, F))
    assert constructor_arg.name == "b"
    assert constructor_arg.full_type == api_pb2.GenericPayloadType(base_type=api_pb2.PARAM_TYPE_STRING)

    method_schemas = modal.cls._get_method_schemas(typing.cast(modal.Cls, F))
    method_schema = F(b="hello").f._get_schema()  # type: ignore  # mypy dataclass_transform bug

    assert method_schema == expected_method_schema
    assert method_schemas["f"] == expected_method_schema

    # Test lazy lookups
    lazy_cls = modal.Cls.from_name("app", "F", client=client)
    assert modal.cls._get_method_schemas(lazy_cls) == method_schemas
    (looked_up_construct_arg,) = modal.cls._get_constructor_args(lazy_cls)
    assert looked_up_construct_arg == constructor_arg


@pytest.mark.parametrize("reason", [None, 0, api_pb2.FunctionLookupError.REASON_CLASS_NAME_USED])
def test_class_lookup_error_details(client, servicer, reason):
    message = "Lookup failed" if reason == 1 else "Object 'MyClass' is a Class, not a Function."

    async def fail_lookup(servicer, stream):
        await stream.recv_message()
        details = [] if reason is None else [api_pb2.FunctionLookupError(reason=reason)]
        raise GRPCError(Status.NOT_FOUND, message, details=details)

    with servicer.intercept() as ctx:
        ctx.set_responder("FunctionGet", fail_lookup)
        with pytest.raises(NotFoundError) as exc:
            Function.from_name("app", "MyClass").hydrate(client=client)

    if reason == api_pb2.FunctionLookupError.REASON_CLASS_NAME_USED:
        assert "modal.Cls.from_name" in str(exc.value)
    else:
        assert message in str(exc.value)
        assert "modal.Cls.from_name" not in str(exc.value)


def test_failed_lookup_error(client, servicer):
    with pytest.raises(NotFoundError, match="Lookup failed for Function 'f' from the 'app' app"):
        Function.from_name("app", "f").hydrate(client=client)

    with pytest.raises(NotFoundError, match="in the 'some-env' environment"):
        Function.from_name("app", "f", environment_name="some-env").hydrate(client=client)


def test_function_from_id(client, servicer):
    lookup_app = App(include_source=False)

    @lookup_app.function(serialized=True)
    def looked_up_function():
        pass

    with lookup_app.run(client=client):
        function_id = looked_up_function.object_id

    with servicer.intercept() as ctx:
        function = Function.from_id(function_id, client=client)
        function_impl = synchronizer._translate_in(function)
        assert not function_impl._is_hydrated
        assert not ctx.get_requests("FunctionGetById")

        function.hydrate()

        (request,) = ctx.get_requests("FunctionGetById")
        assert request.function_id == function_id
        assert function.object_id == function_id
        assert function_impl._is_hydrated


def test_function_from_id_failed_lookup(client):
    with pytest.raises(NotFoundError, match="Lookup failed for Function 'fu-does-not-exist'"):
        Function.from_id("fu-does-not-exist", client=client).hydrate()


@pytest.mark.parametrize(
    ("function", "error"),
    [
        (api_pb2.FunctionData(is_server=True), "is a Server"),
    ],
)
def test_function_from_id_rejects_other_types(client, servicer, function, error):
    async def function_get_by_id(servicer, stream):
        await stream.recv_message()
        await stream.send_message(api_pb2.FunctionGetByIdResponse(function=function))

    with servicer.intercept() as ctx:
        ctx.set_responder("FunctionGetById", function_get_by_id)
        with pytest.raises(InvalidError, match=error) as exc_info:
            Function.from_id("fu-123", client=client).hydrate()


@pytest.fixture
def class_function_id(client, servicer):
    app = App("class-function-lookup", include_source=False)

    @app.cls(serialized=True, cpu=2, memory=1024, min_containers=1)
    class MyCls:
        @modal.method()
        def method(self):
            pass

    result = deploy_app(app, client=client)
    return servicer.app_objects[result.app_id]["MyCls.*"]


@pytest.mark.parametrize("has_data", [False, True])
def test_function_from_id_class_observability(client, servicer, class_function_id, has_data):
    function = Function.from_id(class_function_id, client=client)
    assert not function._is_hydrated
    method = modal.Cls.from_name("class-function-lookup", "MyCls", client=client)().method
    assert function.info() == method.info()
    assert function.object_id == class_function_id
    assert function.get_web_url() == ""
    assert function.autoscaler.settings().min_containers == 1

    count = 3 if has_data else 0
    with servicer.intercept() as ctx:
        ctx.add_response("FunctionGetCurrentStats", api_pb2.FunctionStats(backlog=count))
        assert function.get_current_stats().backlog == count

        ctx.add_response(
            "FunctionGetTimeRangeStats", api_pb2.FunctionGetTimeRangeStatsResponse(input_success_count=count)
        )
        assert function.stats().input_success_count == count

        batches = []
        if has_data:
            batches.append(
                api_pb2.TaskLogsBatch(
                    function_id=class_function_id,
                    items=[
                        api_pb2.TaskLogs(
                            data="hello\n", file_descriptor=api_pb2.FILE_DESCRIPTOR_STDOUT, timestamp=time.time()
                        )
                    ],
                )
            )

        async def fetch_logs(servicer, stream):
            await stream.recv_message()
            await stream.send_message(api_pb2.AppFetchLogsResponse(batches=batches))

        ctx.set_responder("AppFetchLogs", fetch_logs)
        assert [str(log) for log in function.logs.tail(1)] == (["hello\n"] if has_data else [])
        assert ctx.get_requests("AppFetchLogs")[0].function_id == class_function_id

        ctx.add_response("MetricsGetInfo", api_pb2.MetricsGetInfoResponse())
        assert function.metrics.schema() == {}


_CLASS_FUNCTION_BLOCKED_OPERATIONS = [
    ("remote", lambda f: f.remote()),
    ("remote_gen", lambda f: list(f.remote_gen())),
    ("spawn", lambda f: f.spawn()),
    ("map", lambda f: list(f.map([1]))),
    ("starmap", lambda f: list(f.starmap([(1,)]))),
    ("for_each", lambda f: f.for_each([1])),
    ("spawn_map", lambda f: f.spawn_map([1])),
    ("experimental_spawn_map", lambda f: f.experimental_spawn_map([1])),
    ("_experimental_spawn", lambda f: f._experimental_spawn()),
    ("with_options", lambda f: f.with_options(cpu=2).hydrate()),
    ("with_concurrency", lambda f: f.with_concurrency(max_inputs=2).hydrate()),
    ("with_batching", lambda f: f.with_batching(max_batch_size=2, wait_ms=100).hydrate()),
    ("with_options", lambda f: f.with_options(cpu=2).with_concurrency(max_inputs=2).remote()),
]


_CLASS_FUNCTION_ALLOWED_APIS = {
    "name",
    "logs",
    "metrics",
    "info",
    "stats",
    "get_current_stats",
    "get_web_url",
    "autoscaler",
    "update_autoscaler",
}


@pytest.mark.parametrize("hydrated", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("kwargs", [{}, {"min_containers": 2, "max_containers": 5}])
def test_function_from_id_class_updates_autoscaler(client, servicer, class_function_id, hydrated, legacy, kwargs):
    function = Function.from_id(class_function_id, client=client)
    if hydrated:
        function.hydrate()

    with servicer.intercept() as ctx:
        if legacy:
            with pytest.warns(DeprecationError, match=r"`Function.update_autoscaler\(\)` is deprecated"):
                settings = function.update_autoscaler(**kwargs)
        else:
            settings = function.autoscaler.update(**kwargs)

    requests = ctx.get_requests("FunctionUpdateSchedulingParams")
    assert len(requests) == 1
    assert requests[0].function_id == class_function_id
    assert requests[0].settings == api_pb2.AutoscalerSettings(**kwargs)
    assert settings.min_containers == kwargs.get("min_containers", 1)
    assert settings.max_containers == kwargs.get("max_containers")


def test_function_from_id_class_autoscaler_rejects_invalid_settings(client, servicer, class_function_id):
    function = Function.from_id(class_function_id, client=client)
    with servicer.intercept() as ctx:
        with pytest.raises(InvalidError, match="min_containers.*nonnegative"):
            function.autoscaler.update(min_containers=-2)
    assert not ctx.get_requests("FunctionUpdateSchedulingParams")


_CLASS_FUNCTION_IRRELEVANT_APIS = {
    "from_id",
    "from_name",
    "hydrate",
    "object_id",
    "is_hydrated",
    "client",
    "local",
    "app",
    "get_dashboard_url",
}


def test_function_from_id_class_public_api_classification():
    # Require an explicit observability-only classification for every public API.
    public = {name for name in dir(modal.Function) if not name.startswith("_")}
    blocked = {name for name, _ in _CLASS_FUNCTION_BLOCKED_OPERATIONS}
    unclassified = public - _CLASS_FUNCTION_ALLOWED_APIS - blocked - _CLASS_FUNCTION_IRRELEVANT_APIS
    assert not unclassified, (
        f"Classify new public Function attributes for observability-only handles: {sorted(unclassified)}"
    )


@pytest.mark.parametrize("hydrated", [False, True])
@pytest.mark.parametrize("operation_name, operation", _CLASS_FUNCTION_BLOCKED_OPERATIONS)
def test_function_from_id_class_blocks_invocation(
    client, servicer, class_function_id, operation_name, operation, hydrated
):
    function = Function.from_id(class_function_id, client=client)
    if hydrated:
        function.hydrate()
    with servicer.intercept() as ctx:
        with pytest.raises(InvalidError) as exc_info:
            operation(function)
    assert str(exc_info.value) == (
        f"`{class_function_id}` belongs to the Cls `MyCls`. A Function loaded with "
        "`Function.from_id` only supports `.name`, `.logs`, `.metrics`, `.info()`, `.stats()`, "
        "`.get_current_stats()`, `.get_web_url()`, `.autoscaler` and `.update_autoscaler()`. "
        "Use `modal.Cls.from_name(...)` to invoke all other methods."
    )
    assert not ctx.get_requests("FunctionBindParams")
    assert not ctx.get_requests("FunctionMap")
    assert not ctx.get_requests("FunctionUpdateSchedulingParams")


@pytest.mark.parametrize("decorator", ["function", "cls"])
def test_experimental_options(client, servicer, decorator):
    app = App(include_source=False)

    experimental_options = {"foo": 2, "bar": True}

    if decorator == "function":

        @app.function(serialized=True, experimental_options=experimental_options)
        def f():
            pass

    else:

        @app.cls(serialized=True, experimental_options=experimental_options)
        class C:
            @modal.method()
            def f(self):
                pass

    with servicer.intercept() as ctx:
        with app.run(client=client):
            ...

    assert ctx.get_requests("FunctionCreate")[0].function.experimental_options == {"foo": "2", "bar": "True"}


def test_restrict_modal_access(client, servicer):
    app = App(include_source=False)

    @app.function(serialized=True, restrict_modal_access=True)
    def f():
        pass

    with servicer.intercept() as ctx:
        with app.run(client=client):
            pass

    assert ctx.get_requests("FunctionCreate")[0].function.untrusted == True

    # Test that by default, untrusted is False
    app2 = App()

    @app2.function(serialized=True)
    def g():
        pass

    with servicer.intercept() as ctx:
        with app2.run(client=client):
            pass

    assert ctx.get_requests("FunctionCreate")[0].function.untrusted == False


def test_single_use_containers(client, servicer):
    app = App(include_source=False)

    @app.function(serialized=True, single_use_containers=True)
    def f():
        pass

    with servicer.intercept() as ctx:
        with app.run(client=client):
            pass

    request = ctx.pop_request("FunctionCreate")
    assert request.function.max_inputs == 1
    assert request.function.single_use_containers == True


def test_max_inputs(client, servicer):
    app = App(include_source=False)

    with pytest.warns(DeprecationError, match=r"`max_inputs`.+`single_use_containers=True`"):
        decorator = app.function(serialized=True, max_inputs=1)

    @decorator
    def f():
        pass

    with servicer.intercept() as ctx:
        with app.run(client=client):
            pass

    request = ctx.pop_request("FunctionCreate")
    assert request.function.max_inputs == 1
    assert request.function.single_use_containers == True

    with pytest.raises(InvalidError, match="`max_inputs=1`"):
        app.function(max_inputs=2)


# These test and the two below it pass on their own but fail with this error when all the tests are run:
# `modal.exception.NotFoundError: Volume ('my-vol', 'main') not found`
# So there's some interaction happening that needs to be fixed.
@pytest.mark.skip()
def test_input_above_limit_does_blob_upload(client, servicer, blob_server):
    # Setting max_object_size_bytes to 1 should cause input to be blob uploaded
    servicer.max_object_size_bytes = 1
    _, blobs, _, _ = blob_server
    with app.run(client=client):
        assert foo.remote(2, 4) == 20
        assert len(servicer.cleared_function_calls) == 1
    assert len(blobs) == 1


@pytest.mark.skip()
def test_input_above_limit_does_not_blob_upload(client, servicer, blob_server):
    # Setting max_object_size_bytes to 1000 should cause input to not be blob uploaded
    servicer.max_object_size_bytes = 1000
    _, blobs, _, _ = blob_server
    with app.run(client=client):
        assert foo.remote(2, 4) == 20
        assert len(servicer.cleared_function_calls) == 1
    assert len(blobs) == 0


@pytest.mark.skip()
def test_unset_input_limit_does_not_blob_upload(client, servicer, blob_server):
    # This forces the max_object_size_bytes to not be set at all in the proto message. The client should detect this,
    # use the default MAX_OBJECT_SIZE_BYTES value, and not therefore not blob upload our small input.
    servicer.max_object_size_bytes = None
    _, blobs, _, _ = blob_server
    with app.run(client=client):
        assert foo.remote(2, 4) == 20
        assert len(servicer.cleared_function_calls) == 1
    assert len(blobs) == 0


def test_function_call_iter(client, servicer):
    """Test the .iter() method on FunctionCall objects."""
    dummy_function = app.function()(dummy)
    with app.run(client=client):
        # Use experimental_spawn_map to create a FunctionCall with multiple inputs
        fc = dummy_function.experimental_spawn_map([2, 3, 4, 5, 6])

        # Test iterating over all outputs
        results = []
        for result in fc.iter(end=5):
            results.append(result)

        expected_results = [4, 9, 16, 25, 36]
        assert results == expected_results

        # Test without specifying end_index
        results = []
        for result in fc.iter():
            results.append(result)

        assert len(results) == 5
        assert results == expected_results

        # Test iterating over a subset
        subset_results = []
        for result in fc.iter(start=1, end=3):
            subset_results.append(result)

        # Verify subset results
        assert len(subset_results) == 2
        expected_subset = [9, 16]
        assert subset_results == expected_subset


timeout_app = App("timeout-app", include_source=False)


@timeout_app.function(startup_timeout=14)
def hello():
    pass


def test_startup_timeout(client, servicer):
    with servicer.intercept() as ctx:
        with timeout_app.run(client=client):
            pass

    function_creates_requests: list[api_pb2.FunctionCreateRequest] = ctx.get_requests("FunctionCreate")
    assert len(function_creates_requests) == 1
    function_request = function_creates_requests[0]
    assert function_request.function.startup_timeout_secs == 14


timeout_app_default = App("timeout-app-default", include_source=False)


@timeout_app_default.function(timeout=23)
def hello2():
    pass


def test_startup_timeout_default_copies_timeout(client, servicer):
    with servicer.intercept() as ctx:
        with timeout_app_default.run(client=client):
            pass

    function_creates_requests: list[api_pb2.FunctionCreateRequest] = ctx.get_requests("FunctionCreate")
    assert len(function_creates_requests) == 1
    function_request = function_creates_requests[0]
    assert function_request.function.startup_timeout_secs == 23


@pytest.mark.asyncio
async def test_function_call_from_id_is_not_async(monkeypatch):
    # assert that FunctionCall.from_id doesn't do any synchronicity stuff
    forbidden_calls = MagicMock()

    monkeypatch.setattr("modal._utils.async_utils.synchronizer._run_function_sync", forbidden_calls)
    monkeypatch.setattr("modal._utils.async_utils.synchronizer._run_function_async", forbidden_calls)
    # assert there is a deprecation warning emitted#
    with pytest.warns(DeprecationError, match=r"Please use FunctionCall\.from_id\("):
        fc = await FunctionCall.from_id.aio("fc-123")  # type: ignore
    assert isinstance(fc, FunctionCall)  # should return wrapper type

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fc2 = FunctionCall.from_id("fc-123")
    assert isinstance(fc2, FunctionCall)  # should return wrapper type

    forbidden_calls.assert_not_called()
    # there should also be no warnings about sync usage in async contexts:
    assert len(record) == 0


def test_function_get_current_stats(client, servicer):
    f = Function.from_name("dummy-app", "func", client=client)
    function_id = "fu-1"
    function_stats_msg = api_pb2.FunctionStats(backlog=1, num_total_tasks=2, num_running_inputs=3, input_headroom=4)

    async def get_current_stats(servicer, stream):
        msg = await stream.recv_message()
        assert msg.function_id == function_id
        await stream.send_message(function_stats_msg)

    with servicer.intercept() as ctx:
        ctx.set_responder("FunctionGetCurrentStats", get_current_stats)
        ctx.add_response(
            "FunctionGet",
            api_pb2.FunctionGetResponse(
                function_id=function_id,
                function=api_pb2.FunctionData(
                    ranked_functions=[api_pb2.FunctionData.RankedFunction(rank=1, function=api_pb2.Function())]
                ),
            ),
        )

        function_stats = f.get_current_stats()

    assert function_stats.backlog == function_stats_msg.backlog
    assert function_stats.num_total_runners == function_stats_msg.num_total_tasks
    assert function_stats.num_running_inputs == function_stats_msg.num_running_inputs
    assert function_stats.input_headroom == function_stats_msg.input_headroom


def _stats_distribution(unit: str, p50: float, p90: float, p99: float) -> api_pb2.StatsPercentileDistribution:
    return api_pb2.StatsPercentileDistribution(
        unit=unit,
        percentiles=[
            api_pb2.StatsPercentile(percentile_basis_points=5000, value=p50),
            api_pb2.StatsPercentile(percentile_basis_points=9000, value=p90),
            api_pb2.StatsPercentile(percentile_basis_points=9900, value=p99),
        ],
    )


EXAMPLE_FUNCTION = api_pb2.FunctionData(
    ranked_functions=[
        api_pb2.FunctionData.RankedFunction(
            rank=1,
            function=api_pb2.Function(
                function_name="func",
                volume_mounts=[
                    api_pb2.VolumeMount(volume_id="vo-123", mount_path="/tmp"),
                    api_pb2.VolumeMount(volume_id="vo-456", mount_path="/mnt", read_only=True),
                ],
                cloud_bucket_mounts=[
                    api_pb2.CloudBucketMount(
                        bucket_name="bucket-name",
                        mount_path="/dev",
                        bucket_type=api_pb2.CloudBucketMount.BucketType.S3,
                    )
                ],
            ),
        )
    ]
)


@pytest.mark.parametrize("active_count", [0, 37])
def test_function_stats(client, servicer, active_count):
    f = Function.from_name("dummy-app", "func", client=client)
    function_id = "fu-1"
    since = datetime(2026, 8, 20, 12, tzinfo=UTC)
    until = since + timedelta(hours=2)
    historical_response = api_pb2.FunctionGetTimeRangeStatsResponse(
        input_success_count=100,
        input_failure_count=5,
        input_timeout_count=2,
        input_running_at_end_count=3,
        input_percentile_stats={
            "execution_time": _stats_distribution("seconds", 1.0, 2.0, 4.0),
            "end_to_end_latency": _stats_distribution("seconds", 1.5, 3.0, 6.0),
        },
        container_total_count=active_count,
        container_started_count=20,
        container_error_count=4,
        container_creating_at_end_count=2,
        container_percentile_stats={
            "startup_time": _stats_distribution("seconds", 0.25, 0.5, 1.0),
            "cpu_usage": _stats_distribution("cores", 0.1, 0.4, 0.8),
            "memory_usage": _stats_distribution("GiB", 0.2, 0.5, 1.0),
        },
        variant_count=4,
    )
    historical_response.since.FromDatetime(since)
    historical_response.until.FromDatetime(until)

    with servicer.intercept() as ctx:
        ctx.add_response(
            "FunctionGet",
            api_pb2.FunctionGetResponse(function_id=function_id, function=EXAMPLE_FUNCTION),
        )
        ctx.add_response("FunctionGetTimeRangeStats", historical_response)
        stats = f.stats(since=since, until=until, all_variants=True)

    historical_request = ctx.pop_request("FunctionGetTimeRangeStats")
    assert historical_request.function_id == function_id
    assert historical_request.since.ToDatetime(tzinfo=UTC) == since
    assert historical_request.until.ToDatetime(tzinfo=UTC) == until
    assert historical_request.rollup
    assert ctx.get_requests("FunctionGetCurrentStats") == []

    assert stats.since == since
    assert stats.until == until
    assert stats.input_success_count == 100
    assert stats.input_failure_count == 5
    assert stats.input_timeout_count == 2
    assert stats.input_running_at_end_count == 3
    assert set(stats.input_percentile_stats) == {"execution_time", "end_to_end_latency"}
    execution_time = stats.input_percentile_stats["execution_time"]
    assert execution_time.unit == "seconds"
    assert [(percentile.percentile, percentile.value) for percentile in execution_time.percentiles] == [
        (50.0, 1.0),
        (90.0, 2.0),
        (99.0, 4.0),
    ]
    assert stats.container_total_count == active_count
    assert stats.container_started_count == 20
    assert stats.container_error_count == 4
    assert stats.container_creating_at_end_count == 2
    assert set(stats.container_percentile_stats) == {"startup_time", "cpu_usage", "memory_usage"}
    assert stats.container_percentile_stats["startup_time"].unit == "seconds"
    assert stats.container_percentile_stats["cpu_usage"].unit == "cores"
    assert stats.container_percentile_stats["memory_usage"].unit == "GiB"
    assert stats.variant_count == 4
    assert stats.all_variants


def test_function_stats_default_time_range(client, servicer):
    f = Function.from_name("dummy-app", "func", client=client)
    response_since = datetime(2026, 8, 20, 12, tzinfo=UTC)
    response_until = response_since + timedelta(hours=1)
    response = api_pb2.FunctionGetTimeRangeStatsResponse()
    response.since.FromDatetime(response_since)
    response.until.FromDatetime(response_until)

    before = datetime.now(UTC)
    with servicer.intercept() as ctx:
        ctx.add_response(
            "FunctionGet",
            api_pb2.FunctionGetResponse(
                function_id="fu-1",
                function=EXAMPLE_FUNCTION,
            ),
        )
        ctx.add_response("FunctionGetTimeRangeStats", response)
        stats = f.stats()
    after = datetime.now(UTC)

    request = ctx.pop_request("FunctionGetTimeRangeStats")
    requested_since = request.since.ToDatetime(tzinfo=UTC)
    requested_until = request.until.ToDatetime(tzinfo=UTC)
    assert before <= requested_until <= after
    assert requested_until - requested_since == timedelta(hours=1)
    assert not request.rollup
    assert stats.variant_count == 0
    assert not stats.all_variants
    assert ctx.get_requests("FunctionGetCurrentStats") == []


def test_function_stats_rejects_invalid_time_range(client, servicer):
    f = Function.from_name("dummy-app", "func", client=client)
    now = datetime.now(UTC)
    with servicer.intercept() as ctx:
        ctx.add_response(
            "FunctionGet",
            api_pb2.FunctionGetResponse(
                function_id="fu-1",
                function=EXAMPLE_FUNCTION,
            ),
        )
        with pytest.raises(InvalidError, match="must be before"):
            f.stats(since=now, until=now)

    assert ctx.get_requests("FunctionGetTimeRangeStats") == []


def test_function_duplicate_volume_mounts(client, servicer):
    """Regression test: same volume from_name called twice creates different objects."""
    test_app = modal.App()
    vol_a = modal.Volume.from_name("test-vol", create_if_missing=True)
    vol_b = modal.Volume.from_name("test-vol", create_if_missing=True)

    # These are different Python objects but represent the same volume
    assert vol_a is not vol_b

    # Use existing global `foo` function, add volumes via app.function
    func = test_app.function(volumes={"/a": vol_a, "/b": vol_b})(plain_function_for_volume_test)

    # Decoration succeeds, but should raise an error at load time (when app runs)
    # when the volumes are hydrated and we discover they have the same object_id
    with pytest.raises(InvalidError, match="same.*[Vv]olume.*multiple"):
        with test_app.run(client=client):
            pass  # Error should occur during function load


def test_function_from_name_version(client, servicer):
    f = Function.from_name("dummy-app", "func", version=1, client=client)
    function_id = "fu-1"

    with servicer.intercept() as ctx:
        ctx.add_response(
            "FunctionGet",
            api_pb2.FunctionGetResponse(
                function_id=function_id,
                function=api_pb2.FunctionData(
                    ranked_functions=[api_pb2.FunctionData.RankedFunction(rank=1, function=api_pb2.Function())]
                ),
            ),
        )
        f.hydrate()

    req: api_pb2.FunctionGetRequest = ctx.pop_request("FunctionGet")
    assert req.app_version == 1


fn_info_app = App(name="fn-info-app")


@fn_info_app.function(cpu=(1, 2), memory=3, gpu=["L40S:2", "H100"], ephemeral_disk=4, cloud="aws")
def fn_info_fn(x: int):
    return x * x


def test_function_info_local():
    info: FunctionInfo = fn_info_fn.info()
    assert info.cpu == (1, 2)
    assert info.memory_mib == 3
    assert info.gpus == [("L40S", 2), ("H100", 1)]
    assert info.ephemeral_disk_mib == 4
    assert info.cloud == "aws"

    assert not fn_info_fn._is_hydrated


def test_function_info_remote(client, servicer):
    f = Function.from_name("dummy-app", "func", client=client)
    function_id = "fu-1"

    with servicer.intercept() as ctx:
        ctx.add_response(
            "FunctionGet",
            api_pb2.FunctionGetResponse(
                function_id=function_id,
                function=api_pb2.FunctionData(
                    ranked_functions=[
                        api_pb2.FunctionData.RankedFunction(
                            rank=1,
                            function=api_pb2.Function(
                                function_name="func",
                                volume_mounts=[
                                    api_pb2.VolumeMount(volume_id="vo-123", mount_path="/tmp"),
                                    api_pb2.VolumeMount(volume_id="vo-456", mount_path="/mnt", read_only=True),
                                ],
                                cloud_bucket_mounts=[
                                    api_pb2.CloudBucketMount(
                                        bucket_name="bucket-name",
                                        mount_path="/dev",
                                        bucket_type=api_pb2.CloudBucketMount.BucketType.S3,
                                    )
                                ],
                            ),
                        )
                    ]
                ),
            ),
        )

        info = f.info()
        assert f._is_hydrated

        assert info.volumes == {
            "/tmp": VolumeMountInfo(
                name=None,
                volume_id="vo-123",
                read_only=False,
                sub_path=None,
            ),
            "/mnt": VolumeMountInfo(
                name=None,
                volume_id="vo-456",
                read_only=True,
                sub_path=None,
            ),
        }

        assert info.cloud_bucket_mounts == {
            "/dev": CloudBucketMountInfo(
                bucket_name="bucket-name",
                bucket_type="s3",
                read_only=False,
                key_prefix=None,
            )
        }


def test_function_info_refresh(client):
    app = App()

    @app.function(cpu=2, serialized=True)
    def f(x: int):
        return x + 1

    deploy_app(app, "test_function_info_redeploy", client=client)

    handle = f

    info: FunctionInfo = handle.info()
    assert info.cpu == 2

    f = app.function(cpu=3, serialized=True)(f._raw_f_)

    deploy_app(app, "test_function_info_redeploy", client=client)

    new_info = handle.info(refresh=True)
    assert new_info.cpu == 3


@fn_info_app.function(cpu=(1, 2), memory=3, ephemeral_disk=4, cloud="aws")
def fn_info_with_options_fn(x: int):
    return x * x * x


def test_function_info_with_options():
    info: FunctionInfo = fn_info_with_options_fn.info()

    assert info.cpu == (1, 2)
    assert info.memory_mib == 3
    assert info.ephemeral_disk_mib == 4
    assert info.cloud == "aws"
    assert info.timeout == 300
    assert info.max_retries is None

    variant = fn_info_with_options_fn.with_options(
        cpu=(5, 6), memory=(7, 8), region=["eu", "us-west-2"], timeout=301, retries=1
    )
    new_info: FunctionInfo = variant.info()

    assert new_info.cpu == (5, 6)
    assert new_info.memory_mib == (7, 8)
    assert new_info.regions == ["eu", "us-west-2"]
    assert new_info.cloud == "aws"
    assert new_info.timeout == 301
    assert new_info.max_retries == 1


with_options_info_app = App()


@with_options_info_app.function(cpu=2, serialized=True)
def h(x: int):
    return x + 1


def test_remote_function_info_with_options(client):
    deploy_app(with_options_info_app, "test_function_info_with_options_deployed", client=client)

    handle = Function.from_name(
        "test_function_info_with_options_deployed",
        "h",
        client=client,
    )
    variant = handle.with_options(cpu=3)
    assert not variant._is_hydrated

    info = variant.info()
    assert variant._is_hydrated
    assert info.cpu == 3


webapp_info = App()


@webapp_info.function()
@modal.fastapi_endpoint(method="HEAD", requires_proxy_auth=False)
def web_function(): ...


@webapp_info.function()
@modal.web_server(port=1234, requires_proxy_auth=True)
def web_server(): ...


@webapp_info.function()
@modal.asgi_app(requires_proxy_auth=False)
def asgi_app_info(): ...


@webapp_info.function()
@modal.wsgi_app(requires_proxy_auth=True)
def wsgi_app(): ...


@pytest.mark.parametrize(
    "handle,expected",
    [
        (web_function, FunctionInfo.WebInfo(web_url="", method="HEAD", unauthenticated=True)),
        (web_server, FunctionInfo.WebInfo(web_url="", method=None, unauthenticated=False)),
        (asgi_app_info, FunctionInfo.WebInfo(web_url="", method=None, unauthenticated=True)),
        (wsgi_app, FunctionInfo.WebInfo(web_url="", method=None, unauthenticated=False)),
    ],
)
def test_webhook_config_in_info(client, handle: Function, expected: FunctionInfo.WebInfo):
    info = handle.info().web_info
    assert info is not None
    assert info == expected


def test_image_info(client):
    builder_app = App()
    with builder_app.run(client=client):
        Image.debian_slim("3.12").build(builder_app).publish("named-image", client=client)

    app = App(image=Image.debian_slim("3.13"))
    anon_image = Image.debian_slim("3.11").pip_install("aiohttp")
    named_image = Image.from_name("named-image")

    @app.function(serialized=True)
    def f_default_image():
        pass

    @app.function(serialized=True, image=anon_image)
    def f_anon_image():
        pass

    @app.function(serialized=True, image=named_image)
    def f_named_image():
        pass

    assert f_default_image.info().image_info == FunctionInfo.ImageInfo(None, None)

    # Ideally this would not have two `None`s, see todo in the image_info constructor in
    # `_functions.py`
    assert f_anon_image.info().image_info == FunctionInfo.ImageInfo(None, None)

    assert f_named_image.info().image_info == FunctionInfo.ImageInfo("named-image", None)

    with app.run(client=client):
        assert f_default_image.info(refresh=True).image_info.image_id is not None
        assert f_anon_image.info(refresh=True).image_info.image_id is not None
        assert f_named_image.info(refresh=True).image_info.image_id is not None


def test_cluster_info():
    app = App()

    @app.function(serialized=True)
    def no_cluster():
        pass

    @app.function(serialized=True, experimental_options={"fabric_size": 2})
    @modal.clustered(size=10, rdma=True)
    def has_fabric():
        pass

    @app.function(serialized=True)
    @modal.clustered(size=8, rdma=False)
    def has_none_fabric():
        pass

    assert no_cluster.info().cluster_info is None
    assert has_fabric.info().cluster_info == FunctionInfo.ClusterInfo(size=10, rdma=True, fabric_size=2)
    assert has_none_fabric.info().cluster_info == FunctionInfo.ClusterInfo(size=8, rdma=False, fabric_size=None)


def test_batching_concurrency_info(client):
    app = App()

    @app.function(serialized=True)
    def nothing():
        pass

    @app.function(serialized=True)
    @modal.batched(max_batch_size=10, wait_ms=1)
    def batched():
        pass

    @app.function(serialized=True)
    @modal.concurrent(max_inputs=10, target_inputs=2)
    def concurrent():
        pass

    assert nothing.info().batching_info is None
    assert nothing.info().concurrency_info is None

    assert batched.info().batching_info == FunctionInfo.BatchingInfo(max_batch_size=10, wait_ms=1)
    assert batched.info().concurrency_info is None

    assert concurrent.info().batching_info is None
    assert concurrent.info().concurrency_info == FunctionInfo.ConcurrencyInfo(max_inputs=10, target_inputs=2)

    with_batching = nothing.with_batching(max_batch_size=8, wait_ms=2)
    with_concurrency = nothing.with_concurrency(max_inputs=12, target_inputs=4)

    assert with_batching.info().batching_info == FunctionInfo.BatchingInfo(max_batch_size=8, wait_ms=2)
    assert with_batching.info().concurrency_info is None

    assert with_concurrency.info().batching_info is None
    assert with_concurrency.info().concurrency_info == FunctionInfo.ConcurrencyInfo(max_inputs=12, target_inputs=4)


def test_restricted_function_info():
    app = App()

    @app.function(serialized=True)
    def open():
        pass

    @app.function(serialized=True, block_network=True, restrict_modal_access=True, single_use_containers=True)
    def restricted():
        pass

    open_info: FunctionInfo = open.info()
    restricted_info: FunctionInfo = restricted.info()

    assert not open_info.block_network
    assert not open_info.restrict_modal_access
    assert not open_info.single_use_containers

    assert restricted_info.block_network
    assert restricted_info.restrict_modal_access
    assert restricted_info.single_use_containers
