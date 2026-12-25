# Copyright Modal Labs 2022

import asyncio
import base64
import hashlib
import io
import pytest
import random
import tracemalloc
from dataclasses import replace
from unittest.mock import AsyncMock

from grpclib import Status

import modal
from modal._utils import blob_utils
from modal._utils.async_utils import synchronize_api, synchronizer
from modal._utils.blob_utils import (
    MULTIPART_INFLIGHT_BYTES_MIN,
    FunctionBlobTarget,
    _blob_upload_with_fallback,
    _ByteBudget,
    _get_multipart_inflight_budget,
    blob_download as _blob_download,
    blob_upload as _blob_upload,
    blob_upload_file as _blob_upload_file,
    blob_upload_with_results as _blob_upload_with_results,
)
from modal._utils.hash_utils import get_md5_base64, get_part_sha256s_base64, get_sha256_base64
from modal.exception import ConflictError, ExecutionError
from modal_proto import api_pb2
from test.conftest import servicer_factory

blob_upload = synchronize_api(_blob_upload)
blob_download = synchronize_api(_blob_download)
blob_upload_file = synchronize_api(_blob_upload_file)
blob_upload_with_results = synchronize_api(_blob_upload_with_results)


@pytest.mark.asyncio
async def test_blob_put_get(servicer, blob_server, client):
    # Upload
    blob_id = await blob_upload.aio(b"Hello, world", client._stub)

    # Download
    data = await blob_download.aio(blob_id, client._stub)
    assert data == b"Hello, world"


@pytest.mark.asyncio
async def test_blob_upload_with_fallback_results():
    async def upload(item):
        if item == "r2":
            raise RuntimeError("r2 down")

    blob_id, results = await _blob_upload_with_fallback(
        ["r2", "s3"], ["bl-123:r2", "bl-123"], upload, content_length=1000
    )
    assert blob_id == "bl-123"
    assert [(r.blob_id, r.outcome) for r in results] == [
        ("bl-123:r2", api_pb2.BlobUploadResult.OUTCOME_FAILURE),
        ("bl-123", api_pb2.BlobUploadResult.OUTCOME_SUCCESS),
    ]
    assert results[0].throughput_bytes_s == 0
    assert results[1].throughput_bytes_s > 0

    async def ok(item):
        pass

    blob_id, results = await _blob_upload_with_fallback(["r2", "s3"], ["bl-456:r2", "bl-456"], ok, content_length=1000)
    assert blob_id == "bl-456:r2"
    assert [(r.blob_id, r.outcome) for r in results] == [
        ("bl-456:r2", api_pb2.BlobUploadResult.OUTCOME_SUCCESS),
    ]

    async def fail(item):
        raise RuntimeError("down")

    with pytest.raises(RuntimeError):
        await _blob_upload_with_fallback(["r2", "s3"], ["bl-789:r2", "bl-789"], fail, content_length=1000)


@pytest.mark.asyncio
@pytest.mark.parametrize("threshold", [None, 12, 4])
async def test_blob_put_failure(servicer, blob_server, client, monkeypatch, threshold):
    monkeypatch.setattr(modal._utils.async_utils, "RETRY_N_ATTEMPTS_OVERRIDE", 1)
    if threshold is not None:
        servicer.blob_multipart_threshold = threshold
        monkeypatch.setattr(servicer, "next_blob_id", AsyncMock(return_value="fp-1:0"))
        with pytest.raises(ExecutionError, match="checksum mismatch"):
            await blob_upload.aio(b"Hello, world", client._stub)
        return
    with pytest.raises(ExecutionError):
        await blob_upload.aio(b"FAILURE", client._stub)


@pytest.mark.asyncio
async def test_blob_get_failure(servicer, blob_server, client, monkeypatch):
    monkeypatch.setattr(modal._utils.async_utils, "RETRY_N_ATTEMPTS_OVERRIDE", 1)
    with pytest.raises(ExecutionError):
        await blob_download.aio("bl-failure", client._stub)


@pytest.mark.asyncio
async def test_blob_large(servicer, blob_server, client):
    data = b"*" * 10_000_000
    blob_id = await blob_upload.aio(data, client._stub)
    assert await blob_download.aio(blob_id, client._stub) == data


@pytest.mark.asyncio
async def test_blob_multipart(servicer, blob_server, client, monkeypatch, tmp_path):
    monkeypatch.setattr("modal._utils.blob_utils.DEFAULT_SEGMENT_CHUNK_SIZE", 128)
    multipart_threshold = 1024
    servicer.blob_multipart_threshold = multipart_threshold
    # - set high # of parts, to test concurrency correctness
    # - make last part significantly shorter than rest, creating uneven upload time.
    data_len = (256 * multipart_threshold) + (multipart_threshold // 2)
    data = random.randbytes(data_len)  # random data will not hide byte re-ordering corruption
    blob_id = await blob_upload.aio(data, client._stub)
    assert await blob_download.aio(blob_id, client._stub) == data

    data_len = (256 * multipart_threshold) + (multipart_threshold // 2)
    data = random.randbytes(data_len)  # random data will not hide byte re-ordering corruption
    data_filepath = tmp_path / "temp.bin"
    data_filepath.write_bytes(data)
    with data_filepath.open("rb") as f:
        blob_id = await blob_upload_file.aio(f, client._stub)
    assert await blob_download.aio(blob_id, client._stub) == data


@pytest.fixture
def no_retry_delay(monkeypatch):
    original_sleep = asyncio.sleep

    async def sleep_without_waiting(delay, *args, **kwargs):
        # Retry backoff sleeps for at most 30 seconds. Longer sleeps belong to background tasks that park themselves
        # until shutdown, which must keep waiting.
        await original_sleep(0 if delay <= 30 else delay)

    monkeypatch.setattr("modal._utils.async_utils.asyncio.sleep", sleep_without_waiting)


@pytest.mark.asyncio
@pytest.mark.parametrize("function_blob", [False, True])
@pytest.mark.parametrize(
    "failures",
    [
        ["503"],
        ["200-error"],
        ["200-truncated"],
        ["503", "500", "200-error"],
        ["403"],
        ["<CompleteMultipartUploadResult></CompleteMultipartUploadResult>"],
    ],
)
async def test_blob_multipart_completion(servicer, client, no_retry_delay, monkeypatch, failures, function_blob):
    servicer.blob_multipart_threshold = 1024
    monkeypatch.setattr("modal._utils.blob_utils.FUNCTION_BLOB_SINGLE_PART_LIMIT", 1024)
    monkeypatch.setattr("modal._utils.blob_utils.FUNCTION_BLOB_MIN_PART_LENGTH", 1024)
    servicer.blob_multipart_completion_failures = failures
    data = random.randbytes(4 * 1024 + 512)
    target = client._stub
    if function_blob:
        target = FunctionBlobTarget("fu-123", synchronizer._translate_in(client), servicer.client_addr)

    blob_id, results = await blob_upload_with_results.aio(data, target)

    expected = [api_pb2.BlobUploadResult.OUTCOME_SUCCESS]
    if failures[0] == "403" or failures[0].startswith("<"):
        expected.insert(0, api_pb2.BlobUploadResult.OUTCOME_FAILURE)
    assert [r.outcome for r in results] == expected
    assert blob_id.startswith("fp-" if function_blob else "bl-")
    assert await blob_download.aio(blob_id, target) == data


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "size, fail_status, region",
    [
        (4, None, "us-east"),
        (5, None, ""),
        (4, Status.UNIMPLEMENTED, "us-east"),
        (4, Status.FAILED_PRECONDITION, "us-east"),
        (5, Status.FAILED_PRECONDITION, "us-east"),
        (4, Status.ABORTED, "us-east"),
    ],
)
async def test_function_blob_round_trip(
    servicer, blob_server, client, credentials, monkeypatch, size, fail_status, region
):
    monkeypatch.setattr("modal._utils.blob_utils.FUNCTION_BLOB_SINGLE_PART_LIMIT", 4)
    monkeypatch.setattr("modal._utils.blob_utils.FUNCTION_BLOB_MIN_PART_LENGTH", 4)
    function_blob = fail_status is None
    payload = b"x" * size
    async with servicer_factory(blob_server, credentials) as input_plane:
        input_plane.blob_multipart_threshold = 4
        input_plane.fail_function_blob_create = fail_status
        target = FunctionBlobTarget("fu-123", synchronizer._translate_in(client), input_plane.client_addr, region)
        read_only = replace(target, upload_enabled=False)
        if fail_status == Status.ABORTED:
            with pytest.raises(ConflictError):
                await blob_upload.aio(payload, target)
            assert (await blob_upload.aio(payload, read_only)).startswith("bl-")
            return
        with servicer.intercept() as ctx, input_plane.intercept() as calls:
            blob_id = await blob_upload.aio(payload, target)
            assert await blob_download.aio(blob_id, read_only) == payload

    assert blob_id.startswith("fp-" if function_blob else "bl-")
    creates = [
        (req.function_id, req.content_length, req.content_md5, req.content_sha256_base64, list(req.part_sha256s_base64))
        for req in calls.get_requests("FunctionBlobCreate")
    ]
    part_sha256s = [get_sha256_base64(payload[i : i + 4]) for i in range(0, size, 4)]
    assert creates == [("fu-123", size, "", "", part_sha256s)]
    fallback_hashes = [(req.content_md5, req.content_sha256_base64) for req in ctx.get_requests("BlobCreate")]
    assert fallback_hashes == ([] if function_blob else [(get_md5_base64(payload), get_sha256_base64(payload))])
    assert [req.function_id for req in calls.get_requests("FunctionBlobGet")] == (["fu-123"] if function_blob else [])
    legacy_rpcs = [name for name in ("BlobCreate", "BlobGet") for _ in ctx.get_requests(name)]
    assert legacy_rpcs == ([] if function_blob else ["BlobCreate", "BlobGet"])
    if function_blob:
        for metadata in (input_plane.function_blob_create_metadata, input_plane.function_blob_get_metadata):
            assert metadata["x-modal-auth-token"] == servicer.auth_token
            assert metadata.get("x-modal-input-plane-region") == (region or None)


def test_get_part_sha256s_base64_part_lengths():
    assert get_part_sha256s_base64(b"", 0) == [get_sha256_base64(b"")]
    with pytest.raises(ValueError):
        get_part_sha256s_base64(b"abc", -1)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [4, 8])
async def test_function_blob_checksum_mismatch(servicer, client, monkeypatch, size):
    servicer.blob_multipart_threshold = 4
    monkeypatch.setattr("modal._utils.blob_utils.FUNCTION_BLOB_SINGLE_PART_LIMIT", 4)
    monkeypatch.setattr("modal._utils.blob_utils.FUNCTION_BLOB_MIN_PART_LENGTH", 4)
    get_part_sha256s_base64 = blob_utils.get_part_sha256s_base64
    other = base64.b64encode(hashlib.sha256(b"other").digest()).decode("ascii")

    def corrupted_part_sha256s(*args, **kwargs):
        return [other for _ in get_part_sha256s_base64(*args, **kwargs)]

    monkeypatch.setattr("modal._utils.blob_utils.get_part_sha256s_base64", corrupted_part_sha256s)
    target = FunctionBlobTarget("fu-123", synchronizer._translate_in(client), servicer.client_addr)
    with pytest.raises(ExecutionError, match="Hash mismatch during upload"):
        await blob_upload.aio(b"x" * size, target)


@pytest.mark.asyncio
@pytest.mark.parametrize("as_bytes_io", [False, True])
async def test_blob_multipart_does_not_copy_payload_per_part(servicer, blob_server, client, as_bytes_io):
    """Memory used by a multipart upload of in-memory data must not grow with the number of parts."""
    num_parts = 64
    part_size = 64 * 1024
    servicer.blob_multipart_threshold = part_size
    data = random.randbytes(num_parts * part_size)  # 4 MiB
    source = io.BytesIO(data) if as_bytes_io else data

    # Tracing may already be on (e.g. PYTHONTRACEMALLOC), so measure relative to a baseline and leave it on.
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        if as_bytes_io:
            blob_id = await blob_upload_file.aio(source, client._stub)
        else:
            blob_id = await blob_upload.aio(source, client._stub)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()

    assert await blob_download.aio(blob_id, client._stub) == data
    # ~3.3x when correct (mostly the in-process blob server), ~num_parts (64x) with a copy per part.
    max_payload_copies = 8
    used = peak - baseline
    assert used < max_payload_copies * len(data), (
        f"upload used {used} bytes of traced memory for a {len(data)} byte upload"
    )


@pytest.mark.asyncio
async def test_blob_multipart_inflight_bytes_bounded(servicer, blob_server, client, monkeypatch, tmp_path):
    """Verify that multipart upload respects the byte budget when one is set."""
    chunk_size = 128
    monkeypatch.setattr("modal._utils.blob_utils.DEFAULT_SEGMENT_CHUNK_SIZE", chunk_size)
    multipart_threshold = 1024
    servicer.blob_multipart_threshold = multipart_threshold
    file_size = 128 * multipart_threshold
    byte_budget = file_size // 2
    budget = _ByteBudget(byte_budget)

    min_available = budget._available
    assert min_available > 0
    original_upload_to_s3 = modal._utils.blob_utils._upload_to_s3_url

    async def tracking_upload(*args, **kwargs):
        nonlocal min_available
        min_available = min(min_available, budget._available)
        await asyncio.sleep(0.01)
        return await original_upload_to_s3(*args, **kwargs)

    monkeypatch.setattr("modal._utils.blob_utils._upload_to_s3_url", tracking_upload)

    # Upload file
    data = random.randbytes(file_size)
    path = tmp_path / "temp.bin"
    path.write_bytes(data)
    with path.open("rb") as f:
        blob_id = await blob_upload_file.aio(f, client._stub, byte_budget=budget)

    assert await blob_download.aio(blob_id, client._stub) == data

    assert min_available == 0, "test did not exercise concurrent uploads"


@pytest.mark.parametrize("exc_type", [KeyError, TypeError, RuntimeError, OSError])
def test_get_multipart_inflight_budget_psutil_exception_fallback(monkeypatch, exc_type):
    """psutil.virtual_memory() can raise exceptions beyond ImportError/AttributeError
    (e.g. KeyError on malformed /proc/meminfo). The budget function must still return a
    valid value via the os.sysconf fallback or the hard-coded minimum."""
    import psutil

    original_virtual_memory = psutil.virtual_memory

    def broken_virtual_memory():
        raise exc_type("simulated failure")

    monkeypatch.setattr(psutil, "virtual_memory", broken_virtual_memory)
    result = _get_multipart_inflight_budget()
    assert result >= MULTIPART_INFLIGHT_BYTES_MIN

    monkeypatch.setattr(psutil, "virtual_memory", original_virtual_memory)


def test_sync(blob_server, client):
    # just tests that tests running blocking calls that upload to blob storage don't deadlock
    blob_upload(b"adsfadsf", client._stub)
