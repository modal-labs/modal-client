# Copyright Modal Labs 2022
import asyncio
import dataclasses
import hashlib
import os
import platform
import time
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractContextManager, asynccontextmanager, contextmanager
from io import BytesIO, FileIO
from pathlib import Path, PurePosixPath
from typing import (
    TYPE_CHECKING,
    Any,
    BinaryIO,
    ContextManager,
    cast,
)
from urllib.parse import parse_qs, urlparse

from google.protobuf.timestamp_pb2 import Timestamp
from grpclib import Status
from typing_extensions import Self

from modal_proto import api_pb2
from modal_proto.modal_api_grpc import ModalClientModal

from ..exception import ConflictError, ExecutionError, UnimplementedError
from .async_utils import TaskContext, asyncnullcontext, retry
from .hash_utils import (
    FunctionBlobHashes,
    UploadHashes,
    get_composite_sha256_base64,
    get_part_sha256s_base64,
    get_upload_hashes,
)
from .http_utils import ClientSessionRegistry
from .logger import logger

if TYPE_CHECKING:
    import modal.client

    from .bytes_io_segment_payload import BytesIOSegmentPayload

# Max size for function inputs and outputs.
MAX_OBJECT_SIZE_BYTES = 2 * 1024 * 1024  # 2 MiB

# Max size for async function inputs and outputs.
MAX_ASYNC_OBJECT_SIZE_BYTES = 8 * 1024  # 8 KiB

#  If a file is LARGE_FILE_LIMIT bytes or larger, it's uploaded to blob store (s3) instead of going through grpc
#  It will also make sure to chunk the hash calculation to avoid reading the entire file into memory
LARGE_FILE_LIMIT = 4 * 1024 * 1024  # 4 MiB

# Max parallelism during map calls
BLOB_MAX_PARALLELISM = 20

# read ~16MiB chunks by default
DEFAULT_SEGMENT_CHUNK_SIZE = 2**24

FUNCTION_BLOB_SINGLE_PART_LIMIT = 128 * 1024**2
FUNCTION_BLOB_MIN_PART_LENGTH = 64 * 1024**2
FUNCTION_BLOB_MAX_PART_LENGTH = 1024**3
FUNCTION_BLOB_TARGET_PARTS = 64

# Files larger than this will be multipart uploaded. The server might request multipart upload for smaller files as
# well, but the limit will never be raised.
# TODO(dano): remove this once we stop requiring md5 for blobs
MULTIPART_UPLOAD_THRESHOLD = 1024**3

# Memory budget for multipart uploads.
MULTIPART_INFLIGHT_BYTES_MAX = 2 * 1024**3  # 2 GiB
MULTIPART_INFLIGHT_BYTES_MIN = 256 * 1024 * 1024  # 256 MiB
MULTIPART_INFLIGHT_MEMORY_FRACTION = 0.5  # 50% of RAM


# For block based storage like volumefs2: the size of a block
BLOCK_SIZE: int = 8 * 1024 * 1024


class _ByteBudget:
    """Limits total in-flight bytes across concurrent operations."""

    def __init__(self, total: int):
        self._total = total
        self._available = total
        self._cond = asyncio.Condition()

    @classmethod
    def from_system_memory(cls) -> Self:
        return cls(_get_multipart_inflight_budget())

    @asynccontextmanager
    async def acquire(self, n: int):
        async with self._cond:
            # Wait until enough budget is free. If a single part exceeds the
            # total budget, allow it through once nothing else is in-flight.
            while self._available < min(n, self._total):
                await self._cond.wait()
            self._available -= n
        try:
            yield
        finally:
            async with self._cond:
                self._available += n
                self._cond.notify_all()


def _get_multipart_inflight_budget() -> int:
    """Return a byte budget for concurrent part uploads, scaled to available system memory."""
    try:
        import psutil

        available = psutil.virtual_memory().available
    except Exception:
        try:
            available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (AttributeError, ValueError, OSError):
            return MULTIPART_INFLIGHT_BYTES_MIN

    budget = int(available * MULTIPART_INFLIGHT_MEMORY_FRACTION)
    return max(MULTIPART_INFLIGHT_BYTES_MIN, min(budget, MULTIPART_INFLIGHT_BYTES_MAX))


def _signs_checksum_sha256(url: str) -> bool:
    signed_headers = parse_qs(urlparse(url).query).get("X-Amz-SignedHeaders", [""])[0]
    return "x-amz-checksum-sha256" in signed_headers.split(";")


class UploadForbiddenError(ExecutionError):
    """S3 answered 403 to a presigned request."""


class UploadRejectedError(ExecutionError):
    """S3 answered a presigned request with a 4xx that rejects the parts themselves."""


_S3_REJECTED_CODES = frozenset(
    {
        "BadDigest",
        "EntityTooLarge",
        "EntityTooSmall",
        "InvalidArgument",
        "InvalidDigest",
        "InvalidPart",
        "InvalidPartOrder",
        "InvalidRequest",
        "MalformedXML",
        "MetadataTooLarge",
    }
)


def _s3_error_code(body: str) -> str:
    """The code S3 sent with an error, which names the rejection without repeating the request."""
    rest = body.partition("<Code>")[2]
    return rest.partition("</Code>")[0][:64] if "</Code>" in rest else ""


def _s3_error_type(status: int, code: str = "") -> type[ExecutionError]:
    if status == 403:
        return UploadForbiddenError
    # Only fail permanently on S3 rejections of the parts themselves; transient 4xx responses such as
    # RequestTimeout, ExpiredToken, or 409 conflicts can succeed with fresh presigned URLs.
    if status == 413 or (400 <= status < 500 and code in _S3_REJECTED_CODES):
        return UploadRejectedError
    return ExecutionError


@retry(n_attempts=3, base_delay=0.3, attempt_timeout=None)
async def _upload_to_s3_url(
    upload_url,
    payload: "BytesIOSegmentPayload",
    content_md5_b64: str | None = None,
    content_type: str | None = "application/octet-stream",  # set to None to force omission of ContentType header
    *,
    verify_etag: bool,
    checksum_sha256_b64: str | None = None,
) -> str:
    """Returns the etag of the s3 object, which is a md5 hex checksum of the content when verify_etag is set"""
    with payload.reset_on_error():  # ensure retries read the same data
        headers = {}
        if content_md5_b64 and use_md5(upload_url):
            headers["Content-MD5"] = content_md5_b64
        if content_type:
            headers["Content-Type"] = content_type
        sends_sha256 = bool(checksum_sha256_b64) and _signs_checksum_sha256(upload_url)
        if sends_sha256:
            headers["x-amz-checksum-sha256"] = checksum_sha256_b64

        async with ClientSessionRegistry.get_session().put(
            upload_url,
            data=payload,
            headers=headers,
            skip_auto_headers=["content-type"] if content_type is None else [],
        ) as resp:
            # S3 signal to slow down request rate.
            if resp.status == 503:
                logger.debug("Received SlowDown signal from S3, sleeping for 1 second before retrying.")
                await asyncio.sleep(1)

            if resp.status != 200:
                try:
                    text = await resp.text()
                except Exception:
                    text = "<no body>"

                code = _s3_error_code(text)
                if (
                    "The Content-MD5 you specified did not match what we received." in text
                    or "The SHA256 you specified did not match the calculated checksum." in text
                ):
                    raise _s3_error_type(resp.status, code)(
                        "Hash mismatch during upload. This may be caused by files changing while an upload is in "
                        "progress. Please try again."
                    )

                # S3 repeats the presigned URL in its error, whose query string holds the signature, so it is dropped.
                suffix = f" ({code})" if code else ""
                raise _s3_error_type(resp.status, code)(f"Put to url failed with status {resp.status}{suffix}")

            # client side ETag checksum verification
            # the s3 ETag of a single part upload is a quoted md5 hex of the uploaded content
            etag = resp.headers["ETag"].strip()
            if etag.startswith(("W/", "w/")):  # see https://www.rfc-editor.org/rfc/rfc7232#section-2.3
                etag = etag[2:]
            if etag[0] == '"' and etag[-1] == '"':
                etag = etag[1:-1]
            remote_md5 = etag

            md5_checksum = payload.md5_checksum()
            if verify_etag and md5_checksum and (local_md5_hex := md5_checksum.hexdigest()) != remote_md5:
                raise ExecutionError(f"Local data and remote data checksum mismatch ({local_md5_hex} vs {remote_md5})")
            remote_sha256_b64 = resp.headers.get("x-amz-checksum-sha256")
            if sends_sha256 and remote_sha256_b64 != checksum_sha256_b64:
                raise ExecutionError(
                    f"Local data and remote data checksum mismatch ({checksum_sha256_b64} vs {remote_sha256_b64})"
                )

            return remote_md5


_MULTIPART_COMPLETION_RETRYABLE_STATUSES = frozenset({500, 502, 503, 504})


class RetryableMultipartCompletionError(ExecutionError):
    pass


# The 7 sleeps between the 8 attempts are capped at 1 + 2 + 4 + 8 + 16 + 30 + 30 = 91 seconds in total; jitter only
# shortens them. Individual requests have no timeout, since assembling a large upload can take minutes.
@retry(
    n_attempts=8,
    base_delay=1.0,
    max_delay=30.0,
    attempt_timeout=None,
    retry_on=(RetryableMultipartCompletionError,),
    jitter=0.5,
)
async def _complete_multipart_upload(
    completion_url: str,
    completion_body: bytes,
    expected_composite_checksum: str | None,
    headers: Mapping[str, str] | None = None,
) -> None:
    from aiohttp import ClientError

    try:
        async with ClientSessionRegistry.get_session().post(
            completion_url,
            data=completion_body,
            headers=headers,
            skip_auto_headers=["content-type"],
        ) as resp:
            status = resp.status
            try:
                body = await resp.text()
            except Exception:
                # A 200 response is only a success once its body confirms the assembled object.
                if status == 200:
                    raise
                body = "<no body>"
    except ClientError as exc:
        # The exception repeats the completion URL, whose query string holds the signature.
        raise RetryableMultipartCompletionError(
            f"Error when completing multipart upload: {type(exc).__name__}"
        ) from None

    # S3 expects clients to retry CompleteMultipartUpload on 5xx responses, and on a 200 whose body carries an <Error>.
    code = _s3_error_code(body)
    suffix = f" ({code})" if code else ""
    if status in _MULTIPART_COMPLETION_RETRYABLE_STATUSES or (status == 200 and "<Error>" in body):
        raise RetryableMultipartCompletionError(f"Error when completing multipart upload: {status}{suffix}")
    if status != 200:
        # Includes a 404 for an upload that an earlier attempt may have completed: the object cannot be verified from
        # here.
        raise _s3_error_type(status, code)(f"Error when completing multipart upload: {status}{suffix}")
    if expected_composite_checksum is None:
        if "<CompleteMultipartUploadResult" not in body or "<ETag>" not in body:
            raise ExecutionError(f"Multipart upload completion returned no ETag: {body}")
    elif expected_composite_checksum not in body:
        raise ExecutionError(f"Hash mismatch on multipart upload assembly: {expected_composite_checksum} not in {body}")


def _multipart_completion_body(part_etags: list[str], part_sha256s_base64: list[str] | None) -> bytes:
    completion_parts = ["<CompleteMultipartUpload>"]
    for part_number, etag in enumerate(part_etags, 1):
        checksum = ""
        if part_sha256s_base64:
            checksum = f"\n<ChecksumSHA256>{part_sha256s_base64[part_number - 1]}</ChecksumSHA256>"
        completion_parts.append(
            f"""<Part>\n<PartNumber>{part_number}</PartNumber>\n<ETag>"{etag}"</ETag>{checksum}\n</Part>"""
        )
    completion_parts.append("</CompleteMultipartUpload>")
    return "\n".join(completion_parts).encode("ascii")


async def perform_multipart_upload(
    data_file: BinaryIO | BytesIO | FileIO,
    *,
    content_length: int,
    max_part_size: int,
    part_urls: list[str],
    completion_url: str,
    verify_etag: bool,
    part_sha256s_base64: list[str] | None = None,
    upload_chunk_size: int = DEFAULT_SEGMENT_CHUNK_SIZE,
    progress_report_cb: Callable | None = None,
    byte_budget: _ByteBudget | None = None,
    completion_headers: Mapping[str, str] | None = None,
) -> None:
    from .bytes_io_segment_payload import BytesIOSegmentPayload

    upload_coros = []
    file_offset = 0
    num_bytes_left = content_length

    # Give each part its own IO reader object to avoid needing to
    # lock access to the reader's position pointer.
    data_file_readers: list[BinaryIO]
    if isinstance(data_file, BytesIO):
        # BytesIO(bytes) shares the bytes instead of copying them, unlike BytesIO(getbuffer()).
        content = data_file.getvalue()
        data_file_readers = [BytesIO(content) for _ in range(len(part_urls))]
    else:
        filename = data_file.name
        data_file_readers = [open(filename, "rb") for _ in range(len(part_urls))]

    async def _upload_part(part_url: str, part_payload: "BytesIOSegmentPayload", part_sha256_base64: str | None) -> str:
        # BytesIOSegmentPayload limits the amount of memory used, but here we
        # acquire some extra for additional copies for various buffers based on
        # empirical testing.
        bytes_to_acquire = 4 * part_payload.chunk_size
        async with byte_budget.acquire(bytes_to_acquire) if byte_budget else asyncnullcontext():
            return await _upload_to_s3_url(
                part_url,
                payload=part_payload,
                content_type=None,
                verify_etag=verify_etag,
                checksum_sha256_b64=part_sha256_base64,
            )

    for part_number, (data_file_rdr, part_url) in enumerate(zip(data_file_readers, part_urls), start=1):
        part_length_bytes = min(num_bytes_left, max_part_size)
        part_payload = BytesIOSegmentPayload(
            data_file_rdr,
            segment_start=file_offset,
            segment_length=part_length_bytes,
            chunk_size=upload_chunk_size,
            progress_report_cb=progress_report_cb,
            compute_md5=verify_etag,
        )
        part_sha256_base64 = part_sha256s_base64[part_number - 1] if part_sha256s_base64 else None
        upload_coros.append(_upload_part(part_url, part_payload, part_sha256_base64))
        num_bytes_left -= part_length_bytes
        file_offset += part_length_bytes

    part_etags = await TaskContext.gather(*upload_coros)

    expected_composite_checksum = None
    if verify_etag:
        # etag of combined object should be md5 hex of concatenated md5 *bytes* from parts + `-{num_parts}`
        bin_hash_parts = [bytes.fromhex(etag) for etag in part_etags]
        expected_composite_checksum = hashlib.md5(b"".join(bin_hash_parts)).hexdigest() + f"-{len(part_etags)}"
    elif part_sha256s_base64:
        composite = get_composite_sha256_base64(part_sha256s_base64)
        expected_composite_checksum = f"<ChecksumSHA256>{composite}</ChecksumSHA256>"
    completion_body = _multipart_completion_body(part_etags, part_sha256s_base64)
    await _complete_multipart_upload(completion_url, completion_body, expected_composite_checksum, completion_headers)


def get_content_length(data: BinaryIO) -> int:
    # *Remaining* length of file from current seek position
    pos = data.tell()
    data.seek(0, os.SEEK_END)
    content_length = data.tell()
    data.seek(pos)
    return content_length - pos


async def _blob_upload_with_fallback(
    items, blob_ids: list[str], callback, content_length: int
) -> tuple[str, list[api_pb2.BlobUploadResult]]:
    """Try uploading to each provider in order, with fallback on failure."""
    results: list[api_pb2.BlobUploadResult] = []
    for idx, (item, blob_id) in enumerate(zip(items, blob_ids)):
        t0 = time.monotonic_ns()
        try:
            await callback(item)
        except Exception:
            results.append(api_pb2.BlobUploadResult(blob_id=blob_id, outcome=api_pb2.BlobUploadResult.OUTCOME_FAILURE))
            # Ignore all errors except the last one, since we're out of fallback options.
            if idx == len(items) - 1:
                raise
            continue
        dt_ns = time.monotonic_ns() - t0
        results.append(
            api_pb2.BlobUploadResult(
                blob_id=blob_id,
                outcome=api_pb2.BlobUploadResult.OUTCOME_SUCCESS,
                throughput_bytes_s=(content_length * 1_000_000_000) // max(dt_ns, 1),
            )
        )
        return blob_id, results
    raise ExecutionError("Failed to upload blob")


@dataclasses.dataclass(frozen=True)
class FunctionBlobTarget:
    """Routes a function's blob RPCs to its input plane."""

    function_id: str
    client: "modal.client._Client"
    input_plane_url: str
    input_plane_region: str = ""
    upload_enabled: bool = True

    async def stub_and_metadata(self) -> tuple[ModalClientModal, list[tuple[str, str]]]:
        input_plane_stub = await self.client._get_stub(self.input_plane_url)
        return input_plane_stub, await self.client.get_input_plane_metadata(self.input_plane_region)


BlobTarget = ModalClientModal | FunctionBlobTarget


def _control_plane_stub(target: BlobTarget) -> ModalClientModal:
    return target.client._stub if isinstance(target, FunctionBlobTarget) else target


def _function_blob_part_length(content_length: int) -> int:
    if content_length <= FUNCTION_BLOB_SINGLE_PART_LIMIT:
        return content_length
    part_length = content_length // FUNCTION_BLOB_TARGET_PARTS
    return max(FUNCTION_BLOB_MIN_PART_LENGTH, min(FUNCTION_BLOB_MAX_PART_LENGTH, part_length))


def _function_blob_hashes(payload: bytes) -> FunctionBlobHashes:
    part_length = _function_blob_part_length(len(payload))
    return FunctionBlobHashes(part_length, get_part_sha256s_base64(payload, part_length))


async def _function_blob_create(
    target: FunctionBlobTarget, hashes: FunctionBlobHashes, content_length: int
) -> api_pb2.BlobCreateResponse | None:
    req = api_pb2.BlobCreateRequest(
        function_id=target.function_id,
        content_length=content_length,
        part_length=hashes.part_length,
        part_sha256s_base64=hashes.part_sha256s_base64,
    )
    function_stub, metadata = await target.stub_and_metadata()
    try:
        return await function_stub.FunctionBlobCreate(req, metadata=metadata)
    except (UnimplementedError, ConflictError) as exc:
        if exc._grpc_status not in (Status.UNIMPLEMENTED, Status.FAILED_PRECONDITION):
            raise
        return None


async def _blob_upload(
    hashes: UploadHashes | FunctionBlobHashes,
    data: bytes | BinaryIO,
    target: BlobTarget,
    progress_report_cb: Callable | None = None,
    byte_budget: _ByteBudget | None = None,
) -> tuple[str, list[api_pb2.BlobUploadResult]]:
    if isinstance(data, bytes):
        data = BytesIO(data)

    content_length = get_content_length(data)

    resp = None
    if isinstance(hashes, FunctionBlobHashes):
        assert isinstance(target, FunctionBlobTarget)
        resp = await _function_blob_create(target, hashes, content_length)
    if resp is None:
        if isinstance(hashes, FunctionBlobHashes):
            hashes = get_upload_hashes(data)
        req = api_pb2.BlobCreateRequest(
            content_md5=hashes.md5_base64,
            content_sha256_base64=hashes.sha256_base64,
            content_length=content_length,
        )
        resp = await _control_plane_stub(target).BlobCreate(req)

    content_md5_base64 = hashes.md5_base64 if isinstance(hashes, UploadHashes) else None
    part_sha256s_base64 = hashes.part_sha256s_base64 if isinstance(hashes, FunctionBlobHashes) else None
    # Function blob storage returns ETags that are not MD5 digests of the content.
    verify_etag = isinstance(hashes, UploadHashes)

    blob_ids = list(resp.blob_ids)
    if resp.WhichOneof("upload_types_oneof") == "multiparts":

        async def upload_multipart_upload(part):
            return await perform_multipart_upload(
                data,
                content_length=content_length,
                max_part_size=part.part_length,
                part_urls=part.upload_urls,
                completion_url=part.completion_url,
                verify_etag=verify_etag,
                part_sha256s_base64=part_sha256s_base64,
                upload_chunk_size=DEFAULT_SEGMENT_CHUNK_SIZE,
                progress_report_cb=progress_report_cb,
                byte_budget=byte_budget,
            )

        blob_id, upload_results = await _blob_upload_with_fallback(
            resp.multiparts.items,
            blob_ids,
            upload_multipart_upload,
            content_length=content_length,
        )
    else:
        from .bytes_io_segment_payload import BytesIOSegmentPayload

        payload = BytesIOSegmentPayload(
            data,
            segment_start=0,
            segment_length=content_length,
            progress_report_cb=progress_report_cb,
            compute_md5=verify_etag,
        )

        async def upload_to_s3_url(url):
            return await _upload_to_s3_url(
                url,
                payload,
                # S3 checks single-part uploads against the MD5 or SHA-256 checksum sent with them
                content_md5_b64=content_md5_base64,
                verify_etag=verify_etag,
                checksum_sha256_b64=part_sha256s_base64[0] if part_sha256s_base64 else None,
            )

        blob_id, upload_results = await _blob_upload_with_fallback(
            resp.upload_urls.items,
            blob_ids,
            upload_to_s3_url,
            content_length=content_length,
        )

    if progress_report_cb:
        progress_report_cb(complete=True)

    return blob_id, upload_results


async def blob_upload_with_results(payload: bytes, target: BlobTarget) -> tuple[str, list[api_pb2.BlobUploadResult]]:
    size_mib = len(payload) / 1024 / 1024
    logger.debug(f"Uploading large blob of size {size_mib:.2f} MiB")
    t0 = time.time()
    if isinstance(payload, str):
        logger.debug("Blob uploading string, not bytes - auto-encoding as utf8")
        payload = payload.encode("utf8")
    hashes: UploadHashes | FunctionBlobHashes
    if isinstance(target, FunctionBlobTarget) and target.upload_enabled:
        hashes = _function_blob_hashes(payload)
    else:
        hashes = get_upload_hashes(payload)
    blob_id, upload_results = await _blob_upload(hashes, payload, target)
    dur_s = max(time.time() - t0, 0.001)  # avoid division by zero
    throughput_mib_s = (size_mib) / dur_s
    logger.debug(
        f"Uploaded large blob of size {size_mib:.2f} MiB ({throughput_mib_s:.2f} MiB/s, total {dur_s:.2f}s). {blob_id}"
    )
    return blob_id, upload_results


async def blob_upload(payload: bytes, target: BlobTarget) -> str:
    blob_id, _ = await blob_upload_with_results(payload, target)
    return blob_id


async def format_blob_data(
    data: bytes,
    target: BlobTarget,
    max_object_size_bytes: int = MAX_OBJECT_SIZE_BYTES,
) -> dict[str, Any]:
    if len(data) > max_object_size_bytes:
        return {"data_blob_id": await blob_upload(data, target)}
    return {"data": data}


async def blob_upload_file(
    file_obj: BinaryIO,
    stub: ModalClientModal,
    progress_report_cb: Callable | None = None,
    sha256_hex: str | None = None,
    md5_hex: str | None = None,
    byte_budget: _ByteBudget | None = None,
) -> str:
    upload_hashes = get_upload_hashes(file_obj, sha256_hex=sha256_hex, md5_hex=md5_hex)
    blob_id, _ = await _blob_upload(upload_hashes, file_obj, stub, progress_report_cb, byte_budget=byte_budget)
    return blob_id


@retry(n_attempts=5, base_delay=0.1, attempt_timeout=None)
async def _download_from_url(download_url: str) -> bytes:
    async with ClientSessionRegistry.get_session().get(download_url) as s3_resp:
        # S3 signal to slow down request rate.
        if s3_resp.status == 503:
            logger.debug("Received SlowDown signal from S3, sleeping for 1 second before retrying.")
            await asyncio.sleep(1)

        if s3_resp.status != 200:
            text = await s3_resp.text()
            raise ExecutionError(f"Get from url failed with status {s3_resp.status}: {text}")
        return await s3_resp.read()


async def blob_download(blob_id: str, target: BlobTarget) -> bytes:
    """Convenience function for reading all of the downloaded file into memory."""
    logger.debug(f"Downloading large blob {blob_id}")
    t0 = time.time()
    req = api_pb2.BlobGetRequest(blob_id=blob_id)
    if not isinstance(target, FunctionBlobTarget) or not blob_id.startswith("fp-"):
        resp = await _control_plane_stub(target).BlobGet(req)
    else:
        req.function_id = target.function_id
        function_stub, metadata = await target.stub_and_metadata()
        resp = await function_stub.FunctionBlobGet(req, metadata=metadata)
    data = await _download_from_url(resp.download_url)
    size_mib = len(data) / 1024 / 1024
    dur_s = max(time.time() - t0, 0.001)  # avoid division by zero
    throughput_mib_s = size_mib / dur_s
    logger.debug(
        f"Downloaded large blob {blob_id} of size {size_mib:.2f} MiB ({throughput_mib_s:.2f} MiB/s, total {dur_s:.2f}s)"
    )
    return data


async def blob_iter(blob_id: str, stub: ModalClientModal) -> AsyncIterator[bytes]:
    req = api_pb2.BlobGetRequest(blob_id=blob_id)
    resp = await stub.BlobGet(req)
    download_url = resp.download_url
    async with ClientSessionRegistry.get_session().get(download_url) as s3_resp:
        # S3 signal to slow down request rate.
        if s3_resp.status == 503:
            logger.debug("Received SlowDown signal from S3, sleeping for 1 second before retrying.")
            await asyncio.sleep(1)

        if s3_resp.status != 200:
            text = await s3_resp.text()
            raise ExecutionError(f"Get from url failed with status {s3_resp.status}: {text}")

        async for chunk in s3_resp.content.iter_any():
            yield chunk


@dataclasses.dataclass
class FileUploadSpec:
    source: Callable[[], AbstractContextManager | BinaryIO]
    source_description: Any
    source_is_path: bool
    mount_filename: str

    use_blob: bool
    sha256_hex: str
    md5_hex: str
    mode: int  # file permission bits (last 12 bits of st_mode)
    size: int
    content: bytes | None = None  # Set for very small files to avoid double-read
    exists_in_store: bool | None = None  # set after existence check
    checked_at: Timestamp | None = None  # server time of the existence check, set alongside exists_in_store

    def read_content(self) -> bytes:
        """Read content from source."""
        with self.source() as fp:
            fp.seek(0)
            return fp.read()


def _get_file_upload_spec(
    source: Callable[[], AbstractContextManager | BinaryIO],
    source_description: Any,
    mount_filename: PurePosixPath,
    mode: int,
) -> FileUploadSpec:
    content = None
    with source() as fp:
        # Current position is ignored - we always upload from position 0
        fp.seek(0, os.SEEK_END)
        size = fp.tell()
        fp.seek(0)

        if size >= LARGE_FILE_LIMIT:
            # TODO(dano): remove the placeholder md5 once we stop requiring md5 for blobs
            md5_hex = "baadbaadbaadbaadbaadbaadbaadbaad" if size > MULTIPART_UPLOAD_THRESHOLD else None
            use_blob = True
            hashes = get_upload_hashes(fp, md5_hex=md5_hex)
        else:
            use_blob = False
            # For very small files (< 256 KiB), read content once and cache it
            # This avoids double-read penalty while limiting memory usage
            if size < 256 * 1024:  # 256 KiB threshold
                fp.seek(0)
                content = fp.read()
                hashes = get_upload_hashes(content)
            else:
                # For medium files (256 KiB - 4 MiB), compute hashes without caching content
                hashes = get_upload_hashes(fp)

    return FileUploadSpec(
        source=source,
        source_description=source_description,
        source_is_path=isinstance(source_description, Path),
        mount_filename=mount_filename.as_posix(),
        use_blob=use_blob,
        sha256_hex=hashes.sha256_hex(),
        md5_hex=hashes.md5_hex(),
        mode=mode & 0o7777,
        size=size,
        content=content,
    )


def get_file_upload_spec_from_path(
    filename: Path, mount_filename: PurePosixPath, mode: int | None = None
) -> FileUploadSpec:
    # Python appears to give files 0o666 bits on Windows (equal for user, group, and global),
    # so we mask those out to 0o755 for compatibility with POSIX-based permissions.
    mode = mode or os.stat(filename).st_mode & (0o7777 if platform.system() != "Windows" else 0o7755)
    return _get_file_upload_spec(
        lambda: open(filename, "rb"),
        filename,
        mount_filename,
        mode,
    )


def get_file_upload_spec_from_fileobj(fp: BinaryIO, mount_filename: PurePosixPath, mode: int) -> FileUploadSpec:
    @contextmanager
    def source():
        # We ignore position in stream and always upload from position 0
        fp.seek(0)
        yield fp

    return _get_file_upload_spec(
        source,
        str(fp),
        mount_filename,
        mode,
    )


_FileUploadSource2 = Callable[[], ContextManager[BinaryIO]]


@dataclasses.dataclass
class FileUploadBlock:
    # The start (byte offset, inclusive) of the block within the file
    start: int
    # The end (byte offset, exclusive) of the block, after having removed any trailing zeroes
    end: int
    # Raw (unencoded 32 byte) SHA256 sum of the block, not including trailing zeroes
    contents_sha256: bytes


@dataclasses.dataclass
class FileUploadSpec2:
    source: _FileUploadSource2
    source_description: str | Path

    path: str
    # 8MiB file blocks
    blocks: list[FileUploadBlock]
    mode: int  # file permission bits (last 12 bits of st_mode)
    size: int

    @staticmethod
    async def from_path(
        filename: Path,
        mount_filename: PurePosixPath,
        hash_semaphore: asyncio.Semaphore,
        mode: int | None = None,
    ) -> "FileUploadSpec2":
        # Python appears to give files 0o666 bits on Windows (equal for user, group, and global),
        # so we mask those out to 0o755 for compatibility with POSIX-based permissions.
        mode = mode or os.stat(filename).st_mode & (0o7777 if platform.system() != "Windows" else 0o7755)

        def source():
            return open(filename, "rb")

        return await FileUploadSpec2._create(
            source,
            filename,
            mount_filename,
            mode,
            hash_semaphore,
        )

    @staticmethod
    async def from_fileobj(
        source_fp: BinaryIO | BytesIO,
        mount_filename: PurePosixPath,
        hash_semaphore: asyncio.Semaphore,
        mode: int,
    ) -> "FileUploadSpec2":
        source: _FileUploadSource2
        try:
            fileno = source_fp.fileno()
        except OSError:
            # `.fileno()` not available; assume BytesIO-like type
            buffer = cast(BytesIO, source_fp).getbuffer()

            def source_from_buffer():
                return BytesIO(buffer)

            source = source_from_buffer
        else:

            def source_from_fd():
                new_fd = os.dup(fileno)
                fp = os.fdopen(new_fd, "rb")
                fp.seek(0)
                return fp

            source = source_from_fd

        return await FileUploadSpec2._create(
            source,
            str(source),
            mount_filename,
            mode,
            hash_semaphore,
        )

    @staticmethod
    async def _create(
        source: _FileUploadSource2,
        source_description: str | Path,
        mount_filename: PurePosixPath,
        mode: int,
        hash_semaphore: asyncio.Semaphore,
    ) -> "FileUploadSpec2":
        # Current position is ignored - we always upload from position 0
        with source() as source_fp:
            source_fp.seek(0, os.SEEK_END)
            size = source_fp.tell()

        blocks = await _gather_blocks(source, size, hash_semaphore)

        return FileUploadSpec2(
            source=source,
            source_description=source_description,
            path=mount_filename.as_posix(),
            blocks=blocks,
            mode=mode & 0o7777,
            size=size,
        )


async def _gather_blocks(
    source: _FileUploadSource2,
    size: int,
    hash_semaphore: asyncio.Semaphore,
) -> list[FileUploadBlock]:
    def ceildiv(a: int, b: int) -> int:
        return -(a // -b)

    num_blocks = ceildiv(size, BLOCK_SIZE)

    async def gather_block(block_idx: int) -> FileUploadBlock:
        async with hash_semaphore:
            return await asyncio.to_thread(_gather_block, source, block_idx)

    tasks = (gather_block(idx) for idx in range(num_blocks))
    return await asyncio.gather(*tasks)


def _gather_block(source: _FileUploadSource2, block_idx: int) -> FileUploadBlock:
    start = block_idx * BLOCK_SIZE
    end = _find_end_of_block(source, start, start + BLOCK_SIZE)
    contents_sha256 = _hash_range_sha256(source, start, end)
    return FileUploadBlock(start=start, end=end, contents_sha256=contents_sha256)


def _hash_range_sha256(source: _FileUploadSource2, start, end):
    sha256_hash = hashlib.sha256()
    range_size = end - start

    with source() as fp:
        fp.seek(start)

        num_bytes_read = 0
        while num_bytes_read < range_size:
            chunk = fp.read(range_size - num_bytes_read)

            if not chunk:
                break

            num_bytes_read += len(chunk)
            sha256_hash.update(chunk)

    return sha256_hash.digest()


def _find_end_of_block(source: _FileUploadSource2, start: int, end: int) -> int:
    """Finds the appropriate end of a block, which is the index of the byte just past the last non-zero byte in the
    block.

    >>> _find_end_of_block(lambda: BytesIO(b"abc123\0\0\0"), 0, 1024)
    6
    >>> _find_end_of_block(lambda: BytesIO(b"abc123\0\0\0"), 3, 1024)
    6
    >>> _find_end_of_block(lambda: BytesIO(b"abc123\0\0\0"), 0, 3)
    4
    >>> _find_end_of_block(lambda: BytesIO(b"abc123\0\0\0a"), 0, 9)
    6
    >>> _find_end_of_block(lambda: BytesIO(b"\0\0\0"), 0, 3)
    0
    >>> _find_end_of_block(lambda: BytesIO(b"\0\0\0\0\0\0"), 3, 6)
    3
    >>> _find_end_of_block(lambda: BytesIO(b""), 0, 1024)
    0
    """
    size = end - start
    new_end = start

    with source() as block_fp:
        block_fp.seek(start)

        num_bytes_read = 0
        while num_bytes_read < size:
            chunk = block_fp.read(size - num_bytes_read)

            if not chunk:
                break

            stripped_chunk = chunk.rstrip(b"\0")
            if stripped_chunk:
                new_end = start + num_bytes_read + len(stripped_chunk)

            num_bytes_read += len(chunk)

    return new_end


def use_md5(url: str) -> bool:
    """This takes an upload URL in S3 and returns whether we should attach a checksum.

    It's only a workaround for missing functionality in moto.
    https://github.com/spulec/moto/issues/816
    """
    host = urlparse(url).netloc.split(":")[0]
    if host.endswith(".amazonaws.com") or host.endswith(".r2.cloudflarestorage.com"):
        return True
    if host == "localhost":
        return False
    try:
        import ipaddress

        addr = ipaddress.ip_address(host)
        if addr.is_private or addr.is_loopback:
            return False
    except ValueError:
        pass
    raise Exception(f"Unknown S3 host: {host}")
