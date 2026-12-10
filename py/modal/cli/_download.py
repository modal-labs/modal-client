# Copyright Modal Labs 2023
import asyncio
import functools
import multiprocessing
import os
import shutil
import sys
from collections.abc import AsyncIterator, Callable
from pathlib import Path, PurePosixPath

from click import UsageError

from modal._utils.async_utils import TaskContext
from modal.config import logger
from modal.types import FileEntry, FileEntryType
from modal.volume import _Volume

PIPE_PATH = Path("-")

# Characters and device names that Windows does not allow in a file name. See
# https://learn.microsoft.com/en-us/windows/win32/fileio/naming-a-file
_WINDOWS_RESERVED_CHARS = frozenset('<>:"/\\|?*') | {chr(i) for i in range(32)}
_WINDOWS_RESERVED_NAMES = frozenset(
    ["CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"]
    + [f"{device}{number}" for device in ("COM", "LPT") for number in "123456789"]
)


def _is_valid_windows_name(name: str) -> bool:
    # Windows strips trailing spaces and periods, so such a name refers to a different file.
    if not name or name.endswith((" ", ".")) or _WINDOWS_RESERVED_CHARS.intersection(name):
        return False
    # A device name is reserved with or without an extension.
    return name.partition(".")[0].rstrip(" ").upper() not in _WINDOWS_RESERVED_NAMES


def _check_local_names(names: tuple[str, ...], volume_path: str) -> None:
    """Reject Volume names that cannot be used as file names beneath the local destination.

    Volume file names are POSIX names, so they can be names that would resolve to a location
    outside the destination or that the local OS cannot store.
    """
    for name in names:
        if name == ".." or (sys.platform == "win32" and not _is_valid_windows_name(name)):
            raise UsageError(f"Cannot download '{volume_path}': '{name}' is not a valid local file name")


async def _local_entries(
    entries: AsyncIterator[FileEntry], remote_path: str, local_destination: Path
) -> AsyncIterator[tuple[Path, FileEntry]]:
    """Pair each entry listed for `remote_path` with the local path it downloads to.

    Like `cp -r`, the download is nested inside `local_destination` when that is an existing
    directory, and otherwise `local_destination` itself is the target.
    """
    remote_root = PurePosixPath(remote_path.lstrip("/"))
    if ".." in remote_root.parts:
        # Its name would place the download outside of `local_destination`.
        raise UsageError(f"REMOTE_PATH '{remote_path}' must not contain '..'")
    if local_destination.is_dir() and remote_root.name:
        _check_local_names((remote_root.name,), remote_path)
        local_root = local_destination / remote_root.name
    else:
        local_root = local_destination

    # Entry paths are relative to the Volume root. A file path lists as a single entry
    # for the file itself, while a directory lists only the entries beneath it.
    entry = await anext(entries, None)
    if entry is None or PurePosixPath(entry.path) != remote_root:
        if local_root.exists() and not local_root.is_dir():
            raise UsageError(f"Cannot download directory '{remote_path}' to '{local_root}': not a directory")
        # Created up front so that an empty remote directory still produces a local one.
        local_root.mkdir(parents=True, exist_ok=True)

    while entry is not None:
        parts = PurePosixPath(entry.path).relative_to(remote_root).parts
        _check_local_names(parts, entry.path)
        yield local_root.joinpath(*parts), entry
        entry = await anext(entries, None)


async def _volume_download(
    volume: _Volume,
    remote_path: str,
    local_destination: Path,
    overwrite: bool,
    progress_cb: Callable,
    concurrency: int | None = None,
):
    if concurrency is None:
        concurrency = max(128, 2 * multiprocessing.cpu_count())

    is_pipe = local_destination == PIPE_PATH

    q: asyncio.Queue[tuple[Path | None, FileEntry | None]] = asyncio.Queue()
    num_consumers = 1 if is_pipe else concurrency  # concurrency limit for downloading files
    download_semaphore = asyncio.Semaphore(concurrency)
    rpc_semaphore = asyncio.Semaphore(64)  # Limit concurrent RPCs to avoid overwhelming server.

    async def producer():
        iterator: AsyncIterator[FileEntry]
        if isinstance(volume, _Volume):
            iterator = volume.iterdir(remote_path, recursive=True)
        else:
            iterator = volume.iterdir(remote_path)  # NFS still supports "glob" paths

        if is_pipe:
            async for entry in iterator:
                await q.put((None, entry))
        else:
            async for output_path, entry in _local_entries(iterator, remote_path, local_destination):
                if output_path.exists():
                    if overwrite:
                        if output_path.is_file():
                            os.remove(output_path)
                        else:
                            shutil.rmtree(output_path)
                    else:
                        raise UsageError(
                            f"Output path '{output_path}' already exists. Use --force to overwrite the output directory"
                        )
                await q.put((output_path, entry))
        # No more entries to process; issue one shutdown message for each consumer.
        for _ in range(num_consumers):
            await q.put((None, None))

    async def consumer():
        while True:
            output_path, entry = await q.get()
            if entry is None:
                return
            try:
                if is_pipe:
                    if entry.type == FileEntryType.FILE:
                        progress_task_id = progress_cb(name=entry.path, size=entry.size)
                        file_progress_cb = functools.partial(progress_cb, task_id=progress_task_id)

                        async for chunk in volume.read_file(entry.path):
                            sys.stdout.buffer.write(chunk)
                            file_progress_cb(advance=len(chunk))

                        file_progress_cb(complete=True)
                else:
                    # When not streaming to a pipe, the producer always enqueues a real output path.
                    assert output_path is not None
                    if entry.type == FileEntryType.FILE:
                        progress_task_id = progress_cb(name=entry.path, size=entry.size)
                        output_path.parent.mkdir(parents=True, exist_ok=True)
                        file_progress_cb = functools.partial(progress_cb, task_id=progress_task_id)

                        with output_path.open("wb") as fp:
                            if isinstance(volume, _Volume):
                                b = await volume._read_file_into_fileobj(
                                    path=entry.path,
                                    fileobj=fp,
                                    download_semaphore=download_semaphore,
                                    rpc_semaphore=rpc_semaphore,
                                    progress_cb=file_progress_cb,
                                )
                            else:
                                b = 0
                                async for chunk in volume.read_file(entry.path):
                                    b += fp.write(chunk)
                                    file_progress_cb(advance=len(chunk))

                        logger.debug(f"Wrote {b} bytes to {output_path}")
                        file_progress_cb(complete=True)
                    elif entry.type == FileEntryType.DIRECTORY:
                        output_path.mkdir(parents=True, exist_ok=True)
            finally:
                q.task_done()

    consumers = [consumer() for _ in range(num_consumers)]
    await TaskContext.gather(producer(), *consumers)
    progress_cb(complete=True)
    sys.stdout.flush()
