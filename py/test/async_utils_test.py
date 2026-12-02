# Copyright Modal Labs 2022
import asyncio
import functools
import logging
import os
import platform
import pytest
import subprocess
import sys
import textwrap
import time
import unittest.mock
import warnings
from typing import Any

import pytest_asyncio
from synchronicity import Synchronizer

from modal._utils import async_utils
from modal._utils.async_utils import (
    TaskContext,
    TimestampPriorityQueue,
    aclosing,
    async_chain,
    async_map,
    async_map_ordered,
    async_merge,
    async_zip,
    callable_to_agen,
    prevent_cancellation_abortion,
    queue_batch_iterator,
    retry,
    sync_or_async_iter,
    synchronize_api,
    warn_if_generator_is_not_consumed,
)
from test import helpers

# Allow AsyncUsageWarning to be a warning (not error) in this test file
# since we're specifically testing the warning behavior
pytestmark = pytest.mark.filterwarnings("default::modal._utils.async_utils.AsyncUsageWarning")


@pytest_asyncio.fixture(autouse=True)
async def no_dangling_tasks():
    yield
    assert not asyncio.all_tasks() - {asyncio.tasks.current_task()}


skip_github_non_linux = pytest.mark.skipif(
    (os.environ.get("GITHUB_ACTIONS") == "true" and platform.system() != "Linux"),
    reason="sleep is inaccurate on GitHub Actions runners.",
)


class SampleException(Exception):
    pass


class FailNTimes:
    def __init__(self, n_failures, exc=SampleException("Something bad happened")):
        self.n_failures = n_failures
        self.n_calls = 0
        self.exc = exc

    async def __call__(self, x):
        self.n_calls += 1
        if self.n_calls <= self.n_failures:
            raise self.exc
        else:
            return x + 1


@pytest.mark.asyncio
async def test_retry():
    f_retry = retry(FailNTimes(2))
    assert await f_retry(42) == 43

    with pytest.raises(SampleException):
        f_retry = retry(FailNTimes(3))
        assert await f_retry(42) == 43

    f_retry = retry(n_attempts=5)(FailNTimes(4))
    assert await f_retry(42) == 43

    with pytest.raises(SampleException):
        f_retry = retry(n_attempts=5)(FailNTimes(5))
        assert await f_retry(42) == 43


@pytest.mark.asyncio
async def test_retry_max_delay():
    """With base_delay=1, delay_factor=2, max_delay=2, delays should be 1, 2, 2, 2 (capped)."""
    delays = []
    call_count = 0

    @retry(n_attempts=5, base_delay=1, delay_factor=2, max_delay=2, attempt_timeout=None)
    async def fail_and_track():
        nonlocal call_count
        call_count += 1
        if call_count < 5:
            raise SampleException("fail")
        return "ok"

    original_sleep = asyncio.sleep

    async def mock_sleep(d):
        delays.append(d)
        await original_sleep(0)

    with unittest.mock.patch("modal._utils.async_utils.asyncio.sleep", mock_sleep):
        result = await fail_and_track()

    assert result == "ok"
    assert call_count == 5
    # Delays: 1, 2 (1*2), 2 (capped), 2 (capped)
    assert delays == [1, 2, 2, 2]


@pytest.mark.asyncio
async def test_retry_on():
    """Exceptions that are not instances of the retry_on types are raised without further attempts."""

    class Transient(Exception):
        pass

    transient_then_ok = FailNTimes(2, exc=Transient("try again"))
    assert await retry(n_attempts=3, retry_on=(Transient,))(transient_then_ok)(42) == 43
    assert transient_then_ok.n_calls == 3

    permanent = FailNTimes(2)
    with pytest.raises(SampleException):
        await retry(n_attempts=3, retry_on=(Transient,))(permanent)(42)
    assert permanent.n_calls == 1


@pytest.mark.asyncio
async def test_retry_jitter():
    """With jitter=0.5, each sleep falls in the upper half of the unjittered delay."""
    delays = []

    @retry(n_attempts=5, base_delay=1, delay_factor=2, max_delay=4, attempt_timeout=None, jitter=0.5)
    async def always_fail():
        raise SampleException("fail")

    original_sleep = asyncio.sleep

    async def mock_sleep(d):
        delays.append(d)
        await original_sleep(0)

    with unittest.mock.patch("modal._utils.async_utils.asyncio.sleep", mock_sleep):
        with pytest.raises(SampleException):
            await always_fail()

    assert len(delays) == 4
    for delay, unjittered in zip(delays, [1, 2, 4, 4]):
        assert unjittered / 2 <= delay <= unjittered
    # Four sleeps landing exactly on the unjittered delays means no randomization happened.
    assert delays != [1, 2, 4, 4]

    with pytest.raises(ValueError, match="jitter"):
        retry(jitter=1.5)


@pytest.mark.asyncio
async def test_retry_jitter_fits_total_timeout():
    """A retry goes ahead when its jittered sleep fits within total_timeout, even if the unjittered delay would not."""
    delays = []
    fail_once = FailNTimes(1)
    original_sleep = asyncio.sleep

    async def mock_sleep(d):
        delays.append(d)
        await original_sleep(0)

    # The unjittered 10s delay would exhaust the 10s budget; the jittered 5s sleep leaves room for another attempt.
    wrapped = retry(n_attempts=2, base_delay=10, attempt_timeout=None, total_timeout=10, jitter=0.5)(fail_once)
    with (
        unittest.mock.patch("modal._utils.async_utils.asyncio.sleep", mock_sleep),
        unittest.mock.patch("modal._utils.async_utils.random.uniform", lambda low, high: low),
    ):
        assert await wrapped(42) == 43

    assert fail_once.n_calls == 2
    assert delays == [5]


@pytest.mark.asyncio
async def test_retry_total_timeout():
    """total_timeout reduces the per-attempt timeout as elapsed time grows."""

    call_count = 0

    @retry(n_attempts=10, base_delay=0.1, total_timeout=3.0, delay_factor=2)
    async def always_fail():
        nonlocal call_count
        call_count += 1
        raise SampleException("fail")

    with pytest.raises(SampleException):
        await always_fail()

    # 0.1 (1 + 2 + 4 + 8) = 1.5
    assert call_count == 4


@pytest.mark.asyncio
async def test_task_context():
    async with TaskContext() as task_context:
        t = task_context.create_task(asyncio.sleep(0.1))
        assert not t.done()
        # await asyncio.sleep(0.0)
    await asyncio.sleep(0.0)  # just waste a loop step for the cancellation to go through
    assert t.cancelled()


@pytest.mark.asyncio
async def test_task_context_grace():
    async with TaskContext(grace=0.2) as task_context:
        u = task_context.create_task(asyncio.sleep(0.1))
        v = task_context.create_task(asyncio.sleep(0.3))
        assert not u.done()
        assert not v.done()
    await asyncio.sleep(0.0)
    assert u.done()
    assert v.cancelled()


@skip_github_non_linux
@pytest.mark.flaky(max_runs=3)
@pytest.mark.asyncio
async def test_task_context_infinite_loop():
    async with TaskContext(grace=0.01) as task_context:
        counter = 0
        t0 = time.monotonic()

        async def f():
            nonlocal counter
            print(time.monotonic() - t0)
            counter += 1

        t = task_context.infinite_loop(f, sleep=0.1)
        assert not t.done()
        await asyncio.sleep(0.35)
        assert counter == 4  # at 0.00, 0.10, 0.20, 0.30
    await asyncio.sleep(0.0)  # just waste a loop step for the cancellation to go through
    assert not t.cancelled()
    assert t.done()
    assert counter == 4  # should be exited immediately


@skip_github_non_linux
@pytest.mark.asyncio
async def test_task_context_infinite_loop_non_functions():
    async with TaskContext(grace=0.01) as task_context:

        async def f(x):
            pass

        task_context.infinite_loop(lambda: f(123))
        task_context.infinite_loop(functools.partial(f, 123))


@skip_github_non_linux
@pytest.mark.asyncio
async def test_task_context_infinite_loop_timeout(caplog):
    async with TaskContext(grace=0.01) as task_context:

        async def f():
            await asyncio.sleep(5.0)

        task_context.infinite_loop(f, timeout=0.1)
        await asyncio.sleep(0.15)

    # TODO(elias): Find the tests that leak `Task was destroyed but it is pending` warnings into this test
    # so we can assert a single record here:
    # assert len(caplog.records) == 1
    for record in caplog.records:
        if "timed out" in caplog.text:
            break
    else:
        assert False, "no timeout"


@pytest.mark.asyncio
async def test_task_context_gather():
    state = "none"

    async def t1(error=False):
        nonlocal state
        await asyncio.sleep(0.1)
        state = "t1"
        if error:
            raise ValueError()

    async def t2():
        nonlocal state
        await asyncio.sleep(0.2)
        state = "t2"

    await asyncio.gather(t1(), t2())
    assert state == "t2"

    # On t1 error: asyncio.gather() does not cancel t2, which is bad behavior.
    state = "none"
    with pytest.raises(ValueError):
        await asyncio.gather(t1(error=True), t2())
    assert state == "t1"
    await asyncio.sleep(0.2)
    assert state == "t2"  # t2 still runs because asyncio.gather() does not cancel tasks

    # On t1 error: TaskContext.gather() should cancel the remaining tasks.
    state = "none"
    with pytest.raises(ValueError):
        await TaskContext.gather(t1(error=True), t2())
    assert state == "t1"
    await asyncio.sleep(0.2)
    assert state == "t1"


DEBOUNCE_TIME = 0.1


@pytest.mark.asyncio
async def test_queue_batch_iterator():
    queue: asyncio.Queue = asyncio.Queue()
    await queue.put(1)
    drained_items = []

    async def drain_queue(logs_queue):
        async for batch in queue_batch_iterator(logs_queue, debounce_time=DEBOUNCE_TIME):
            drained_items.extend(batch)

    async with TaskContext(grace=0.0) as tc:
        tc.create_task(drain_queue(queue))

        # Make sure the queue gets drained.
        await asyncio.sleep(0.001)

        assert len(drained_items) == 1

        # Add items to the queue and a sentinel while it's still waiting for DEBOUNCE_TIME.
        await queue.put(2)
        await queue.put(3)
        await queue.put(None)

        await asyncio.sleep(DEBOUNCE_TIME + 0.001)

        assert len(drained_items) == 3


@pytest.mark.asyncio
async def test_warn_if_generator_is_not_consumed(caplog):
    @warn_if_generator_is_not_consumed()
    async def my_generator():
        yield 42

    with caplog.at_level(logging.WARNING):
        g = my_generator()
        assert "my_generator" in repr(g)
        del g  # Force destructor

    assert len(caplog.records) == 1
    assert "my_generator" in caplog.text
    assert "for" in caplog.text
    assert "list" in caplog.text


def test_warn_if_generator_is_not_consumed_sync(caplog):
    @warn_if_generator_is_not_consumed()
    def my_generator():
        yield 42

    with caplog.at_level(logging.WARNING):
        g = my_generator()
        assert "my_generator" in repr(g)
        del g  # Force destructor

    assert len(caplog.records) == 1
    assert "my_generator" in caplog.text
    assert "for" in caplog.text
    assert "list" in caplog.text


@pytest.mark.asyncio
async def test_no_warn_if_generator_is_consumed(caplog):
    @warn_if_generator_is_not_consumed()
    async def my_generator():
        yield 42

    with caplog.at_level(logging.WARNING):
        g = my_generator()
        async for _ in g:
            pass
        del g  # Force destructor

    assert len(caplog.records) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("started", [False, True])
async def test_unregister_shutdown(started):
    called = False

    async def cleanup():
        nonlocal called
        called = True

    tasks = async_utils._shutdown_tasks.copy()
    count = len(tasks)
    unregister = async_utils.on_shutdown(cleanup)
    (task,) = async_utils._shutdown_tasks - tasks
    if started:
        await asyncio.sleep(0)
    unregister()
    unregister()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not called
    assert len(async_utils._shutdown_tasks) == count


@pytest.mark.asyncio
async def test_shutdown_cleanup_error():
    async def cleanup():
        raise ValueError("cleanup failed")

    tasks = async_utils._shutdown_tasks.copy()
    count = len(tasks)
    async_utils.on_shutdown(cleanup)
    (task,) = async_utils._shutdown_tasks - tasks
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(ValueError, match="cleanup failed"):
        await task
    await asyncio.sleep(0)
    assert len(async_utils._shutdown_tasks) == count


@pytest.mark.asyncio
async def test_shutdown_cleanup_unregisters_itself():
    finished = False

    async def cleanup():
        nonlocal finished
        unregister()
        await asyncio.sleep(0)
        finished = True

    tasks = async_utils._shutdown_tasks.copy()
    unregister = async_utils.on_shutdown(cleanup)
    (task,) = async_utils._shutdown_tasks - tasks
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert finished
    assert task not in async_utils._shutdown_tasks


@pytest.mark.parametrize("closed_loop", [False, True])
@pytest.mark.parametrize("running_loop", [False, True])
def test_unregister_shutdown_other_loop(closed_loop, running_loop):
    async def cleanup():
        pytest.fail("Unregistered cleanup must not run")

    async def register():
        return async_utils.on_shutdown(cleanup)

    tasks = async_utils._shutdown_tasks.copy()
    count = len(tasks)
    loop = asyncio.new_event_loop()
    unregister = loop.run_until_complete(register())
    (task,) = async_utils._shutdown_tasks - tasks
    if closed_loop:
        loop.close()

    async def unregister_async():
        unregister()

    try:
        if running_loop:
            asyncio.run(unregister_async())
        else:
            unregister()
        unregister()
        assert task not in async_utils._shutdown_tasks
        assert len(async_utils._shutdown_tasks) == count
    finally:
        if closed_loop:
            task.get_coro().close()
            loop.set_exception_handler(lambda loop, context: None)
        else:
            loop.run_until_complete(asyncio.gather(task, return_exceptions=True))
            loop.close()


def test_exit_handler():
    result = None
    sync = Synchronizer()

    async def cleanup():
        nonlocal result
        result = "bye"

    async def _setup_code():
        async_utils.on_shutdown(cleanup)

    setup_code = sync.create_blocking(_setup_code)
    setup_code()

    sync._close_loop()  # this is called on exit by synchronicity, which shuts down the event loop
    assert result == "bye"


def test_synchronize_api_blocking_name():
    class _MyClass:
        async def foo(self):
            await asyncio.sleep(0.1)
            return "bar"

    async def _myfunc():
        await asyncio.sleep(0.1)
        return "bar"

    MyClass = synchronize_api(_MyClass)
    assert MyClass.__name__ == "MyClass"
    assert MyClass().foo() == "bar"

    myfunc = synchronize_api(_myfunc)
    assert myfunc.__name__ == "myfunc"
    assert myfunc() == "bar"


@pytest.mark.asyncio
async def test_aclosing():
    result = []
    states = []

    async def foo():
        states.append("enter")
        try:
            yield 1
            yield 2
        finally:
            states.append("exit")

    # test that things are cleaned up when we fully exhaust the generator
    async with aclosing(foo()) as stream:
        async for it in stream:
            result.append(it)

    assert sorted(result) == [1, 2]
    assert states == ["enter", "exit"]

    # test that things are cleaned up when we exit the context manager without fully exhausting the generator
    states.clear()
    result.clear()
    async with aclosing(foo()) as stream:
        async for it in stream:
            break

    assert result == []
    assert states == ["enter", "exit"]


@pytest.mark.asyncio
async def test_sync_or_async_iter_sync_gen():
    result = []

    def sync_gen():
        yield 4
        yield 5
        yield 6

    async for i in sync_or_async_iter(sync_gen()):
        result.append(i)
    assert result == [4, 5, 6]


@pytest.mark.asyncio
async def test_sync_or_async_iter_async_gen():
    result = []
    states = []

    async def async_gen():
        states.append("enter")
        try:
            yield 1
            await asyncio.sleep(0.1)
            yield 2
            await asyncio.sleep(0.1)
            yield 3
        finally:
            states.append("exit")

    # test that things are cleaned up when we fully exhaust the generator
    async for i in sync_or_async_iter(async_gen()):
        result.append(i)
    assert result == [1, 2, 3]
    assert states == ["enter", "exit"]

    # test that things are cleaned up when we exit the context manager without fully exhausting the generator
    result.clear()
    states.clear()
    async with aclosing(sync_or_async_iter(async_gen())) as stream:
        async for _ in stream:
            break
    assert states == ["enter", "exit"]
    assert result == []


@pytest.mark.asyncio
async def test_async_zip():
    states = []
    result = []

    async def gen(x):
        states.append(f"enter {x}")
        try:
            await asyncio.sleep(0.1)
            yield x
            yield x + 1
        finally:
            await asyncio.sleep(0)
            states.append(f"exit {x}")

    async with aclosing(async_zip(gen(1), gen(5), gen(10))) as stream:
        async for item in stream:
            result.append(item)

    assert result == [(1, 5, 10), (2, 6, 11)]
    assert states == ["enter 1", "enter 5", "enter 10", "exit 1", "exit 5", "exit 10"]


@pytest.mark.asyncio
async def test_async_zip_different_lengths():
    states = []
    result = []

    async def gen_short():
        states.append("enter short")
        try:
            await asyncio.sleep(0.1)
            yield 1
            yield 2
        finally:
            await asyncio.sleep(0)
            states.append("exit short")

    async def gen_long():
        states.append("enter long")
        try:
            await asyncio.sleep(0.1)
            yield 3
            yield 4
            yield 5
            yield 6

        finally:
            await asyncio.sleep(0)
            states.append("exit long")

    async with aclosing(async_zip(gen_short(), gen_long())) as stream:
        async for item in stream:
            result.append(item)

    assert result == [(1, 3), (2, 4)]
    assert states == ["enter short", "enter long", "exit short", "exit long"]


@pytest.mark.asyncio
async def test_async_zip_exception():
    states = []
    result = []

    async def gen(x):
        states.append(f"enter {x}")
        try:
            await asyncio.sleep(0.1)
            yield x
            if x == 1:
                raise SampleException("test")
            yield x + 1
        finally:
            await asyncio.sleep(0)
            states.append(f"exit {x}")

    with pytest.raises(SampleException):
        async with aclosing(async_zip(gen(1), gen(5))) as stream:
            async for item in stream:
                result.append(item)

    assert result == [(1, 5)]
    assert states == ["enter 1", "enter 5", "exit 1", "exit 5"]


@pytest.mark.asyncio
async def test_async_zip_parallel():
    ev1 = asyncio.Event()
    ev2 = asyncio.Event()

    async def gen1():
        await asyncio.sleep(0.1)
        ev1.set()
        yield 1
        await ev2.wait()
        yield 2

    async def gen2():
        await ev1.wait()
        yield 3
        await asyncio.sleep(0.1)
        ev2.set()
        yield 4

    result = []
    async for item in async_zip(gen1(), gen2()):
        result.append(item)

    assert result == [(1, 3), (2, 4)]


@pytest.mark.asyncio
async def test_async_zip_cancellation():
    ev = asyncio.Event()

    async def gen1():
        await asyncio.sleep(0.1)
        yield 1
        await ev.wait()
        raise asyncio.CancelledError()
        yield 2

    async def gen2():
        yield 3
        await asyncio.sleep(0.1)
        yield 4

    async def zip_coro():
        async with aclosing(async_zip(gen1(), gen2())) as stream:
            async for _ in stream:
                pass

    zip_task = asyncio.create_task(zip_coro())
    await asyncio.sleep(0.1)
    zip_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await zip_task


@pytest.mark.asyncio
async def test_async_zip_producer_cancellation():
    async def gen1():
        await asyncio.sleep(0.1)
        yield 1
        raise asyncio.CancelledError()
        yield 2

    async def gen2():
        yield 3
        await asyncio.sleep(0.1)
        yield 4

    await asyncio.sleep(0.1)
    with pytest.raises(asyncio.CancelledError):
        async with aclosing(async_zip(gen1(), gen2())) as stream:
            async for _ in stream:
                pass


@pytest.mark.asyncio
async def test_async_merge():
    result = []
    states = []

    ev1 = asyncio.Event()
    ev2 = asyncio.Event()

    async def gen1():
        states.append("gen1 enter")
        try:
            await asyncio.sleep(0.1)
            yield 1
            ev1.set()
            await ev2.wait()
            yield 2
        finally:
            await asyncio.sleep(0)
            states.append("gen1 exit")

    async def gen2():
        states.append("gen2 enter")
        try:
            await ev1.wait()
            yield 3
            await asyncio.sleep(0.1)
            ev2.set()
            yield 4
        finally:
            await asyncio.sleep(0)
            states.append("gen2 exit")

    async for item in async_merge(gen1(), gen2()):
        result.append(item)

    assert result == [1, 3, 4, 2]
    assert states == [
        "gen1 enter",
        "gen2 enter",
        "gen2 exit",
        "gen1 exit",
    ]


@pytest.mark.asyncio
async def test_async_merge_cleanup():
    states = []

    ev1 = asyncio.Event()
    ev2 = asyncio.Event()

    async def gen1():
        states.append("gen1 enter")
        try:
            await asyncio.sleep(0.1)
            yield 1
            ev1.set()
            await ev2.wait()
            yield 2
        finally:
            await asyncio.sleep(0)
            states.append("gen1 exit")

    async def gen2():
        states.append("gen2 enter")
        try:
            await ev1.wait()
            yield 3
            await asyncio.sleep(0.1)
            ev2.set()
            yield 4
        finally:
            await asyncio.sleep(0)
            states.append("gen2 exit")

    async with aclosing(async_merge(gen1(), gen2())) as stream:
        async for _ in stream:
            break

    assert sorted(states) == [
        "gen1 enter",
        "gen1 exit",
        "gen2 enter",
        "gen2 exit",
    ]


@pytest.mark.asyncio
async def test_async_merge_exception():
    result = []
    states = []

    async def gen1():
        states.append("gen1 enter")
        try:
            await asyncio.sleep(0.1)
            yield 1
            await asyncio.sleep(0.1)  # ensure that 4 gets added by gen2 before the exception cancels it
            raise SampleException("test")
        finally:
            await asyncio.sleep(0)
            states.append("gen1 exit")

    async def gen2():
        states.append("gen2 enter")
        try:
            yield 3
            await asyncio.sleep(0.1)
            yield 4
        finally:
            await asyncio.sleep(0)
            states.append("gen2 exit")

    with pytest.raises(SampleException):
        async for item in async_merge(gen1(), gen2()):
            result.append(item)

    assert sorted(result) == [1, 3, 4]
    assert sorted(states) == [
        "gen1 enter",
        "gen1 exit",
        "gen2 enter",
        "gen2 exit",
    ]


@pytest.mark.asyncio
async def test_async_merge_cancellation():
    ev = asyncio.Event()

    async def gen1():
        await asyncio.sleep(0.1)
        yield 1
        await ev.wait()
        yield 2

    async def gen2():
        yield 3
        await asyncio.sleep(0.1)
        yield 4

    async def merge_coro():
        async with aclosing(async_merge(gen1(), gen2())) as stream:
            async for _ in stream:
                pass

    merge_task = asyncio.create_task(merge_coro())
    await asyncio.sleep(0.1)
    merge_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await merge_task


@pytest.mark.asyncio
async def test_async_merge_producer_cancellation():
    async def gen1():
        await asyncio.sleep(0.1)
        yield 1
        raise asyncio.CancelledError()
        yield 2

    async def gen2():
        yield 3
        await asyncio.sleep(0.1)
        yield 4

    await asyncio.sleep(0.1)
    with pytest.raises(asyncio.CancelledError):
        async with aclosing(async_merge(gen1(), gen2())) as stream:
            async for _ in stream:
                pass


@pytest.mark.asyncio
async def test_callable_to_agen():
    async def foo():
        await asyncio.sleep(0.1)
        return 42

    result = []
    async for item in callable_to_agen(foo):
        result.append(item)
    assert result == [await foo()]


@pytest.mark.parametrize("in_order", [True, False])
@pytest.mark.asyncio
async def test_async_map(in_order):
    result = []
    states = []

    async def foo():
        states.append("enter")
        try:
            yield 1
            yield 2
            yield 3
        finally:
            states.append("exit")

    async def mapper(x):
        await asyncio.sleep(0.1)  # Simulate some async work
        return x * 2

    if in_order:
        async for item in async_map_ordered(foo(), mapper, concurrency=3):
            result.append(item)
    else:
        async for item in async_map(foo(), mapper, concurrency=3):
            result.append(item)

    assert sorted(result) == [2, 4, 6]
    assert states == ["enter", "exit"]


@pytest.mark.asyncio
@pytest.mark.parametrize("in_order", [True, False])
async def test_async_map_input_exception_async_producer(in_order):
    # test exception async producer
    states = []

    async def mapper_func(x):
        await asyncio.sleep(0.1)
        return x * 2

    async def gen():
        states.append("enter")
        try:
            for i in range(5):
                if i == 3:
                    raise SampleException("test")
                yield i
        finally:
            states.append("exit")

    with pytest.raises(SampleException):
        if in_order:
            async for _ in async_map_ordered(gen(), mapper_func, concurrency=3):
                pass
        else:
            async for _ in async_map(gen(), mapper_func, concurrency=3):
                pass

    assert sorted(states) == ["enter", "exit"]


@pytest.mark.asyncio
@pytest.mark.parametrize("in_order", [True, False])
async def test_async_map_input_cancellation_async_producer(in_order):
    # test cancelling async_map while waiting for input
    states = []

    async def mapper_func(x):
        await asyncio.sleep(0.1)
        return x * 2

    async def gen():
        states.append("enter")
        try:
            for i in range(5):
                if i == 3:
                    raise asyncio.CancelledError()
                yield i
        finally:
            states.append("exit")

    with pytest.raises(asyncio.CancelledError):
        if in_order:
            async for _ in async_map_ordered(gen(), mapper_func, concurrency=3):
                pass
        else:
            async for _ in async_map(gen(), mapper_func, concurrency=3):
                pass

    assert sorted(states) == ["enter", "exit"]


@pytest.mark.asyncio
@pytest.mark.parametrize("in_order", [True, False])
async def test_async_map_cancellation_waiting_for_input(in_order):
    # test cancelling async_map while waiting for input
    result = []
    states = []

    async def mapper_func(x):
        return x * 2

    blocking_event = asyncio.Event()

    async def gen():
        states.append("enter")
        try:
            await blocking_event.wait()
            yield 1
        finally:
            states.append("exit")

    async def mapper_coro():
        if in_order:
            async for item in async_map_ordered(gen(), mapper_func, concurrency=3):
                result.append(item)
        else:
            async for item in async_map(gen(), mapper_func, concurrency=3):
                result.append(item)

    mapper_task = asyncio.create_task(mapper_coro())
    await asyncio.sleep(0.1)
    mapper_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await mapper_task

    assert sorted(result) == []
    assert sorted(states) == ["enter", "exit"]


@pytest.mark.asyncio
@pytest.mark.parametrize("in_order", [True, False])
async def test_async_map_input_exception_sync_producer(in_order):
    # test exception sync producer
    states = []

    async def mapper_func(x):
        await asyncio.sleep(0.1)
        return x * 2

    def gen():
        states.append("enter")
        try:
            for i in range(5):
                if i == 3:
                    raise SampleException("test")
                yield i
        finally:
            states.append("exit")

    with pytest.raises(SampleException):
        if in_order:
            async for _ in async_map_ordered(sync_or_async_iter(gen()), mapper_func, concurrency=3):
                pass
        else:
            async for _ in async_map(sync_or_async_iter(gen()), mapper_func, concurrency=3):
                pass

    assert sorted(states) == ["enter", "exit"]


@pytest.mark.asyncio
@pytest.mark.parametrize("in_order", [True, False])
async def test_async_map_output_exception_async_func(in_order):
    # test cancelling async mapper function
    result = []
    states = []

    def gen():
        states.append("enter")
        try:
            yield from range(5)
        finally:
            states.append("exit")

    async def mapper_func(x):
        await asyncio.sleep(0.1)
        if x == 3:
            raise SampleException("test")
        return x * 2

    with pytest.raises(SampleException):
        if in_order:
            async for item in async_map_ordered(sync_or_async_iter(gen()), mapper_func, concurrency=3):
                result.append(item)
        else:
            async for item in async_map(sync_or_async_iter(gen()), mapper_func, concurrency=3):
                result.append(item)

    assert sorted(result) == [0, 2, 4]
    assert states == ["enter", "exit"]


@pytest.mark.asyncio
@pytest.mark.parametrize("in_order", [True, False])
async def test_async_map_streaming_input(in_order):
    # ensure we can stream input
    # and dont buffer all the items and return them after
    result = []
    states = []

    async def gen():
        states.append("enter")
        try:
            yield 1
            await asyncio.sleep(1)
            yield 2
            yield 3
        finally:
            states.append("exit")

    async def mapper(x):
        await asyncio.sleep(0.1)
        return x * 2

    import time

    start = time.time()
    if in_order:
        async for item in async_map_ordered(gen(), mapper, concurrency=3):
            if item == 2:
                assert time.time() - start < 0.5
            else:
                assert time.time() - start > 0.5
            result.append(item)
    else:
        async for item in async_map(gen(), mapper, concurrency=3):
            if item == 2:
                assert time.time() - start < 0.5
            else:
                assert time.time() - start > 0.5
            result.append(item)

    assert result == [2, 4, 6]
    assert states == ["enter", "exit"]


@pytest.mark.asyncio
async def test_async_map_concurrency():
    active_mappers = 0
    active_mappers_history = []

    async def mapper(x):
        nonlocal active_mappers
        active_mappers += 1
        await asyncio.sleep(0.1)  # Simulate some async work
        active_mappers_history.append(active_mappers)
        await asyncio.sleep(0.1)  # Simulate some async work
        active_mappers -= 1
        return x * 2

    result = [item async for item in async_map(sync_or_async_iter(range(10)), mapper, concurrency=3)]
    assert sorted(result) == [x * 2 for x in range(10)]
    assert max(active_mappers_history) == 3
    assert active_mappers_history == [3] * 9 + [1]  # first 9 items would have 3 concurrency, last item 1


@pytest.mark.asyncio
@pytest.mark.parametrize("in_order", [True, False])
async def test_async_map_ordering(in_order):
    result = []
    ev = asyncio.Event()

    async def foo():
        yield 1
        yield 2
        yield 3

    async def mapper(x):
        if x == 1:
            await ev.wait()

        if x == 2:
            ev.set()

        return x * 2

    if in_order:
        async for item in async_map_ordered(foo(), mapper, concurrency=3):
            result.append(item)
        assert result == [2, 4, 6]
    else:
        async for item in async_map(foo(), mapper, concurrency=3):
            result.append(item)
        assert result == [4, 6, 2]


@pytest.mark.asyncio
async def test_async_map_ordered_buffer_size():
    processing = []

    async def mapper(x: int) -> int:
        processing.append(x)
        # Item 0 will block, causing buffer to fill up
        if x == 0:
            await asyncio.sleep(0.2)
        await asyncio.sleep(0.01)
        return x

    async def inputs():
        for i in range(100):
            yield i

    # Use small buffer_size to ensure we don't process too far ahead
    results = []
    async for result in async_map_ordered(inputs(), mapper, concurrency=5, buffer_size=3):
        # Check that we never processed more than buffer_size + 1 items ahead
        # (+1 because one item is being yielded while buffer_size items are buffered)
        assert max(processing) - result <= 3
        results.append(result)

    assert results == list(range(100))


@pytest.mark.asyncio
async def test_async_map_ordered_buffer_size2():
    result = []
    ev = asyncio.Event()
    cancel_ev = asyncio.Event()

    async def mapper_func(x: int) -> int:
        if x == 3:
            # Item 3 will block, causing buffer to fill up
            await ev.wait()

        if x == 10:
            # Item 10 will unblock the buffer
            # but with concurrency=3, it will never be reached
            ev.set()
        return x

    async def gen():
        for i in range(100):
            yield i

    async def mapper_coro():
        async with aclosing(async_map_ordered(gen(), mapper_func, concurrency=3)) as stream:
            async for item in stream:
                result.append(item)
                if item == 2:
                    cancel_ev.set()

    mapper_task = asyncio.create_task(mapper_coro())
    await cancel_ev.wait()
    mapper_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await mapper_task

    assert sorted(result) == [0, 1, 2]


@pytest.mark.asyncio
async def test_async_chain():
    async def gen1():
        await asyncio.sleep(0.1)
        yield 1
        yield 2

    async def gen2():
        yield 3
        await asyncio.sleep(0.1)
        yield 4

    async def gen3():
        yield 5
        yield 6

    result = []
    async for item in async_chain(gen1(), gen2(), gen3()):
        result.append(item)

    assert result == [1, 2, 3, 4, 5, 6]


@pytest.mark.asyncio
async def test_async_chain_sequential():
    ev = asyncio.Event()

    async def gen1():
        await asyncio.sleep(0.1)
        yield 1
        await ev.wait()
        yield 2

    async def gen2():
        yield 3
        ev.set()
        await asyncio.sleep(0.1)
        yield 4

    results = []

    async def concat_coro():
        async with aclosing(async_chain(gen1(), gen2())) as stream:
            async for item in stream:
                results.append(item)

    concat_task = asyncio.create_task(concat_coro())
    await asyncio.sleep(0.5)
    concat_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await concat_task

    assert results == [1]


@pytest.mark.asyncio
async def test_async_chain_exception():
    # test exception bubbling up
    result = []
    states = []

    async def gen1():
        states.append("enter 1")
        try:
            yield 1
            yield 2
        finally:
            states.append("exit 1")

    async def gen2():
        states.append("enter 2")
        try:
            await asyncio.sleep(0.1)
            yield 3
            raise SampleException("test")
            yield 4
        finally:
            await asyncio.sleep(0)
            states.append("exit 2")

    with pytest.raises(SampleException):
        async for item in async_chain(gen1(), gen2()):
            result.append(item)

    assert result == [1, 2, 3]
    assert states == ["enter 1", "exit 1", "enter 2", "exit 2"]


@pytest.mark.asyncio
async def test_async_chain_cancellation():
    ev = asyncio.Event()

    async def gen1():
        await asyncio.sleep(0.1)
        yield 1
        await ev.wait()
        raise asyncio.CancelledError()
        yield 2

    async def gen2():
        yield 3
        await asyncio.sleep(0.1)
        yield 4

    async def concat_coro():
        async with aclosing(async_chain(gen1(), gen2())) as stream:
            async for _ in stream:
                pass

    concat_task = asyncio.create_task(concat_coro())
    await asyncio.sleep(0.1)
    concat_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await concat_task


@pytest.mark.asyncio
async def test_async_chain_producer_cancellation():
    async def gen1():
        await asyncio.sleep(0.1)
        yield 1
        raise asyncio.CancelledError()
        yield 2

    async def gen2():
        yield 3
        await asyncio.sleep(0.1)
        yield 4

    await asyncio.sleep(0.1)
    with pytest.raises(asyncio.CancelledError):
        async with aclosing(async_chain(gen1(), gen2())) as stream:
            async for _ in stream:
                pass


@pytest.mark.asyncio
async def test_async_chain_cleanup():
    # test cleanup of generators
    result = []
    states = []

    async def gen1():
        states.append("enter 1")
        try:
            await asyncio.sleep(0.1)
            yield 1
            yield 2
        finally:
            await asyncio.sleep(0)
            states.append("exit 1")

    async def gen2():
        states.append("enter 2")
        try:
            yield 3
            await asyncio.sleep(0.1)
            yield 4
        finally:
            await asyncio.sleep(0)
            states.append("exit 2")

    async with aclosing(async_chain(gen1(), gen2())) as stream:
        async for item in stream:
            result.append(item)
            if item == 3:
                break

    assert result == [1, 2, 3]
    assert states == ["enter 1", "exit 1", "enter 2", "exit 2"]


@pytest.mark.skipif(sys.platform == "win32", reason="console_ctrl cannot reach CREATE_NEW_CONSOLE subprocesses in CI")
def test_sigint_run_async_gen_shuts_down_gracefully():
    code = textwrap.dedent(
        """
    import asyncio
    import time
    from itertools import count
    from synchronicity.async_utils import Runner
    from modal._utils.async_utils import run_async_gen
    async def async_gen():
        print("enter")
        try:
            for i in count():
                yield i
                await asyncio.sleep(0.1)
        finally:
            # this could be either CancelledError or GeneratorExit depending on timing
            # CancelledError happens if sigint is during this generator's await
            # GeneratorExit is during the yielded block in the sync caller
            print("cancel")
            await asyncio.sleep(0.1)
            print("bye")
    try:
        with Runner() as runner:
            for res in run_async_gen(runner, async_gen()):
                print("res", res)
    except KeyboardInterrupt:
        print("KeyboardInterrupt")
    """
    )

    p = helpers.PopenWithCtrlC(
        [sys.executable, "-u", "-c", code],
        encoding="utf8",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    def line():
        s = p.stdout.readline().rstrip("\n")
        if s == "":
            print(p.stderr.read())
            raise Exception("no stdout")
        print(s)
        return s

    assert line() == "enter"
    assert line() == "res 0"
    assert line() == "res 1"

    p.send_ctrl_c()
    print("sent ctrl-C")

    # Drain any "res N" lines that were emitted before the signal landed.
    while (nextline := line()).startswith("res"):
        pass

    # A graceful Ctrl-C shutdown must do three things: run the async generator's
    # finally cleanup ("cancel" then "bye") and let the top-level handler catch
    # the KeyboardInterrupt. Whether "KeyboardInterrupt" is printed before or
    # after the generator cleanup is timing-dependent -- the finalizer may run
    # while the asend task is being cancelled or later when the event loop is
    # torn down -- so we assert that all expected output appears (with cleanup
    # keeping its "cancel" -> "bye" order) rather than a fixed interleaving.
    tail = [nextline]
    while (raw := p.stdout.readline()) != "":
        s = raw.rstrip("\n")
        if s:
            tail.append(s)

    assert set(tail) == {"cancel", "bye", "KeyboardInterrupt"}, tail
    assert tail.index("cancel") < tail.index("bye"), tail
    assert p.wait() == 0
    stderr = p.stderr.read()
    assert stderr == ""


@pytest.mark.asyncio
async def test_timed_priority_queue():
    queue: TimestampPriorityQueue = TimestampPriorityQueue()
    now = time.time()

    async def producer():
        await queue.put(now + 0.2, 2)
        await queue.put(now + 0.1, 1)
        await queue.put(now + 0.3, 3)

    async def consumer():
        items = []
        for _ in range(3):
            item = await queue.get()
            items.append(item)
        return items

    await producer()
    assert queue.qsize() == 3
    items = await consumer()
    assert items == [1, 2, 3]


@pytest.mark.asyncio
async def test_timed_priority_queue_duplicates():
    queue: TimestampPriorityQueue = async_utils.TimestampPriorityQueue()
    now = time.time()
    x = now + 0.1

    async def producer():
        await queue.put(1, x)
        await queue.put(1, x)

    async def consumer():
        items = []
        for _ in range(2):
            item = await queue.get()
            items.append(item)
        return items

    await producer()
    assert queue.qsize() == 2
    items = await consumer()
    assert len([it for it in items]) == 2


@pytest.mark.asyncio
async def test_mapper_that_aborts_cancellation_still_exits():
    async def mapper(x):
        # This aborts cancellation but still resolves quickly
        try:
            await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            return x * 100
        return x

    async def it():
        yield 1
        raise SampleException()

    # The following should not inf-loop
    with pytest.raises(SampleException):
        # This should not deadlock!
        async for res in async_map(it(), mapper, 1):
            pass


@pytest.mark.asyncio
async def test_merge_cancellation_timeout():
    cleanup_event = asyncio.Event()

    async def non_cooperative_gen():
        yield 0
        try:
            await asyncio.sleep(0.5)
        except asyncio.CancelledError:
            pass
        await cleanup_event.wait()
        yield 1  # should not happen

    side_effect = []

    async def f():
        async with aclosing(async_merge(non_cooperative_gen(), cancellation_timeout=1.0)) as stream:
            async for res in stream:
                side_effect.append(res)

    t = asyncio.create_task(f())
    await asyncio.sleep(0.2)  # let task get started
    t.cancel()
    t0 = time.monotonic()
    with pytest.raises(asyncio.CancelledError):
        await t
    assert 0.95 < time.monotonic() - t0 < 1.5
    # first output arrives before cancellation, undefined if the ones yielded during cancellation
    # should be in result set - probably not!
    assert side_effect == [0]

    # clean up
    cleanup_event.set()
    await asyncio.sleep(0.1)  # allow the non_cooperative_gen to exit to clean up tasks


@pytest.mark.asyncio
async def test_prevent_cancellation_abortion():
    async def rogue_coro():
        try:
            await asyncio.sleep(1)
            return 0
        except asyncio.CancelledError:
            return 1

    t = asyncio.create_task(prevent_cancellation_abortion(rogue_coro()))
    t2 = asyncio.create_task(rogue_coro())  # without prevent_cancellation_abortion for reference
    await asyncio.sleep(0.1)
    t.cancel()
    t2.cancel()
    assert await t2 == 1
    with pytest.raises(asyncio.CancelledError):
        await t


def test_volume_ephemeral_global_scope_no_errors():
    """
    Test that Volume.ephemeral() in global scope doesn't emit errors on exit.

    This test is expected to fail currently due to a bug in TaskContext where
    loops aren't fully cancelled on task context exit, which causes ClientClosed
    errors to be emitted.
    """
    import subprocess

    script_path = os.path.join(os.path.dirname(__file__), "supports", "volume_ephemeral_global_scope.py")

    result = subprocess.run(
        [sys.executable, script_path],
        capture_output=True,
        text=True,
        timeout=10,
    )
    # There used to be a bug causing "unhandled exception during asyncio.run() shutdown"
    # during shutdown due to TaskContext loops with rpcs not getting cleaned up immedately
    # on context manager exit
    assert "exception" not in result.stderr
    assert "Traceback" not in result.stderr
    print(result.stderr)


@pytest.mark.asyncio
async def test_task_context_waits_for_cancellations():
    """Test that TaskContext waits for async finalization logic in cancelled tasks.

    When a task is cancelled, it may have cleanup logic in an except asyncio.CancelledError
    block. TaskContext should wait up to 1 second for this cleanup to complete before exiting.
    """
    cleanup_state = []

    async def task_with_cleanup():
        try:
            await asyncio.sleep(60)  # Long sleep that will be cancelled
        except asyncio.CancelledError:
            # Simulate async cleanup that takes some time
            await asyncio.sleep(0.1)
            cleanup_state.append("cleaned_up")
            raise  # Re-raise to properly complete cancellation

    t0 = time.time()
    async with TaskContext() as task_context:
        task_context.create_task(task_with_cleanup())

    # The context manager should have waited for cleanup
    assert cleanup_state == ["cleaned_up"]
    # Should have waited at least 0.1 seconds for cleanup
    assert time.time() - t0 >= 0.1
    # But should have exited well before 60 seconds
    assert time.time() - t0 < 1.0


@pytest.mark.asyncio
async def test_task_context_cancellation_timeout():
    """Test that TaskContext times out if cancellation cleanup takes too long.

    If a task's cancellation cleanup takes longer than the cancellation_grace period,
    the context manager should exit anyway to prevent freezes.
    """
    cleanup_started = []
    cleanup_finished = []

    async def task_with_slow_cleanup():
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cleanup_started.append("started")
            # This cleanup takes way too long (5 seconds)
            await asyncio.sleep(5.0)
            cleanup_finished.append("finished")
            raise

    cancellation_grace = 0.5
    t0 = time.monotonic()
    async with TaskContext(cancellation_grace=cancellation_grace) as task_context:
        task_context.create_task(task_with_slow_cleanup())

    elapsed = time.monotonic() - t0

    # Should have started cleanup
    assert cleanup_started == ["started"]
    # Should NOT have waited for the full cleanup
    assert cleanup_finished == []
    # Should have timed out around the cancellation_grace period
    # Use generous upper bound to avoid flakiness in CI environments
    assert cancellation_grace * 0.8 < elapsed < cancellation_grace * 6


@pytest.mark.asyncio
async def test_sync_in_async_warning(client):
    """Test that using blocking interface from async context emits a warning."""
    import warnings

    import modal
    from modal._utils.async_utils import AsyncUsageWarning

    # Call the blocking interface from within an async context
    # This should trigger the sync_in_async_warning_callback
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        modal.Dict.objects.list(client=client)

        # Verify the warning was emitted
        assert len(w) == 1
        assert issubclass(w[0].category, AsyncUsageWarning)

        warning_message = str(w[0].message)
        print(warning_message)
        # Verify the warning contains key information
        assert "A blocking Modal interface is being used in " in warning_message
        assert "await modal.Dict.objects.list.aio(client=client)" in warning_message


@pytest.mark.asyncio
async def test_sync_in_async_warning_iteration(servicer, client, set_env_client):
    """Test that using blocking function call from async context emits a warning."""
    import warnings

    import modal
    from modal._utils.async_utils import AsyncUsageWarning

    async with modal.Queue.ephemeral(client=client) as q:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            for _ in q.iterate():  # this blocks!
                pass
            # Verify the warning was emitted
            assert len(w) == 1
            assert issubclass(w[0].category, AsyncUsageWarning)
            warning_message = str(w[0].message)
            print(warning_message)

            # Verify the warning contains key information
            assert "A blocking Modal interface is being used in " in warning_message
            assert "async for _ in q.iterate():" in warning_message


@pytest.mark.asyncio
async def test_sync_in_async_warning_iteration_volume(servicer, client, set_env_client):
    """Test that using blocking Volume.read_file from async context emits a warning."""
    import warnings

    import modal
    from modal._utils.async_utils import AsyncUsageWarning

    async with modal.Volume.ephemeral(client=client) as vol:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            with pytest.raises(FileNotFoundError):
                for chunk in vol.read_file("dummy"):
                    pass
            # Verify the warning was emitted
            assert len(w) == 1
            assert issubclass(w[0].category, AsyncUsageWarning)
            warning_message = str(w[0].message)
            print(warning_message)

            # Verify the warning contains key information
            assert "A blocking Modal interface is being used in " in warning_message
            assert 'async for chunk in vol.read_file("dummy"):' in warning_message


@pytest.mark.asyncio
async def test_sync_in_async_warning_context_manager(servicer, client):
    """Test that using blocking context manager from async context emits a warning."""
    import warnings

    import modal
    from modal._utils.async_utils import AsyncUsageWarning

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")

        # Try to use blocking context manager from async context
        # This should trigger the warning
        with modal.Queue.ephemeral(client=client) as q:  # This triggers the warning
            pass

        # Verify the warning was emitted
        assert len(w) == 1
        warning_message = str(w[0].message)
        assert issubclass(w[0].category, AsyncUsageWarning)
        print(warning_message)

        # Verify the warning contains key information
        assert "A blocking Modal interface is being used in " in warning_message
        assert "async with modal.Queue.ephemeral(client=client) as q:" in warning_message


@pytest.mark.asyncio
async def test_disable_async_warnings(servicer, client, monkeypatch, set_env_client):
    import modal

    monkeypatch.setenv("MODAL_ASYNC_WARNINGS", "0")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        modal.Dict.objects.list()
    assert len(w) == 1
    assert issubclass(w[0].category, modal.exception.DeprecationError)
    assert "MODAL_ASYNC_WARNINGS" in str(w[0].message)


def test_extract_user_call_frame_filters_packages_not_filenames():
    """Test that _extract_user_call_frame correctly filters packages, not just filenames containing those words."""
    from modal._utils.async_utils import _extract_user_call_frame

    # This test itself is in a file that might contain "asyncio" or other keywords
    # The important thing is that it should NOT be filtered out just because the filename contains those words
    call_frame = _extract_user_call_frame()

    # We should get a call frame (not None)
    assert call_frame is not None

    # The filename should be this test file
    assert call_frame.filename.endswith("async_utils_test.py")

    # The line should contain our function call
    assert "_extract_user_call_frame()" in call_frame.line


def test_extract_user_call_frame_with_asyncio_in_filename():
    """Test that files with 'asyncio' or 'synchronicity' in their names are not filtered out."""
    from test.supports.my_asyncio_test_helper import call_extract_from_asyncio_named_file

    # Call the function from a file that has 'asyncio' in its name
    call_frame = call_extract_from_asyncio_named_file()

    # We should get a call frame (not None) - proving the file wasn't filtered
    assert call_frame is not None

    # The filename should be the helper file with 'asyncio' in its name
    assert "my_asyncio_test_helper.py" in call_frame.filename

    # Verify it's not from a package path (no /asyncio/ in the path)
    assert "/asyncio/" not in call_frame.filename


@pytest.mark.asyncio
async def test_sync_in_async_no_warning_in_ipython(client, monkeypatch):
    """Test that no warning is emitted when using sync code in async blocks in IPython."""
    import modal

    # Monkeypatch is_interactive_ipython at the module where it's used
    from modal._utils import async_utils

    monkeypatch.setattr(async_utils, "is_interactive_ipython", lambda: True)

    # Call the blocking interface from within an async context
    # This should NOT trigger a warning because we're in "IPython mode"
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        modal.Dict.objects.list(client=client)

        # Verify NO warning was emitted
        assert len(w) == 0


@pytest.mark.asyncio
async def test_cancellations_dont_mask_real_errors():
    async def raises():
        await asyncio.sleep(0.1)
        raise ValueError("hello")

    fut: asyncio.Future[Any] = asyncio.Future()

    async def other():
        await fut

    with pytest.raises(ValueError):
        async with TaskContext() as tc:
            tc.create_task(other())
            try:
                await tc.create_task(raises())
            except:
                fut.cancel()
                raise


@pytest.mark.asyncio
async def test_task_context_dangling_task_error_doesnt_raise():
    async def raises():
        raise ValueError()

    async with TaskContext() as tc:
        tc.create_task(raises())
        await asyncio.sleep(0.1)  # at this point the task should have failed


@pytest.mark.asyncio
async def test_cancelling_aexit_propagates_cancellation():
    # task context's exit will ignore cancellations,
    # but it should still reraise the cancellederror (unless there is an exception
    # in the context). This is to ensure that a cancellation during a "clean"
    # aexit won't swallow cancellations entirely, preventing unwinding of a
    # call stack
    async def longrunning():
        await asyncio.sleep(2)

    async def context_task():
        async with TaskContext(grace=0.2) as tc:
            tc.create_task(longrunning())
            raise Exception()  # we exit with an exception

    t0 = time.monotonic()
    t = asyncio.create_task(context_task())
    await asyncio.sleep(0.01)
    t.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t
    dur = time.monotonic() - t0
    # Time from before the sleep so dur captures the full grace period: the
    # TaskContext grace timer starts when context_task first hits its internal
    # wait_for (during the sleep), not when t.cancel() is called.
    assert 0.15 < dur < 0.5, "cancellation of aexit will still run the full cancellation"
