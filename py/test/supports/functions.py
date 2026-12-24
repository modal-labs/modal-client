# Copyright Modal Labs 2022
import asyncio
import contextlib
import subprocess
import sys
import threading
import time
import warnings
from collections.abc import Sequence

import modal
from modal import (
    App,
    Sandbox,
    asgi_app,
    batched,
    concurrent,
    current_function_call_id,
    current_input_id,
    enter,
    exit,
    fastapi_endpoint,
    is_local,
    method,
    web_server,
    wsgi_app,
)
from modal._utils.deprecation import deprecation_warning
from modal.exception import DeprecationError
from modal.experimental import get_local_input_concurrency, set_local_input_concurrency
from modal.queue import Queue

SLEEP_DELAY = 0.1

app = App(include_source=False)


@app.function()
def square(x: int):
    return x * x


@app.function()
def function_names():
    return function_names.name, square.name


with warnings.catch_warnings():
    # `_experimental_restrict_output` is deprecated, but it still forces CBOR outputs for pickled inputs
    warnings.simplefilter("ignore", DeprecationError)

    @app.function(_experimental_restrict_output=True)
    def square_restrict_output(x: int):
        return x * x

    @app.function(_experimental_restrict_output=True)
    def cbor_incompatible_output(x: int):
        with Queue.ephemeral() as q:
            return q


@app.function(allow_pickle=False)
def square_allow_pickle_false(x: int):
    return x * x


@app.function(allow_pickle=False)
def no_args_allow_pickle_false():
    return 123


@app.function(allow_pickle=False)
def raise_allow_pickle_false(x: int):
    raise ValueError(f"bad value {x}")


def _try_dict_get(x: int) -> str:
    d = modal.Dict.from_name("allow-pickle-false-dict", create_if_missing=True)
    d.put("k", x)
    try:
        d.get("k")
    except modal.exception.InvalidError as exc:
        return str(exc)
    return "fetched"


@app.function(allow_pickle=False)
def dict_get_allow_pickle_false(x: int) -> str:
    return _try_dict_get(x)


@app.function()
def dict_get(x: int) -> str:
    return _try_dict_get(x)


@app.cls(allow_pickle=False)
class NoPicklePayloadsCls:
    @method()
    def square(self, x: int) -> int:
        return x**2

    @method()
    def dict_get(self, x: int) -> str:
        return _try_dict_get(x)


@app.cls(allow_pickle=False)
class NoPicklePayloadsParamCls:
    p: int = modal.parameter()

    @method()
    def mul(self, x: int) -> int:
        return self.p * x


@app.cls()
class SimpleCls:
    @method()
    def square(self, x: int) -> int:
        return x**2


with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationError)

    @app.cls(_experimental_restrict_output=True)
    class SimpleCbor:
        @method()
        def square(self, x: int) -> int:
            return x**2


@app.function()
def ident(x):
    return x


@app.function()
def delay(t):
    time.sleep(t)
    return t


@app.function()
async def delay_async(t):
    await asyncio.sleep(t)
    return t


@app.function()
async def async_cancel_doesnt_reraise(t):
    try:
        await asyncio.sleep(t)
    except asyncio.CancelledError:
        pass


@app.function()
async def square_async(x):
    await asyncio.sleep(SLEEP_DELAY)
    return x * x


@app.function()
def raises(x):
    raise Exception("Failure!")


@app.function()
def raises_sysexit(x):
    raise SystemExit(1)


@app.function()
def raises_keyboardinterrupt(x):
    raise KeyboardInterrupt()


with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationError)

    @app.function()
    def gen_n(n):
        for i in range(n):
            yield i**2

    @app.function()
    def gen_n_fail_on_m(n, m):
        for i in range(n):
            if i == m:
                raise Exception("bad")
            yield i**2

    @app.function()
    async def async_gen_n_fail_on_m(n, m):
        for i in range(n):
            if i == m:
                raise Exception("bad")
            yield i**2


def deprecated_function(x):
    deprecation_warning((2000, 1, 1), "This function is deprecated")
    return x**2


@app.function()
@fastapi_endpoint()
def webhook(arg="world"):
    return {"hello": arg}


@app.function(serialized=True)
@fastapi_endpoint()
def webhook_serialized(arg="world"):
    return f"Hello, {arg}"


def stream():
    for i in range(10):
        time.sleep(SLEEP_DELAY)
        yield f"{i}..."


@app.function()
@fastapi_endpoint()
def webhook_streaming():
    from fastapi.responses import StreamingResponse

    return StreamingResponse(stream())


async def stream_async():
    for i in range(10):
        await asyncio.sleep(SLEEP_DELAY)
        yield f"{i}..."


@app.function()
@fastapi_endpoint()
async def webhook_streaming_async():
    from fastapi.responses import StreamingResponse

    return StreamingResponse(stream_async())


if __name__ == "__main__":
    raise Exception("This line is not supposed to be reachable")


def gen(n):
    for i in range(n):
        yield i**2


with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationError)

    @app.function(is_generator=True)
    def fun_returning_gen(n):
        return gen(n)


@app.function()
@asgi_app()
def fastapi_app():
    from fastapi import FastAPI

    web_app = FastAPI()

    @web_app.get("/foo")
    async def foo(arg="world"):
        return {"hello": arg}

    return web_app


@app.function()
@web_server(8765, startup_timeout=10)
def non_blocking_web_server():
    subprocess.Popen([sys.executable, "-m", "http.server", "-b", "0.0.0.0", "8765"])


lifespan_global_asgi_app_func: list[str] = []


@app.function()
@asgi_app()
def fastapi_app_with_lifespan():
    from fastapi import FastAPI, Request

    assert len(lifespan_global_asgi_app_func) == 0

    @contextlib.asynccontextmanager
    async def lifespan(wapp: FastAPI):
        lifespan_global_asgi_app_func.append("enter")
        yield {"foo": "this was set from state"}
        lifespan_global_asgi_app_func.append("exit")

    web_app = FastAPI(lifespan=lifespan)

    @web_app.get("/")
    async def foo(request: Request):
        lifespan_global_asgi_app_func.append("foo")
        return request.state.foo

    return web_app


@app.function()
@asgi_app()
def fastapi_app_with_lifespan_failing_startup():
    from fastapi import FastAPI

    @contextlib.asynccontextmanager
    async def lifespan(wapp: FastAPI):
        print("enter")
        raise Exception("Error while setting up asgi app")
        yield
        print("exit")

    web_app = FastAPI(lifespan=lifespan)

    @web_app.get("/")
    async def foo():
        print("foo")
        return "bar"

    return web_app


@app.function()
@asgi_app()
def fastapi_app_with_lifespan_failing_shutdown():
    from fastapi import FastAPI

    @contextlib.asynccontextmanager
    async def lifespan(wapp: FastAPI):
        print("enter")
        yield
        raise Exception("Error while setting up asgi app")
        print("exit")

    web_app = FastAPI(lifespan=lifespan)

    @web_app.get("/")
    async def foo():
        print("foo")
        return "bar"

    return web_app


lifespan_global_asgi_app_cls: list[str] = []


@app.cls(scaledown_window=300, max_containers=1)
@concurrent(max_inputs=100)
class fastapi_class_multiple_asgi_apps_lifespans:
    @modal.enter()
    def enter_assertion(self):
        assert len(lifespan_global_asgi_app_cls) == 0

    @asgi_app()
    def my_app1(self):
        from fastapi import FastAPI

        @contextlib.asynccontextmanager
        async def lifespan1(wapp):
            lifespan_global_asgi_app_cls.append("enter1")
            yield
            lifespan_global_asgi_app_cls.append("exit1")

        web_app1 = FastAPI(lifespan=lifespan1)

        @web_app1.get("/")
        async def foo1():
            lifespan_global_asgi_app_cls.append("foo1")
            return "foo1"

        return web_app1

    @asgi_app()
    def my_app2(self):
        from fastapi import FastAPI

        @contextlib.asynccontextmanager
        async def lifespan2(wapp):
            lifespan_global_asgi_app_cls.append("enter2")
            yield
            lifespan_global_asgi_app_cls.append("exit2")

        web_app2 = FastAPI(lifespan=lifespan2)

        @web_app2.get("/")
        async def foo2():
            lifespan_global_asgi_app_cls.append("foo2")
            return "foo2"

        return web_app2

    @exit()
    def exit(self):
        lifespan_global_asgi_app_cls.append("exit")


lifespan_global_asgi_app_cls_fail: list[str] = []


@app.cls(scaledown_window=300, max_containers=1)
@concurrent(max_inputs=100)
class fastapi_class_lifespan_shutdown_failure:
    @modal.enter()
    def enter_assertion(self):
        assert len(lifespan_global_asgi_app_cls_fail) == 0

    @asgi_app()
    def my_app1(self):
        from fastapi import FastAPI

        @contextlib.asynccontextmanager
        async def lifespan1(wapp):
            lifespan_global_asgi_app_cls_fail.append("enter")
            yield
            raise

        web_app1 = FastAPI(lifespan=lifespan1)

        @web_app1.get("/")
        async def foo():
            lifespan_global_asgi_app_cls_fail.append("foo")
            return "foo"

        return web_app1

    @exit()
    def exit(self):
        lifespan_global_asgi_app_cls_fail.append("lifecycle exit")


@app.function()
@asgi_app()
def asgi_app_with_slow_lifespan_wind_down():
    async def _asgi_app(scope, receive, send):
        if scope["type"] == "lifespan":
            while True:
                message = await receive()
                if message["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif message["type"] == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                await asyncio.sleep(1)  # take some time to shut down - this should either be cancelled or awaited
        else:
            # dummy response to other requests
            await send({"type": "http.response.start", "status": 200})
            await send({"type": "http.response.body", "body": b'{"some_result":"foo"}'})

    return _asgi_app


@app.function()
@asgi_app()
def non_lifespan_asgi():
    async def app(scope, receive, send):
        if not scope["type"] == "http":
            return

        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [
                    (b"content-type", b"application/json"),
                ],
            }
        )

        await send(
            {
                "type": "http.response.body",
                "body": b'"foo"',
            }
        )

    return app


@app.function()
@asgi_app()
def error_in_asgi_setup():
    raise Exception("Error while setting up asgi app")


@app.function()
@wsgi_app()
def basic_wsgi_app():
    def simple_app(environ, start_response):
        status = "200 OK"
        headers = [("Content-type", "text/plain; charset=utf-8")]
        body = environ["wsgi.input"].read()

        start_response(status, headers)
        yield b"got body: " + body

    return simple_app


@app.cls()
class LifecycleCls:
    """Ensures that {sync,async} lifecycle hooks work with {sync,async} functions."""

    print_at_exit: int = modal.parameter(default=0)
    sync_enter_duration: int = modal.parameter(default=0)
    async_enter_duration: int = modal.parameter(default=0)
    sync_exit_duration: int = modal.parameter(default=0)
    async_exit_duration: int = modal.parameter(default=0)

    @property
    def events(self) -> list[str]:
        return self.__dict__.setdefault("_events", [])

    def _print_at_exit(self):
        import atexit

        atexit.register(lambda: print("[events:" + ",".join(self.events) + "]"))

    @enter()
    def enter_sync(self):
        if self.print_at_exit:
            self._print_at_exit()
        self.events.append("enter_sync")
        time.sleep(self.sync_enter_duration)

    @enter()
    async def enter_async(self):
        self.events.append("enter_async")
        await asyncio.sleep(self.async_enter_duration)

    @exit()
    def exit_sync(self):
        self.events.append("exit_sync")
        time.sleep(self.sync_exit_duration)

    @exit()
    async def exit_async(self):
        self.events.append("exit_async")
        await asyncio.sleep(self.async_exit_duration)

    @method()
    def local(self):
        self.events.append("local")

    @method()
    def f_sync(self):
        self.events.append("f_sync")
        self.local.local()
        return self.events

    @method()
    async def f_async(self):
        self.events.append("f_async")
        self.local.local()
        return self.events

    @method()
    def delay(self, duration: float):
        self._print_at_exit()
        self.events.append("delay")
        time.sleep(duration)
        return self.events

    @method()
    async def delay_async(self, duration: float):
        self._print_at_exit()
        self.events.append("delay_async")
        await asyncio.sleep(duration)
        return self.events


@app.function()
@concurrent(max_inputs=6)
def sleep_100_sync(x):
    time.sleep(0.1)
    return x * x, current_input_id(), current_function_call_id()


@app.function()
@concurrent(max_inputs=6)
async def sleep_100_async(x):
    await asyncio.sleep(0.1)
    return x * x, current_input_id(), current_function_call_id()


@app.function()
@batched(max_batch_size=4, wait_ms=500)
def batch_function_sync(x: tuple[int], y: tuple[int]):
    outputs = []
    for x_i, y_i in zip(x, y):
        outputs.append(x_i / y_i)
    return outputs


@app.function()
@batched(max_batch_size=4, wait_ms=500)
def batch_function_cbor_tester(c_list: list[Sequence[str]]) -> Sequence[Sequence[str]]:
    # batch processing so we process all entries before returning:
    res = []
    for input_entry in c_list:
        if input_entry[0] == "error":
            raise Exception("custom error!")
        input_type = type(input_entry).__name__  # if input was cbor this becomes "list", if pickle then "tuple"
        res.append((input_type,))  # returns a tuple per input (gets transformed to list for cbor)

    return res


@app.function()
@batched(max_batch_size=500, wait_ms=500)
def batch_function_sync_large_batch(x: tuple[int], y: tuple[int]):
    return [x_i / y_i for x_i, y_i in zip(x, y)]


@app.function()
@batched(max_batch_size=4, wait_ms=500)
def batch_function_outputs_not_list(x: tuple[int], y: tuple[int]):
    return str(x)


@app.function()
@batched(max_batch_size=4, wait_ms=500)
def batch_function_outputs_wrong_len(x: tuple[int], y: tuple[int]):
    return list(x) + [0]


@app.function()
@batched(max_batch_size=4, wait_ms=500)
async def batch_function_async(x: tuple[int], y: tuple[int]):
    outputs = []
    for x_i, y_i in zip(x, y):
        outputs.append(x_i / y_i)
    await asyncio.sleep(0.1)
    return outputs


def unassociated_function(x):
    return 100 - x


class BaseCls:
    @enter()
    def enter(self):
        self.x = 2

    @method()
    def run(self, y):
        return self.x * y


@app.cls()
class DerivedCls(BaseCls):
    pass


@app.function()
def cube(x):
    # Note: this ends up calling the servicer fixture,
    # which always just returns the sum of the squares of the inputs,
    # regardless of the actual funtion.
    assert square._is_hydrated
    return square.remote(x) * x


@app.cls(enable_memory_snapshot=True)
class SnapshottingCls:
    @property
    def _vals(self) -> list[str]:
        return self.__dict__.setdefault("__vals", [])

    @enter(snap=True)
    def enter1(self):
        self._vals.append("A")

    @enter(snap=True)
    def enter2(self):
        self._vals.append("B")

    @enter()
    def enter3(self):
        self._vals.append("C")

    @method()
    def f(self, x):
        return "".join(self._vals) + x


@app.function(enable_memory_snapshot=True)
def snapshotting_square(x):
    return x * x


snapshot_input_plane_app = App("snapshot-input-plane", include_source=False)


@snapshot_input_plane_app.function(routing_region="us-east")
def snapshot_input_plane_square(x):
    return x * x


@snapshot_input_plane_app.cls(enable_memory_snapshot=True)
class SnapshotInputPlaneCls:
    @enter(snap=True)
    def lookup(self):
        by_name = modal.Function.from_name("snapshot-input-plane", "snapshot_input_plane_square").hydrate()
        by_id = modal.Function.from_id(by_name.object_id)
        self.handles = {"name": by_name, "id": by_id}
        for handle in self.handles.values():
            assert handle.remote(2) == 4

    @method()
    def invoke(self, handle_kind, call_kind):
        handle = self.handles[handle_kind]
        if call_kind == "remote":
            return handle.remote(3)
        return list(handle.map([3, 4]))


@snapshot_input_plane_app.cls(enable_memory_snapshot=True)
class SnapshotClientRefsCls:
    @enter(snap=True)
    def capture(self):
        self.client = modal.Client.from_env()
        self.function = modal.Function.from_name("snapshot-input-plane", "snapshot_plain_square").hydrate()
        self.dictionary = modal.Dict.from_name("snapshot-client-refs", create_if_missing=True)
        self.dictionary.put("key", "before")
        self.sandbox = Sandbox.create("sleep", "60", app=snapshot_input_plane_app)
        assert self.function.remote(2) == 4
        assert self.sandbox.exec("echo", "before").stdout.read() == "before\n"
        self.sandbox.poll()
        self.client.hello()

    @method()
    def check(self):
        assert self.function.remote(3) == 9
        self.dictionary.put("key", "after")
        assert self.dictionary.get("key") == "after"
        assert self.sandbox.exec("echo", "after").stdout.read() == "after\n"
        self.sandbox.poll()
        self.client.hello()
        assert modal.Function.from_name("snapshot-input-plane", "snapshot_plain_square").remote(4) == 16
        assert modal.Dict.from_name("snapshot-client-refs").get("key") == "after"
        fresh = Sandbox.create("sleep", "60", app=snapshot_input_plane_app)
        assert fresh.exec("echo", "fresh").stdout.read() == "fresh\n"
        fresh.terminate()
        modal.Client.from_env().hello()
        self.sandbox.terminate()
        return "ok"


@snapshot_input_plane_app.function()
def snapshot_plain_square(x):
    return x * x


@snapshot_input_plane_app.cls(enable_memory_snapshot=True)
class SnapshotSandboxCls:
    @enter(snap=True)
    def create_sandbox(self):
        self.sandbox = Sandbox.create("echo", "hello", app=snapshot_input_plane_app)
        self.sandbox.poll()

    @method()
    def poll_sandbox(self):
        return self.sandbox.poll()


@app.cls()
class EventLoopCls:
    @enter()
    async def enter(self):
        self.loop = asyncio.get_running_loop()

    @method()
    async def f(self):
        return self.loop.is_running()


@app.function()
def sandbox_f(x):
    # TODO(erikbern): maybe inside containers, `app=app` should be automatic?
    sb = Sandbox.create("echo", str(x), app=app)
    return sb.object_id


@app.function()
def is_local_f(x):
    return is_local()


@app.function()
def raise_large_unicode_exception():
    byte_str = (b"k" * 3_000_000) + b"\x99"
    byte_str.decode("utf-8")


@app.function()
@modal.concurrent(target_inputs=2, max_inputs=10)
def get_input_concurrency(timeout: int):
    time.sleep(timeout)
    return get_local_input_concurrency()


@app.function()
@modal.concurrent(target_inputs=3, max_inputs=6)
def set_input_concurrency(start: float):
    set_local_input_concurrency(3)
    time.sleep(0.2)
    return time.time() - start


@app.function()
def check_container_app():
    # The container app should be associated with the app object
    assert App._get_container_app() == app


@app.function()
def get_running_loop(x):
    return asyncio.get_running_loop()


@app.function()
def is_main_thread_sync(x):
    return threading.main_thread() == threading.current_thread()


@app.function()
async def is_main_thread_async(x):
    return threading.main_thread() == threading.current_thread()


_import_thread_is_main_thread = threading.main_thread() == threading.current_thread()


@app.function()
def import_thread_is_main_thread(x):
    return _import_thread_is_main_thread


class CustomException(Exception):
    pass


@app.function()
def raises_custom_exception(x):
    raise CustomException("Failure!")


@app.cls()
class StopFetching:
    @enter()
    def init(self):
        self.counter = 0

    @method()
    def after_two(self, x):
        self.counter += 1

        if self.counter >= 2:
            modal.experimental.stop_fetching_inputs()

        return x * x


@app.cls(serialized=True)
class SerializedCls:
    @enter()
    def enter(self):
        self.power = 5

    @method()
    def method(self, x):
        return x**self.power


@app.cls(serialized=True)
class SerializedClassWithParams:
    p: int = modal.parameter()

    @modal.method()
    def method(self):
        return "hello"


@app.function(
    volumes={
        "/var/foo": modal.Volume.from_name("foo", create_if_missing=True),
        "/var/bar": modal.Volume.from_name("bar", create_if_missing=True),
    }
)
def function_with_volumes(should_raise: bool):
    if should_raise:
        raise Exception("Failure!")
    return "success"


@app.cls(serialized=True)
class Foo:
    x: str = modal.parameter()

    @enter()
    def some_enter(self):
        self.x += "_enter"

    @method()
    def method_a(self, y):
        return self.x + f"_a_{y}"

    @method()
    def method_b(self, y):
        return self.x + f"_b_{y}"


@app.function(serialized=True)
def serialized_triple(x):
    return 3 * x


# Global list to track lifecycle events in order for FullLifecycleCls
full_lifecycle_events: list[str] = []


@app.cls(enable_memory_snapshot=True)
class FullLifecycleCls:
    """
    Test class that tracks all lifecycle operations in order:
    1. modal.enter(snap=True) - pre-snapshot enter
    2. modal.enter(snap=False) - post-snapshot enter
    3. ASGI lifespan startup
    4. function call
    5. signals disabled (checked in exit)
    6. ASGI lifespan shutdown
    7. modal.exit
    8. volume commit (verified via servicer)
    """

    print_at_exit: int = modal.parameter(default=0)

    def _print_at_exit(self):
        import atexit

        atexit.register(lambda: print("[lifecycle_events:" + ",".join(full_lifecycle_events) + "]"))

    @enter(snap=True)
    def enter_pre_snapshot(self):
        full_lifecycle_events.append("enter_pre_snapshot")

    @enter(snap=False)
    def enter_post_snapshot(self):
        full_lifecycle_events.append("enter_post_snapshot")

    @asgi_app()
    def web(self):
        import signal as signal_module

        from fastapi import FastAPI

        @contextlib.asynccontextmanager
        async def lifespan(app):
            full_lifecycle_events.append("asgi_startup")
            yield
            # Check signal state during ASGI shutdown - signals should be disabled
            sigint_handler = signal_module.getsignal(signal_module.SIGINT)
            if sigint_handler == signal_module.SIG_IGN:
                full_lifecycle_events.append("asgi_shutdown_signals_disabled")
            else:
                full_lifecycle_events.append("asgi_shutdown_signals_enabled")

        web_app = FastAPI(lifespan=lifespan)

        @web_app.get("/")
        async def root():
            full_lifecycle_events.append("asgi_request")
            return "ok"

        return web_app

    @method()
    def run_method(self):
        if self.print_at_exit:
            self._print_at_exit()
        full_lifecycle_events.append("method_call")
        return full_lifecycle_events.copy()

    @exit()
    def exit_handler(self):
        import signal

        # Check if signals are enabled during exit (they should be re-enabled after volume commit)
        # Note: The signal disabling only covers the volume_commit operation, not exit methods
        sigint_handler = signal.getsignal(signal.SIGINT)
        if sigint_handler == signal.SIG_IGN:
            full_lifecycle_events.append("exit_signals_disabled")
        else:
            full_lifecycle_events.append("exit_signals_enabled")
        full_lifecycle_events.append("modal_exit")


server_lifecycle_events: list[str] = []
server_signal_events: list[str] = []

# Create a separate app for server tests since servers require different config
server_app = modal.App("server-support-app")


class BasicServer:
    @modal.enter(snap=True)
    def enter(self):
        # Redirect stdout/stderr to DEVNULL so communicate() doesn't hang waiting
        # for the subprocess's inherited file descriptors to close.
        self.process = subprocess.Popen(
            ["python3", "-m", "http.server", "8002"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        server_lifecycle_events.append("enter")
        # Print lifecycle events after enter method runs
        print(f"[server_lifecycle_events:{','.join(server_lifecycle_events)}]")
        print(f"[server_is_local:{modal.is_local()}]")

    @modal.enter(snap=False)
    def enter_post_snapshot(self):
        server_lifecycle_events.append("enter_post_snapshot")
        # Print lifecycle events after all enter methods have run
        # This will be captured by the test before the container exits
        print(f"[server_lifecycle_events:{','.join(server_lifecycle_events)}]")

    @modal.exit()
    def on_exit(self):
        server_lifecycle_events.append("exit")
        if hasattr(self, "process"):
            self.process.terminate()


@server_app.server(port=8002, routing_region="us-east", enable_memory_snapshot=True)
class ServerWithEnter(BasicServer):
    pass


@server_app.server(port=8002, routing_region="us-east", serialized=True, enable_memory_snapshot=True)
class SerializedServerWithEnter(BasicServer):
    pass


@server_app.server(port=8003, routing_region="us-east", serialized=True, enable_memory_snapshot=True)
class ServerWithExitSignals:
    @modal.enter(snap=True)
    def enter(self):
        # Redirect stdout/stderr to DEVNULL so communicate() doesn't hang waiting
        # for the subprocess's inherited file descriptors to close.
        self.process = subprocess.Popen(
            ["python3", "-m", "http.server", "8003"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        server_signal_events.append("enter")

    @modal.enter(snap=False)
    def enter_post_snapshot(self):
        server_signal_events.append("enter_post_snapshot")

    @modal.exit()
    def on_exit(self):
        import signal

        sigint_handler = signal.getsignal(signal.SIGINT)
        if sigint_handler == signal.SIG_IGN:
            server_signal_events.append("exit_signals_disabled")
        else:
            server_signal_events.append("exit_signals_enabled")
        print(f"[server_signal_events:{','.join(server_signal_events)}]")
        if hasattr(self, "process"):
            self.process.terminate()


@app.function(name="custom_name")
def impl_for_custom_name(x):
    return x * x
