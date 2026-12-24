# Copyright Modal Labs 2024
import functools
import sys
import warnings
from collections.abc import Callable
from datetime import date
from typing import Any, TypeVar

from typing_extensions import ParamSpec  # Needed for Python 3.9

from ..exception import DeprecationError

_INTERNAL_MODULES = ["modal", "synchronicity"]
_warning_registry: dict[Any, Any] = {}


def _is_internal_frame(frame):
    module = frame.f_globals["__name__"].split(".")[0]
    return module in _INTERNAL_MODULES


def deprecation_error(deprecated_on: tuple[int, int, int], msg: str):
    raise DeprecationError(f"Deprecated on {date(*deprecated_on)}: {msg}")


GENERATOR_DEPRECATION_GUIDANCE = (
    "Use Modal Servers (`@app.server()`) for HTTP streaming, or `.spawn()` with `modal.Queue` for asynchronous"
    " background Functions. See https://modal.com/docs/guide/migrate-generators."
)


def deprecation_warning(deprecated_on: tuple[int, int, int], msg: str, *, show_source: bool = True) -> None:
    """Issue a Modal deprecation warning with source optionally attributed to user code.

    See the implementation of the built-in warnings.warn:
    https://docs.python.org/3/library/warnings.html#available-functions.
    """
    filename, lineno = "<unknown>", 0
    if show_source:
        # Find the last non-Modal line that triggered the warning
        try:
            frame = sys._getframe()
            while frame is not None and _is_internal_frame(frame):
                frame = frame.f_back
            if frame is not None:
                filename = frame.f_code.co_filename
                lineno = frame.f_lineno
        except ValueError:
            # Use the defaults from above
            pass

    # This is a lower-level function that warnings.warn uses
    registry = _warning_registry if not show_source else None
    warnings.warn_explicit(f"{date(*deprecated_on)}: {msg}", DeprecationError, filename, lineno, registry=registry)


P = ParamSpec("P")
R = TypeVar("R")


def renamed_parameter(
    date: tuple[int, int, int],
    old_name: str,
    new_name: str,
    show_source: bool = True,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator for semi-gracefully changing a parameter name.

    Functions wrapped with this decorator can be defined using only the `new_name` of the parameter.
    If the function is invoked with the `old_name`, the wrapper will pass the value as a keyword
    argument for `new_name` and issue a Modal deprecation warning about the change.

    Note that this only prevents parameter renamings from breaking code at runtime.
    Type checking will fail when code uses `old_name`. To avoid this, the `old_name` can be
    preserved in the function signature with an `Annotated` type hint indicating the renaming.
    """

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            mut_kwargs: dict[str, Any] = locals()["kwargs"]  # Avoid referencing kwargs directly due to bug in sigtools
            if old_name in mut_kwargs:
                mut_kwargs[new_name] = mut_kwargs.pop(old_name)
                func_name = func.__qualname__.removeprefix("_")  # Avoid confusion when synchronicity-wrapped
                message = (
                    f"The '{old_name}' parameter of `{func_name}` has been renamed to '{new_name}'."
                    "\nUsing the old name will become an error in a future release. Please update your code."
                )
                deprecation_warning(date, message, show_source=show_source)

            return func(*args, **kwargs)

        return wrapper

    return decorator


def handle_deprecated_parameters(func: Callable[P, R]) -> Callable[P, R]:
    """Meta-decorator for modal.Function decorators that errors when deprecated parameters are passed.

    We use this for a select parameters that might still be suggested by LLMs.
    """

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        _kwargs: dict[str, Any] = locals()["kwargs"]  # Avoid referencing kwargs directly due to bug in sigtools

        # Basic autoscaler parameters
        autoscaler_settings = {
            "keep_warm": "min_containers",
            "concurrency_limit": "max_containers",
            "container_idle_timeout": "scaledown_window",
        }

        for old_name, new_name in autoscaler_settings.items():
            if old_name in _kwargs:
                deprecation_error((2025, 2, 24), f"The '{old_name}' parameter has been renamed to '{new_name}'.")

        # Input concurrency
        if "allow_concurrent_inputs" in _kwargs:
            deprecation_error(
                (2025, 4, 9),
                "The 'allow_concurrent_inputs' parameter is deprecated. Use the '@modal.concurrent' decorator instead.",
            )

        return func(*args, **kwargs)

    return wrapper


def with_deprecation_warning(
    deprecated_on: tuple[int, int, int], msg: str, *, show_source: bool = True
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    def decorator(method: Callable[P, R]) -> Callable[P, R]:
        is_static = False
        if isinstance(method, staticmethod):
            is_static = True
            method = method.__wrapped__

        # Note: despite `wrapped` being synchronous, this also works with async functions, in that if
        # a function returns a coroutine, then this function will also return a coroutine. So, when
        # called from an async context, the return can be awaited without issues. However, code that
        # introspects `wrapped` with, e.g. inspect.iscoroutinefunction(), will not pick up on the
        # fact that it returns a coroutine unless it unwraps `wrapped` and tries to introspect `method`
        # directly. Synchronicity already does this (https://github.com/modal-labs/synchronicity/blob/441085df7dfa953c86304d06da5e0e74cebbe858/src/synchronicity/async_wrap.py#L42-L57),
        # but this is fixable on Python >= 3.12, which adds `inspect.markcoroutinefunction`.
        @functools.wraps(method)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
            deprecation_warning(deprecated_on, msg, show_source=show_source)
            return method(*args, **kwargs)

        if is_static:
            return staticmethod(wrapped)

        return wrapped

    return decorator
