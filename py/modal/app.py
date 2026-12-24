# Copyright Modal Labs 2022
import inspect
import typing
from collections.abc import AsyncGenerator, Callable, Collection, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import PurePosixPath
from textwrap import dedent
from typing import (
    Any,
    ClassVar,
    overload,
)

import typing_extensions
from google.protobuf.message import Message
from synchronicity.async_wrap import asynccontextmanager

from modal._logs import LogsFilters
from modal_proto import api_pb2

from ._functions import _Function
from ._image import _Image
from ._ipython import is_interactive_ipython
from ._load_context import LoadContext
from ._logs_manager import _AppLogsManager
from ._object import _get_environment_name, _Object
from ._partial_function import (
    _find_partial_methods_for_user_cls,
    _PartialFunction,
    _PartialFunctionFlags,
    verify_concurrent_params,
)
from ._server import _DirectServerCls, _Server, validate_http_server_config
from ._supports_logs import _LogQueryData
from ._utils.async_utils import synchronize_api
from ._utils.deprecation import (
    GENERATOR_DEPRECATION_GUIDANCE,
    deprecation_warning,
    handle_deprecated_parameters,
    with_deprecation_warning,
)
from ._utils.function_utils import (
    FunctionSourceInfo,
    is_flash_object,
    is_global_object,
    is_method_fn,
    validate_target_concurrency,
)
from ._utils.mount_utils import validate_volumes
from ._utils.name_utils import check_object_name, check_tag_dict, is_app_id
from .client import _Client
from .cloud_bucket_mount import _CloudBucketMount
from .cls import _Cls, parameter
from .config import logger
from .exception import ExecutionError, InvalidError
from .functions import Function
from .partial_function import PartialFunction
from .proxy import _Proxy
from .retries import Retries
from .running_app import RunningApp
from .schedule import Schedule
from .secret import _Secret
from .types import AppInfo, AppStats, SandboxGroupStats
from .volume import _Volume

_default_image: _Image = _Image.debian_slim()


class _LocalEntrypoint:
    _info: FunctionSourceInfo
    _app: "_App"

    def __init__(self, info: FunctionSourceInfo, app: "_App") -> None:
        self._info = info
        self._app = app

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._info.raw_f(*args, **kwargs)

    @property
    def info(self) -> FunctionSourceInfo:
        return self._info

    @property
    def app(self) -> "_App":
        return self._app


LocalEntrypoint = synchronize_api(_LocalEntrypoint)


def check_sequence(items: typing.Sequence[typing.Any], item_type: type[typing.Any], error_msg: str) -> None:
    if not isinstance(items, (list, tuple)):
        raise InvalidError(error_msg)
    if not all(isinstance(v, item_type) for v in items):
        raise InvalidError(error_msg)


CLS_T = typing.TypeVar("CLS_T", bound=type[Any])


P = typing_extensions.ParamSpec("P")
ReturnType = typing.TypeVar("ReturnType")
OriginalReturnType = typing.TypeVar("OriginalReturnType")


class _FunctionDecoratorType:
    @overload
    def __call__(
        self, func: PartialFunction[P, ReturnType, OriginalReturnType]
    ) -> Function[P, ReturnType, OriginalReturnType]: ...  # already wrapped by a modal decorator, e.g. web_endpoint

    @overload
    def __call__(
        self, func: Callable[P, Coroutine[Any, Any, ReturnType]]
    ) -> Function[P, ReturnType, Coroutine[Any, Any, ReturnType]]: ...  # decorated async function

    @overload
    def __call__(
        self, func: Callable[P, ReturnType]
    ) -> Function[P, ReturnType, ReturnType]: ...  # decorated non-async function

    def __call__(self, func): ...


@dataclass()
class _LocalAppState:
    """All state for apps that's part of the local/definition state"""

    functions: dict[str, _Function]
    classes: dict[str, _Cls]
    image_default: _Image | None
    web_endpoints: list[str]  # Used by the CLI
    local_entrypoints: dict[str, _LocalEntrypoint]
    tags: dict[str, str]

    include_source_default: bool
    secrets_default: Sequence[_Secret]
    volumes_default: dict[str | PurePosixPath, _Volume]


class _AppSandboxesManager:
    """mdmd:namespace"""

    def __init__(self, app: "_App"):
        """mdmd:hidden"""
        self._app = app

    async def stats(
        self,
        *,
        since: datetime,
        until: datetime | None = None,
        group_by_tags: Sequence[str] | None = None,
        tags: dict[str, str] | None = None,
    ) -> AsyncGenerator[SandboxGroupStats, None]:
        """Return statistics for this App's Sandboxes over a time range, optionally grouped by tag values.

        The maximum time range is 7 days.

        Args:
            since: The beginning of the time range, inclusive, on a UTC hour boundary. Values without a
                timezone are interpreted as local time.
            until: The end of the time range, exclusive, on a UTC hour boundary. If omitted, this defaults to
                the current time. Values without a timezone are interpreted as local time.
            group_by_tags: Tag names to group by. Sandboxes with the same values for these names form one group;
                a name not present on a Sandbox counts as `None`. If omitted, all matching Sandboxes are returned
                as a single group.
            tags: Only include Sandboxes that have at least these tags.

        Yields:
            `SandboxGroupStats` objects, one per combination of tag values, with the following fields:
            - `tags`: the value of each name in `group_by_tags` for the group's Sandboxes, `None` where not present.
            - `cost`: total cost in USD as a `decimal.Decimal`, the sum of `cost_by_resource`.
            - `cost_by_resource`: cost in USD as `decimal.Decimal`s, by billed resource: `CPU`, `Memory`, and GPU
              types such as `H100`. The resource names are subject to change as Modal's billing model evolves.

        Raises:
            InvalidError: If the time range is invalid or there are more than 10,000 groups.

        Examples:
            ```python notest
            app = modal.App.lookup("my-app")
            since = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) - timedelta(days=1)
            for group in app.sandboxes.stats(since=since, group_by_tags=["team"]):
                print(group.tags, group.cost, group.cost_by_resource)
            ```
        """
        if self._app._app_id is None:
            raise InvalidError("`App.sandboxes.stats` requires a running, deployed or looked-up App.")
        if until is not None:
            if until.tzinfo is None:
                until = until.astimezone()
            until = until.astimezone(UTC)
        if since.tzinfo is None:
            since = since.astimezone()
        since = since.astimezone(UTC)
        if since >= datetime.now(UTC):
            raise InvalidError("`since` must be in the past.")
        if until is not None and since >= until:
            raise InvalidError("`since` must be before `until`.")
        client = self._app._client or await _Client.from_env()
        request = api_pb2.SandboxGetTimeRangeStatsRequest(
            group_by_tags=list(group_by_tags or []), tags=tags or {}, app_id=self._app._app_id
        )
        request.since.FromDatetime(since)
        if until is not None:
            request.until.FromDatetime(until)
        while True:
            response = await client._stub.SandboxGetTimeRangeStats(request)
            for group in response.groups:
                yield SandboxGroupStats._from_proto(group)
            if not response.next_page_token:
                return
            request.page_token = response.next_page_token


class _App:
    """A Modal App is a group of functions and classes that are deployed together.

    The app serves at least three purposes:

    * A unit of deployment for functions and classes.
    * Syncing of identities of (primarily) functions and classes across processes
      (your local Python interpreter and every Modal container active in your application).
    * Manage log collection for everything that happens inside your code.

    **Registering functions with an app**

    The most common way to explicitly register an Object with an app is through the
    `@app.function()` decorator. It both registers the annotated function itself and
    other passed objects, like schedules and secrets, with the app:

    ```python
    import modal

    app = modal.App()

    @app.function(
        secrets=[modal.Secret.from_name("some_secret")],
        schedule=modal.Period(days=1),
    )
    def foo():
        pass
    ```

    In this example, the secret and schedule are registered with the app.
    """

    _all_apps: ClassVar[dict[str | None, list["_App"]]] = {}
    _container_app: ClassVar["_App | None"] = None

    _name: str | None
    _description: str | None

    _local_state_attr: _LocalAppState | None = None

    # Running apps only (container apps or running local)
    _app_id: str | None  # Kept after app finishes
    _running_app: RunningApp | None  # Various app info
    _client: _Client | None  # Kept after app finishes

    # Metadata for loading objects within this app
    # passed by reference to functions and classes so it can be updated by run()/deploy()
    _root_load_context: LoadContext
    _info: AppInfo | None

    @property
    def _local_state(self) -> _LocalAppState:
        """For internal use only. Do not use this property directly."""

        if self._local_state_attr is None:
            raise AttributeError("Local state is not initialized - app is not locally available")
        return self._local_state_attr

    def __init__(
        self,
        name: str | None = None,
        *,
        tags: dict[str, str] | None = None,
        image: _Image | None = None,
        secrets: Sequence[_Secret] = [],
        volumes: dict[str | PurePosixPath, _Volume] = {},
        include_source: bool = True,
    ) -> None:
        """Construct a new app, optionally with default image, mounts, secrets, or volumes.

        Args:
            name: Optional app name used for registration and lookup.
            tags: Additional metadata to set on the App.
            image: Default image for the App (otherwise defaults to `modal.Image.debian_slim()`).
            secrets: Secrets to add for all Functions in the App.
            volumes: Volume mounts to use for all Functions.
            include_source:
                Default for whether Function source files are added to the Modal container (per-function override
                possible).


        Examples:
            ```python notest
            image = modal.Image.debian_slim().pip_install(...)
            secret = modal.Secret.from_name("my-secret")
            volume = modal.Volume.from_name("my-data")
            app = modal.App(image=image, secrets=[secret], volumes={"/mnt/data": volume})
            ```
        """
        if name is not None and not isinstance(name, str):
            raise InvalidError("Invalid value for `name`: Must be string.")

        if tags is not None:
            check_tag_dict(tags)

        self._name = name
        self._description = name

        check_sequence(secrets, _Secret, "`secrets=` has to be a list or tuple of `modal.Secret` objects")
        validate_volumes(volumes)

        if image is not None and not isinstance(image, _Image):
            raise InvalidError("`image=` has to be a `modal.Image` object")

        self._local_state_attr = _LocalAppState(
            functions={},
            classes={},
            image_default=image,
            secrets_default=secrets,
            volumes_default=volumes,
            include_source_default=include_source,
            web_endpoints=[],
            local_entrypoints={},
            tags=tags or {},
        )

        # Running apps only
        self._app_id = None
        self._running_app = None  # Set inside container, OR during the time an app is running locally

        # Client is special - needed to be set just before the app is "hydrated" or running at the latest
        # Guaranteed to be set for running apps, but also needed to actually *hydrate* the app and make it running
        self._client = None
        self._root_load_context = LoadContext.empty()

        # Register this app. This is used to look up the app in the container, when we can't get it from the function
        _App._all_apps.setdefault(self._name, []).append(self)

    def __repr__(self) -> str:
        if self._name is not None or self._description is not None:
            return f"App({(self._name or self._description)!r})"
        return super().__repr__()

    @property
    def name(self) -> str | None:
        """The user-provided name of the App.

        Returns:
            The configured app name, if any.
        """
        return self._name

    @property
    def _is_interactive_(self) -> bool:
        """mdmd:hidden
        Whether the current app for the app is running in interactive mode.

        Note: this method will likely be deprecated in the future.

        """
        # return self._name
        if self._running_app:
            return self._running_app.interactive
        else:
            return False

    @property
    def app_id(self) -> str | None:
        """Return the app_id of a running or stopped app.

        Returns:
            The app ID when the app has been deployed or run, otherwise None.
        """
        return self._app_id

    @property
    def description(self) -> str | None:
        """The App's `name`, if available, or a fallback descriptive identifier.

        Returns:
            Human-readable description string for the app.
        """
        return self._description

    @description.setter
    def description(self, value):
        """mdmd:hidden"""
        self._description = value

    @staticmethod
    def _new_remote(
        name: str | None,
        app_id: str,
        environment_name: str,
        client: _Client,
        info: AppInfo | None = None,
        description: str | None = None,
    ) -> "_App":
        """Construct a handle for an existing remote App without making an RPC."""
        # Skip registration in _all_apps
        app = object.__new__(_App)
        app._name = name
        app._description = description if description is not None else name
        app._local_state_attr = None
        app._app_id = app_id
        app._client = client
        app._root_load_context = LoadContext(client=client, environment_name=environment_name, app_id=app_id)
        app._running_app = RunningApp(app_id, interactive=False)
        app._info = info
        return app

    @staticmethod
    async def lookup(
        name: str,
        *,
        client: _Client | None = None,
        environment_name: str | None = None,
        create_if_missing: bool = False,
    ) -> "_App":
        """Look up an App by name or App ID, creating a new App if necessary.

        Note that Apps created through this method will be in a deployed state,
        but they will not have any associated Functions or Classes. This method
        is mainly useful for creating an App to associate with a Sandbox.

        Passing an App ID (`ap-...`) instead of a name looks up that specific App,
        which also works for ephemeral Apps started with `app.run()` and for stopped
        Apps. A lookup by ID ignores `environment_name` and cannot be combined with
        `create_if_missing`.

        Args:
            name: App name to resolve or create, or the ID of an existing App.
            client: Modal client to use; defaults to `Client.from_env()` when omitted.
            environment_name: Optional environment name; defaults to the configured environment.
                Ignored when `name` is an App ID.
            create_if_missing: If True, create the app when it does not already exist.
                Not supported when looking up an App by ID.

        Returns:
            An `App` handle tied to the App record.

        Examples:
            ```python
            app = modal.App.lookup("my-app", create_if_missing=True)
            modal.Sandbox.create("echo", "hi", app=app)
            ```

            Look up an ephemeral App by its ID and read its most recent logs:

            ```python notest
            app = modal.App.lookup("ap-Xk7fT2qLm9RzVb4NwYc8Hd")
            for entry in app.logs.tail(20):
                print(entry.message, end="")
            ```
        """
        if is_app_id(name):
            if create_if_missing:
                raise InvalidError("`create_if_missing=True` is not supported when looking up an App by ID.")
        else:
            check_object_name(name, "App")

        if client is None:
            client = await _Client.from_env()

        environment_name = _get_environment_name(environment_name)

        request = api_pb2.AppGetOrCreateRequest(
            app_name=name,
            environment_name=environment_name,
            object_creation_type=(api_pb2.OBJECT_CREATION_TYPE_CREATE_IF_MISSING if create_if_missing else None),
        )

        response = await client._stub.AppGetOrCreate(request)

        return _App._new_remote(
            name,
            response.app_id,
            environment_name,
            client,
            AppInfo._from_proto(response.handle_metadata, response.app_id),
        )

    async def get_dashboard_url(self) -> str:
        """Get the dashboard URL for the App.

        Returns:
            The dashboard URL for the App.

        Examples:
            ```python
            app = modal.App.lookup("my-app")
            print(app.get_dashboard_url())
            ```
        """
        app_id = self._ensure_app_id("get_dashboard_url")
        return f"https://modal.com/id/{app_id}"

    def _ensure_app_id(self, method: str) -> str:
        if self._app_id is None:
            raise InvalidError(f"`App.{method}` requires the App to have an ID.")
        return self._app_id

    def _validate_blueprint_value(self, key: str, value: Any):
        if not isinstance(value, _Object):
            raise InvalidError(f"App attribute `{key}` with value {value!r} is not a valid Modal object")

    def _uncreate_all_objects(self):
        # TODO(erikbern): this doesn't unhydrate objects that aren't tagged
        local_state = self._local_state
        for obj in local_state.functions.values():
            obj._unhydrate()
        for obj in local_state.classes.values():
            obj._unhydrate()

    @asynccontextmanager
    async def _set_local_app(self, client: _Client, running_app: RunningApp) -> AsyncGenerator[None, None]:
        self._app_id = running_app.app_id
        self._running_app = running_app
        self._client = client
        try:
            yield
        finally:
            self._running_app = None
            self._uncreate_all_objects()

    @asynccontextmanager
    async def run(
        self,
        *,
        name: str | None = None,
        client: _Client | None = None,
        detach: bool = False,
        interactive: bool = False,
        environment_name: str | None = None,
    ) -> AsyncGenerator["_App", None]:
        """Context manager that runs an ephemeral app on Modal.

        Use this as the main entry point for your Modal application. All calls
        to Modal Functions should be made within the scope of this context
        manager, and they will correspond to the current App.

        Note that you should not invoke this in global scope of a file where you have
        Modal Functions or Classes defined, since that would run the block when the Function
        or Cls is imported in your containers as well. If you want to run it as your entrypoint,
        consider protecting it with ``if __name__ == "__main__"``.

        Args:
            client: Modal client to use for the run session.
            detach: Whether to detach after starting the app.
            interactive: Whether to run in interactive mode.
            environment_name: Optional environment name; defaults to the configured environment.

        Returns:
            Async context manager yielding this `App` while it is running.

        Examples:
            ```python notest
            with app.run():
                some_modal_function.remote()
            ```

            To enable output printing (i.e., to see App logs), use `modal.enable_output()`:

            ```python notest
            with modal.enable_output():
                with app.run():
                    some_modal_function.remote()
            ```

            Note that you should not invoke this in global scope of a file where you have Modal
            Functions or Classes defined, since that would run the block when the Function or Cls
            is imported in your containers as well. If you want to run it as your entrypoint,
            consider protecting it:

            ```python
            if __name__ == "__main__":
                with app.run():
                    some_modal_function.remote()
            ```

            You can then run your script with:

            ```shell
            python app_module.py
            ```
        """
        from .runner import _run_app  # Defer import of runner.py, which imports a lot from Rich

        async with _run_app(
            self, name=name, client=client, detach=detach, interactive=interactive, environment_name=environment_name
        ):
            yield self

    async def deploy(
        self,
        *,
        name: str | None = None,
        environment_name: str | None = None,
        tag: str = "",
        client: _Client | None = None,
        strategy: str = "rolling",
    ) -> typing_extensions.Self:
        """Deploy the App so that it is available persistently.

        Deployed Apps will be available for lookup or web-based invocations until they are stopped.
        Unlike with `App.run`, this method will return as soon as the deployment completes.

        This method is a programmatic alternative to the `modal deploy` CLI command.

        Unlike with `App.run`, Function logs will not stream back to the local client after the
        App is deployed.

        Note that you should not invoke this method in global scope, as that would redeploy
        the App every time the file is imported. If you want to write a programmatic deployment
        script, protect this call so that it only runs when the file is executed directly.

        Args:
            name: Name for the deployment, overriding any set on the App.
            environment_name: Environment to deploy the App in.
            tag: Optional metadata that is specific to this deployment.
            client: Alternate client to use for communication with the server.
            strategy:
                Deployment strategy. ``rolling`` (default) shifts traffic gradually to new containers while old ones
                drain. ``recreate`` terminates all running containers as part of the deployment before new work starts.

        Returns:
            This app instance after deployment completes.

        Examples:
            ```python notest
            app = App("my-app")
            app.deploy()
            ```

            To enable output printing (i.e., to see build logs), use `modal.enable_output()`:

            ```python notest
            app = App("my-app")
            with modal.enable_output():
                app.deploy()
            ```

            Unlike with `App.run`, Function logs will not stream back to the local client after the App is deployed.

            Note that you should not invoke this method in global scope, as that would redeploy the App every time
            the file is imported. If you want to write a programmatic deployment script, protect this call so that it
            only runs when the file is executed directly. You can then run your script with:

            ```python notest
            if __name__ == "__main__":
                with modal.enable_output():
                    app.deploy()
            ```

            Then you can deploy your app with:

            ```shell
            python app_module.py
            ```
        """
        from .runner import (  # Defer import of runner.py, which imports a lot from Rich
            _deploy_app,
            _validate_deployment_strategy,
        )

        if name is None and self._name is None:
            raise InvalidError(
                "You need to either supply a deployment name or have a name set on the app.\n"
                "\n"
                "Examples:\n"
                'app.deploy(name="some-name")\n\n'
                "or\n"
                'app = modal.App("some-name")'
            )
        strategy = _validate_deployment_strategy(strategy)
        result = await _deploy_app(
            self, name=name, environment_name=environment_name, tag=tag, client=client, deployment_strategy=strategy
        )
        self._app_id = result.app_id
        self._client = self._root_load_context.client
        return self

    def _get_default_image(self):
        local_state = self._local_state
        if local_state.image_default:
            return local_state.image_default
        else:
            return _default_image

    def _get_watch_mounts(self):
        if not self._running_app:
            raise ExecutionError("`_get_watch_mounts` requires a running app.")

        all_mounts = []
        for function in self._local_state.functions.values():
            all_mounts.extend(function._serve_mounts)

        return [m for m in all_mounts if m.is_local()]

    def _add_function(self, function: _Function, is_web_endpoint: bool):
        local_state = self._local_state
        if old_function := local_state.functions.get(function._tag_, None):
            if old_function is function:
                return  # already added the same exact instance, ignore

            # In a notebook or interactive REPL it would be relatively normal to rerun a cell that
            # registers a function multiple times (i.e. as you iterate on the Function definition),
            # and we don't want to warn about a collision in that case.
            if not is_interactive_ipython():
                logger.warning(
                    f"Warning: function name '{function._tag_}' collision!"
                    " Overriding existing function "
                    f"[{old_function._source_info.module_name}].{old_function._source_info.function_name}"
                    f" with new function [{function._source_info.module_name}].{function._source_info.function_name}"
                )
        if function._tag_ in local_state.classes:
            logger.warning(f"Warning: tag {function._tag_} exists but is overridden by function")

        if self._running_app:
            # If this is inside a container, then objects can be defined after app initialization.
            # So we may have to initialize objects once they get bound to the app.
            if function._tag_ in self._running_app.function_ids:
                object_id: str = self._running_app.function_ids[function._tag_]
                metadata: Message = self._running_app.object_handle_metadata[object_id]
                function._hydrate(object_id, self._client, metadata)

        local_state.functions[function._tag_] = function
        if is_web_endpoint:
            local_state.web_endpoints.append(function._tag_)

    def _add_class(self, tag: str, cls: _Cls):
        if self._running_app:
            # If this is inside a container, then objects can be defined after app initialization.
            # So we may have to initialize objects once they get bound to the app.
            if tag in self._running_app.class_ids:
                object_id: str = self._running_app.class_ids[tag]
                metadata: Message = self._running_app.object_handle_metadata[object_id]
                cls._hydrate(object_id, self._client, metadata)

        self._local_state.classes[tag] = cls

    def _init_container(self, client: _Client, running_app: RunningApp):
        self._app_id = running_app.app_id
        self._running_app = running_app
        self._client = client

        _App._container_app = self
        local_state = self._local_state
        # Hydrate function objects
        for tag, object_id in running_app.function_ids.items():
            if tag in local_state.functions:
                obj = local_state.functions[tag]
                handle_metadata = running_app.object_handle_metadata[object_id]
                obj._hydrate(object_id, client, handle_metadata)

        # Hydrate class objects
        for tag, object_id in running_app.class_ids.items():
            if tag in local_state.classes:
                obj = local_state.classes[tag]
                handle_metadata = running_app.object_handle_metadata[object_id]
                obj._hydrate(object_id, client, handle_metadata)

    @property
    @with_deprecation_warning(
        (2026, 8, 26),
        "`App.registered_functions` is deprecated and will be removed in `modal` version 1.8.0",
    )
    def registered_functions(self) -> dict[str, _Function]:
        """mdmd:hidden
        All modal.Function objects registered on the app.

        Note: this property is populated only during the build phase, and it is not
        expected to work when a deployed App has been retrieved via `modal.App.lookup`.
        This method is likely to be deprecated in the future in favor of a different
        approach for retrieving the layout of a deployed App.
        """
        return self._local_state.functions

    @property
    @with_deprecation_warning(
        (2026, 8, 26),
        "`App.registered_classes` is deprecated and will be removed in `modal` version 1.8.0",
    )
    def registered_classes(self) -> dict[str, _Cls]:
        """mdmd:hidden
        All modal.Cls objects registered on the app.

        Note: this property is populated only during the build phase, and it is not
        expected to work when a deployed App has been retrieved via `modal.App.lookup`.
        This method is likely to be deprecated in the future in favor of a different
        approach for retrieving the layout of a deployed App.
        """
        return self._local_state.classes

    @property
    @with_deprecation_warning(
        (2026, 8, 26),
        "`App.registered_entrypoints` is deprecated and will be removed in `modal` version 1.8.0",
    )
    def registered_entrypoints(self) -> dict[str, _LocalEntrypoint]:
        """mdmd:hidden
        All local CLI entrypoints registered on the app.

        Note: this property is populated only during the build phase, and it is not
        expected to work when a deployed App has been retrieved via `modal.App.lookup`.
        This method is likely to be deprecated in the future.
        """
        return self._local_state.local_entrypoints

    @property
    @with_deprecation_warning(
        (2026, 8, 26),
        "`App.registered_web_endpoints` is deprecated and will be removed in `modal` version 1.8.0",
    )
    def registered_web_endpoints(self) -> list[str]:
        """mdmd:hidden
        Names of Web Functions registered on the app.

        Note: this property is populated only during the build phase, and it is not
        expected to work when a deployed App has been retrieved via `modal.App.lookup`.
        This method is likely to be deprecated in the future in favor of a different
        approach for retrieving the layout of a deployed App.
        """
        return self._local_state.web_endpoints

    def local_entrypoint(self, *, name: str | None = None) -> Callable[[Callable[..., Any]], _LocalEntrypoint]:
        """Decorate a function to be used as a CLI entrypoint for a Modal App.

        These functions can be used to define code that runs locally to set up the app,
        and act as an entrypoint to start Modal functions from. Note that regular
        Modal functions can also be used as CLI entrypoints, but unlike `local_entrypoint`,
        those functions are executed remotely directly.

        Note that an explicit [`app.run()`](https://modal.com/docs/sdk/py/latest/App#run) is not needed, as an
        [app](https://modal.com/docs/guide/apps) is automatically created for you.

        Args:
            name: Optional name for the entrypoint; defaults to the function's qualified name.

        Returns:
            A decorator that registers the wrapped callable as a local CLI entrypoint.

        Examples:
            ```python
            @app.local_entrypoint()
            def main():
                some_modal_function.remote()
            ```

            You can call the function using `modal run` directly from the CLI:

            ```shell
            modal run app_module.py
            ```

            Note that an explicit `app.run()` is not needed, as an app is automatically created for you.

            **Multiple entrypoints**

            If you have multiple `local_entrypoint` functions, qualify the name:

            ```shell
            modal run app_module.py::app.some_other_function
            ```

            **Parsing arguments**

            If your entrypoint function take arguments with primitive types, `modal run` automatically
            parses them as CLI options. For example, the following function can be called with
            `modal run app_module.py --foo 1 --bar "hello"`:

            ```python
            @app.local_entrypoint()
            def main(foo: int, bar: str):
                some_modal_function.call(foo, bar)
            ```

            Currently, `str`, `int`, `float`, `bool`, and `datetime.datetime` are supported.
            Use `modal run app_module.py --help` for more information on usage.
        """
        if name is not None and not isinstance(name, str):
            raise InvalidError("Invalid value for `name`: Must be string.")

        def wrapped(raw_f: Callable[..., Any]) -> _LocalEntrypoint:
            info = FunctionSourceInfo(raw_f)
            tag = name if name is not None else raw_f.__qualname__
            local_state = self._local_state
            if tag in local_state.local_entrypoints:
                # TODO: get rid of this limitation.
                raise InvalidError(f"Duplicate local entrypoint name: {tag}. Local entrypoint names must be unique.")
            entrypoint = local_state.local_entrypoints[tag] = _LocalEntrypoint(info, self)
            return entrypoint

        return wrapped

    @handle_deprecated_parameters
    def function(
        self,
        *,
        image: _Image | None = None,
        schedule: Schedule | None = None,
        env: dict[str, str | None] | None = None,
        secrets: Collection[_Secret] | None = None,
        gpu: str | list[str] | None = None,
        serialized: bool = False,
        volumes: dict[str | PurePosixPath, _Volume | _CloudBucketMount] = {},
        cpu: float | tuple[float, float] | None = None,
        memory: int | tuple[int, int] | None = None,
        ephemeral_disk: int | None = None,
        min_containers: int | None = None,
        max_containers: int | None = None,
        buffer_containers: int | None = None,
        scaledown_window: int | None = None,
        proxy: _Proxy | None = None,
        retries: int | Retries | None = None,
        timeout: int = 300,
        startup_timeout: int | None = None,
        name: str | None = None,
        is_generator: None | bool = None,
        cloud: str | None = None,
        region: str | Sequence[str] | None = None,
        routing_region: str | None = None,
        nonpreemptible: bool = False,
        enable_memory_snapshot: bool = False,
        block_network: bool = False,
        restrict_modal_access: bool = False,
        allow_pickle: bool = True,
        single_use_containers: bool = False,
        i6pn: bool | None = None,
        include_source: bool | None = None,
        experimental_options: dict[str, Any] | None = None,
        _experimental_restrict_output: bool = False,
        max_inputs: int | None = None,
    ) -> _FunctionDecoratorType:
        """Decorator to register a new Modal Function with this App.

        Args:
            image: The image to run as the container for the function.
            schedule: An optional Modal Schedule for the function.
            env: Environment variables to set in the container.
            secrets: Secrets to inject into the container as environment variables.
            gpu: GPU request; either a single GPU type or a list of types.
            serialized: Whether to send the function over using cloudpickle.
            volumes: Mount points for Modal Volumes & CloudBucketMounts.
            cpu:
                Specify, in fractional CPU cores, how many CPU cores to request. Or, pass (request, limit) to
                additionally specify a hard limit in fractional CPU cores. CPU throttling will prevent a container from
                exceeding its specified limit.
            memory:
                Specify, in MiB, a memory request which is the minimum memory required. Or, pass (request, limit) to
                additionally specify a hard limit in MiB.
            ephemeral_disk: Specify, in MiB, the ephemeral disk size for the Function.
            min_containers: Minimum number of containers to keep warm, even when Function is idle.
            max_containers: Limit on the number of containers that can be concurrently running.
            buffer_containers: Number of additional idle containers to maintain under active load.
            scaledown_window: Seconds of recent demand considered when deciding whether to scale down containers.
            proxy: Reference to a Modal Proxy to use in front of this function.
            retries: Number of times to retry each input in case of failure.
            timeout: Maximum execution time for inputs and startup time in seconds.
            startup_timeout: Maximum startup time in seconds with higher precedence than `timeout`.
            name: Sets the Modal name of the function within the app.
            is_generator:
                Deprecated. Set this to True if it's a non-generator function returning a sync or async generator.
            cloud: Cloud provider to run the function on. Possible values are aws, gcp, oci, auto.
            region: Region or regions to run the function on.
            routing_region: Region to route inputs to the function through.
            nonpreemptible: Whether to run the function on a nonpreemptible instance.
            enable_memory_snapshot: Enable memory checkpointing for faster cold starts.
            block_network: Whether to block network access.
            restrict_modal_access: Whether to allow this function access to other Modal resources.
            allow_pickle:
                When False, the Function never accepts or returns pickled payloads. Inputs sent as pickle are
                rejected, return values are never pickled, and exceptions are returned as their string
                representation and traceback. Arguments and return values must be basic types such as `None`,
                `bool`, `int`, `float`, `str`, `bytes`, lists and dicts. The Function's containers also turn off the
                `allow_pickle` setting, so Function calls its code makes don't serialize their inputs with pickle. Not
                supported for web functions, generators or batched functions. The Function's own code is still pickled
                when `serialized=True` or when it's defined in a Jupyter notebook.
            single_use_containers: When True, containers will shut down after handling a single input.
            i6pn: Whether to enable IPv6 container networking within the region.
            include_source:
                Whether the file or directory containing the Function's source should automatically be included in the
                container. When unset, falls back to the App-level configuration, or is otherwise True by default.
            experimental_options: Experimental options for the function.
            _experimental_restrict_output: Deprecated; replaced with `allow_pickle=False`.
            max_inputs: Deprecated; replaced with `single_use_containers`.

        Returns:
            A decorator that registers the wrapped callable or partial as a Modal `Function`.
        """

        if image is None:
            image = self._get_default_image()

        if _experimental_restrict_output:
            deprecation_warning(
                (2026, 11, 24),
                "The `_experimental_restrict_output` parameter is deprecated. Please set `allow_pickle=False` instead,"
                " which also rejects pickled inputs.",
            )

        if max_inputs is not None:
            if not isinstance(max_inputs, int):
                raise InvalidError(f"`max_inputs` must be an int, not {type(max_inputs).__name__}")
            if max_inputs <= 0:
                raise InvalidError("`max_inputs` must be positive")
            if max_inputs > 1:
                raise InvalidError("Only `max_inputs=1` is currently supported")
            deprecation_warning(
                (2025, 12, 16),
                "The `max_inputs` parameter is deprecated. Please set `single_use_containers=True` instead.",
            )
            single_use_containers = max_inputs == 1

        secrets = secrets or []
        if env:
            secrets = [*secrets, _Secret.from_dict(env)]
        local_state = self._local_state
        secrets = [*local_state.secrets_default, *secrets]

        def wrapped(
            f: _PartialFunction | Callable[..., Any] | None,
        ) -> _Function:
            nonlocal is_generator, cloud, serialized, region, nonpreemptible

            # Check if the decorated object is a class
            if inspect.isclass(f):
                raise TypeError(
                    "The `@app.function` decorator cannot be used on a class. Please use `@app.cls` instead."
                )

            if isinstance(f, _PartialFunction):
                if f.flags & _PartialFunctionFlags.SESSIONED:
                    raise InvalidError("`@modal.sessioned()` can only be used with `@app.server()`.")
                if is_method_fn(f.raw_f.__qualname__):
                    raise InvalidError(
                        "The `@app.function` decorator cannot be used on class methods. "
                        "Swap with `@modal.method` or one of the Web Function decorators. "
                        "Example: "
                        "\n\n"
                        "```python\n"
                        "@app.cls()\n"
                        "class MyClass:\n"
                        "    @modal.method()\n"
                        "    def f(self, x):\n"
                        "        ...\n"
                        "```\n"
                    )
                i6pn_enabled = i6pn or (f.flags & _PartialFunctionFlags.CLUSTERED)
                cluster_size = f.params.cluster_size  # Experimental: Clustered functions
                rdma = f.params.rdma
                fabric_size = f.params.fabric_size
                localized = f.params.localized

                info = FunctionSourceInfo(f.raw_f, serialized=serialized, name_override=name)
                raw_f = f.raw_f
                webhook_config = f.params.webhook_config
                is_generator = f.params.is_generator
                batch_max_size = f.params.batch_max_size
                batch_wait_ms = f.params.batch_wait_ms
                if f.flags & _PartialFunctionFlags.CONCURRENT:
                    verify_concurrent_params(params=f.params, is_flash=is_flash_object(experimental_options, None))
                    max_concurrent_inputs = f.params.max_concurrent_inputs
                    target_concurrent_inputs = f.params.target_concurrent_inputs
                else:
                    max_concurrent_inputs = None
                    target_concurrent_inputs = None
            else:
                if not is_global_object(f.__qualname__) and not serialized:
                    raise InvalidError(
                        dedent(
                            """
                            The `@app.function` decorator must apply to functions in global scope,
                            unless `serialized=True` is set.
                            If trying to apply additional decorators, they may need to use `functools.wraps`.
                            """
                        )
                    )

                if is_method_fn(f.__qualname__):
                    raise InvalidError(
                        dedent(
                            """
                            The `@app.function` decorator cannot be used on class methods.
                            Please use `@app.cls` with `@modal.method` instead. Example:

                            ```python
                            @app.cls()
                            class MyClass:
                                @modal.method()
                                def f(self, x):
                                    ...
                            ```
                            """
                        )
                    )

                info = FunctionSourceInfo(f, serialized=serialized, name_override=name)
                raw_f = f
                webhook_config = None
                batch_max_size = None
                batch_wait_ms = None
                max_concurrent_inputs = None
                target_concurrent_inputs = None

                cluster_size = None  # Experimental: Clustered functions
                rdma = None
                fabric_size = None
                localized = None
                i6pn_enabled = i6pn

            if is_generator is None:
                is_generator = inspect.isgeneratorfunction(raw_f) or inspect.isasyncgenfunction(raw_f)

            function = _Function._from_local(
                info,
                app=self,
                image=image,
                secrets=secrets,
                schedule=schedule,
                is_generator=is_generator,
                gpu=gpu,
                volumes={**local_state.volumes_default, **volumes},
                cpu=cpu,
                memory=memory,
                ephemeral_disk=ephemeral_disk,
                proxy=proxy,
                retries=retries,
                min_containers=min_containers,
                max_containers=max_containers,
                buffer_containers=buffer_containers,
                scaledown_window=scaledown_window,
                max_concurrent_inputs=max_concurrent_inputs,
                target_concurrent_inputs=target_concurrent_inputs,
                batch_max_size=batch_max_size,
                batch_wait_ms=batch_wait_ms,
                timeout=timeout,
                startup_timeout=startup_timeout or timeout,
                cloud=cloud,
                region=region,
                routing_region=routing_region,
                nonpreemptible=nonpreemptible,
                webhook_config=webhook_config,
                enable_memory_snapshot=enable_memory_snapshot,
                block_network=block_network,
                restrict_modal_access=restrict_modal_access,
                allow_pickle=allow_pickle,
                single_use_containers=single_use_containers,
                i6pn_enabled=i6pn_enabled,
                cluster_size=cluster_size,  # Experimental: Clustered functions
                rdma=rdma,
                fabric_size=fabric_size,  # Experimental: Clustered functions
                include_source=include_source if include_source is not None else local_state.include_source_default,
                experimental_options={k: str(v) for k, v in (experimental_options or {}).items()},
                localized=localized,
                restrict_output=_experimental_restrict_output,
            )

            if is_generator:
                deprecation_warning(
                    (2026, 12, 21),
                    "Generator Functions are deprecated and will be removed in a future release."
                    f" {GENERATOR_DEPRECATION_GUIDANCE}",
                )

            self._add_function(function, webhook_config is not None)

            return function

        return wrapped

    @typing_extensions.dataclass_transform(field_specifiers=(parameter,), kw_only_default=True)
    @handle_deprecated_parameters
    def cls(
        self,
        *,
        image: _Image | None = None,
        env: dict[str, str | None] | None = None,
        secrets: Collection[_Secret] | None = None,
        gpu: str | list[str] | None = None,
        serialized: bool = False,
        volumes: dict[str | PurePosixPath, _Volume | _CloudBucketMount] = {},
        cpu: float | tuple[float, float] | None = None,
        memory: int | tuple[int, int] | None = None,
        ephemeral_disk: int | None = None,
        min_containers: int | None = None,
        max_containers: int | None = None,
        buffer_containers: int | None = None,
        scaledown_window: int | None = None,
        proxy: _Proxy | None = None,
        retries: int | Retries | None = None,
        timeout: int = 300,
        startup_timeout: int | None = None,
        cloud: str | None = None,
        region: str | Sequence[str] | None = None,
        routing_region: str | None = None,
        nonpreemptible: bool = False,
        enable_memory_snapshot: bool = False,
        block_network: bool = False,
        restrict_modal_access: bool = False,
        single_use_containers: bool = False,
        i6pn: bool | None = None,
        include_source: bool | None = None,
        experimental_options: dict[str, Any] | None = None,
        _experimental_restrict_output: bool = False,
        allow_pickle: bool = True,
        max_inputs: int | None = None,
    ) -> Callable[[CLS_T | _PartialFunction[..., Any, Any]], CLS_T]:
        """
        Decorator to register a new Modal [Cls](https://modal.com/docs/sdk/py/latest/Cls) with this App.

        Args:
            image: The image to run as the container for the class service.
            env: Environment variables to set in the container.
            secrets: Secrets to inject into the container as environment variables.
            gpu: GPU request; either a single GPU type or a list of types.
            serialized: Whether to send the class over using cloudpickle.
            volumes: Mount points for Modal Volumes & CloudBucketMounts.
            cpu:
                Specify, in fractional CPU cores, how many CPU cores to request. Or, pass (request, limit) to
                additionally specify a hard limit in fractional CPU cores. CPU throttling will prevent a container from
                exceeding its specified limit.
            memory:
                Specify, in MiB, a memory request which is the minimum memory required. Or, pass (request, limit) to
                additionally specify a hard limit in MiB.
            ephemeral_disk: Specify, in MiB, the ephemeral disk size for the Function.
            min_containers: Minimum number of containers to keep warm, even when Function is idle.
            max_containers: Limit on the number of containers that can be concurrently running.
            buffer_containers: Number of additional idle containers to maintain under active load.
            scaledown_window: Seconds of recent demand considered when deciding whether to scale down containers.
            proxy: Reference to a Modal Proxy to use in front of this function.
            retries: Number of times to retry each input in case of failure.
            timeout: Maximum execution time for inputs and startup time in seconds.
            startup_timeout: Maximum startup time in seconds with higher precedence than `timeout`.
            cloud: Cloud provider to run the function on. Possible values are aws, gcp, oci, auto.
            region: Region or regions to run the function on.
            routing_region: Region to route inputs to the function through.
            nonpreemptible: Whether to run the function on a non-preemptible instance.
            enable_memory_snapshot: Enable memory checkpointing for faster cold starts.
            block_network: Whether to block network access.
            restrict_modal_access: Whether to allow this class access to other Modal resources.
            single_use_containers: When True, containers will shut down after handling a single input.
            i6pn: Whether to enable IPv6 container networking within the region.
            include_source: When ``False``, don't automatically add the App source to the container.
            experimental_options: Experimental options for the class service.
            _experimental_restrict_output: Deprecated; replaced with `allow_pickle=False`.
            allow_pickle:
                When False, no method accepts or returns pickled payloads, and constructor parameters are never
                pickled. Inputs sent as pickle are rejected, return values are never pickled, and exceptions are
                returned as their string representation and traceback. Arguments and return values must be basic
                types such as `None`, `bool`, `int`, `float`, `str`, `bytes`, lists and dicts. The class's containers
                also turn off the `allow_pickle` setting, so Function calls its code makes don't serialize their inputs
                with pickle. Not supported for classes with web, generator or batched methods. The class's own code
                is still pickled when `serialized=True` or when it's defined in a Jupyter notebook.
            max_inputs: Deprecated; replaced with `single_use_containers`.

        Returns:
            A decorator that registers the wrapped class or partial as a Modal `Cls`.
        """

        if _experimental_restrict_output:
            deprecation_warning(
                (2026, 11, 24),
                "The `_experimental_restrict_output` parameter is deprecated. Please set `allow_pickle=False` instead,"
                " which also rejects pickled inputs.",
            )

        if max_inputs is not None:
            if not isinstance(max_inputs, int):
                raise InvalidError(f"`max_inputs` must be an int, not {type(max_inputs).__name__}")
            if max_inputs <= 0:
                raise InvalidError("`max_inputs` must be positive")
            if max_inputs > 1:
                raise InvalidError("Only `max_inputs=1` is currently supported")
            deprecation_warning(
                (2025, 12, 16),
                "The `max_inputs` parameter is deprecated. Please set `single_use_containers=True` instead.",
            )
            single_use_containers = max_inputs == 1

        secrets = secrets or []
        if env:
            secrets = [*secrets, _Secret.from_dict(env)]

        def wrapper(wrapped_cls: CLS_T | _PartialFunction[..., Any, Any]) -> CLS_T:
            local_state = self._local_state
            # Check if the decorated object is a class
            http_config = None
            if isinstance(wrapped_cls, _PartialFunction):
                if wrapped_cls.flags & _PartialFunctionFlags.SESSIONED:
                    raise InvalidError("`@modal.sessioned()` can only be used with `@app.server()`.")
                user_cls = wrapped_cls.user_cls
                localized = wrapped_cls.params.localized
                if wrapped_cls.flags & _PartialFunctionFlags.HTTP_WEB_INTERFACE:
                    http_config = wrapped_cls.params.http_config
                if wrapped_cls.flags & _PartialFunctionFlags.CONCURRENT:
                    verify_concurrent_params(
                        params=wrapped_cls.params,
                        is_flash=is_flash_object(experimental_options or {}, http_config=http_config),
                    )
                    max_concurrent_inputs = wrapped_cls.params.max_concurrent_inputs
                    target_concurrent_inputs = wrapped_cls.params.target_concurrent_inputs
                else:
                    max_concurrent_inputs = None
                    target_concurrent_inputs = None

                if wrapped_cls.flags & _PartialFunctionFlags.CLUSTERED:
                    cluster_size = wrapped_cls.params.cluster_size
                    rdma = wrapped_cls.params.rdma
                    fabric_size = wrapped_cls.params.fabric_size

                else:
                    cluster_size = None
                    rdma = None
                    fabric_size = None
            else:
                user_cls = wrapped_cls
                localized = None
                max_concurrent_inputs = None
                target_concurrent_inputs = None
                cluster_size = None
                rdma = None
                fabric_size = None
            if not inspect.isclass(user_cls):
                raise TypeError("The @app.cls decorator must be used on a class.")

            interface_methods = _find_partial_methods_for_user_cls(user_cls, _PartialFunctionFlags.interface_flags())
            if cluster_size:
                if len(interface_methods) > 1:
                    raise InvalidError(f"Modal class {user_cls.__name__} cannot have multiple methods when clustered.")

            batch_functions = _find_partial_methods_for_user_cls(user_cls, _PartialFunctionFlags.BATCHED)
            if batch_functions:
                if len(batch_functions) > 1:
                    raise InvalidError(f"Modal class {user_cls.__name__} can only have one batched function.")
                if len(_find_partial_methods_for_user_cls(user_cls, _PartialFunctionFlags.interface_flags())) > 1:
                    raise InvalidError(
                        f"Modal class {user_cls.__name__} with a modal batched function cannot have other modal methods."  # noqa
                    )
                batch_function = next(iter(batch_functions.values()))
                batch_max_size = batch_function.params.batch_max_size
                batch_wait_ms = batch_function.params.batch_wait_ms
            else:
                batch_max_size = None
                batch_wait_ms = None

            if (
                _find_partial_methods_for_user_cls(user_cls, _PartialFunctionFlags.ENTER_PRE_SNAPSHOT)
                and not enable_memory_snapshot
            ):
                raise InvalidError("A class must have `enable_memory_snapshot=True` to use `snap=True` on its methods.")

            for method in _find_partial_methods_for_user_cls(user_cls, _PartialFunctionFlags.CONCURRENT).values():
                raise InvalidError(
                    "The `@modal.concurrent` decorator cannot be used on methods; decorate the class instead."
                )

            for method in _find_partial_methods_for_user_cls(
                user_cls, _PartialFunctionFlags.HTTP_WEB_INTERFACE
            ).values():
                raise InvalidError(
                    "The `@modal.http_server` decorator cannot be used on methods; decorate the class instead."
                )

            if http_config is not None:
                for method in _find_partial_methods_for_user_cls(
                    user_cls, _PartialFunctionFlags.CALLABLE_INTERFACE
                ).values():
                    raise InvalidError("Callable decorators cannot be combined with web interface decorators.")

            info = FunctionSourceInfo(None, serialized=serialized, user_cls=user_cls)

            i6pn_enabled = i6pn or cluster_size is not None
            cls_func = _Function._from_local(
                info,
                app=self,
                image=image or self._get_default_image(),
                secrets=[*local_state.secrets_default, *secrets],
                gpu=gpu,
                volumes={**local_state.volumes_default, **volumes},
                cpu=cpu,
                memory=memory,
                ephemeral_disk=ephemeral_disk,
                min_containers=min_containers,
                max_containers=max_containers,
                buffer_containers=buffer_containers,
                scaledown_window=scaledown_window,
                proxy=proxy,
                retries=retries,
                max_concurrent_inputs=max_concurrent_inputs,
                target_concurrent_inputs=target_concurrent_inputs,
                batch_max_size=batch_max_size,
                batch_wait_ms=batch_wait_ms,
                timeout=timeout,
                startup_timeout=startup_timeout or timeout,
                cloud=cloud,
                region=region,
                routing_region=routing_region,
                nonpreemptible=nonpreemptible,
                enable_memory_snapshot=enable_memory_snapshot,
                block_network=block_network,
                restrict_modal_access=restrict_modal_access,
                single_use_containers=single_use_containers,
                http_config=http_config,
                i6pn_enabled=i6pn_enabled,
                cluster_size=cluster_size,
                rdma=rdma,
                fabric_size=fabric_size,
                include_source=include_source if include_source is not None else local_state.include_source_default,
                experimental_options={k: str(v) for k, v in (experimental_options or {}).items()},
                localized=localized,
                restrict_output=_experimental_restrict_output,
                allow_pickle=allow_pickle,
            )

            self._add_function(cls_func, is_web_endpoint=False)

            cls: _Cls = _Cls._from_local(user_cls, self, cls_func)

            for method_name, partial_function in cls._method_partials.items():
                if partial_function.params.webhook_config is not None:
                    full_name = f"{user_cls.__name__}.{method_name}"
                    local_state.web_endpoints.append(full_name)

            tag: str = user_cls.__name__
            self._add_class(tag, cls)
            return cls  # type: ignore  # a _Cls instance "simulates" being the user provided class

        return wrapper

    def server(
        self,
        *,
        image: _Image | None = None,  # The image to run as the container for the server
        env: dict[str, str | None] | None = None,  # Environment variables to set in the container
        secrets: Collection[_Secret] | None = None,  # Secrets to inject into the container as environment variables
        gpu: str | list[str] | None = None,  # GPU request; either a single GPU type or a list of types
        serialized: bool = False,  # Whether to send the server class over using cloudpickle.
        volumes: dict[
            str | PurePosixPath, _Volume | _CloudBucketMount
        ] = {},  # Mount points for Modal Volumes & CloudBucketMounts
        cpu: float | tuple[float, float] | None = None,  # CPU cores to request
        memory: int | tuple[int, int] | None = None,  # Memory in MiB to request
        ephemeral_disk: int | None = None,  # Ephemeral disk size in MiB
        target_concurrency: float | None = None,  # Target concurrency for the server; 0 disables autoscaling
        max_concurrency: int | None = None,  # Maximum concurrent requests per container
        min_containers: int | None = None,  # Minimum number of containers to keep warm
        max_containers: int | None = None,  # Maximum number of containers
        buffer_containers: int | None = None,  # Additional idle containers under active load
        scaleup_window: int | None = None,  # Stabilization window (seconds) of sustained demand before scaling up
        # Seconds of recent demand considered when deciding whether to scale down containers
        scaledown_window: int | None = None,
        startup_timeout: int = 30,  # Maximum container startup time in seconds
        name: str | None = None,  # Name of the server
        port: int = 8000,  # Port the HTTP server listens on
        unauthenticated: bool = False,  # Whether the endpoint requires proxy authentication, required by default.
        h2_enabled: bool = False,  # Enable HTTP/2
        exit_grace_period: int = 0,  # Grace period for in-flight requests on shutdown
        routing_region: str = "us-east",  # Region to route Server requests through
        compute_region: str | Sequence[str] | None = None,  # Region(s) where containers can be scheduled
        cloud: str | None = None,  # Cloud provider (aws, gcp, oci, auto)
        nonpreemptible: bool = False,  # Whether to use non-preemptible instances
        proxy: _Proxy | None = None,  # Modal Proxy to use in front of this server
        i6pn: bool | None = None,  # Enable IPv6 container networking
        enable_memory_snapshot: bool = False,  # Enable memory checkpointing
        include_source: bool | None = None,  # Whether to add source to container
        restrict_modal_access: bool = False,  # Whether to deny this server access to other Modal resources
        # Experimental options
        experimental_options: dict[str, Any] | None = None,
    ) -> Callable[[type[Any] | _PartialFunction[..., Any, Any]], _Server]:
        """
        Decorator to register a new Modal Server with this App.

        Servers run HTTP servers that are started in a `@modal.enter()` method.
        Unlike `@app.cls()`, servers only expose HTTP endpoints and do not
        support `.remote()` method calls.

        See the [guide](https://modal.com/docs/guide/servers) for more information.

        Args:
            image: The image to run as the container for the server.
            env: Environment variables to set in the container.
            secrets: Secrets to inject into the container as environment variables.
            gpu: GPU request; either a single GPU type or a list of types.
            serialized: Whether to send the server class over using cloudpickle.
            volumes: Mount points for Modal Volumes & CloudBucketMounts.
            cpu:
                Specify, in fractional CPU cores, how many CPU cores to request. Or, pass (request, limit) to
                additionally specify a hard limit in fractional CPU cores. CPU throttling will prevent a container
                from exceeding its specified limit.
            memory:
                Specify, in MiB, a memory request which is the minimum memory required. Or, pass (request, limit) to
                additionally specify a hard limit in MiB.
            ephemeral_disk: Specify, in MiB, the ephemeral disk size for the server.
            target_concurrency:
                Target number of concurrent requests per container; 0 disables autoscaling. May be
                fractional, e.g. 1.5 to target three concurrent requests per two containers.
            max_concurrency:
                Maximum number of concurrent requests per container. Requests above this limit
                receive a 429 response. If set to 0 or unset, request concurrency is unlimited.
            min_containers: Minimum number of containers to keep running regardless of demand.
            max_containers: Limit on the number of containers that can be concurrently running.
            buffer_containers: Extra containers to scale up beyond current demand.
            scaleup_window: Seconds of sustained demand required before scaling up new containers.
            scaledown_window: Seconds of recent demand considered when deciding whether to scale down containers.
            startup_timeout: Maximum container startup time in seconds.
            name: Sets the Modal name of the function within the app, defaults to class name.
            port: Port the HTTP server listens on.
            unauthenticated: Whether the endpoint requires proxy authentication; required by default.
            h2_enabled: Enable HTTP/2.
            exit_grace_period: Grace period for in-flight requests on shutdown.
            routing_region: Region to route Server requests through.
            compute_region: Region(s) where containers can be scheduled.
            cloud: Cloud provider (aws, gcp, oci, auto).
            nonpreemptible: Whether to use non-preemptible instances.
            proxy: Modal Proxy to use in front of this server.
            i6pn: Enable IPv6 container networking.
            enable_memory_snapshot: Enable memory checkpointing.
            include_source: Whether to add source to container.
            restrict_modal_access:
                Whether to deny this server's containers access to other Modal resources, such as
                Functions, Queues and Dicts.
            experimental_options: Experimental options.

        Examples:
            ```python
            @app.server(port=8000, routing_region="us-east")
            class MyServer:
                @modal.enter()
                def start(self):
                    self.proc = subprocess.Popen(["python3", "-m", "http.server", "8000"])

                @modal.exit()
                def stop(self):
                    self.proc.terminate()
            ```
        """

        # Validate HTTP server config
        validate_http_server_config(
            port=port,
            proxy_regions=[routing_region],
            startup_timeout=startup_timeout,
            exit_grace_period=exit_grace_period,
            is_server=True,
        )

        if target_concurrency is not None:
            validate_target_concurrency(target_concurrency, "target_concurrency", allow_fractional=True)

        if max_concurrency is not None:
            if experimental_options is not None and "max_concurrency" in experimental_options:
                raise InvalidError(
                    "`max_concurrency` cannot be set both as an app.server parameter and an experimental option."
                )
            if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, (int, float)):
                raise InvalidError(
                    f"The `max_concurrency` argument must be a number, not {type(max_concurrency).__name__}."
                )
            if not isinstance(max_concurrency, int):
                raise InvalidError("The `max_concurrency` argument must be an integer.")
            if max_concurrency < 0:
                raise InvalidError("The `max_concurrency` argument must be non-negative.")
            if max_concurrency and target_concurrency is not None and target_concurrency > max_concurrency:
                raise InvalidError("The `target_concurrency` argument cannot be greater than `max_concurrency`.")

        if scaleup_window is not None and scaleup_window <= 0:
            raise InvalidError("`scaleup_window` must be > 0")

        # Build secrets list
        secrets_list: list[_Secret] = list(secrets) if secrets else []
        if env:
            secrets_list.append(_Secret.from_dict(env))

        def wrapper(wrapped_user_cls: type[Any] | _PartialFunction[..., Any, Any] | Callable[..., Any]) -> _Server:
            direct = _Server._extract_user_cls(wrapped_user_cls) is _DirectServerCls
            _Server._validate_wrapped_user_cls_decorators(wrapped_user_cls, enable_memory_snapshot, direct)

            # Validate the server class
            _Server._validate_construction_mechanism(wrapped_user_cls)

            http_config = api_pb2.HTTPConfig(
                port=port,
                proxy_regions=[routing_region],
                startup_timeout=startup_timeout,
                exit_grace_period=exit_grace_period,
                h2_enabled=h2_enabled,
                unauthenticated=unauthenticated,
                lift_and_shift_config=api_pb2.LiftAndShiftConfig() if direct else None,
            )

            # Extract the underlying class if wrapped in a _PartialFunction (e.g., from @modal.clustered())
            cluster_size = None
            rdma = None
            fabric_size = None
            localized = None
            is_sessioned = False
            user_cls = wrapped_user_cls

            if isinstance(wrapped_user_cls, _PartialFunction):
                user_cls = wrapped_user_cls.user_cls
                localized = wrapped_user_cls.params.localized
                is_sessioned = bool(wrapped_user_cls.flags & _PartialFunctionFlags.SESSIONED)
                if wrapped_user_cls.flags & _PartialFunctionFlags.CLUSTERED:
                    cluster_size = wrapped_user_cls.params.cluster_size
                    rdma = wrapped_user_cls.params.rdma
                    fabric_size = wrapped_user_cls.params.fabric_size

            local_state = self._local_state

            # Create the FunctionInfo for the server, note we treat FunctionInfo as a class for servers
            info = FunctionSourceInfo(
                None, serialized=serialized, user_cls=user_cls, name_override=name or user_cls.__name__
            )
            # Create the service function
            service_function = _Function._from_local(
                info,
                app=self,
                image=image or self._get_default_image(),
                secrets=[*local_state.secrets_default, *secrets_list],
                gpu=gpu,
                volumes={**local_state.volumes_default, **volumes},
                cpu=cpu,
                memory=memory,
                ephemeral_disk=ephemeral_disk,
                min_containers=min_containers,
                max_containers=max_containers,
                buffer_containers=buffer_containers,
                scaleup_window=scaleup_window,
                scaledown_window=scaledown_window,
                proxy=proxy,
                retries=None,  # No support for Server level retries
                max_concurrent_inputs=max_concurrency,
                target_concurrent_inputs=target_concurrency,
                batch_max_size=None,  # No support for Server level batching
                batch_wait_ms=None,  # No support for Server level batching
                startup_timeout=startup_timeout,
                cloud=cloud,
                region=compute_region,
                nonpreemptible=nonpreemptible,
                enable_memory_snapshot=enable_memory_snapshot,
                single_use_containers=False,  # No support for single-use server containers
                http_config=http_config,
                is_server=True,
                is_sessioned=is_sessioned,
                i6pn_enabled=i6pn or (cluster_size is not None),
                cluster_size=cluster_size,
                rdma=rdma,
                fabric_size=fabric_size,
                include_source=include_source if include_source is not None else local_state.include_source_default,
                experimental_options={k: str(v) for k, v in (experimental_options or {}).items()},
                localized=localized,
                restrict_modal_access=restrict_modal_access,
                restrict_output=False,
                include_client_mounts=not direct,
            )

            self._add_function(service_function, is_web_endpoint=False)
            server: _Server = _Server._from_local(
                wrapped_user_cls,
                self,
                service_function,
                is_sessioned=is_sessioned,
            )
            return server

        return wrapper

    def include(self, /, other_app: "_App", inherit_tags: bool = True) -> typing_extensions.Self:
        """Include another App's objects in this one.

        Useful for splitting up Modal Apps across different self-contained files.

        When `inherit_tags=True` any tags set on the other App will be inherited by this App
        (with this App's tags taking precedence in the case of conflicts).

        Args:
            other_app: App whose registered functions and classes are merged into this app.
            inherit_tags: If True, merge tags from `other_app` into this app (this app wins on conflicts).

        Returns:
            This app instance for chaining.

        Examples:
            ```python
            app_a = modal.App("a")
            @app_a.function()
            def foo():
                ...

            app_b = modal.App("b")
            @app_b.function()
            def bar():
                ...

            app_a.include(app_b)

            @app_a.local_entrypoint()
            def main():
                # use function declared on the included app
                bar.remote()
            ```
        """
        other_app_local_state = other_app._local_state
        this_local_state = self._local_state

        for tag, function in other_app_local_state.functions.items():
            self._add_function(function, False)  # TODO(erikbern): webhook config?

        for tag, cls in other_app_local_state.classes.items():
            existing_cls = this_local_state.classes.get(tag)
            if existing_cls and existing_cls != cls:
                logger.warning(
                    f"Named app class {tag} with existing value {existing_cls} is being "
                    f"overwritten by a different class {cls}"
                )

            self._add_class(tag, cls)

        if inherit_tags:
            this_local_state.tags = {**other_app_local_state.tags, **this_local_state.tags}

        return self

    async def set_tags(self, tags: Mapping[str, str], *, client: _Client | None = None) -> None:
        """Attach key-value metadata to the App.

        Tag metadata can be used to add organization-specific context to the App and can be
        included in billing reports and other informational APIs. Tags can also be set in
        the App constructor.

        Any tags set on the App before calling this method will be removed if they are not
        included in the argument (i.e., this method does not have `.update()` semantics).

        Args:
            tags: Complete tag set to store on the app (replaces previous tags).
            client: Modal client to use for the RPC.

        """
        # Note that we are requiring the App to be "running" before we set the tags.
        # Alternatively, we could hold onto the tags (i.e. in `self._local_state.tags`) and then pass
        # then up when AppPublish gets called. I'm not certain we want to support it, though.
        # It might not be obvious to users that `.set_tags()` is eager and has immediate effect
        # when the App is running, but lazy (and potentially ignored) otherwise. There would be
        # other complications, like what do you do with any tags set in the constructor, and
        # what should  `.get_tags()` do when it's called before the App is running?
        app_id = self._ensure_app_id("set_tags")
        check_tag_dict(tags)
        req = api_pb2.AppSetTagsRequest(app_id=app_id, tags=tags)

        client = client or self._client or await _Client.from_env()
        await client._stub.AppSetTags(req)

    async def get_tags(self, *, client: _Client | None = None) -> dict[str, str]:
        """Get the tags that are currently attached to the App.

        Args:
            client: Modal client to use for the RPC.

        Returns:
            Tags as a map from key to value.
        """
        app_id = self._ensure_app_id("get_tags")
        req = api_pb2.AppGetTagsRequest(app_id=app_id)
        client = client or self._client or await _Client.from_env()
        resp = await client._stub.AppGetTags(req)
        return dict(resp.tags)

    async def stop(self, *, client: _Client | None = None) -> None:
        """Stop the App.

        Stopping an App terminates all of its running containers and sandboxes and prevents
        new inputs from being processed.

        **Examples:**

        ```python notest
        app = modal.App.lookup("my-app")
        app.stop()
        ```

        Args:
            client: Modal client to use for the RPC.
        """
        app_id = self._ensure_app_id("stop")
        req = api_pb2.AppStopRequest(app_id=app_id, source=api_pb2.APP_STOP_SOURCE_PYTHON_CLIENT)
        client = client or self._client or await _Client.from_env()
        await client._stub.AppStop(req)

    @classmethod
    def _get_container_app(cls) -> "_App | None":
        """Returns the `App` running inside a container.

        This will return `None` outside of a Modal container."""
        return cls._container_app

    @classmethod
    def _reset_container_app(cls):
        """Only used for tests."""
        cls._container_app = None

    async def _get_log_query_data(self) -> _LogQueryData:
        """Get the data needed to query logs for this app."""
        app_id = self._ensure_app_id("logs")
        client = self._client or await _Client.from_env()
        filters = LogsFilters()
        return _LogQueryData(client=client, app_id=app_id, filters=filters, source_object_id=app_id)

    @property
    def logs(self) -> _AppLogsManager:
        """Access logs for an `App`.

        Use [`fetch()`](#logsfetch)
        to read logs from a UTC time range, [`tail()`](#logstail)
        to read the most recent logs, and [`stream()`](#logsstream)
        to follow new logs as they arrive.

        See also:
            - [`modal app logs`](https://modal.com/docs/cli/latest/app#modal-app-logs):
                CLI access to logs for an App.
        """
        self._ensure_app_id("logs")

        return _AppLogsManager(self)

    @property
    def sandboxes(self) -> _AppSandboxesManager:
        """Namespace for the Sandboxes belonging to this App."""
        return _AppSandboxesManager(self)

    async def stats(self, *, since: datetime | None = None, until: datetime | None = None) -> AppStats:
        """Return aggregate Function, Server, and Sandbox statistics for this App.

        The default window is the most recent hour. Windows can span at most seven days,
        with a start in the past 30 days.

        App stats show total call counts, request counts, and the count of active and errored containers in
        the time window. The count of sandboxes that finished in the interval as well as the count
        that were still running as of the end of the window is also returned.

        The available stats and their definitions are subject to change and are provided
        on a best-effort basis. They may be delayed or incomplete.

        Args:
            since: The beginning of the time range, inclusive. If omitted, this defaults to an hour before `until`.
               Values without a timezone are interpeted as local time.
            until: The end of the time range, exclusive. If omitted, this defaults to current time.
                Values without a timezone are interpeted as local time.

        Examples:
            ```python notest
            stats = modal.App.lookup("my-app").stats()
            print(stats.functions.total.calls.failed)
            print(stats.functions["embed"].counts.containers.errors)
            ```
        """
        if not self._app_id:
            raise InvalidError("`app.stats` requires a running or stopped app.")
        until = (until or datetime.now(UTC)).astimezone(UTC)
        since = (since or until - timedelta(hours=1)).astimezone(UTC)
        if since >= until:
            raise InvalidError("`since` must be before `until`.")
        request = api_pb2.AppGetTimeRangeStatsRequest(app_id=self._app_id)
        request.since.FromDatetime(since)
        request.until.FromDatetime(until)
        client = self._client or await _Client.from_env()
        response = await client._stub.AppGetTimeRangeStats(request)
        return AppStats._from_proto(response)

    async def info(self, refresh: bool = False) -> AppInfo:
        """Return information for a modal `App`.

        The information returned includes the App's ID, member functions and servers,
        as well as basic lifecycle information, e.g. who created the app and when.

        Args:
            refresh: Whether to fetch the latest info. By default, false, so
                the info corresponds the App state at the time of the previous lookup.

        See also:
            - [`AppInfo`](https://modal.com/docs/sdk/py/latest/types#appinfo)

        Returns:
            `AppInfo` object.
        """
        if hasattr(self, "_info") and self._info and not refresh:
            return AppInfo(
                app_id=self._info.app_id,
                description=self._info.description,
                functions=self._info.functions,
                servers=self._info.servers,
                lifecycle=self._info.lifecycle,
            )
        app_id = self._ensure_app_id("info")
        request = api_pb2.AppGetInfoRequest(app_id=app_id)
        client = self._client or await _Client.from_env()
        resp = await client._stub.AppGetInfo(request)
        self._info = AppInfo._from_proto(resp.info, app_id)
        return self._info


AppSandboxesManager = synchronize_api(_AppSandboxesManager)
App = synchronize_api(_App)
