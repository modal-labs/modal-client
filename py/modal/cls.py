# Copyright Modal Labs 2022
import copy
import inspect
import sys
import typing
from collections.abc import Callable, Collection, Sequence
from pathlib import PurePosixPath
from typing import Any, TypeVar

from google.protobuf.message import Message

from modal_proto import api_pb2

from ._function_variants import _FunctionOptions, _make_function_variant
from ._functions import _Function
from ._load_context import LoadContext
from ._object import _Object, live_method
from ._partial_function import (
    _find_callables_for_obj,
    _find_partial_methods_for_user_cls,
    _PartialFunction,
    _PartialFunctionFlags,
)
from ._resolver import Resolver
from ._serialization import check_valid_cls_constructor_arg, pickle_allowed
from ._traceback import print_server_warnings
from ._type_manager import parameter_serde_registry
from ._utils.async_utils import synchronize_api, synchronizer
from ._utils.deprecation import (
    handle_deprecated_parameters,
)
from .client import _Client
from .cloud_bucket_mount import _CloudBucketMount
from .exception import ExecutionError, InvalidError, NotFoundError
from .retries import Retries
from .secret import _Secret
from .types import FunctionAutoscalerSettings
from .volume import _Volume

T = TypeVar("T")


if typing.TYPE_CHECKING:
    import modal.app


def _get_annotations(user_cls: type) -> dict[str, Any]:
    """Annotations of `user_cls` and its bases, without failing on unresolvable forward references."""
    annotations: dict[str, Any] = {}
    for klass in reversed(user_cls.__mro__):
        if sys.version_info >= (3, 14):
            import annotationlib

            # Evaluates resolvable annotations and returns ForwardRefs for the rest
            annotations.update(inspect.get_annotations(klass, format=annotationlib.Format.FORWARDREF))
        else:
            # Leaves string annotations unevaluated
            annotations.update(inspect.get_annotations(klass))
    return annotations


def _get_parameters(user_cls: type) -> dict[str, "_Parameter"]:
    """Effective modal.parameter() declarations of `user_cls` and its bases."""
    # Merge all attributes before filtering so a subclass attribute that is not a
    # parameter shadows a parameter of the same name on a base class
    attributes: dict[str, Any] = {}
    for klass in reversed(user_cls.__mro__):
        attributes.update(vars(klass))

    return {name: value for name, value in attributes.items() if is_parameter(value)}


def _use_annotation_parameters(user_cls: type) -> bool:
    has_parameters = bool(_get_parameters(user_cls))
    has_explicit_constructor = user_cls.__init__ != object.__init__
    return has_parameters and not has_explicit_constructor


def _get_class_constructor_signature(user_cls: type) -> inspect.Signature:
    if not _use_annotation_parameters(user_cls):
        return inspect.signature(user_cls)
    else:
        constructor_parameters = []
        for name, annotation_value in _get_annotations(user_cls).items():
            if hasattr(user_cls, name):
                parameter_spec = getattr(user_cls, name)
                if is_parameter(parameter_spec):
                    maybe_default = {}
                    if not isinstance(parameter_spec.default, _NO_DEFAULT):
                        maybe_default["default"] = parameter_spec.default

                    param = inspect.Parameter(
                        name=name,
                        annotation=annotation_value,
                        kind=inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        **maybe_default,
                    )
                    constructor_parameters.append(param)

        return inspect.Signature(constructor_parameters)


def _bind_instance_method(cls: "_Cls", service_function: _Function, method_name: str):
    """Binds an "instance service function" to a specific method using metadata for that method

    This "dummy" _Function gets no unique object_id and isn't backend-backed at all, since all
    it does it forward invocations to the underlying instance_service_function with the specified method
    """
    assert service_function._obj

    def hydrate_from_instance_service_function(new_function: _Function):
        assert service_function._is_hydrated
        assert cls._is_hydrated

        assert service_function._method_handle_metadata
        method_metadata = service_function._method_handle_metadata[method_name]
        new_function._hydrate(service_function.object_id, service_function.client, method_metadata)
        if not new_function._app_id:
            new_function._app_id = service_function._app_id
        if service_function._function_info is not None:
            new_function._function_info = copy.deepcopy(service_function._function_info)

    async def _load(fun: "_Function", resolver: Resolver, load_context: LoadContext, existing_object_id: str | None):
        # there is currently no actual loading logic executed to create each method on
        # the *parametrized* instance of a class - it uses the parameter-bound service-function
        # for the instance. This load method just makes sure to set all attributes after the
        # `service_function` has been loaded (it's in the `_deps`)
        hydrate_from_instance_service_function(fun)

    def _deps():
        unhydrated_deps = []
        # without this check, the common service_function will be reloaded by all methods
        # TODO(elias): Investigate if we can fix this multi-loader in the resolver - feels like a bug?
        if not cls._is_hydrated:
            unhydrated_deps.append(cls)
        if not service_function._is_hydrated:
            unhydrated_deps.append(service_function)
        return unhydrated_deps

    rep = f"Method({cls._name}.{method_name})"

    # Bound methods should *reference* their parent Cls's LoadContext
    # so that it can be modified in place on the parent and be reflected in the method
    fun = _Function._from_loader(
        _load,
        rep,
        deps=_deps,
        hydrate_lazily=True,
        name=f"{cls._name}.*",
        load_context_overrides=cls._load_context_overrides,
    )
    if service_function._is_hydrated:
        # Eager hydration (skip load) if the instance service function is already loaded
        hydrate_from_instance_service_function(fun)

    if cls._is_local():
        partial_function = cls._method_partials[method_name]
        from modal._utils.function_utils import FunctionSourceInfo

        fun._source_info = FunctionSourceInfo(
            # ugly - needed for .local()  TODO (elias): Clean up!
            partial_function.raw_f,
            user_cls=cls._user_cls,
            serialized=True,  # service_function.info.is_serialized(),
        )

    fun._obj = service_function._obj
    fun._is_method = True
    fun._app = service_function._app
    fun._spec = service_function._spec
    if service_function._function_info is not None:
        fun._function_info = copy.deepcopy(service_function._function_info)

    return fun


class _Obj:
    """An instance of a `Cls`, i.e. `Cls("foo", 42)` returns an `Obj`.

    All this class does is to return `Function` objects."""

    _cls: "_Cls"  # parent
    _functions: dict[str, _Function]
    _has_entered: bool
    _user_cls_instance: Any | None = None
    _args: tuple[Any, ...]
    _kwargs: dict[str, Any]

    _instance_service_function: _Function | None = None  # this gets set lazily
    _options: _FunctionOptions | None

    def __init__(
        self,
        cls: "_Cls",
        user_cls: type | None,  # this would be None in case of lookups
        options: _FunctionOptions | None,
        args,
        kwargs,
    ):
        if pickle_allowed():
            # Without the setting, parameters may be sent pickled, so check that they can be.
            # With it, parameters are only sent proto-encoded and are validated against the schema when bound.
            for i, arg in enumerate(args):
                check_valid_cls_constructor_arg(i + 1, arg)
            for key, kwarg in kwargs.items():
                check_valid_cls_constructor_arg(key, kwarg)
        self._cls = cls

        # Used for construction local object lazily
        self._has_entered = False
        self._user_cls = user_cls

        # used for lazy construction in case of explicit constructors
        self._args = args
        self._kwargs = kwargs
        self._options = options

    def _cached_service_function(self) -> _Function:
        # Returns a service function for this _Obj, serving all its methods
        # In case of methods without parameters or options, this is simply proxying to the class service function
        if not self._cls._is_hydrated and not self._cls._is_local():
            raise ExecutionError("Class is not hydrated - this is probably a bug in the Modal client. Contact support")

        if not self._instance_service_function:
            parent = self._cls._get_class_service_function()

            parameter_schema = None
            if parent._class_parameter_info is None:
                parameter_format = api_pb2.ClassParameterInfo.PARAM_SERIALIZATION_FORMAT_UNSPECIFIED
            else:
                parameter_format = parent._class_parameter_info.format
                if parameter_format == api_pb2.ClassParameterInfo.PARAM_SERIALIZATION_FORMAT_PROTO:
                    parameter_schema = parent._class_parameter_info.schema
                    if self._args:
                        raise InvalidError(
                            "Can't use positional arguments with modal.parameter-based synthetic constructors.\n"
                            "Use (<parameter_name>=value) keyword arguments when constructing classes instead."
                        )

            instance_uses_function_variant = (
                # Cls uses explicit modal.parameter() annotations for parameterization. A proto format with
                # an empty schema means the class has no parameters, so instances without options use the base
                # function, like un-parameterized classes using the pickle format.
                (
                    parameter_format == api_pb2.ClassParameterInfo.PARAM_SERIALIZATION_FORMAT_PROTO
                    and bool(parameter_schema)
                )
                # This is an un-parameterized class *or* it uses an "old-style" custom constructor.
                # A Cls with a custom constructor will use the base_function_id for the instance
                # with all *default* parameter values, whereas new style classes with an explicit schema
                # will always use a function variant even when parameters are left at their defaults.
                # Custom constructors were deprecated pre-1.0 and will eventually be removed.
                or (self._args or self._kwargs)
                # Cls uses dynamic configuration so it is a variant regardless of parameterization
                or (self._options != _FunctionOptions())
            )

            if instance_uses_function_variant:
                fun = _make_function_variant(
                    parent,
                    self._options,
                    parameter_schema,
                    self._args,
                    self._kwargs,
                )
                fun._obj = self
            else:
                # Make a loadable version of the class service function, skipping FunctionBindParams
                async def _load(
                    function: _Function,
                    resolver: Resolver,
                    load_context: LoadContext,
                    existing_object_id: str | None,
                ):
                    if not parent._is_hydrated:
                        await parent.hydrate(load_context.client)

                    assert parent._is_hydrated

                    function._hydrate_from_other(parent)
                    if parent._function_info is not None:
                        function._function_info = copy.deepcopy(parent._function_info)

                fun = _Function._from_loader(
                    _load,
                    rep="Function()",
                    hydrate_lazily=True,
                    load_context_overrides=parent._load_context_overrides,
                )
                fun._obj = self
                fun._source_info = parent._source_info
                fun._spec = parent._spec
                if parent._function_info is not None:
                    fun._function_info = copy.deepcopy(parent._function_info)

            self._instance_service_function = fun

        return self._instance_service_function

    def _get_parameter_values(self) -> dict[str, Any]:
        # binds args and kwargs according to the class constructor signature
        # (implicit by parameters or explicit)
        # can only be called where the local definition exists
        sig = _get_class_constructor_signature(self._user_cls)
        bound_vars = sig.bind(*self._args, **self._kwargs)
        bound_vars.apply_defaults()
        return bound_vars.arguments

    def _new_user_cls_instance(self):
        if not _use_annotation_parameters(self._user_cls):
            # TODO(elias): deprecate this code path eventually
            user_cls_instance = self._user_cls(*self._args, **self._kwargs)
        else:
            # ignore constructor (assumes there is no custom constructor,
            # which is guaranteed by _use_annotation_parameters)
            # set the attributes on the class corresponding to annotations
            # with = parameter() specifications
            param_values = self._get_parameter_values()
            user_cls_instance = self._user_cls.__new__(self._user_cls)  # new instance without running __init__
            user_cls_instance.__dict__.update(param_values)

        # TODO: always use Obj instances instead of making modifications to user cls
        # TODO: OR (if simpler for now) replace all the PartialFunctions on the user cls
        #   with getattr(self, method_name)

        # user cls instances are only created locally, so we have all partial functions available
        instance_methods = {}
        for method_name in _find_partial_methods_for_user_cls(self._user_cls, _PartialFunctionFlags.interface_flags()):
            instance_methods[method_name] = getattr(self, method_name)

        user_cls_instance._modal_functions = instance_methods
        return user_cls_instance

    async def update_autoscaler(
        self,
        *,
        min_containers: int | None = None,
        max_containers: int | None = None,
        scaledown_window: int | None = None,
        buffer_containers: int | None = None,
    ) -> FunctionAutoscalerSettings:
        """Override the current autoscaler behavior for this Cls instance.

        Unspecified parameters will retain their current value, i.e. either the static value
        from the function decorator, or an override value from a previous call to this method.

        Subsequent deployments of the App containing this Cls will reset the autoscaler back to
        its static configuration.

        Note: When calling this method on a Cls that is defined locally, static type checkers will
        issue an error, because the object will appear to have the user-defined type.

        Args:
            min_containers: Minimum containers to keep warm; omit to leave unchanged.
            max_containers: Maximum concurrent containers; omit to leave unchanged.
            scaledown_window: Seconds of recent demand considered when deciding whether to scale down containers;
                omit to leave unchanged.
            buffer_containers: Extra idle containers under load; omit to leave unchanged.

        Returns:
            An `FunctionAutoscalerSettings` dataclass which contains the current autoscaler settings
            of this Cls instance after the call.

        Examples:
            ```python notest
            Model = modal.Cls.from_name("my-app", "Model")
            model = Model()  # This method is called on an *instance* of the class

            # Always have at least 2 containers running, with an extra buffer when the Function is active
            model.update_autoscaler(min_containers=2, buffer_containers=1)

            # Limit this Function to avoid spinning up more than 5 containers
            f.update_autoscaler(max_containers=5)
            ```

        """
        if not self._cls._is_hydrated and not self._cls._is_local():
            await self._cls.hydrate()

        return await self._cached_service_function().update_autoscaler(
            min_containers=min_containers,
            max_containers=max_containers,
            scaledown_window=scaledown_window,
            buffer_containers=buffer_containers,
        )

    def _cached_user_cls_instance(self):
        """Get or construct the local object

        Used for .local() calls and getting attributes of classes"""
        if not self._user_cls_instance:
            self._user_cls_instance = self._new_user_cls_instance()  # Instantiate object

        return self._user_cls_instance

    def _enter(self):
        assert self._user_cls
        if not self._has_entered:
            user_cls_instance = self._cached_user_cls_instance()
            if hasattr(user_cls_instance, "__enter__"):
                user_cls_instance.__enter__()

            for method_flag in (
                _PartialFunctionFlags.ENTER_PRE_SNAPSHOT,
                _PartialFunctionFlags.ENTER_POST_SNAPSHOT,
            ):
                for enter_method in _find_callables_for_obj(user_cls_instance, method_flag).values():
                    enter_method()

            self._has_entered = True

    @property
    def _entered(self) -> bool:
        # needed because _aenter is nowrap
        return self._has_entered

    @_entered.setter
    def _entered(self, val: bool):
        self._has_entered = val

    @synchronizer.nowrap
    async def _aenter(self):
        if not self._entered:  # use the property to get at the impl class
            user_cls_instance = self._cached_user_cls_instance()
            if hasattr(user_cls_instance, "__aenter__"):
                await user_cls_instance.__aenter__()
            elif hasattr(user_cls_instance, "__enter__"):
                user_cls_instance.__enter__()
        self._has_entered = True

    def __getattr__(self, k):
        # This is a bit messy and branchy because:
        # * Support .remote() on both hydrated (local or remote classes) or unhydrated classes (remote classes only)
        # * Support .local() on both hydrated and unhydrated classes (assuming local access to code)
        # * Support attribute access (when local cls is available)

        # The returned _Function objects need to be lazily loaded (including loading the Cls and/or service function)
        # since we can't assume the class is already loaded when this gets called, e.g.
        # CLs.from_name(...)().my_func.remote().

        def _get_maybe_method() -> "_Function | None":
            """Gets _Function object for method - either for a local or a hydrated remote class

            * If class is neither local or hydrated - raise exception (should never happen)
            * If attribute isn't a method - return None
            """
            if self._cls._is_local():
                if k not in self._cls._method_partials:
                    return None
            elif self._cls._is_hydrated:
                if k not in self._cls._method_metadata:
                    return None
            else:
                raise ExecutionError(
                    "Class is neither hydrated or local - this is probably a bug in the Modal client. Contact support"
                )

            return _bind_instance_method(self._cls, self._cached_service_function(), k)

        if self._cls._is_hydrated or self._cls._is_local():
            # Class is hydrated or local so we know which methods exist
            if maybe_method := _get_maybe_method():
                return maybe_method
            elif self._cls._is_local():
                # We have the local definition, and the attribute isn't a method
                # so we instantiate if we don't have an instance, and try to get the attribute
                user_cls_instance = self._cached_user_cls_instance()
                return getattr(user_cls_instance, k)
            else:
                # This is the case for a *hydrated* class without the local definition, i.e. a lookup
                # where the attribute isn't a registered method of the class
                raise NotFoundError(
                    f"Class has no method `{k}` and attributes (or undecorated methods) can't be accessed for"
                    f" remote classes (`Cls.from_name` instances)"
                )

        # Not hydrated Cls, and we don't have the class - typically a Cls.from_name that
        # has not yet been loaded. So use a special loader that loads it lazily:
        async def method_loader(fun, resolver: Resolver, load_context: LoadContext, existing_object_id):
            method_function = _get_maybe_method()
            if method_function is None:
                raise NotFoundError(
                    f"Class has no method {k}, and attributes can't be accessed for `Cls.from_name` instances"
                )
            await resolver.load(method_function, load_context)  # get the appropriate method handle (lazy)
            fun._hydrate_from_other(method_function)
            fun._app_id = method_function._app_id
            if method_function._function_info is not None:
                fun._function_info = copy.deepcopy(method_function._function_info)

        # The reason we don't *always* use this lazy loader is because it precludes attribute access
        # on local classes.
        return _Function._from_loader(
            method_loader,
            rep=f"Method({self._cls._name}.{k})",
            deps=lambda: [self._cls],
            hydrate_lazily=True,
            name=f"{self._cls._name}.*",
            load_context_overrides=self._cls._load_context_overrides,
        )


Obj = synchronize_api(_Obj)


class _Cls(_Object, type_prefixes=("cs",)):
    """
    Cls adds method pooling and [lifecycle hook](https://modal.com/docs/guide/lifecycle-functions) behavior
    to [modal.Function](https://modal.com/docs/sdk/py/latest/Function).

    Generally, you will not construct a Cls directly.
    Instead, use the [`@app.cls()`](https://modal.com/docs/sdk/py/latest/App#cls) decorator on the App object.
    """

    _class_service_function: _Function | None  # The _Function (read "service") serving *all* methods of the class
    _options: _FunctionOptions

    _app: "modal.app._App | None" = None  # not set for lookups
    _name: str | None
    # Only set for hydrated classes:
    _method_metadata: dict[str, api_pb2.FunctionHandleMetadata] | None = None

    # These are only set where source is locally available:
    # TODO: wrap these in a single optional/property for consistency
    _user_cls: type | None = None
    _method_partials: dict[str, _PartialFunction] | None = None
    _callables: dict[str, Callable[..., Any]]

    def _initialize_from_empty(self):
        self._user_cls = None
        self._class_service_function = None
        self._options = _FunctionOptions()
        self._callables = {}
        self._name = None

    def _initialize_from_other(self, other: "_Cls"):
        super()._initialize_from_other(other)
        self._app = other._app
        self._user_cls = other._user_cls
        self._class_service_function = other._class_service_function
        self._method_partials = other._method_partials
        self._options = other._options
        self._callables = other._callables
        self._name = other._name
        self._method_metadata = other._method_metadata
        self._load_context_overrides = other._load_context_overrides

    def _get_partial_functions(self) -> dict[str, _PartialFunction]:
        if not self._user_cls:
            raise AttributeError("You can only get the partial functions of a local Cls instance")
        return _find_partial_methods_for_user_cls(self._user_cls, _PartialFunctionFlags.all())

    def _get_app(self) -> "modal.app._App":
        assert self._app is not None
        return self._app

    def _get_user_cls(self) -> type:
        assert self._user_cls is not None
        return self._user_cls

    def _get_name(self) -> str:
        assert self._name is not None
        return self._name

    def _get_class_service_function(self) -> _Function:
        assert self._class_service_function is not None
        return self._class_service_function

    def _get_method_names(self) -> Collection[str]:
        # returns method names for a *local* class only for now (used by cli)
        return self._method_partials.keys()

    def _apply_dynamic_config(self: "_Cls", new_options: _FunctionOptions, method_name: str) -> "_Cls":
        """Clone the parent Cls and add updated _FunctionOptions from builder-pattern configuration."""
        combined_options = self._options.merge_options(new_options)

        async def _load_from_base(new_cls, resolver, load_context, existing_object_id):
            if not self._is_hydrated:
                await resolver.load(self, load_context)

            new_cls._initialize_from_other(self)
            new_cls._options = combined_options

        new_cls = _Cls._from_loader(
            _load_from_base,
            rep=f"{self._name}.{method_name}(...)",
            skip_reload=True,
            deps=lambda: [],
            load_context_overrides=self._load_context_overrides,
            hydrate_lazily=True,
        )
        new_cls._initialize_from_other(self)
        new_cls._options = combined_options
        return new_cls

    @live_method
    async def _experimental_get_flash_urls(self) -> list[str] | None:
        """URL of the flash service for the class."""
        return await self._get_class_service_function()._experimental_get_flash_urls()

    def _hydrate_metadata(self, metadata: Message):
        assert isinstance(metadata, api_pb2.ClassHandleMetadata)
        class_service_function = self._get_class_service_function()
        assert class_service_function._is_hydrated

        if class_service_function._method_handle_metadata and len(class_service_function._method_handle_metadata):
            # If we have the metadata on the class service function
            # This should be the case for any loaded class (remote or local) as of v0.67
            method_metadata = class_service_function._method_handle_metadata
        else:
            # Method metadata stored on the backend Cls object - pre 0.67 lookups
            # Can be removed when v0.67 is least supported version (all metadata is on the function)
            method_metadata = {}
            for method in metadata.methods:
                method_metadata[method.function_name] = method.function_handle_metadata
        self._method_metadata = method_metadata

    @staticmethod
    def _validate_construction_mechanism(user_cls):
        """mdmd:hidden"""
        params = _get_parameters(user_cls)
        # This also rejects constructors inherited from a base class
        if user_cls.__init__ != object.__init__:
            raise InvalidError(
                f"""
Modal class {user_cls.__name__} cannot have a custom constructor (__init__) method.

Use @modal.enter() for initialization logic, and parameterize classes with
dataclass-style modal.parameter() declarations, e.g.:

class {user_cls.__name__}:
    model_name: str = modal.parameter()

More information on class parameterization can be found here: https://modal.com/docs/guide/parametrized-functions
"""
            )
        annotations = _get_annotations(user_cls)
        missing_annotations = params.keys() - annotations.keys()
        if missing_annotations:
            raise InvalidError("All modal.parameter() specifications need to be type-annotated")

        annotated_params = {k: t for k, t in annotations.items() if k in params}
        for k, t in annotated_params.items():
            try:
                parameter_serde_registry.validate_parameter_type(t)
            except TypeError as exc:
                raise InvalidError(f"Class parameter '{k}': {exc}")

    @staticmethod
    def _from_local(user_cls, app: "modal.app._App", class_service_function: _Function) -> "_Cls":
        """mdmd:hidden"""
        # validate signature
        _Cls._validate_construction_mechanism(user_cls)

        lifecycle_method_partials = _find_partial_methods_for_user_cls(
            user_cls, ~_PartialFunctionFlags.interface_flags()
        )

        method_partials = _find_partial_methods_for_user_cls(user_cls, _PartialFunctionFlags.interface_flags())

        # Get all callables
        callables: dict[str, Callable] = {
            k: pf.raw_f
            for k, pf in _find_partial_methods_for_user_cls(user_cls, _PartialFunctionFlags.all()).items()
            if pf.raw_f is not None  # Should be true for _find_partial_methods output, but hard to annotate
        }

        def _deps() -> list[_Function]:
            return [class_service_function]

        async def _load(self: "_Cls", resolver: Resolver, load_context: LoadContext, existing_object_id: str | None):
            req = api_pb2.ClassCreateRequest(
                app_id=load_context.app_id, existing_class_id=existing_object_id, only_class_function=True
            )
            resp = await load_context.client._stub.ClassCreate(req)
            self._hydrate(resp.class_id, load_context.client, resp.handle_metadata)

        rep = f"Cls({user_cls.__name__})"
        # Pass a *reference* to the App's LoadContext - this is important since the App is
        # the only way to infer a LoadContext for an `@app.cls`, and the App doesn't
        # get its client until *after* the Cls is created.
        cls: _Cls = _Cls._from_loader(_load, rep, deps=_deps, load_context_overrides=app._root_load_context)
        cls._app = app
        cls._user_cls = user_cls
        cls._class_service_function = class_service_function
        cls._method_partials = method_partials
        cls._callables = callables
        cls._name = user_cls.__name__
        return cls

    @classmethod
    def from_name(
        cls: type["_Cls"],
        app_name: str,
        name: str,
        *,
        version: int | None = None,
        environment_name: str | None = None,
        client: "_Client | None" = None,
    ) -> "_Cls":
        """Reference a Cls from a deployed App by its name.

        This is a lazy method that defers hydrating the local
        object with metadata from Modal servers until the first
        time it is actually used.

        Args:
            app_name: Name of the deployed App that defines this class.
            name: Object tag of the Cls within that App.
            environment_name: Workspace environment for the lookup; defaults to the active environment.
            client: Optional Modal client; defaults to the process client.

        Returns:
            A ``Cls`` reference that hydrates on first use.

        Examples:
            ```python
            Model = modal.Cls.from_name("other-app", "Model")
            ```

            The `version` parameter constructs a version-pinned Cls:

            ```python
            Modelv3 = modal.Cls.from_name("other-app", "Model", version=3)
            ```
        """

        async def _load_remote(
            self: _Cls, resolver: Resolver, load_context: LoadContext, existing_object_id: str | None
        ):
            request = api_pb2.ClassGetRequest(
                app_name=app_name,
                object_tag=name,
                environment_name=load_context.environment_name,
                only_class_function=True,
            )
            try:
                response = await load_context.client._stub.ClassGet(request)
            except NotFoundError as exc:
                env_context = (
                    f" (in the '{load_context.environment_name}' environment)" if load_context.environment_name else ""
                )
                raise NotFoundError(
                    f"Lookup failed for Cls '{name}' from the '{app_name}' app{env_context}: {exc}."
                ) from None

            print_server_warnings(response.server_warnings)
            await resolver.load(self._class_service_function, load_context)
            self._hydrate(response.class_id, load_context.client, response.handle_metadata)

        environment_rep = f", environment_name={environment_name!r}" if environment_name else ""
        rep = f"Cls.from_name({app_name!r}, {name!r}{environment_rep})"

        load_context_overrides = LoadContext(client=client, environment_name=environment_name)
        cls = cls._from_loader(
            _load_remote,
            rep,
            skip_reload=True,
            hydrate_lazily=True,
            load_context_overrides=load_context_overrides,
        )

        class_service_name = f"{name}.*"  # special name of the base service function for the class
        cls._class_service_function = _Function._from_name(
            app_name,
            class_service_name,
            load_context_overrides=load_context_overrides,
            version=version,
        )
        cls._name = name
        return cls

    @handle_deprecated_parameters
    def with_options(
        self: "_Cls",
        *,
        cpu: float | tuple[float, float] | None = None,
        memory: int | tuple[int, int] | None = None,
        gpu: str | None = None,
        env: dict[str, str | None] | None = None,
        secrets: Collection[_Secret] | None = None,
        volumes: dict[str | PurePosixPath, _Volume | _CloudBucketMount] = {},
        retries: int | Retries | None = None,
        max_containers: int | None = None,
        buffer_containers: int | None = None,
        scaledown_window: int | None = None,
        timeout: int | None = None,
        region: str | Sequence[str] | None = None,
        cloud: str | None = None,
        routing_region: str | None = None,
    ) -> "_Cls":
        """Override the static Cls configuration with invocation-specific values.

        This method will return a new variant of the Cls that will autoscale independently of the
        base configuration.

        Note that options cannot be "unset" with this method (i.e., if a GPU is configured in the
        `@app.cls()` decorator, passing `gpu=None` here will not create a CPU-only instance).

        Container arguments (``volumes`` and ``secrets``) from later calls replace earlier values; they are not merged.

        Args:
            cpu: CPU cores for instances created from this Cls (see ``@app.function`` / ``@app.cls`` resource options).
            memory: Memory in MiB, or min/max pair, for those instances.
            gpu: GPU type string, for example ``A100``.
            env: Environment variables merged into a temporary secret for this configuration.
            secrets: Additional secrets attached to the service function.
            volumes: Volume and cloud-bucket mounts (paths to ``Volume`` or ``CloudBucketMount``).
            retries: Retry policy or count for invocations.
            max_containers: Cap on concurrently running containers for this Cls configuration.
            buffer_containers: Extra idle containers kept warm while the Function is active.
            scaledown_window: Seconds of recent demand considered when deciding whether to scale down containers.
            timeout: Function timeout in seconds.
            region: One region or a list of regions to schedule on.
            cloud: Cloud provider (for example ``aws``, ``gcp``, ``oci``, or ``auto``).
            routing_region: Region that inputs and outputs are routed through for this Cls.

        Returns:
            A new ``Cls`` with the merged options.

        Examples:
            You can use this method after looking up the Cls from a deployed App or if you have a
            direct reference to a Cls from another Function or local entrypoint on its App:

            ```python notest
            Model = modal.Cls.from_name("my_app", "Model")
            ModelUsingGPU = Model.with_options(gpu="A100")
            ModelUsingGPU().generate.remote(input_prompt)  # Run with an A100 GPU
            ```

            The method can be called multiple times to "stack" updates:

            ```python notest
            Model.with_options(gpu="A100").with_options(scaledown_window=300)  # Use an A100 with slow scaledown
            ```
        """
        options = _FunctionOptions.new(
            cpu=cpu,
            memory=memory,
            gpu=gpu,
            env=env,
            secrets=secrets,
            volumes=volumes,
            retries=retries,
            max_containers=max_containers,
            buffer_containers=buffer_containers,
            scaledown_window=scaledown_window,
            timeout=timeout,
            region=region,
            cloud=cloud,
            routing_region=routing_region,
        )

        return self._apply_dynamic_config(options, "with_options")

    def with_concurrency(self: "_Cls", *, max_inputs: int, target_inputs: int | None = None) -> "_Cls":
        """Override the static Cls configuration with invocation-specific input concurrency settings.

        Args:
            max_inputs: Maximum number of inputs processed concurrently per container.
            target_inputs: Optional target concurrency; see ``@app.cls`` / Function concurrency docs.

        Returns:
            A new ``Cls`` with the merged concurrency settings.

        Examples:
            ```python notest
            Model = modal.Cls.from_name("my_app", "Model")
            ModelUsingGPU = Model.with_options(gpu="A100").with_concurrency(max_inputs=100)
            ModelUsingGPU().generate.remote(42)  # will run on an A100 GPU with input concurrency enabled
            ```
        """
        options = _FunctionOptions.new(max_concurrent_inputs=max_inputs, target_concurrent_inputs=target_inputs)
        return self._apply_dynamic_config(options, "with_concurrency")

    def with_batching(self: "_Cls", *, max_batch_size: int, wait_ms: int) -> "_Cls":
        """Override the static Cls configuration with invocation-specific dynamic batching settings.

        Args:
            max_batch_size: Maximum batch size for dynamic batching.
            wait_ms: Maximum time to wait to fill a batch, in milliseconds.

        Returns:
            A new ``Cls`` with the merged batching settings.

        Examples:
            ```python notest
            Model = modal.Cls.from_name("my_app", "Model")
            ModelUsingGPU = Model.with_options(gpu="A100").with_batching(max_batch_size=100, wait_ms=1000)
            ModelUsingGPU().generate.remote(42)  # A100 with dynamic batching
            ```
        """
        options = _FunctionOptions.new(batch_max_size=max_batch_size, batch_wait_ms=wait_ms)
        return self._apply_dynamic_config(options, "with_batching")

    @synchronizer.no_input_translation
    def __call__(self, *args, **kwargs) -> _Obj:
        """Construct a parameterized class instance (``Obj``) for remote or local use.

        Args:
            *args: Positional arguments passed to your class constructor or ``modal.parameter`` bindings.
            **kwargs: Keyword arguments for the constructor or parameters.

        Returns:
            An ``Obj`` bound to this ``Cls`` and the given arguments.
        """
        return _Obj(
            self,
            self._user_cls,
            self._options,
            args,
            kwargs,
        )

    def __getattr__(self, k):
        if self._user_cls is not None:
            # local class, we can check if there are static attributes and let the user access them
            # except if they are PartialFunction (i.e. methods)
            v = getattr(self._user_cls, k)
            if not isinstance(v, modal.partial_function.PartialFunction):
                return v

        # We create a synthetic dummy Function that is guaranteed to raise an AttributeError when
        # a user tries to use any of its "live methods" - this lets us raise exceptions for users
        # only if they try to access methods on a Cls as if they were methods on the instance.
        async def error_loader(
            fun: _Function, resolver: Resolver, load_context: LoadContext, existing_object_id: str | None
        ):
            raise AttributeError(
                "You can't access methods on a Cls directly - Did you forget to instantiate the class first?\n"
                "e.g. instead of MyClass.method.remote(), do MyClass().method.remote()"
            )

        return _Function._from_loader(
            error_loader,
            rep=f"UnboundMethod({self._name}.{k})",
            deps=lambda: [],
            hydrate_lazily=True,
            load_context_overrides=self._load_context_overrides,
        )

    def _is_local(self) -> bool:
        return self._user_cls is not None


Cls = synchronize_api(_Cls)


@synchronize_api
async def _get_constructor_args(cls: _Cls) -> typing.Sequence[api_pb2.ClassParameterSpec]:
    # for internal use only - defined separately to not clutter Cls namespace
    await cls.hydrate()
    service_function = cls._get_class_service_function()
    metadata = service_function._metadata
    assert metadata
    if metadata.class_parameter_info.format != metadata.class_parameter_info.PARAM_SERIALIZATION_FORMAT_PROTO:
        raise InvalidError("Can only get constructor args for strictly parameterized classes")
    return metadata.class_parameter_info.schema


@synchronize_api
async def _get_method_schemas(cls: _Cls) -> dict[str, api_pb2.FunctionSchema]:
    # for internal use only - defined separately to not clutter Cls namespace
    await cls.hydrate()
    assert cls._method_metadata
    return {
        method_name: method_metadata.function_schema for method_name, method_metadata in cls._method_metadata.items()
    }


class _NO_DEFAULT:
    def __repr__(self):
        return "modal.cls._NO_DEFAULT()"


_no_default = _NO_DEFAULT()


class _Parameter:
    default: Any
    init: bool

    def __init__(self, default: Any, init: bool):
        self.default = default
        self.init = init

    def __get__(self, obj, obj_type=None) -> Any:
        if obj:
            if self.default is _no_default:
                raise AttributeError("field has no default value and no specified value")
            return self.default
        return self


def is_parameter(p: Any) -> bool:
    return isinstance(p, _Parameter) and p.init


def parameter(*, default: Any = _no_default, init: bool = True) -> Any:
    """Used to specify options for modal.cls parameters, similar to dataclass.field for dataclasses
    ```python
    class A:
        a: str = modal.parameter()

    ```

    If `init=False` is specified, the field is not considered a parameter for the
    Modal class and not used in the synthesized constructor. This can be used to
    optionally annotate the type of a field that's used internally, for example values
    being set by @enter lifecycle methods, without breaking type checkers, but it has
    no runtime effect on the class.
    """
    # has to return Any to be assignable to any annotation (https://github.com/microsoft/pyright/issues/5102)
    return _Parameter(default=default, init=init)
