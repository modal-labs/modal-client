# Copyright Modal Labs 2022
r"""Modal client configuration.

Configuration values are read from the active profile in `.modal.toml`. Each
setting can be overridden by an environment variable named `MODAL_<SETTING>`.

Client processes can authenticate in four ways:

1. Modal API tokens use `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`. The
   `modal token set` command stores these values in `.modal.toml`.
2. An access token uses `MODAL_ACCESS_TOKEN`. The client sends it
   as-is and does not renew it.
3. A workload with an OIDC identity token uses `MODAL_OIDC_TOKEN_FILE`, the
   path of a file holding the token, and `MODAL_OIDC_TRUST_ID`, the OIDC trust
   that accepts it. The client exchanges the token for a short-lived access token
   and renews it before it expires.
4. Third-party OAuth integrations typically inject `MODAL_OAUTH_REFRESH_TOKEN`,
   `MODAL_OAUTH_CLIENT_ID`, and `MODAL_OAUTH_JWT_KEY` (an unencrypted RSA private
   key in PEM) into the process.

These authentication methods cannot be combined, and all values for the
selected method must be provided.

.modal.toml
---------------

The `.modal.toml` file is generally stored in your home directory.
It should look like this::

```toml
[default]
token_id = "ak-12345..."
token_secret = "as-12345..."
```

You can create this file manually, or you can run the `modal token set ...`
command (see below).

Setting tokens using the CLI
----------------------------

You can set a token by running the command::

```
modal token set \
  --token-id <token id> \
  --token-secret <token secret>
```

This will write the token id and secret to `.modal.toml`.

If the token id or secret is provided as the string `-` (a single dash),
then it will be read in a secret way from stdin instead.

Other configuration options
---------------------------

Other possible configuration options are:

* `loglevel` (in the .toml file) / `MODAL_LOGLEVEL` (as an env var).
  Defaults to `WARNING`. Set this to `DEBUG` to see internal messages.
* `logs_timeout` (in the .toml file) / `MODAL_LOGS_TIMEOUT` (as an env var).
  Defaults to 10.
  Number of seconds to wait for logs to drain when closing the session,
  before giving up.
* `max_throttle_wait` (in the .toml file) / `MODAL_MAX_THROTTLE_WAIT` (as an env var).
  Defaults to None (no limit).
  Maximum number of seconds to wait when requests are being throttled (i.e., due
  to rate limiting or other cases that can normally be resolved through backoff).
* `force_build` (in the .toml file) / `MODAL_FORCE_BUILD` (as an env var).
  Defaults to False.
  When set, ignores the Image cache and builds all Image layers. Note that this
  will break the cache for all images based on the rebuilt layers, so other images
  may rebuild on subsequent runs / deploys even if the config is reverted.
* `ignore_cache` (in the .toml file) / `MODAL_IGNORE_CACHE` (as an env var).
  Defaults to False.
  When set, ignores the Image cache and builds all Image layers. Unlike `force_build`,
  this will not overwrite the cache for other images that have the same recipe.
  Subsequent runs that do not use this option will pull the *previous* Image from
  the cache, if one exists. It can be useful for testing an App's robustness to
  Image rebuilds without clobbering Images used by other Apps.
* `traceback` (in the .toml file) / `MODAL_TRACEBACK` (as an env var).
  Defaults to False. Enables printing full tracebacks on unexpected CLI
  errors, which can be useful for debugging client issues.
* `log_pattern` (in the .toml file) / `MODAL_LOG_PATTERN` (as an env var).
  Defaults to `"[modal-client] %(asctime)s %(message)s"`
  The log formatting pattern that will be used by the modal client itself.
  See https://docs.python.org/3/library/logging.html#logrecord-attributes for available
  log attributes.
* `dev_suffix` (in the .toml file) / `MODAL_DEV_SUFFIX` (as an env var).
  Overrides the default `-dev` suffix added to URLs generated for Web Functions
  when the App is ephemeral (i.e., created via `modal serve`). Must be a short
  alphanumeric string.
* `allow_pickle` (in the .toml file) / `MODAL_ALLOW_PICKLE` (as an env var).
  Defaults to True. When False, calls made from this process (`.remote()`, `.spawn()`,
  `.map()` and related methods) send their arguments without pickle, and raise
  an error if the target Function can't accept inputs without pickle. Results
  and exceptions returned by those calls are never unpickled: a pickled result
  raises an error, and a remote exception is raised as a `modal.exception.FunctionCallError`
  with its repr and traceback. `modal.Dict` and `modal.Queue` operations that
  return stored keys or values (e.g. `Dict.get`, `Dict.keys`, `Queue.get`) raise an
  error, since those are always pickled. Operations that only store or look up
  keys and values (e.g. `Dict.put`, `Dict.contains`, `Queue.put`) still work.
* `sandbox_explicit_resume` (in the .toml file) / `MODAL_SANDBOX_EXPLICIT_RESUME` (as an env var).
  Defaults to False. When True, an operation that needs a running session raises
  `SandboxPaused` on a paused persistent Sandbox, which then has to be resumed explicitly.
  When False, the Sandbox resumes on its own.

TLS certificate trust
---------------------

The Python SDK and CLI use the bundled certifi roots for Modal API and HTTPS
data transfer requests. If your network uses a TLS-inspecting proxy, set one
or both of these environment variables before starting the SDK or CLI:

* `MODAL_EXTRA_CA_CERT_FILE`: path to a PEM file containing one or more
  additional CA certificates.
* `MODAL_EXTRA_CA_CERT_DIR`: path to a directory of PEM CA certificates
  indexed by OpenSSL subject hash (run `openssl rehash /path/to/certs`).

You can also set `extra_ca_cert_file` and `extra_ca_cert_dir` in your
`.modal.toml` profile. Environment variables take precedence. These settings
add to the bundled certifi roots.

Meta-configuration
------------------

Some "meta-options" are set using environment variables only:

* `MODAL_CONFIG_PATH` lets you override the location of the .toml file,
  by default `~/.modal.toml`.
* `MODAL_PROFILE` lets you use multiple sections in the .toml file
  and switch between them. It defaults to "default".
"""

import locale
import logging
import os
import re
import stat
import sys
import tomllib
import typing
import warnings
from collections.abc import Callable, Mapping
from typing import Any

from google.protobuf.empty_pb2 import Empty

from modal_proto import api_pb2

from ._utils import toml_utils
from ._utils.deprecation import deprecation_warning
from ._utils.logger import configure_logger
from .exception import AuthError, InvalidError, NotFoundError

# By default, try api.modal.com and fail over to api.modal2.com
DEFAULT_SERVER_URL = "https://api.modal.com,https://api.modal2.com"
DEFAULT_STREAMS_URL = "https://modal-labs-streams--streams-service-proxy-direct.us-east.modal.direct"
DEFAULT_KVQ_URL = "https://modal-labs-streams--kvq-service-proxy-direct.us-east.modal.direct"
DEFAULT_KVQ_US_WEST_URL = "https://modal-labs-streams--kvq-service-us-west-proxy-direct.us-west.modal.direct"
DEFAULT_WORKFLOWS_URL = "https://modal-labs-streams--workflows-service-api-direct.us-east.modal.direct"
DEFAULT_DATABASES_URL = "https://modal-labs-streams--modal-db-db-proxy-direct.us-east.modal.direct"
DEFAULT_DATABASES_US_WEST_URL = "https://modal-labs-streams--modal-db-us-west-db-proxy-direct.us-west.modal.direct"


# Locate config file and read it

user_config_path: str = os.environ.get("MODAL_CONFIG_PATH") or os.path.expanduser("~/.modal.toml")


def _is_remote() -> bool:
    # We want to prevent read/write on a modal config file in the container
    # environment because that doesn't make sense and might cause weird behavior.
    return os.environ.get("MODAL_IS_REMOTE") == "1"


def _agent_environment() -> str | None:
    """Detect if the current process is running inside an AI agent harness.

    Returns the agent name if detected, or None otherwise.

    Checks tool-specific environment variables used by known agent harnesses
    first, then falls back to the emerging `AGENT` and `AI_AGENT` standards.
    """
    # Tool-specific environment variables
    _TOOL_SPECIFIC_ENV_VARS: list[tuple[str, str]] = [
        ("CLAUDECODE", "claude-code"),
        ("CODEX_THREAD_ID", "codex"),
        ("CODEX_SESSION_ID", "codex"),  # unified exec, always injected
        ("CODEX_SANDBOX", "codex"),
        ("GEMINI_CLI", "gemini-cli"),
        ("CURSOR_AGENT", "cursor"),
        ("CLINE_ACTIVE", "cline"),
        ("AUGMENT_AGENT", "augment"),
        ("OPENCODE_CLIENT", "opencode"),
        ("OPENCODE", "opencode"),
        ("OPENCODE_SESSION_ID", "opencode"),
        ("GOOSE_TERMINAL", "goose"),  # honk
        ("TRAE_AI_SHELL_ID", "trae"),
        ("PI_CODING_AGENT", "pi"),
        ("PI_SESSION_ID", "pi"),
        ("COPILOT_AGENT_SESSION_ID", "copilot"),
        ("ANTIGRAVITY_AGENT", "antigravity"),
        ("JUNIE_SHIM_PATH", "junie"),
        ("QWEN_CODE", "qwen-code"),
        ("QWEN_CODE_SESSION_ID", "qwen-code"),
        ("MUSE_SESSION_ID", "muse-code"),
        ("HERMES_AGENT", "hermes-agent"),
        ("CRUSH", "crush"),
    ]
    for env_var, agent_name in _TOOL_SPECIFIC_ENV_VARS:
        if os.environ.get(env_var):
            return agent_name

    # OpenClaw sets OPENCLAW_SHELL=tui-local for human-operated terminal commands.
    if os.environ.get("OPENCLAW_SHELL") == "exec":
        return "openclaw"

    # Emerging standards, checked last because neither value is normalized.
    # `AGENT` may be a bare `1` rather than a name (opencode), and `AI_AGENT`
    # may embed a version or suffix (e.g. `claude-code_2-1-268_agent`).
    if agent := os.environ.get("AGENT") or os.environ.get("AI_AGENT"):
        for prefix in ("claude-code", "devin"):
            if agent.startswith(prefix):
                return prefix
        return agent

    return None


def _decode_user_config(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        # TOML is UTF-8, but config files written by older Modal SDK versions use the platform's default
        # encoding, which is not UTF-8 on some Windows systems. Writes are always UTF-8.
        try:
            return raw.decode(locale.getpreferredencoding(False))
        except UnicodeDecodeError:
            pass
        raise


def _read_user_config():
    config_data = {}
    if not _is_remote() and os.path.exists(user_config_path):
        try:
            with open(user_config_path, "rb") as f:
                config_data = tomllib.loads(_decode_user_config(f.read()))
        except Exception as exc:
            config_problem = str(exc)
        else:
            if not all(isinstance(e, dict) for e in config_data.values()):
                config_problem = "TOML file must contain table sections for each profile."
            else:
                config_problem = ""
        if config_problem:
            message = f"\nError when reading the modal configuration from `{user_config_path}`.\n\n{config_problem}"
            raise InvalidError(message)
    return config_data


_user_config = _read_user_config()


def _check_single_credential_type(
    *,
    has_access_token: bool,
    has_token_config: bool,
    has_oauth_config: bool,
    has_oidc_config: bool,
) -> None:
    configured = [
        name
        for name, present in (
            ("Modal token", has_token_config),
            ("access token", has_access_token),
            ("OIDC", has_oidc_config),
            ("OAuth", has_oauth_config),
        )
        if present
    ]
    if len(configured) > 1:
        raise InvalidError(f"Multiple credential types can't be combined: {', '.join(configured)}.")


async def _lookup_workspace(
    server_url: str,
    token_id: str | None = None,
    token_secret: str | None = None,
    *,
    oauth_refresh_token: str | None = None,
    oauth_client_id: str | None = None,
    oauth_jwt_key: str | None = None,
    access_token: str | None = None,
    oidc_token_file: str | None = None,
    oidc_trust_id: str | None = None,
) -> api_pb2.WorkspaceNameLookupResponse:
    from .client import _Client, _OAuthCredentials, _OIDCCredentials

    has_token_config = bool(token_id or token_secret)
    has_oauth_config = bool(oauth_refresh_token or oauth_client_id or oauth_jwt_key)
    has_access_token = bool(access_token)
    has_oidc_config = bool(oidc_token_file or oidc_trust_id)
    _check_single_credential_type(
        has_access_token=has_access_token,
        has_token_config=has_token_config,
        has_oauth_config=has_oauth_config,
        has_oidc_config=has_oidc_config,
    )
    oidc_credentials = None
    if has_access_token:
        credentials = None
        oauth_credentials = None
    elif has_oidc_config:
        if not oidc_token_file or not oidc_trust_id:
            raise InvalidError("OIDC token file and trust ID must both be configured.")
        credentials = None
        oauth_credentials = None
        oidc_credentials = _OIDCCredentials(oidc_token_file, oidc_trust_id)
    elif has_oauth_config:
        missing_oauth_credentials = [
            name
            for name, value in (
                ("refresh token", oauth_refresh_token),
                ("client ID", oauth_client_id),
                ("JWT key", oauth_jwt_key),
            )
            if not value
        ]
        if missing_oauth_credentials:
            raise InvalidError(f"OAuth credentials are incomplete; missing {', '.join(missing_oauth_credentials)}.")
        assert oauth_refresh_token and oauth_client_id and oauth_jwt_key
        credentials = None
        oauth_credentials = _OAuthCredentials(
            refresh_token=oauth_refresh_token,
            client_id=oauth_client_id,
            jwt_key=oauth_jwt_key,
        )
    else:
        if not token_id or not token_secret:
            raise AuthError("Token ID and secret must both be configured.")
        credentials = (token_id, token_secret)
        oauth_credentials = None
    async with _Client(
        server_url,
        api_pb2.CLIENT_TYPE_CLIENT,
        credentials,
        oauth_credentials=oauth_credentials,
        access_token=access_token,
        oidc_credentials=oidc_credentials,
    ) as client:
        return await client._stub.WorkspaceNameLookup(Empty(), retry=None, timeout=3)


def config_profiles():
    """List the available Modal profiles in the ``.modal.toml`` file.

    Returns:
        Profile section names present in the configuration file.
    """
    return _user_config.keys()


def _config_active_profile() -> str:
    for key, values in _user_config.items():
        if values.get("active", False) is True:
            return key
    else:
        return "default"


def config_set_active_profile(profile: str) -> None:
    """Set the user's active Modal profile by writing it to the ``.modal.toml`` file.

    Args:
        profile: Name of an existing profile section to mark as active.
    """
    if profile not in _user_config:
        raise NotFoundError(f"No profile named '{profile}' found in {user_config_path}")

    for profile_data in _user_config.values():
        profile_data.pop("active", None)

    _user_config[profile]["active"] = True  # type: ignore
    global _profile
    _profile = profile
    _write_user_config(_user_config)


def _warn_if_user_config_accessible_by_others() -> None:
    """Warn when users other than the current one can access the config file, which can hold credentials."""
    # Windows mode bits only control the read-only flag, so they say nothing about access by other users.
    if sys.platform == "win32" or _is_remote():
        return
    try:
        mode = os.stat(user_config_path).st_mode
    except OSError:
        return
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        warnings.warn(
            f"The Modal config file at `{user_config_path}` can be accessed by other users on this machine. "
            "We recommend setting restrictive permissions on this file, which typically contains API credentials.",
            UserWarning,
            stacklevel=1,
        )


def _check_config() -> None:
    _warn_if_user_config_accessible_by_others()
    num_profiles = len(_user_config)
    num_active = sum(v.get("active", False) for v in _user_config.values())
    if num_active > 1:
        raise InvalidError(
            "More than one Modal profile is active. "
            "Please fix with `modal profile activate` or by editing your Modal config file "
            f"({user_config_path})."
        )
    elif num_profiles > 1 and num_active == 0 and _profile == "default":
        # TODO: We should get rid of the `_profile = "default"` concept entirely now
        raise InvalidError(
            "No Modal profile is active.\n\n"
            "Please fix by running `modal profile activate` or by editing your Modal config file "
            f"({user_config_path})."
        )


_profile = os.environ.get("MODAL_PROFILE") or _config_active_profile()


def _set_profile(profile: str) -> None:
    os.environ["MODAL_PROFILE"] = profile
    global _profile
    _profile = profile


def _to_boolean(x: object) -> bool:
    return str(x).lower() not in {"", "0", "false"}


def _check_value(options: list[str], lowercase: bool = True) -> Callable[[str], str]:
    def checker(x: str) -> str:
        if lowercase:
            x = x.lower()
        if x not in options:
            raise ValueError(f"Must be one of {options}.")
        return x

    return checker


def _enforce_suffix_rules(x: str) -> str:
    if x and not re.match(r"^[a-zA-Z0-9]{1,8}$", x):
        raise ValueError("Suffix must be an alphanumeric string of no more than 8 characters.")
    return x


def _transform_headers(s: str) -> dict[str, str]:
    error_msg = (
        "Must be a comma-separated list of `<header>:<value>` pairs (whitespace is ignored). "
        "<header> and <value> must contain at least one non-whitespace character, and may "
        "not contain commas."
    )

    if s == "":
        return {}

    pairs = s.split(",")

    headers: dict[str, str] = {}
    for pair in pairs:
        res = pair.split(":", maxsplit=1)
        if len(res) != 2:
            raise ValueError(error_msg)

        header, value = res[0].strip(), res[1].strip()
        if len(header) == 0 or len(value) == 0:
            raise ValueError(error_msg)

        headers[header] = value

    return headers


class _Setting(typing.NamedTuple):
    default: typing.Any = None
    transform: typing.Callable[[str], typing.Any] = lambda x: x  # noqa: E731
    deprecated: tuple[int, int, int] | None = None
    # Appended to the deprecation warning, e.g. to name the replacement.
    deprecation_hint: str = ""
    internal: bool = False


def _warn_if_deprecated(setting: _Setting, subject: str) -> None:
    if setting.deprecated is None:
        return
    message = f"{subject} is deprecated and will be ignored in the future."
    if setting.deprecation_hint:
        message += f" {setting.deprecation_hint}"
    deprecation_warning(setting.deprecated, message, show_source=False)


_SETTINGS = {
    # --- Authentication ---------------------------------------------------------
    "server_url": _Setting(DEFAULT_SERVER_URL),
    "token_id": _Setting(),
    "token_secret": _Setting(),
    "access_token": _Setting(),
    "oidc_token_file": _Setting(),
    "oidc_trust_id": _Setting(),
    "oauth_refresh_token": _Setting(),
    "oauth_client_id": _Setting(),
    "oauth_jwt_key": _Setting(),
    # --- Logging ----------------------------------------------------------------
    "loglevel": _Setting("WARNING", lambda s: s.upper()),
    "log_format": _Setting("STRING", lambda s: s.upper()),
    "log_pattern": _Setting(),
    # --- User-facing feature flags ----------------------------------------------
    "sandbox_v2": _Setting(True, transform=_to_boolean),
    "sandbox_explicit_resume": _Setting(False, transform=_to_boolean),
    "payload_format": _Setting(
        "pickle",
        transform=_check_value(["pickle", "cbor"]),
        deprecated=(2026, 11, 20),
        deprecation_hint="To call Functions without pickle, turn off the `allow_pickle` setting instead.",
    ),
    "allow_pickle": _Setting(True, transform=_to_boolean),
    "async_warnings": _Setting(True, transform=_to_boolean, deprecated=(2026, 9, 12)),
    # --- User-facing configuration ----------------------------------------------
    "environment": _Setting(),
    "dev_suffix": _Setting("", transform=_enforce_suffix_rules),
    "traceback": _Setting(False, transform=_to_boolean),
    "build_validation": _Setting("error", transform=_check_value(["error", "warn", "ignore"])),
    "image_builder_version": _Setting(),
    "force_build": _Setting(False, transform=_to_boolean),
    "ignore_cache": _Setting(False, transform=_to_boolean),
    "disable_api_proxy": _Setting(False, transform=_to_boolean),
    "extra_ca_cert_file": _Setting(),
    "extra_ca_cert_dir": _Setting(),
    "default_cloud": _Setting(None, transform=lambda x: x if x else None, deprecated=(2026, 9, 12)),
    # --- User-facing time controls -----------------------------------------------
    "max_throttle_wait": _Setting(None, transform=lambda x: int(x) if x else None),
    "logs_timeout": _Setting(10, float),
    "serve_timeout": _Setting(transform=float),
    "sandbox_channel_idle_timeout": _Setting(30, transform=float),
    "volume_block_read_timeout": _Setting(60, transform=float),
    # --- Internal configuration --------------------------------------------------
    "streams_url": _Setting(DEFAULT_STREAMS_URL, internal=True),
    "kvq_url": _Setting(DEFAULT_KVQ_URL, internal=True),
    "workflows_url": _Setting(DEFAULT_WORKFLOWS_URL, internal=True),
    "databases_url": _Setting(DEFAULT_DATABASES_URL, internal=True),
    "sync_entrypoint": _Setting(internal=True),
    "heartbeat_interval": _Setting(15, float, internal=True),
    "function_runtime": _Setting(internal=True),
    "function_runtime_debug": _Setting(False, transform=_to_boolean, internal=True),
    "runtime_perf_record": _Setting(False, transform=_to_boolean, internal=True),
    "worker_id": _Setting(internal=True),
    "task_id": _Setting(internal=True),  # Read only -- unneeded?
    "image_id": _Setting(internal=True),  # Read only -- unneeded?
    # --- Internal CUDA checkpointing options -------------------------------------
    "cuda_checkpoint_path": _Setting("/__modal/.bin/cuda-checkpoint", internal=True),
    "restore_state_path": _Setting("/__modal/restore-state.json", internal=True),
    "snapshot_debug": _Setting(False, transform=_to_boolean, internal=True),
    "override_headers": _Setting(None, transform=_transform_headers, internal=True),
}


def _env_var_name(key: str) -> str:
    return f"MODAL_{key.upper()}" if key in _SETTINGS else key.upper()


class Config:
    """Singleton that holds configuration used by Modal internally."""

    def __init__(self):
        pass

    def get(self, key: str, *, profile: str | None = None, use_env: bool = True) -> Any:
        """Look up a configuration value.

        Resolution order (highest priority first):

        1. Environment variable ``MODAL_<KEY>`` (underscore-separated, uppercased), when ``use_env`` is True.
        2. The named profile in ``.modal.toml``.
        3. The built-in default for that setting.

        Args:
            key: Setting name (for example ``"loglevel"`` or ``"server_url"``); see the ``modal.config`` module docs.
            profile: Profile section to read from the TOML file; defaults to the active profile.
            use_env: When False, skip environment variables and read only from the file or defaults.

        Returns:
            The transformed configuration value (type depends on the setting).

        Raises:
            KeyError: If ``key`` is not the name of a setting.
        """
        if profile is None:
            profile = _profile
        s = _SETTINGS[key]
        env_var_key = "MODAL_" + key.upper()

        def transform(val: str) -> Any:
            try:
                return s.transform(val)
            except Exception as e:
                raise InvalidError(f"Invalid value for {key} config ({val!r}): {e}")

        if use_env and env_var_key in os.environ:
            _warn_if_deprecated(s, f"The MODAL_{key.upper()} environment variable")
            return transform(os.environ[env_var_key])
        elif profile in _user_config and key in _user_config[profile]:
            _warn_if_deprecated(s, f"The {key} profile setting")
            return transform(_user_config[profile][key])
        else:
            return s.default

    def override_locally(self, key: str, value: str):
        # Override setting in this process by overriding environment variable for the setting
        #
        # Does NOT write back to settings file etc.
        os.environ[_env_var_name(key)] = value

    def __getitem__(self, key):
        return self.get(key)

    def __repr__(self):
        return repr(self.to_dict())

    def to_dict(self, *, include_internal: bool = False):
        """Return every public setting along with its current value."""
        return {
            key: self.get(key) for key, setting in sorted(_SETTINGS.items()) if include_internal or not setting.internal
        }


config = Config()

__doc__config = """The process-wide `Config` instance the Modal client reads its settings from.

```python
from modal.config import config

log_level = config.get("loglevel")
```

"""

# Logging

logger = logging.getLogger("modal-client")
configure_logger(logger, config["loglevel"], config["log_format"])

# Utils to write config


def _store_user_config(
    new_settings: Mapping[str, str | bool | int | float],
    profile: str | None = None,
    active_profile: str | None = None,
):
    """Internal method, used by the CLI to set tokens."""
    if profile is None:
        profile = _profile

    user_config = _read_user_config()
    user_config.setdefault(profile, {}).update(**new_settings)
    if active_profile is not None:
        for prof_name, prof_config in user_config.items():
            if prof_name == active_profile:
                prof_config["active"] = True
            else:
                prof_config.pop("active", None)
    _write_user_config(user_config)


def _serialize_user_config(user_config) -> bytes:
    try:
        return toml_utils.dumps(user_config)
    except (TypeError, ValueError) as exc:
        raise InvalidError(f"Can't write the modal configuration to {user_config_path}: {exc}") from exc


def _check_user_config_serializable() -> None:
    """Raise `InvalidError` if the config file holds values that can't be written back.

    Call this before an action whose result must be saved to the config file and can't be repeated safely.
    """
    if not _is_remote():
        _serialize_user_config(_read_user_config())


def _write_user_config(user_config):
    if _is_remote():
        raise InvalidError("Can't update config file in remote environment.")

    content = _serialize_user_config(user_config)

    # Serializing before opening the file means a value that can't be written leaves the file untouched.
    # On POSIX systems, new files are created owner-only and existing files are restricted before any content is
    # written to them. Truncating only once the warning has been issued keeps the old contents if the warning is
    # raised as an error.
    flags = os.O_WRONLY | os.O_CREAT | getattr(os, "O_BINARY", 0)
    with open(os.open(user_config_path, flags, 0o600), "wb") as f:
        if sys.platform != "win32":
            try:
                os.fchmod(f.fileno(), 0o600)
            except OSError as exc:
                warnings.warn(
                    f"Couldn't restrict the permissions of the Modal config file at `{user_config_path}`: {exc}",
                    UserWarning,
                    stacklevel=2,
                )
        f.truncate()
        f.write(content)


# Make sure all deprecation warnings are shown
# See https://docs.python.org/3/library/warnings.html#overriding-the-default-filter
warnings.filterwarnings(
    "default",
    category=DeprecationWarning,
    module="modal",
)
