# Copyright Modal Labs 2022
import getpass
import os
from datetime import datetime

import click

from modal._utils.async_utils import synchronizer
from modal._utils.time_utils import parse_duration
from modal.client import _Client
from modal.output import OutputManager
from modal.token_flow import _new_token, _set_token
from modal_proto import api_pb2

from ._help import ModalGroup

token_cli = ModalGroup(name="token", help="Manage tokens.")

_ACTIVATE_HELP = "Activate the profile containing this token after creation."
_VERIFY_HELP = "Make a test request to verify the new credentials."


@token_cli.command("info")
@synchronizer.create_blocking
async def info():
    """Display information about the token that is currently in use."""
    client = await _Client.from_env()
    req = api_pb2.TokenInfoGetRequest()
    resp = await client._stub.TokenInfoGet(req)

    output = OutputManager.get()
    env_vars = []
    for env_var in (
        "MODAL_TOKEN_ID",
        "MODAL_TOKEN_SECRET",
        "MODAL_ACCESS_TOKEN",
        "MODAL_OIDC_TOKEN_FILE",
        "MODAL_OIDC_TRUST_ID",
        "MODAL_OAUTH_REFRESH_TOKEN",
        "MODAL_OAUTH_CLIENT_ID",
        "MODAL_OAUTH_JWT_KEY",
    ):
        if os.environ.get(env_var):
            env_vars.append(env_var)

    if env_vars:
        env_vars_str = " and ".join(env_vars)
        plural = "s" if len(env_vars) > 1 else ""
        output.print(f"[dim](Using {env_vars_str} environment variable{plural})[/dim]")

    output.print(f"[bold]Token:[/bold] {resp.token_id}")
    if resp.token_name:
        output.print(f"[bold]Name:[/bold] {resp.token_name}")
    output.print(f"[bold]Workspace:[/bold] {resp.workspace_name} [dim]({resp.workspace_id})[/dim]")

    if resp.HasField("user_identity"):
        output.print(f"[bold]User:[/bold] {resp.user_identity.username} [dim]({resp.user_identity.user_id})[/dim]")
    elif resp.HasField("service_user_identity"):
        service = resp.service_user_identity
        output.print(f"[bold]Service User:[/bold] {service.service_user_name} [dim]({service.service_user_id})[/dim]")
        if service.HasField("created_by"):
            output.print(
                f"[bold]Created By:[/bold] {service.created_by.username} [dim]({service.created_by.user_id})[/dim]"
            )

    if resp.HasField("created_at") and resp.created_at.seconds > 0:
        created_dt = datetime.fromtimestamp(resp.created_at.seconds).astimezone()
        output.print(f"[bold]Created at:[/bold] [white]{created_dt.strftime('%Y-%m-%d %H:%M:%S %Z')}[/white]")

    if resp.HasField("expires_at") and resp.expires_at.seconds > 0:
        expires_dt = datetime.fromtimestamp(resp.expires_at.seconds).astimezone()
        output.print(f"[bold]Expires at:[/bold] [white]{expires_dt.strftime('%Y-%m-%d %H:%M:%S %Z')}[/white]")


def _validate_expires_in(expires_in: str | None) -> int | None:
    expires_in_seconds: int | None = None
    if expires_in is not None:
        try:
            expires_in_seconds = int(parse_duration(expires_in).total_seconds())
        except (OverflowError, ValueError):
            raise click.BadParameter(
                "Expected a duration such as 30m, 12h, or 7d.", param_hint="--expires-in"
            ) from None
        if expires_in_seconds <= 0:
            raise click.BadParameter("Duration must be positive.", param_hint="--expires-in")
        if expires_in_seconds > 2**32 - 1:
            raise click.BadParameter("Duration is too large.", param_hint="--expires-in")

    return expires_in_seconds


@token_cli.command("new")
@click.option("--activate/--no-activate", default=True, help=_ACTIVATE_HELP)
@click.option("--verify/--no-verify", default=True, help=_VERIFY_HELP)
@click.option(
    "--expires-in",
    default=None,
    help="Lifetime of the new token, e.g. 12h, 7d, or 90d. Defaults to the workspace's maximum allowed lifetime.",
)
@click.option(
    "--delete-existing",
    default=False,
    is_flag=True,
    help="In addition to creating a new token, delete the existing token in the active profile",
)
@click.option("--source", default=None, hidden=True)
@synchronizer.create_blocking
async def new(
    activate: bool,
    verify: bool,
    expires_in: str | None,
    delete_existing: bool,
    source: str | None,
):
    """Create a new token by using an authenticated web session."""

    await _new_token(
        activate=activate,
        verify=verify,
        source=source,
        expires_in_seconds=_validate_expires_in(expires_in),
        delete_existing=delete_existing,
    )


@token_cli.command("rotate")
@click.option(
    "--expires-in",
    default=None,
    help="Lifetime of the new token, e.g. 12h, 7d, or 90d. Defaults to the workspace's maximum allowed lifetime.",
)
@synchronizer.create_blocking
async def rotate(expires_in: str | None):
    """Create a new token in a web session, then delete the current token.

    Note that this is equivalent to `modal token new --delete-existing --no-activate`. You may also
    optionally provide a custom expiration window with `--expires-in`. If not provided, the token's
    TTL will fall back to the workspace default.

    Examples:

    ```bash
    modal token rotate

    # Set a custom TTL of 1 week
    modal token rotate --expires-in 7d
    ```
    """

    await _new_token(
        activate=False,
        verify=True,
        expires_in_seconds=_validate_expires_in(expires_in),
        delete_existing=True,
    )


@token_cli.command("set")
@click.option("--token-id", default=None, help="Account token ID.")
@click.option("--token-secret", default=None, help="Account token secret.")
@click.option("--activate/--no-activate", default=True, help=_ACTIVATE_HELP)
@click.option("--verify/--no-verify", default=True, help=_VERIFY_HELP)
@click.option(
    "--delete-existing",
    default=False,
    is_flag=True,
    help="In addition to setting a new token, delete the existing token in the active profile",
)
@synchronizer.create_blocking
async def set(
    token_id: str | None,
    token_secret: str | None,
    activate: bool,
    verify: bool,
    delete_existing: bool,
):
    """Set account credentials for connecting to Modal.

    If the credentials are not provided on the command line, you will be prompted to enter them.
    """
    if token_id is None:
        token_id = getpass.getpass("Token ID:")
    if token_secret is None:
        token_secret = getpass.getpass("Token secret:")
    await _set_token(
        token_id,
        token_secret,
        activate=activate,
        verify=verify,
        delete_existing=delete_existing,
    )
