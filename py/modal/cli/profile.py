# Copyright Modal Labs 2022

import asyncio
import os
from contextlib import suppress

import click
from rich.box import SIMPLE_HEAD
from rich.text import Text

from modal import config as config_module
from modal._utils.async_utils import synchronizer
from modal.cli.utils import display_table
from modal.config import (
    Config,
    _lookup_workspace,
    config_profiles,
    config_set_active_profile,
)
from modal.environments import Environment
from modal.exception import AuthError, InvalidError
from modal.output import OutputManager

from ._help import ModalGroup

profile_cli = ModalGroup(name="profile", help="Switch between Modal profiles.")


@profile_cli.command("list", help="Show all Modal profiles and highlight the active one.")
@click.option("--json", is_flag=True, default=False)
@synchronizer.create_blocking
async def list_(json: bool = False):
    config = Config()
    profiles = config_profiles()
    lookup_coros = [
        _lookup_workspace(
            config.get("server_url", profile=profile, use_env=False),
            token_id=config.get("token_id", profile=profile, use_env=False),
            token_secret=config.get("token_secret", profile=profile, use_env=False),
            oauth_refresh_token=config.get("oauth_refresh_token", profile=profile, use_env=False),
            oauth_client_id=config.get("oauth_client_id", profile=profile, use_env=False),
            oauth_jwt_key=config.get("oauth_jwt_key", profile=profile, use_env=False),
            access_token=config.get("access_token", profile=profile, use_env=False),
            oidc_token_file=config.get("oidc_token_file", profile=profile, use_env=False),
            oidc_trust_id=config.get("oidc_trust_id", profile=profile, use_env=False),
        )
        for profile in profiles
    ]
    responses = await asyncio.gather(*lookup_coros, return_exceptions=True)

    env_based_workspace: str | None = None
    credential_env_vars = (
        "MODAL_TOKEN_ID",
        "MODAL_TOKEN_SECRET",
        "MODAL_ACCESS_TOKEN",
        "MODAL_OIDC_TOKEN_FILE",
        "MODAL_OIDC_TRUST_ID",
        "MODAL_OAUTH_REFRESH_TOKEN",
        "MODAL_OAUTH_CLIENT_ID",
        "MODAL_OAUTH_JWT_KEY",
    )
    if any(env_var in os.environ for env_var in credential_env_vars):
        try:
            env_based_resp = await _lookup_workspace(
                config.get("server_url", profile=config_module._profile),
                token_id=config.get("token_id", profile=config_module._profile),
                token_secret=config.get("token_secret", profile=config_module._profile),
                oauth_refresh_token=config.get("oauth_refresh_token", profile=config_module._profile),
                oauth_client_id=config.get("oauth_client_id", profile=config_module._profile),
                oauth_jwt_key=config.get("oauth_jwt_key", profile=config_module._profile),
                access_token=config.get("access_token", profile=config_module._profile),
                oidc_token_file=config.get("oidc_token_file", profile=config_module._profile),
                oidc_trust_id=config.get("oidc_trust_id", profile=config_module._profile),
            )
            env_based_workspace = env_based_resp.username
        except AuthError:
            env_based_workspace = "Unknown (authentication failure)"
        except InvalidError:
            env_based_workspace = "Unknown (invalid credential configuration)"

    output = OutputManager.get()
    highlight = "bold green" if env_based_workspace is None else "yellow"

    if not json:
        table_columns = ["  Profile", "Workspace"]
    else:
        table_columns = ["name", "workspace", "active"]

    table_rows: list[list[str | Text | bool]] = []
    for profile, resp in zip(profiles, responses):
        active = profile == config_module._profile

        if isinstance(resp, AuthError):
            workspace = "Unknown (authentication failure)"
        elif isinstance(resp, TimeoutError):
            workspace = "Unknown (timed out)"
        elif isinstance(resp, Exception):
            # Catch-all for other exceptions, like incorrect server url
            workspace = "Unknown (profile misconfigured)"
        else:
            assert not isinstance(resp, BaseException)
            workspace = resp.username

        if json:
            table_rows.append([profile, workspace, active])
            continue

        rendered_profile = f"• {profile}" if active else f"  {profile}"
        style = highlight if active else "dim"

        table_rows.append(
            [
                Text(rendered_profile, style=style),
                Text(workspace, style=style),
            ]
        )

    display_table(table_columns, table_rows, json=json, table_box=SIMPLE_HEAD)

    if not json and env_based_workspace is not None:
        output.print(
            f"[yellow]Using [bold]{env_based_workspace}[/bold] workspace based on environment variables[/yellow]"
        )


@profile_cli.command("current", help="Print the currently active Modal profile.")
def current():
    click.echo(config_module._profile)


@profile_cli.command("activate", help="Change the active Modal profile.", no_args_is_help=True)
@click.argument("profile")
def activate(profile: str):
    config_set_active_profile(profile)
    config = Config()
    click.echo(f"Active profile: {profile}")
    env = config.get("environment", profile=profile)
    if not env:
        with suppress(Exception):
            env = Environment.from_context().hydrate().name
    if env:
        click.echo(f"Active environment: {env}")
