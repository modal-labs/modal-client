# Copyright Modal Labs 2023
import itertools
import os
import urllib.parse
from collections.abc import AsyncGenerator

from synchronicity.async_wrap import asynccontextmanager

from modal_proto import api_pb2

from ._utils.async_utils import synchronize_api
from ._utils.browser_utils import open_url
from ._utils.http_utils import run_temporary_http_server
from .client import _Client
from .config import (
    DEFAULT_SERVER_URL,
    _check_user_config_serializable,
    _lookup_workspace,
    _read_user_config,
    _store_user_config,
    config,
    config_profiles,
    user_config_path,
)
from .exception import AuthError
from .output import OutputManager


class _TokenFlow:
    def __init__(self, client: _Client):
        self.stub = client._stub

    @asynccontextmanager
    async def start(
        self, utm_source: str | None = None, next_url: str | None = None, expires_in_seconds: int | None = None
    ) -> AsyncGenerator[tuple[str, str, str], None]:
        """mdmd:hidden"""
        import aiohttp.web  # Deferred because aiohttp is a heavy dependency

        # Run a temporary http server returning the token id on /
        # This helps us add direct validation later
        # TODO(erikbern): handle failure launching server

        async def slash(request):
            # Only the web page for this flow may read the flow id from a browser.
            headers = {"Access-Control-Allow-Origin": self.web_origin}
            return aiohttp.web.Response(text=self.token_flow_id, headers=headers)

        app = aiohttp.web.Application()
        app.add_routes([aiohttp.web.get("/", slash)])
        async with run_temporary_http_server(app) as url:
            req = api_pb2.TokenFlowCreateRequest(
                utm_source=utm_source or "",
                next_url=next_url or "",
                localhost_port=int(url.split(":")[-1]),
                expires_in_seconds=expires_in_seconds or 0,
            )
            resp = await self.stub.TokenFlowCreate(req)
            self.token_flow_id = resp.token_flow_id
            self.wait_secret = resp.wait_secret
            web_url = urllib.parse.urlsplit(resp.web_url)
            self.web_origin = f"{web_url.scheme}://{web_url.netloc}"
            yield (resp.token_flow_id, resp.web_url, resp.code)

    async def finish(
        self, timeout: float = 40.0, grpc_extra_timeout: float = 5.0
    ) -> api_pb2.TokenFlowWaitResponse | None:
        """mdmd:hidden"""
        # Wait for token flow to finish
        req = api_pb2.TokenFlowWaitRequest(
            token_flow_id=self.token_flow_id, timeout=timeout, wait_secret=self.wait_secret
        )
        resp = await self.stub.TokenFlowWait(req, retry=None, timeout=timeout + grpc_extra_timeout)
        if not resp.timeout:
            return resp
        else:
            return None


TokenFlow = synchronize_api(_TokenFlow)


async def _new_token(
    *,
    profile: str | None = None,
    activate: bool = True,
    verify: bool = True,
    source: str | None = None,
    next_url: str | None = None,
    expires_in_seconds: int | None = None,
    delete_existing: bool = False,
):
    server_url = config.get("server_url", profile=profile)
    # The token flow creates a token that only this process can save, so fail before creating it.
    _check_user_config_serializable()

    output = OutputManager.get()
    result: api_pb2.TokenFlowWaitResponse | None = None
    async with _Client.anonymous(server_url) as client:
        token_flow = _TokenFlow(client)

        async with token_flow.start(source, next_url, expires_in_seconds) as (_, web_url, code):
            with output.status("Waiting for authentication in the web browser"):
                # Open the web url in the browser
                if open_url(web_url):
                    output.print(
                        "The web browser should have opened for you to authenticate and get an API token.\n"
                        "If it didn't, please copy this URL into your web browser manually:\n"
                    )
                else:
                    output.print(
                        "[red]Was not able to launch web browser[/red]\n"
                        "Please go to this URL manually and complete the flow:\n"
                    )
                output.print(f"[link={web_url}]{web_url}[/link]\n")
                if code:
                    output.print(f"If your browser asks for a code, enter: [yellow]{code}[/yellow]\n")

            with output.status("Waiting for token flow to complete...") as status:
                for attempt in itertools.count():
                    result = await token_flow.finish()
                    if result is not None:
                        break
                    status.update(f"Waiting for token flow to complete... (attempt {attempt + 2})")

        output.print("[green]Web authentication finished successfully![/green]")

        server_url = client.server_url

    assert result is not None

    if result.workspace_username:
        output.print(
            f"[green]Token is connected to the [magenta]{result.workspace_username}[/magenta] workspace.[/green]"
        )

    await _set_token(
        result.token_id,
        result.token_secret,
        profile=profile,
        activate=activate,
        verify=verify,
        server_url=server_url,
        delete_existing=delete_existing,
    )


async def _set_token(
    token_id: str,
    token_secret: str,
    *,
    profile: str | None = None,
    activate: bool = True,
    verify: bool = True,
    server_url: str | None = None,
    delete_existing: bool = False,
):
    if server_url is None:
        server_url = config.get("server_url", profile=profile)
    # config always resolves server_url, falling back to DEFAULT_SERVER_URL
    assert server_url is not None
    output = OutputManager.get()
    if verify:
        output.print(f"Verifying token against [blue]{server_url}[/blue]")
        await _Client.verify(server_url, (token_id, token_secret))
        output.print("[green]Token verified successfully![/green]")

    if profile is None:
        if "MODAL_PROFILE" in os.environ:
            profile = os.environ["MODAL_PROFILE"]
        else:
            try:
                workspace = await _lookup_workspace(server_url, token_id, token_secret)
            except AuthError as exc:
                if not verify:
                    # Improve the error message for verification failure with --no-verify to reduce surprise
                    msg = "No profile name given, but could not authenticate client to look up workspace name."
                    raise AuthError(msg) from exc
                raise exc
            profile = workspace.username

    existing_config = _read_user_config()

    config_data = {"token_id": token_id, "token_secret": token_secret}
    if server_url != DEFAULT_SERVER_URL:
        config_data["server_url"] = server_url
    # Activate the profile when requested or if no other profiles currently exist
    active_profile = profile if (activate or not config_profiles()) else None
    with output.status("Storing token"):
        _store_user_config(config_data, profile=profile, active_profile=active_profile)
    output.print(
        f"[green]Token written to [magenta]{user_config_path}[/magenta] in profile "
        f"[magenta]{profile}[/magenta].[/green]"
    )

    if delete_existing:
        old_token_id = existing_config.get(profile, {}).get("token_id")
        old_token_secret = existing_config.get(profile, {}).get("token_secret")
        if old_token_id is not None and old_token_secret is not None:
            client = await _Client.from_credentials(old_token_id, old_token_secret)
            try:
                await client._stub.TokenDelete(api_pb2.TokenDeleteRequest(token_id=old_token_id))
            except AuthError:
                pass

            output.print(f"[green]Previous token in profile [magenta]{profile}[/magenta] has been deleted.[/green]")

    # Warn the user if their token will be ignored
    credential_env_vars = [
        "MODAL_TOKEN_ID",
        "MODAL_TOKEN_SECRET",
        "MODAL_ACCESS_TOKEN",
        "MODAL_OIDC_TOKEN_FILE",
        "MODAL_OIDC_TRUST_ID",
        "MODAL_OAUTH_REFRESH_TOKEN",
        "MODAL_OAUTH_CLIENT_ID",
        "MODAL_OAUTH_JWT_KEY",
    ]
    env_vars = [var if os.environ.get(var) else None for var in credential_env_vars]
    env_vars_used = [var for var in env_vars if var is not None]
    env_vars_str = " / ".join(env_vars_used)
    if env_vars_used:
        s = "s" if len(env_vars_used) > 1 else ""
        verb = "are" if len(env_vars_used) > 1 else "is"
        output.print(
            f"[yellow]Warning: The {env_vars_str} environment variable{s} {verb} set; "
            "this will override your new credentials.[/yellow]"
        )
