# Copyright Modal Labs 2026
import asyncio
import os
from collections.abc import Mapping

from grpclib import GRPCError, Status

from modal_proto import api_pb2

from .auth_token_manager import TokenFetcher, _AuthTokenManager
from .grpc_utils import Retry, _retry_transient_errors


class OIDCMetadataProvider:
    """Authenticates each request with an access token obtained from an OIDC identity token file."""

    def __init__(self, token_manager: _AuthTokenManager):
        self._token_manager = token_manager

    async def __call__(self) -> Mapping[str, str]:
        return {"x-modal-access-token": await self._token_manager.get_token()}


async def _read_identity_token(path: str) -> str:
    # Raises gRPC errors because this runs inside a request's retry loop, which converts them to Modal exceptions.
    def read() -> str:
        with open(path) as f:
            return f.read().strip()

    try:
        identity_token = await asyncio.to_thread(read)
    except OSError as exc:
        raise GRPCError(
            Status.INVALID_ARGUMENT, f"Could not read the OIDC token file {path}: {exc.strerror}."
        ) from None
    if not identity_token:
        raise GRPCError(Status.INVALID_ARGUMENT, f"The OIDC token file {path} is empty.")
    return identity_token


def oidc_token_fetcher(token_file: str, trust_id: str, server_url: str) -> TokenFetcher:
    """A fetcher that exchanges the OIDC identity token in a file for a Modal access token.

    The file belongs to whatever issues the identity token (a projected Kubernetes service account token, a
    CI job's token, a sidecar). It is read again for every exchange, so the identity token it holds is
    always the issuer's current one.
    """
    path = os.path.expanduser(token_file)

    async def fetch(retry: Retry) -> str:
        from modal.client import _Client

        identity_token = await _read_identity_token(path)
        # The identity token is the credential, so the exchange goes over a connection with no Modal
        # credentials: the client's own connection would ask for an access token to send.
        async with _Client.anonymous(server_url) as client:
            # The server's error is left as a gRPC error, which the request this token is for converts
            # to the matching Modal exception. It is not an auth error for the token manager, which
            # keeps using a cached access token when a renewal fails.
            resp = await _retry_transient_errors(
                client._stub.OIDCTokenExchange,
                api_pb2.OIDCTokenExchangeRequest(oidc_trust_id=trust_id, identity_token=identity_token),
                retry=retry,
            )
        return resp.access_token

    return fetch
