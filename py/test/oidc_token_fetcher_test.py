# Copyright Modal Labs 2026
import pytest

import jwt
from grpclib import GRPCError, Status

from modal import Client
from modal._utils.auth_token_manager import _AuthTokenManager
from modal.exception import AuthError, InvalidError


@pytest.fixture
def oidc_token_file(tmp_path):
    path = tmp_path / "oidc-token"
    path.write_text("identity-token-1\n")
    return path


def _client(servicer, token_file, **overrides):
    return Client.from_env(
        _override_config={
            "server_url": servicer.client_addr,
            "token_id": None,
            "token_secret": None,
            "oidc_token_file": str(token_file),
            "oidc_trust_id": "ot-123",
            **overrides,
        }
    )


def _renew_on_every_request(monkeypatch):
    monkeypatch.setattr(_AuthTokenManager, "REFRESH_FRACTION", 0.0)
    monkeypatch.setattr(_AuthTokenManager, "REFRESH_JITTER", 0.0)


def test_exchanges_the_identity_token_for_the_access_token_it_sends(servicer, oidc_token_file):
    client = _client(servicer, oidc_token_file)
    client.hello()

    [request] = servicer.oidc_exchange_requests
    assert (request.oidc_trust_id, request.identity_token) == ("ot-123", "identity-token-1")
    access_token = servicer.last_metadata["x-modal-access-token"]
    assert jwt.decode(access_token, options={"verify_signature": False})["n"] == 1
    assert "x-modal-token-id" not in servicer.last_metadata
    assert "x-modal-refresh-token" not in servicer.last_metadata


def test_reuses_the_access_token_until_it_is_due_for_renewal(servicer, oidc_token_file):
    client = _client(servicer, oidc_token_file)
    client.hello()
    first = servicer.last_metadata["x-modal-access-token"]
    client.hello()

    assert len(servicer.oidc_exchange_requests) == 1
    assert servicer.last_metadata["x-modal-access-token"] == first


def test_renews_with_the_current_contents_of_the_file(servicer, oidc_token_file, monkeypatch):
    _renew_on_every_request(monkeypatch)
    client = _client(servicer, oidc_token_file)
    client.hello()
    first = servicer.last_metadata["x-modal-access-token"]

    oidc_token_file.write_text("identity-token-2\n")
    client.hello()

    assert [r.identity_token for r in servicer.oidc_exchange_requests] == ["identity-token-1", "identity-token-2"]
    assert servicer.last_metadata["x-modal-access-token"] != first


def test_keeps_the_access_token_while_a_renewal_fails(servicer, oidc_token_file, monkeypatch):
    _renew_on_every_request(monkeypatch)
    client = _client(servicer, oidc_token_file)
    client.hello()
    first = servicer.last_metadata["x-modal-access-token"]

    servicer.oidc_exchange_error = GRPCError(Status.UNAVAILABLE, "try again")
    client.hello()

    assert len(servicer.oidc_exchange_requests) == 2
    assert servicer.last_metadata["x-modal-access-token"] == first


def test_keeps_the_access_token_while_the_identity_token_is_rejected(servicer, oidc_token_file, monkeypatch):
    _renew_on_every_request(monkeypatch)
    # A backoff that outlasts the test, so the third request is always inside it.
    monkeypatch.setattr(_AuthTokenManager, "FAILURE_BACKOFF_BASE", 3600.0)
    client = _client(servicer, oidc_token_file)
    client.hello()
    first = servicer.last_metadata["x-modal-access-token"]

    servicer.oidc_exchange_error = GRPCError(Status.UNAUTHENTICATED, "The identity token was not accepted")
    client.hello()
    client.hello()

    assert servicer.last_metadata["x-modal-access-token"] == first
    # The rejected renewal is not retried on every request.
    assert len(servicer.oidc_exchange_requests) == 2


def test_a_rejected_identity_token_is_an_auth_error(servicer, oidc_token_file):
    servicer.oidc_exchange_error = GRPCError(Status.UNAUTHENTICATED, "The identity token was not accepted")
    client = _client(servicer, oidc_token_file)

    with pytest.raises(AuthError, match="The identity token was not accepted"):
        client.hello()


def test_a_missing_token_file_is_reported(servicer, tmp_path):
    client = _client(servicer, tmp_path / "missing")

    with pytest.raises(InvalidError, match="Could not read the OIDC token file"):
        client.hello()
    assert servicer.oidc_exchange_requests == []


def test_an_empty_token_file_is_reported(servicer, oidc_token_file):
    oidc_token_file.write_text("\n")
    client = _client(servicer, oidc_token_file)

    with pytest.raises(InvalidError, match="is empty"):
        client.hello()


@pytest.mark.parametrize("missing", ["oidc_token_file", "oidc_trust_id"])
def test_token_file_and_trust_id_must_both_be_configured(servicer, oidc_token_file, missing):
    with pytest.raises(InvalidError, match="OIDC token file and trust ID must both be configured"):
        _client(servicer, oidc_token_file, **{missing: None})


@pytest.mark.parametrize(
    "extra,message",
    [
        ({"token_id": "ak-id", "token_secret": "as-secret"}, "Modal token, OIDC"),
        ({"access_token": "token"}, "access token, OIDC"),
        ({"oauth_refresh_token": "ak-id.as-secret"}, "OIDC, OAuth"),
    ],
)
def test_oidc_credentials_cannot_be_combined_with_other_credentials(servicer, oidc_token_file, extra, message):
    with pytest.raises(InvalidError, match=f"Multiple credential types can't be combined: {message}"):
        _client(servicer, oidc_token_file, **extra)
