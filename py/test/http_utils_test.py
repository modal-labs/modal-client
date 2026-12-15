# Copyright Modal Labs 2026
import asyncio
import gc
import pytest
import socket
import ssl
import weakref
from contextlib import nullcontext

import certifi
from aiohttp import ClientConnectorCertificateError, web

from modal._utils.async_utils import _shutdown_tasks
from modal._utils.http_utils import ClientSessionRegistry, _http_client_with_tls
from modal._utils.ssl_utils import SANDBOX_EGRESS_CA_CERT_FILE_ENV, create_client_ssl_context

from .supports.tls import _make_tls_server_context, make_tls_server_context


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ca_env", "trust_source"),
    [
        (None, "bundled"),
        ("MODAL_EXTRA_CA_CERT_FILE", "override"),
        ("MODAL_EXTRA_CA_CERT_DIR", "override"),
        (SANDBOX_EGRESS_CA_CERT_FILE_ENV, "override"),
        ("MODAL_EXTRA_CA_CERT_FILE", "bundled"),
        ("MODAL_EXTRA_CA_CERT_DIR", "bundled"),
        ("MODAL_EXTRA_CA_CERT_FILE", "both"),
        ("MODAL_EXTRA_CA_CERT_FILE", "untrusted"),
        ("SSL_CERT_FILE", "untrusted"),
        ("SSL_CERT_DIR", "untrusted"),
        ("extra_ca_cert_file", "profile"),
        ("extra_ca_cert_file", "profile_with_egress"),
        ("extra_ca_cert_dir", "profile"),
    ],
)
async def test_http_session_ca_trust(tmp_path, monkeypatch, modal_config, ca_env, trust_source):
    if trust_source in ("profile", "profile_with_egress"):
        context = make_tls_server_context(tmp_path, monkeypatch, None, "override")
        if trust_source == "profile_with_egress":
            _, egress_ca_file, _ = _make_tls_server_context(tmp_path / "egress")
            monkeypatch.setenv(SANDBOX_EGRESS_CA_CERT_FILE_ENV, str(egress_ca_file))
        ca_path = tmp_path / "server" / ("ca.pem" if ca_env.endswith("_file") else "certs")
        profile = modal_config(f'[custom]\nactive = true\n{ca_env} = "{ca_path.as_posix()}"')
    else:
        context = make_tls_server_context(tmp_path, monkeypatch, ca_env, trust_source)
        profile = nullcontext()
    expected_error = pytest.raises(ClientConnectorCertificateError) if trust_source == "untrusted" else nullcontext()

    async def handle_request(request):
        return web.Response(text="ok")

    app = web.Application()
    app.router.add_get("/", handle_request)
    runner = web.AppRunner(app)
    await runner.setup()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        try:
            await web.SockSite(runner, sock, ssl_context=context).start()
            with profile:
                async with _http_client_with_tls(timeout=5) as session:
                    with expected_error:
                        async with session.get(f"https://127.0.0.1:{port}") as response:
                            assert response.status == 200
                            assert await response.text() == "ok"
        finally:
            await runner.cleanup()


@pytest.mark.parametrize("file_exists", [False, True])
def test_invalid_ca_file_keeps_bundled_roots(tmp_path, monkeypatch, caplog, file_exists):
    ca_file = tmp_path / "invalid.pem"
    if file_exists:
        ca_file.write_text("Not a certificate")
    ca_dir = tmp_path / "missing-certs"
    monkeypatch.setenv("MODAL_EXTRA_CA_CERT_FILE", str(ca_file))
    monkeypatch.setenv("MODAL_EXTRA_CA_CERT_DIR", str(ca_dir))
    bundled_roots = ssl.create_default_context(cafile=certifi.where()).get_ca_certs(binary_form=True)

    with caplog.at_level("WARNING", logger="modal-utils"):
        for _ in range(2):
            roots = create_client_ssl_context().get_ca_certs(binary_form=True)
            assert set(bundled_roots) <= set(roots)

    warnings = [message for message in caplog.messages if "MODAL_EXTRA_CA_CERT_" in message]
    assert len(warnings) == 2
    assert warnings[0].startswith(f"Ignoring MODAL_EXTRA_CA_CERT_FILE={str(ca_file)!r}: ")
    assert warnings[1].startswith(f"Ignoring MODAL_EXTRA_CA_CERT_DIR={str(ca_dir)!r}: ")


@pytest.mark.parametrize("explicit_close", [False, True])
def test_session_registry_releases_loop(explicit_close, monkeypatch):
    monkeypatch.setattr(ClientSessionRegistry, "_client_session_active", False)
    if hasattr(ClientSessionRegistry, "_client_session"):
        monkeypatch.setattr(ClientSessionRegistry, "_client_session", None)
    monkeypatch.setattr(ClientSessionRegistry, "_shutdown_unregister", None)

    async def cycle():
        session = ClientSessionRegistry.get_session()
        assert ClientSessionRegistry.get_session() is session
        refs = [weakref.ref(session), weakref.ref(asyncio.get_running_loop())]
        await asyncio.sleep(0)
        if explicit_close:
            await ClientSessionRegistry.close_session()
            await ClientSessionRegistry.close_session()
            assert session.closed
        return refs

    count = len(_shutdown_tasks)
    for _ in range(3):
        refs = asyncio.run(cycle())
        gc.collect()
        assert all(ref() is None for ref in refs)
        assert not ClientSessionRegistry._client_session_active
        assert len(_shutdown_tasks) <= count
