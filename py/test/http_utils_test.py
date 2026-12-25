# Copyright Modal Labs 2026
import asyncio
import gc
import os
import pytest
import socket
import ssl
import sys
import weakref
from contextlib import nullcontext

import certifi
from aiohttp import ClientConnectorCertificateError, ClientTimeout, web

from modal._utils import http_utils
from modal._utils.async_utils import _shutdown_tasks
from modal._utils.http_utils import ClientSessionRegistry, _http_client_with_tls, run_temporary_http_server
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


@pytest.fixture
def empty_session_registry(monkeypatch):
    for slot in (ClientSessionRegistry, http_utils._UnboundedSession):
        monkeypatch.setattr(slot, "_client_session_active", False)
        if hasattr(slot, "_client_session"):
            monkeypatch.setattr(slot, "_client_session", None)
        monkeypatch.setattr(slot, "_shutdown_unregister", None)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_proxy", [False, True])
async def test_held_requests_do_not_block_others(empty_session_registry, monkeypatch, use_proxy):
    async def serve(reader, writer):
        request = await reader.readuntil(b"\r\n\r\n")
        assert request.startswith(b"CONNECT ") == use_proxy
        if use_proxy:
            writer.write(b"HTTP/1.1 200 OK\r\n\r\n")
            request = await reader.readuntil(b"\r\n\r\n")
        if b" /held " in request:
            await barrier.wait()  # Every held request has arrived.
            await barrier.wait()  # The test lets them finish.
        writer.write(b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n")
        writer.close()

    async def fetch(path, unbounded, timeout=None):
        session = ClientSessionRegistry.get_session(unbounded=unbounded)
        async with session.get(host + path, timeout=ClientTimeout(total=timeout)) as response:
            return response.status

    server = await asyncio.start_server(serve, "127.0.0.1", 0, backlog=128)
    host = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    monkeypatch.setenv("MODAL_DISABLE_API_PROXY", "" if use_proxy else "1")
    monkeypatch.setenv("https_proxy", host)
    async with asyncio.timeout(10):
        for unbounded, num_held in [(True, 101), (False, 100)]:
            barrier = asyncio.Barrier(num_held + 1)
            held = [asyncio.create_task(fetch("/held", unbounded)) for _ in range(num_held)]
            await barrier.wait()
            assert await fetch("/", unbounded=True) == 204
            # 100 held requests use every connection the shared session allows.
            with nullcontext() if unbounded else pytest.raises(TimeoutError):
                assert await fetch("/", unbounded=False, timeout=5 if unbounded else 0.1) == 204
            await barrier.wait()
            assert await asyncio.gather(*held) == [204] * num_held
    await ClientSessionRegistry.close_session()
    await ClientSessionRegistry.close_session(unbounded=True)
    server.close()


@pytest.mark.parametrize("unbounded", [False, True])
@pytest.mark.parametrize("explicit_close", [False, True])
def test_session_registry_releases_loop(explicit_close, unbounded, empty_session_registry):
    async def cycle():
        session = ClientSessionRegistry.get_session(unbounded=unbounded)
        assert ClientSessionRegistry.get_session(unbounded=unbounded) is session
        refs = [weakref.ref(session), weakref.ref(asyncio.get_running_loop())]
        await asyncio.sleep(0)
        if explicit_close:
            await ClientSessionRegistry.close_session(unbounded=unbounded)
            await ClientSessionRegistry.close_session(unbounded=unbounded)
            assert session.closed
        return refs

    count = len(_shutdown_tasks)
    for _ in range(3):
        refs = asyncio.run(cycle())
        gc.collect()
        assert all(ref() is None for ref in refs)
        assert not ClientSessionRegistry._client_session_active
        assert len(_shutdown_tasks) <= count


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork is not available on this platform")
@pytest.mark.asyncio
@pytest.mark.parametrize("unbounded", [False, True])
async def test_session_registry_resets_after_fork(unbounded):
    script = f"""import asyncio, os, sys, weakref
from modal._utils.http_utils import ClientSessionRegistry
async def fetch():
    s = ClientSessionRegistry.get_session(unbounded={unbounded})
    async with s.get(sys.argv[1]) as r:
        assert await r.text() == "ok"
    return weakref.ref(s)
runner = asyncio.Runner()
parent_ref = runner.run(fetch())
if (pid := os.fork()) == 0:
    child_runner = asyncio.Runner()
    child_ref = child_runner.run(fetch())
    assert child_ref() is not None and child_ref() is not parent_ref()
    if sys.platform == "linux": runner.close()
    assert not child_ref().closed
    assert child_runner.run(fetch())() is child_ref()
    child_runner.close()
    os._exit(0)
assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
assert runner.run(asyncio.wait_for(fetch(), timeout=4))() is parent_ref()
runner.close()"""

    async def ok(_):
        return web.Response(text="ok")

    app = web.Application()
    app.router.add_get("/", ok)
    async with run_temporary_http_server(app) as host:
        proc = await asyncio.create_subprocess_exec(sys.executable, "-c", script, host, stderr=asyncio.subprocess.PIPE)
        _, stderr = await asyncio.wait_for(proc.communicate(), timeout=30)
    assert proc.returncode == 0, stderr.decode()
    assert stderr == b"", stderr.decode()
