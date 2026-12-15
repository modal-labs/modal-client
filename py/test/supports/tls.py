# Copyright Modal Labs 2026
import datetime
import hashlib
import ipaddress
import ssl

import certifi
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from modal._utils.ssl_utils import SANDBOX_EGRESS_CA_CERT_FILE_ENV


def _make_tls_server_context(tmp_path):
    tmp_path.mkdir()
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"modal sdk test {tmp_path.name} ca")])
    now = datetime.datetime.now(datetime.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(x509.KeyUsage(True, False, False, False, False, True, True, False, False), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ipaddress.IPv4Address("127.0.0.1"))]), critical=False
        )
        .sign(key, hashes.SHA256())
    )
    ca_file = tmp_path / "ca.pem"
    ca_file.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_file = tmp_path / "key.pem"
    key_file.write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )

    # This subject is already canonical; OpenSSL hashes the DER name without its outer sequence header.
    digest = hashlib.sha1(subject.public_bytes()[2:], usedforsecurity=False).digest()
    ca_dir = tmp_path / "certs"
    ca_dir.mkdir()
    (ca_dir / f"{int.from_bytes(digest[:4], 'little'):08x}.0").write_bytes(ca_file.read_bytes())

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(ca_file, key_file)
    return context, ca_file, ca_dir


def make_tls_server_context(tmp_path, monkeypatch, ca_env, trust_source):
    context, ca_file, ca_dir = _make_tls_server_context(tmp_path / "server")
    monkeypatch.setenv("MODAL_DISABLE_API_PROXY", "1")
    monkeypatch.delenv("MODAL_EXTRA_CA_CERT_FILE", raising=False)
    monkeypatch.delenv("MODAL_EXTRA_CA_CERT_DIR", raising=False)
    monkeypatch.delenv(SANDBOX_EGRESS_CA_CERT_FILE_ENV, raising=False)
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    if trust_source in ("bundled", "both"):
        monkeypatch.setattr(certifi, "where", lambda: str(ca_file))
    if ca_env is not None:
        if trust_source not in ("override", "both") and not ca_env.startswith("SSL_CERT_"):
            _, override_file, override_dir = _make_tls_server_context(tmp_path / "override")
        else:
            override_file, override_dir = ca_file, ca_dir
        monkeypatch.setenv(ca_env, str(override_file if ca_env.endswith("_FILE") else override_dir))
    return context
