# Copyright Modal Labs 2026
import os
import ssl
from functools import lru_cache

import certifi

from ..config import config
from .logger import logger


@lru_cache
def _warn_unusable_extra_ca(variable: str, path: str, reason: str) -> None:
    logger.warning(f"Ignoring {variable}={path!r}: {reason}")


def create_client_ssl_context() -> ssl.SSLContext:
    """Use certifi roots plus any CA certificates explicitly configured for Modal.

    Certifi provides public roots for systems whose Python trust store may not
    have the certificates needed to verify services such as Amazon S3.
    """
    context = ssl.create_default_context(cafile=certifi.where())
    load_extra_ca_certs(context, config.get("extra_ca_cert_file"), config.get("extra_ca_cert_dir"))
    return context


def load_extra_ca_certs(context: ssl.SSLContext, ca_file: str | None, ca_dir: str | None) -> None:
    if ca_file:
        try:
            context.load_verify_locations(cafile=ca_file)
        except (OSError, ValueError) as exc:
            _warn_unusable_extra_ca("MODAL_EXTRA_CA_CERT_FILE", ca_file, str(exc))
    if ca_dir:
        # OpenSSL loads capath certificates lazily and does not reject a missing directory here.
        if os.path.isdir(ca_dir):
            context.load_verify_locations(capath=ca_dir)
        else:
            _warn_unusable_extra_ca("MODAL_EXTRA_CA_CERT_DIR", ca_dir, "directory does not exist or is inaccessible")
