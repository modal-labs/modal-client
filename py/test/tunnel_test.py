# Copyright Modal Labs 2023

import pytest

from modal import forward
from modal.exception import InvalidError

from .supports.skip import skip_windows_unix_socket


def test_tunnel_outside_container(client):
    with pytest.raises(InvalidError):
        with forward(8000, client=client):
            pass


@skip_windows_unix_socket
def test_invalid_port_numbers(container_client):
    for port in (-1, 0, 65536):
        with pytest.raises(InvalidError):
            with forward(port, client=container_client):
                pass


@skip_windows_unix_socket
def test_create_tunnel(container_client):
    with forward(8000, client=container_client) as tunnel:
        assert tunnel.host == "8000.modal.test"
        assert tunnel.url == "https://8000.modal.test"


@skip_windows_unix_socket
def test_create_h3_tunnel(container_client):
    with forward(8000, client=container_client, _experimental_h3=True) as tunnel:
        assert tunnel.host == "8000.h3.modal.test"
        assert tunnel.url == "https://8000.h3.modal.test"


@skip_windows_unix_socket
@pytest.mark.parametrize("option", ["unencrypted", "h2_enabled"])
def test_h3_tunnel_refuses_tcp_only_options(container_client, option):
    with pytest.raises(InvalidError):
        with forward(8000, client=container_client, _experimental_h3=True, **{option: True}):
            pass
