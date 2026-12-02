# Copyright Modal Labs 2022
import asyncio
import json
import os
import platform
import pytest
import re
import shutil
import sys
import threading
from collections.abc import Callable, Sequence
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Literal, get_args
from unittest import mock

from google.protobuf.empty_pb2 import Empty

import modal
from modal import App, Dict, Image, Secret
from modal._image import (
    LATEST_IMAGE_BUILDER_VERSION,
    SUPPORTED_PYTHON_SERIES,
    ImageBuilderVersion,
    _base_image_config,
    _dockerhub_python_version,
    _FailedBuildAttempt,
    _get_modal_requirements_path,
    _validate_python_version,
)
from modal._serialization import serialize, serialize_data_format
from modal._utils.async_utils import synchronizer
from modal.client import Client
from modal.exception import (
    ExecutionError,
    ImageBuildError,
    InvalidError,
    ModuleNotMountable,
    NotFoundError,
    RemoteError,
    VersionError,
)
from modal.file_pattern_matcher import FilePatternMatcher
from modal.mount import PYTHON_STANDALONE_VERSIONS
from modal.runner import deploy_app
from modal_proto import api_pb2

from .supports.skip import skip_windows

# Avoid parametrizing tests over ImageBuilderVersion not supported by current Python
PYTHON_MAJOR_MINOR = "{}.{}".format(*sys.version_info)
SUPPORTED_IMAGE_BUILDER_VERSIONS = [
    v for v in get_args(ImageBuilderVersion) if PYTHON_MAJOR_MINOR in SUPPORTED_PYTHON_SERIES[v]
]


def test_supported_python_series():
    for builder_version in get_args(ImageBuilderVersion):
        assert set(SUPPORTED_PYTHON_SERIES[builder_version]) <= set(PYTHON_STANDALONE_VERSIONS[builder_version])


def build_image(image: Image, client: Client) -> None:
    with App().run(client=client) as app:
        image.build(app)


def get_image_layers(image_id: str, servicer) -> list[api_pb2.Image]:
    """Follow pointers to the previous image recursively in the servicer's list of images,
    and return a list of image layers from top to bottom."""

    result = []

    while True:
        if image_id not in servicer.images:
            break

        image = servicer.images[image_id]
        result.append(servicer.images[image_id])

        if not image.base_images:
            break

        image_id = image.base_images[0].image_id

    return result


def get_all_dockerfile_commands(image_id: str, servicer) -> str:
    layers = get_image_layers(image_id, servicer)
    return "\n".join([cmd for layer in layers for cmd in layer.dockerfile_commands])


def copy_uv_directory(source, tmp_path) -> Path:
    # Given that these uv.lock files are used only for testing and not in prod, we
    # do not want to trigger dependabot alerts. To prevent the alert, we name the lock files
    # `uv_lock.txt` and when the test runs, we create a temporary directory and rename the
    # file back to `uv.lock`

    uv_lock_project_dir = tmp_path / "uv_project"
    shutil.copytree(source, uv_lock_project_dir)
    uv_lock_text = uv_lock_project_dir / "uv_lock.txt"
    uv_lock_text.rename(uv_lock_project_dir / "uv.lock")
    return uv_lock_project_dir


@pytest.fixture
def uv_lock_project_dir(tmp_path) -> Path:
    uv_project_path = os.path.join(os.path.dirname(__file__), "supports", "uv_lock_project")
    return copy_uv_directory(uv_project_path, tmp_path)


@pytest.fixture
def uv_lock_no_modal_dir(tmp_path) -> Path:
    uv_project_path = os.path.join(os.path.dirname(__file__), "supports", "uv_lock_no_modal")
    return copy_uv_directory(uv_project_path, tmp_path)


@pytest.fixture
def uv_lock_workspace_dir(tmp_path) -> Path:
    uv_project_path = os.path.join(os.path.dirname(__file__), "supports", "uv_lock_workspace")
    return copy_uv_directory(uv_project_path, tmp_path)


@pytest.fixture(params=SUPPORTED_IMAGE_BUILDER_VERSIONS)
def builder_version(request, server_url_env, modal_config):
    builder_version = request.param
    if (
        builder_version != LATEST_IMAGE_BUILDER_VERSION
        and platform.system() == "Darwin"
        and platform.machine() == "x86_64"
    ):
        pytest.skip(f"Skipping Image test for {builder_version} on Darwin x86_64")
    with modal_config():
        with mock.patch("test.conftest.ImageBuilderVersion", Literal[builder_version]):  # type: ignore
            yield builder_version


def test_python_version_validation(builder_version):
    assert _validate_python_version(None, builder_version) == "{}.{}".format(*sys.version_info)
    assert _validate_python_version("3.12", builder_version) == "3.12"
    assert _validate_python_version("3.12.0", builder_version) == "3.12.0"

    with pytest.raises(InvalidError, match="Unsupported Python version"):
        _validate_python_version("3.7", builder_version)

    with pytest.raises(InvalidError, match="Python version must be specified as a string"):
        _validate_python_version(3.10, builder_version)  # type: ignore

    with pytest.raises(InvalidError, match="Invalid Python version"):
        _validate_python_version("3.10.2.9", builder_version)

    with pytest.raises(InvalidError, match="Invalid Python version"):
        _validate_python_version("3.10.x", builder_version)

    with pytest.raises(InvalidError, match="Python version must be specified as 'major.minor'"):
        _validate_python_version("3.10.5", builder_version, allow_micro_granularity=False)

    with pytest.raises(InvalidError, match="Free threaded Python is not supported with Image.debian_slim"):
        _validate_python_version("3.14t", builder_version, allow_free_threading=False, caller_name="Image.debian_slim")

    with pytest.raises(InvalidError, match="Free threaded Python is not supported"):
        _validate_python_version("3.14.2t", builder_version, allow_free_threading=False, allow_micro_granularity=True)


@pytest.mark.parametrize("builder_version", get_args(ImageBuilderVersion))
@pytest.mark.parametrize("python_version,python_series", [("3.10", "3.10"), ("3.10.8", "3.10"), ("3.10t", "3.10t")])
def test_python_310_unsupported(
    servicer, client, server_url_env, modal_config, builder_version, python_version, python_series
):
    with modal_config():
        with mock.patch("test.conftest.ImageBuilderVersion", Literal[builder_version]):  # type: ignore
            images = (
                [Image.from_registry("ubuntu", add_python="3.10t")]
                if python_version.endswith("t")
                else [
                    Image.debian_slim(python_version),
                    Image.micromamba(python_version),
                ]
            )
            if python_version == "3.10":
                images.append(Image.from_registry("ubuntu", add_python=python_version))
            for image in images:
                with pytest.raises(InvalidError) as excinfo:
                    build_image(image, client)
                assert str(excinfo.value) == (
                    f"Python {python_series} is not supported by Modal 1.7.0 and later."
                    " Use Python 3.11 or newer, or pin `modal<1.7.0`"
                    f" to keep deploying Python {python_series} Images."
                )
                assert "builder" not in str(excinfo.value)

            with mock.patch.object(sys, "version_info", (3, 10, 0)):
                with pytest.raises(InvalidError, match="Python 3.10 is not supported by Modal 1.7.0 and later"):
                    build_image(Image.debian_slim(), client)


def test_python_version_validation_free_threading():
    assert (
        _validate_python_version("3.14.2t", "PREVIEW", allow_free_threading=True, allow_micro_granularity=True)
        == "3.14.2t"
    )
    assert (
        _validate_python_version("3.15.0t", "PREVIEW", allow_free_threading=True, allow_micro_granularity=True)
        == "3.15.0t"
    )
    assert (
        _validate_python_version("3.15.0t", "2025.06", allow_free_threading=True, allow_micro_granularity=True)
        == "3.15.0t"
    )


def test_dockerhub_python_version(builder_version):
    assert _dockerhub_python_version(builder_version, "3.11.8") == "3.11.8"

    expected_3_11_full = {
        "2023.12": "3.11.0",
        "2024.04": "3.11.8",
        "2024.10": "3.11.10",
        "2025.06": "3.11.12",
        "2026.10": "3.11",
        "PREVIEW": "3.11",
    }[builder_version]
    assert _dockerhub_python_version(builder_version, "3.11") == expected_3_11_full

    if builder_version == "2025.06":
        assert _dockerhub_python_version(builder_version, "3.15") == "3.15.0"
    if builder_version > "2025.06":
        assert _dockerhub_python_version(builder_version, "3.15") == "3.15"

    v = _dockerhub_python_version(builder_version, None).split(".")

    if builder_version > "2025.06":
        assert len(v) == 2
    else:
        assert len(v) == 3

    assert (int(v[0]), int(v[1])) == sys.version_info[:2]


def test_image_base(builder_version, servicer, client, test_dir):
    constructors = [
        (Image.debian_slim, ()),
        (Image.from_registry, ("ubuntu",)),
        (Image.from_dockerfile, (test_dir / "supports" / "test-dockerfile",)),
        (Image.micromamba, ()),
    ]
    for meth, args in constructors:
        image = meth(*args)  # type: ignore
        build_image(image, client)
        commands = get_all_dockerfile_commands(image.object_id, servicer)
        if builder_version <= "2024.10":
            assert "COPY /modal_requirements.txt /modal_requirements.txt" in commands
            if builder_version == "2023.12":
                assert "pip install -r /modal_requirements.txt" in commands
            else:
                assert "rm /modal_requirements.txt" in commands
                if builder_version == "2024.04":
                    assert "pip install --no-cache --no-deps -r /modal_requirements.txt" in commands
                else:
                    assert (
                        "uv pip install --system --compile-bytecode --no-cache --no-deps -r /modal_requirements.txt"
                    ) in commands
        else:
            assert "modal_requirements.txt" not in commands


def test_from_scratch(builder_version, servicer, client):
    image = Image.from_scratch()
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert len(layers) == 1
    assert layers[0].dockerfile_commands == ["FROM scratch"]


@pytest.mark.parametrize("python_version", [None, "3.11", "3.11.4"])
def test_python_version(builder_version, servicer, client, python_version):
    local_python = "{}.{}".format(*sys.version_info)
    expected_python = local_python if python_version is None else python_version

    image = Image.debian_slim() if python_version is None else Image.debian_slim(python_version)
    expected_dockerhub_python = _dockerhub_python_version(builder_version, expected_python)
    expected_dockerhub_debian = _base_image_config("debian", builder_version)
    assert expected_dockerhub_python.startswith(expected_python)
    build_image(image, client)
    commands = get_all_dockerfile_commands(image.object_id, servicer)
    assert re.match(rf"FROM python:{expected_dockerhub_python}-slim-{expected_dockerhub_debian}", commands)

    image = Image.micromamba() if python_version is None else Image.micromamba(python_version)
    build_image(image, client)
    commands = get_all_dockerfile_commands(image.object_id, servicer)
    assert re.search(rf"install.* python={expected_python}", commands)


def test_image_python_packages(builder_version, servicer, client):
    image = (
        Image.debian_slim()
        .pip_install("sklearn[xyz]")
        .pip_install("numpy", "scipy", extra_index_url="https://xyz", find_links="https://abc?q=123", pre=True)
        .pip_install("flash-attn", extra_options="--no-build-isolation --no-cache-dir")
        .pip_install("pandas", pre=True)
    )
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert any("pip install 'sklearn[xyz]'" in cmd for cmd in layers[3].dockerfile_commands)
    assert any(
        "pip install numpy scipy --find-links 'https://abc?q=123' --extra-index-url https://xyz --pre" in cmd
        for cmd in layers[2].dockerfile_commands
    )
    assert any(
        "pip install flash-attn --no-build-isolation --no-cache-dir" in cmd for cmd in layers[1].dockerfile_commands
    )
    assert any("pip install pandas" + 2 * " " + "--pre" in cmd for cmd in layers[0].dockerfile_commands)

    with pytest.raises(InvalidError, match="try the `extra_options` parameter instead"):
        Image.debian_slim().pip_install("--no-build-isolation", "flash-attn")


def test_image_uv_python_packages(builder_version, servicer, client, test_dir):
    requirements = test_dir / "supports" / "test-requirements.txt"
    image = (
        Image.debian_slim()
        .uv_pip_install("sklearn[xyz]")
        .uv_pip_install("numpy", "scipy", extra_index_url="https://xyz", find_links="https://abc?q=123", pre=True)
        .uv_pip_install("flash-attn", extra_options="--no-build-isolation")
        .uv_pip_install("pandas", pre=True)
        .uv_pip_install(requirements=[requirements, requirements])
    )
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert any(
        "/.uv/uv pip install --python $(command -v python) --compile-bytecode 'sklearn[xyz]'" in cmd
        for cmd in layers[4].dockerfile_commands
    )
    assert any(
        "/.uv/uv pip install --python $(command -v python) --compile-bytecode "
        "--find-links 'https://abc?q=123' --extra-index-url https://xyz --prerelease allow numpy scipy" in cmd
        for cmd in layers[3].dockerfile_commands
    )
    assert any(
        "/.uv/uv pip install --python $(command -v python) --compile-bytecode --no-build-isolation flash-attn" in cmd
        for cmd in layers[2].dockerfile_commands
    )
    assert any(
        "/.uv/uv pip install --python $(command -v python) --compile-bytecode --prerelease allow pandas" in cmd
        for cmd in layers[1].dockerfile_commands
    )
    assert any(
        "/.uv/uv pip install --python $(command -v python) --compile-bytecode --requirements "
        "/.uv/0/test-requirements.txt" in cmd
        for cmd in layers[0].dockerfile_commands
    )
    assert any(
        "COPY /.0_test-requirements.txt /.uv/0/test-requirements.txt" in cmd for cmd in layers[0].dockerfile_commands
    )
    assert any(
        "COPY /.1_test-requirements.txt /.uv/1/test-requirements.txt" in cmd for cmd in layers[0].dockerfile_commands
    )


def test_image_uv_python_requirements_error():
    with pytest.raises(InvalidError, match="requirements must be None or a list of strings"):
        Image.debian_slim().uv_pip_install(requirements="requirements.txt")  # type: ignore


def test_run_commands_secrets_type_validation(builder_version, servicer, client):
    # Happy case
    Image.debian_slim().run_commands("echo hi", secrets=[Secret.from_dict({"xyz": "123"}), Secret.from_name("foo")])

    with pytest.raises(InvalidError):
        Image.debian_slim().run_commands(
            "echo hi",
            secrets=[
                Secret.from_dict({"xyz": "123"}),
                Secret.from_name("foo"),
                Dict.from_name("mydict"),  # type: ignore
            ],  # Dict is not a valid Secret
        )


@pytest.mark.parametrize(
    "env,secrets,expected",
    [
        (None, None, 0),
        ({"EV1": "ev1"}, None, 1),
        ({"EV1": "ev1", "EV2": "ev2"}, None, 1),
        ({"EV1": "ev1"}, [Secret.from_dict({"S1": "s1"})], 2),
        ({"EV1": "ev1"}, [Secret.from_dict({"S1": "s1"}), Secret.from_dict({"S2": "s2"})], 3),
    ],
)
def test_env_parameter_conversion(builder_version, servicer, client, env, secrets, expected):
    """Test that env parameter is properly converted to secrets."""
    image = Image.debian_slim().run_commands("echo $FOO", env=env, secrets=secrets)
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert len(layers[0].secret_ids) == expected


def test_wrong_type(builder_version, servicer, client):
    image = Image.debian_slim()
    for m in [image.pip_install, image.apt_install, image.run_commands]:
        m(["xyz"])  # type: ignore
        m("xyz")  # type: ignore
        m("xyz", ["def", "foo"], "ghi")  # type: ignore
        with pytest.raises(InvalidError):
            m(3)  # type: ignore
        with pytest.raises(InvalidError):
            m([3])  # type: ignore
        with pytest.raises(InvalidError):
            m([["double-nested-package"]])  # type: ignore


def test_image_construction_error_on_class_call():
    # Calling an instance method directly on the Image class (instead of on a constructed
    # image instance) should raise a clear error rather than the obscure AttributeError
    # that synchronicity's proxy would otherwise produce.
    with pytest.raises(InvalidError, match="factory"):
        Image.pip_install("pandas")  # type: ignore

    with pytest.raises(InvalidError, match="factory"):
        Image.add_local_file("local.txt", "/remote.txt")  # type: ignore

    with pytest.raises(TypeError, match="self"):
        Image.micromamba_install()  # type: ignore

    with pytest.raises(InvalidError, match="factory"):
        Image.micromamba_install("foo")  # type: ignore


def assert_metadata(image, expected_metadata):
    # TODO: change this to use public property workdir when/if we introduce one
    _image = synchronizer._translate_in(image)
    assert _image._metadata == expected_metadata


def test_image_from_id(builder_version, servicer, client):
    image = Image.debian_slim().pip_install("numpy")
    dummy_metadata = api_pb2.ImageMetadata(
        workdir="/proj",
        python_packages={"fastapi": "0.100.0"},
        python_version_info="Python 3.11.8 (main, Feb 25 2024, 03:55:37) [Clang 17.0.6 ]",
    )
    with servicer.intercept() as ctx:
        build_image(image, client)

        ctx.add_response(
            "ImageFromId",
            api_pb2.ImageFromIdResponse(
                image_id=image.object_id,
                metadata=dummy_metadata,
            ),
        )

        image_from_id = Image.from_id(image.object_id, client)
        build_image(image_from_id, client)
        assert image_from_id.object_id == image.object_id
        assert_metadata(image_from_id, dummy_metadata)


def test_image_requirements_txt(builder_version, servicer, client):
    requirements_txt = os.path.join(os.path.dirname(__file__), "supports/test-requirements.txt")
    image = Image.debian_slim().pip_install_from_requirements(requirements_txt)
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)

    assert any("COPY /.requirements.txt /.requirements.txt" in cmd for cmd in layers[0].dockerfile_commands)
    assert any("pip install -r /.requirements.txt" in cmd for cmd in layers[0].dockerfile_commands)
    assert any(b"banana" in f.data for f in layers[0].context_files)


def test_empty_install(builder_version, servicer, client):
    # Install functions with no packages should be ignored.
    image = (
        Image.debian_slim()
        .pip_install()
        .pip_install([], [], [], [])
        .apt_install([])
        .run_commands()
        .micromamba_install()
    )
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert len(layers) == 1


def test_debian_slim_apt_install(builder_version, servicer, client):
    image = Image.debian_slim().pip_install("numpy").apt_install("git", "ssh").pip_install("scikit-learn")
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert any("pip install scikit-learn" in cmd for cmd in layers[0].dockerfile_commands)
    assert any("apt-get install -y git ssh" in cmd for cmd in layers[1].dockerfile_commands)
    assert any("pip install numpy" in cmd for cmd in layers[2].dockerfile_commands)


def test_from_registry_add_python(builder_version, servicer, client):
    image = Image.from_registry("ubuntu", add_python="3.11")
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    commands = layers[0].dockerfile_commands
    assert layers[0].context_mount_id == "mo-py311"
    assert any("COPY /python/. /usr/local" in cmd for cmd in commands)
    # Newer standalone releases ship a `python` binary, so the symlink would fail
    has_symlink = any("ln -s /usr/local/bin/python3" in cmd for cmd in commands)
    assert has_symlink == (builder_version <= "2025.06")
    if builder_version > "2025.06":
        assert commands[0] == "FROM base"
        assert len(layers) == 2
        assert layers[1].dockerfile_commands == ["FROM ubuntu"]
        assert not layers[1].context_mount_id
    else:
        assert commands[0] == "FROM ubuntu"
        assert len(layers) == 1

    if builder_version >= "2024.10":
        image = Image.from_registry("ubuntu", add_python="3.13")
        build_image(image, client)
        layers = get_image_layers(image.object_id, servicer)
        commands = layers[0].dockerfile_commands
        assert layers[0].context_mount_id == "mo-py313"
        assert any("COPY /python/. /usr/local" in cmd for cmd in commands)
        assert not any("ln -s /usr/local/bin/python3" in cmd for cmd in commands)


def test_from_registry_add_python_downstream_layers(builder_version, servicer, client):
    image = (
        Image.from_registry("ubuntu", add_python="3.12", setup_dockerfile_commands=["RUN echo setup"])
        .pip_install("numpy")
        .run_commands("echo hello")
        .env({"FOO": "bar"})
    )
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)

    assert any("ENV FOO=bar" in cmd for cmd in layers[0].dockerfile_commands)
    assert any("echo hello" in cmd for cmd in layers[1].dockerfile_commands)
    assert any("pip install numpy" in cmd for cmd in layers[2].dockerfile_commands)
    for layer in layers[:3]:
        assert layer.dockerfile_commands[0] == "FROM base"
        assert not layer.context_mount_id

    python_layer = layers[3]
    assert python_layer.context_mount_id == "mo-py312"
    assert "RUN echo setup" in python_layer.dockerfile_commands
    assert any("COPY /python/. /usr/local" in cmd for cmd in python_layer.dockerfile_commands)
    if builder_version > "2025.06":
        assert python_layer.dockerfile_commands[0] == "FROM base"
        assert len(layers) == 5
        assert layers[4].dockerfile_commands == ["FROM ubuntu"]
    else:
        assert python_layer.dockerfile_commands[0] == "FROM ubuntu"
        assert len(layers) == 4


def test_from_registry_add_python_shares_registry_layer(builder_version, servicer, client):
    image_311 = Image.from_registry("ubuntu", add_python="3.11").pip_install("numpy")
    image_312 = Image.from_registry("ubuntu", add_python="3.12").pip_install("numpy")
    build_image(image_311, client)
    build_image(image_312, client)
    python_layer_311 = get_image_layers(image_311.object_id, servicer)[1]
    python_layer_312 = get_image_layers(image_312.object_id, servicer)[1]

    if builder_version > "2025.06":
        # Only the Python layers differ; both are built on the same registry layer.
        assert python_layer_311.base_images[0].image_id == python_layer_312.base_images[0].image_id
        assert len(servicer.images) == 5
    else:
        assert not python_layer_311.base_images and not python_layer_312.base_images
        assert len(servicer.images) == 4


@pytest.mark.parametrize("copy", [True, False])
def test_from_registry_add_python_add_local_file(builder_version, servicer, client, tmp_path_with_content, copy):
    image = (
        Image.from_registry("ubuntu", add_python="3.12")
        .pip_install("numpy")
        .add_local_file(tmp_path_with_content / "data.txt", "/data.txt", copy=copy)
    )
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)

    if copy:
        assert layers[0].dockerfile_commands == ["FROM base", "COPY . /"]
        assert set(servicer.mount_contents[layers[0].context_mount_id]) == {"/data.txt"}
        layers = layers[1:]
    else:
        assert len(image._mount_layers) == 1
        assert set(servicer.mount_contents[image._mount_layers[0].object_id]) == {"/data.txt"}

    assert any("pip install numpy" in cmd for cmd in layers[0].dockerfile_commands)
    assert layers[1].context_mount_id == "mo-py312"
    assert len(layers) == (3 if builder_version > "2025.06" else 2)


def test_from_registry_add_python_chained_registry_credentials(builder_version, servicer, client):
    image_tag = "000000000000.dkr.ecr.us-east-1.amazonaws.com/my-private-registry:latest"
    image = Image.from_aws_ecr(
        image_tag,
        secret=Secret.from_dict({"AWS_ACCESS_KEY_ID": "", "AWS_SECRET_ACCESS_KEY": ""}),
        add_python="3.12",
    ).pip_install("numpy")
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)

    assert any("pip install numpy" in cmd for cmd in layers[0].dockerfile_commands)
    assert not layers[0].image_registry_config.registry_auth_type
    assert layers[-1].dockerfile_commands[0] == f"FROM {image_tag}"
    for layer in layers[1:]:
        assert layer.image_registry_config.registry_auth_type == api_pb2.REGISTRY_AUTH_TYPE_AWS


def test_from_registry_empty_add_python(builder_version, servicer, client):
    image = Image.from_registry("ubuntu", add_python="")
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert len(layers) == 1
    assert layers[0].dockerfile_commands[0] == "FROM ubuntu"
    assert not layers[0].context_mount_id
    assert not any("COPY /python/. /usr/local" in cmd for cmd in layers[0].dockerfile_commands)


def test_from_registry_unsupported_add_python(builder_version, servicer, client):
    image = Image.from_registry("ubuntu", add_python="3.9")
    with pytest.raises(InvalidError, match="Unsupported"):
        build_image(image, client)
    assert not servicer.images


def test_image_pip_install_pyproject(builder_version, servicer, client):
    pyproject_toml = os.path.join(os.path.dirname(__file__), "supports/test-pyproject.toml")
    image = Image.debian_slim().pip_install_from_pyproject(pyproject_toml)
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert any("pip install 'banana >=1.2.0' 'potato >=0.1.0'" in cmd for cmd in layers[0].dockerfile_commands)


def test_image_pip_install_pyproject_with_optionals(builder_version, servicer, client):
    pyproject_toml = os.path.join(os.path.dirname(__file__), "supports/test-pyproject.toml")
    image = Image.debian_slim().pip_install_from_pyproject(pyproject_toml, optional_dependencies=["dev", "test"])
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert any(
        "pip install 'banana >=1.2.0' 'linting-tool >=0.0.0' 'potato >=0.1.0' 'pytest >=1.2.0'" in cmd
        for cmd in layers[0].dockerfile_commands
    )
    assert not (any("'mkdocs >=1.4.2'" in cmd for cmd in layers[0].dockerfile_commands))


def test_image_pip_install_private_repos(builder_version, servicer, client):
    with pytest.raises(InvalidError):
        Image.debian_slim().pip_install_private_repos(
            "github.com/ecorp/private-one@1.0.0",
            git_user="erikbern",
            secrets=[],  # Invalid: missing secret
        )

    bad_repo_refs = [
        "ecorp/private-one@1.0.0",
        "gitspace.com/corp/private-one@1.0.0",
    ]
    for invalid_ref in bad_repo_refs:
        with pytest.raises(InvalidError):
            Image.debian_slim().pip_install_private_repos(
                invalid_ref,
                git_user="erikbern",
                secrets=[Secret.from_name("test-gh-read")],
            )

    image = Image.debian_slim().pip_install_private_repos(
        "github.com/corp/private-one@1.0.0",
        "gitlab.com/corp2/private-two@0.0.2",
        git_user="erikbern",
        secrets=[
            Secret.from_dict({"GITHUB_TOKEN": "not-a-secret"}),
            Secret.from_dict({"GITLAB_TOKEN": "not-a-secret"}),
        ],
    )

    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert len(layers[0].secret_ids) == 2
    assert any(
        'pip install "git+https://erikbern:$GITHUB_TOKEN@github.com/corp/private-one@1.0.0"' in cmd
        for cmd in layers[0].dockerfile_commands
    )
    assert any(
        'pip install "git+https://erikbern:$GITLAB_TOKEN@gitlab.com/corp2/private-two@0.0.2"' in cmd
        for cmd in layers[0].dockerfile_commands
    )


def test_dockerfile_image(builder_version, servicer, client):
    path = os.path.join(os.path.dirname(__file__), "supports/test-dockerfile")
    image = Image.from_dockerfile(path)
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    if builder_version > "2025.06":
        # Without add_python, there is no layer on top of the Dockerfile's layers.
        assert len(layers) == 2
        assert layers[0].dockerfile_commands[0] == "FROM base"
        assert any("RUN pip install numpy" in cmd for cmd in layers[0].dockerfile_commands)
        assert layers[1].dockerfile_commands == ["FROM python:3.10-slim-bullseye"]
    else:
        assert len(layers) == 2
        assert layers[1].dockerfile_commands[0] == "FROM python:3.10-slim-bullseye"
        assert any("RUN pip install numpy" in cmd for cmd in layers[1].dockerfile_commands)


@pytest.mark.parametrize(
    "contents",
    [
        "FROM python:3.12-slim AS app\nFROM debian:bookworm-slim\nCOPY --from=app /usr/local /usr/local\n",
        "ARG PY=3.12\nFROM python:${PY}-slim\nARG PY\nRUN echo $PY\n",
        "# syntax=docker/dockerfile:1\nFROM python:3.12-slim\nRUN echo hi\n",
        "# escape=`\nFROM python:3.12-slim\nRUN echo hi\n",
        "FROM \\\n    python:3.12-slim\nRUN echo hi\n",
        "FROM python:3.12-slim AS app\nRUN echo hi\n",
        "FROM python:3.12-slim AS app\nRUN echo $((1<<2))\nFROM debian:bookworm-slim\n",
        'FROM python:3.12-slim AS app\nRUN echo "x <<EOF"\nFROM debian:bookworm-slim\n',
        "FROM python:3.12-slim\nRUN \\\n    cat <<EOF > /x\nFROM nothing\nEOF\n",
    ],
    ids=[
        "multi-stage",
        "global-arg",
        "syntax-directive",
        "escape-directive",
        "continued-from",
        "stage-alias",
        "shift-not-heredoc",
        "quoted-heredoc-marker",
        "from-in-heredoc",
    ],
)
def test_dockerfile_image_not_split(builder_version, servicer, client, tmp_path, contents):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text(contents)
    image = Image.from_dockerfile(dockerfile)
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert len(layers) == (1 if builder_version > "2025.06" else 2)
    assert layers[-1].dockerfile_commands == contents.split("\n")


@pytest.mark.parametrize(
    "contents, expected_commands",
    [
        (
            "from python:3.12-slim\nRUN \\\n    cat <<EOF > /x\nhello\nEOF\n",
            ["FROM base", "RUN \\", "    cat <<EOF > /x", "hello", "EOF", ""],
        ),
    ],
    ids=["heredoc-in-continuation"],
)
def test_dockerfile_image_split(builder_version, servicer, client, tmp_path, contents, expected_commands):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text(contents)
    image = Image.from_dockerfile(dockerfile)
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    if builder_version > "2025.06":
        assert len(layers) == 2
        assert layers[0].dockerfile_commands == expected_commands
        assert layers[1].dockerfile_commands == [contents.split("\n")[0]]
    else:
        assert len(layers) == 2
        assert layers[1].dockerfile_commands == contents.split("\n")


def test_dockerfile_image_split_ignores_header_comments(builder_version, servicer, client, tmp_path):
    variants = [
        "FROM python:3.12-slim\nRUN echo 0\n",
        "# Service: billing-worker\n# Owner: platform\nFROM python:3.12-slim\nRUN echo 1\n",
        "\n\nFROM python:3.12-slim\nRUN echo 2\n",
        "  # indented comment\n   \nFROM python:3.12-slim\nRUN echo 3\n",
    ]
    for i, contents in enumerate(variants):
        dockerfile = tmp_path / f"Dockerfile{i}"
        dockerfile.write_text(contents)
        build_image(Image.from_dockerfile(dockerfile), client)

    root_images = [im for im in servicer.images.values() if not im.base_images]
    if builder_version > "2025.06":
        assert [im.dockerfile_commands for im in root_images] == [["FROM python:3.12-slim"]]
    else:
        assert len(root_images) == len(variants)


def test_dockerfile_image_split_from_only(builder_version, servicer, client, tmp_path):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM python:3.12-slim\n# trailing comment\n")
    image = Image.from_dockerfile(dockerfile)
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    if builder_version > "2025.06":
        assert len(layers) == 1
        assert layers[0].dockerfile_commands == ["FROM python:3.12-slim"]
    else:
        assert len(layers) == 2
        assert layers[1].dockerfile_commands == ["FROM python:3.12-slim", "# trailing comment", ""]


def test_dockerfile_image_unsupported_add_python(builder_version, servicer, client, tmp_path):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM ubuntu\nRUN echo hi\n")
    image = Image.from_dockerfile(dockerfile, add_python="3.9")
    with pytest.raises(InvalidError, match="Unsupported"):
        build_image(image, client)
    assert not servicer.images


_STATIC_REGISTRY_SECRET = {"REGISTRY_USERNAME": "a", "REGISTRY_PASSWORD": "b"}


def test_dockerfile_image_registry_secret_not_split(builder_version, servicer, client, tmp_path):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("ARG TAG=latest\nFROM ghcr.io/my-org/my-image:${TAG}\nRUN echo hi\n")
    image = Image.from_dockerfile(dockerfile, registry_secret=Secret.from_dict(_STATIC_REGISTRY_SECRET))
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    # The whole Dockerfile builds in the bottom layer, so that layer pulls with the Secret
    assert layers[-1].dockerfile_commands[0] == "ARG TAG=latest"
    assert layers[-1].image_registry_config.registry_auth_type == api_pb2.REGISTRY_AUTH_TYPE_STATIC_CREDS
    assert layers[-1].image_registry_config.secret_id
    for layer in layers[:-1]:
        assert not layer.image_registry_config.secret_id


def test_dockerfile_image_registry_secret_split(builder_version, servicer, client, tmp_path):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM ghcr.io/my-org/my-image\nRUN echo hi\n")
    image = Image.from_dockerfile(dockerfile, registry_secret=Secret.from_dict(_STATIC_REGISTRY_SECRET))
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert layers[-1].image_registry_config.registry_auth_type == api_pb2.REGISTRY_AUTH_TYPE_STATIC_CREDS
    assert layers[-1].image_registry_config.secret_id
    # Layers above the one that pulls the base image build from a Modal Image, so they don't use the Secret
    for layer in layers[:-1]:
        assert not layer.image_registry_config.secret_id
    if builder_version > "2025.06":
        assert layers[-1].dockerfile_commands == ["FROM ghcr.io/my-org/my-image"]


def test_dockerfile_image_registry_secret_invalid(builder_version, servicer, client, tmp_path):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM ghcr.io/my-org/my-image\nRUN echo hi\n")
    image = Image.from_dockerfile(dockerfile, registry_secret=Secret.from_dict({"TOKEN": "a"}))
    with pytest.raises(InvalidError, match="must include"):
        build_image(image, client)


def test_dockerfile_image_registry_secret_multi_stage(builder_version, servicer, client, tmp_path):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM ghcr.io/my-org/builder AS build\nRUN echo hi\nFROM ghcr.io/my-org/runtime\n")
    image = Image.from_dockerfile(dockerfile, registry_secret=Secret.from_dict(_STATIC_REGISTRY_SECRET))
    with pytest.raises(InvalidError, match="multi-stage"):
        build_image(image, client)
    assert not servicer.images


def test_dockerfile_image_layer_on_top(builder_version, servicer, client, tmp_path):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM ubuntu\nRUN echo hi\n")
    image = Image.from_dockerfile(dockerfile, add_python="3.12").run_commands("echo bye")
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert layers[0].dockerfile_commands == ["FROM base", "RUN echo bye"]
    assert layers[-1].dockerfile_commands[0] == "FROM ubuntu"
    assert len(layers) == (4 if builder_version > "2025.06" else 3)


def test_micromamba_install(builder_version, servicer, client):
    spec_file = os.path.join(os.path.dirname(__file__), "supports/test-conda-environment.yml")
    image = (
        Image.micromamba()
        .pip_install("numpy")
        .micromamba_install("pymc3", "theano", channels=["conda-forge"])
        .pip_install("scikit-learn")
        .micromamba_install(spec_file=spec_file)
    )
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert any(
        "COPY /test-conda-environment.yml /test-conda-environment.yml" in cmd for cmd in layers[0].dockerfile_commands
    )
    assert any("micromamba install -f /test-conda-environment.yml" in cmd for cmd in layers[0].dockerfile_commands)
    assert any("pip install scikit-learn" in cmd for cmd in layers[1].dockerfile_commands)
    assert any("micromamba install pymc3 theano -c conda-forge --yes" in cmd for cmd in layers[2].dockerfile_commands)
    assert any("pip install numpy" in cmd for cmd in layers[3].dockerfile_commands)
    assert any(b"foo=1.0" in f.data for f in layers[0].context_files)
    assert any(b"bar=2.1" in f.data for f in layers[0].context_files)


def test_run_commands(builder_version, servicer, client):
    base = Image.debian_slim()

    command = "echo 'Hello Modal'"
    image = base.run_commands(command)
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert layers[0].dockerfile_commands[1] == f"RUN {command}"

    commands = ["echo 'Hello world'", "touch agi.yaml"]
    for image in [base.run_commands(commands), base.run_commands(*commands)]:
        build_image(image, client)
        layers = get_image_layers(image.object_id, servicer)
        for i, cmd in enumerate(commands, 1):
            assert layers[0].dockerfile_commands[i] == f"RUN {cmd}"


def test_pipe(builder_version, servicer, client):
    def add_commands(image: Image, message: str, *, env_value: str = "default") -> Image:
        return image.run_commands(f"echo {message}").env({"FOO": env_value})

    image = Image.debian_slim().pipe(add_commands, "piped", env_value="bar")
    build_image(image, client)

    commands = get_all_dockerfile_commands(image.object_id, servicer)
    assert "RUN echo piped" in commands
    assert "ENV FOO=bar" in commands


def test_pipe_with_secret_build_step(builder_version, servicer, client):
    def add_secret_command(image: Image) -> Image:
        return image.run_commands("echo $TOKEN", secrets=[Secret.from_dict({"TOKEN": "piped"})])

    image = Image.debian_slim().pipe(add_secret_command)
    build_image(image, client)

    layers = get_image_layers(image.object_id, servicer)
    assert len(layers[0].secret_ids) == 1
    assert "RUN echo $TOKEN" in layers[0].dockerfile_commands


def test_run_commands_with_volume(servicer, client):
    vol = modal.Volume.from_name("xyz", create_if_missing=True)
    image = modal.Image.debian_slim().run_commands("echo 'Hello Modal'", volumes={"/root/foo": vol})

    with servicer.intercept():
        build_image(image, client)
        layers = get_image_layers(image.object_id, servicer)

    volume_mount = layers[0].volume_mounts[0]
    assert volume_mount.mount_path == "/root/foo"
    assert volume_mount.volume_id == vol.object_id


def test_run_commands_with_cloud_bucket_mnt_error(servicer, client):
    secret = modal.Secret.from_dict({"AWS_ACCESS_KEY_ID": "1", "AWS_SECRET_ACCESS_KEY": "2"})
    cld_bckt_mnt = modal.CloudBucketMount(bucket_name="foo", secret=secret)

    msg = "Image.run_commands only supports volumes that are modal.Volume"
    with pytest.raises(InvalidError, match=msg):
        modal.Image.debian_slim().run_commands("echo 'hello'", volumes={"/root/foo": cld_bckt_mnt})  # type: ignore


def test_dockerhub_install(builder_version, servicer, client):
    image = Image.from_registry("gisops/valhalla:latest", setup_dockerfile_commands=["RUN apt-get update"])
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert any("FROM gisops/valhalla:latest" in cmd for cmd in layers[0].dockerfile_commands)
    assert any("RUN apt-get update" in cmd for cmd in layers[0].dockerfile_commands)


def test_ecr_install(builder_version, servicer, client):
    image_tag = "000000000000.dkr.ecr.us-east-1.amazonaws.com/my-private-registry:latest"
    image = Image.from_aws_ecr(
        image_tag,
        secret=Secret.from_dict({"AWS_ACCESS_KEY_ID": "", "AWS_SECRET_ACCESS_KEY": ""}),
        add_python="3.12",
    )
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    registry_layer = layers[-1]
    assert registry_layer.dockerfile_commands[0] == f"FROM {image_tag}"
    assert registry_layer.image_registry_config.registry_auth_type == api_pb2.REGISTRY_AUTH_TYPE_AWS
    # Setup commands like `COPY --from` may pull from the registry, so every layer keeps the credentials.
    assert all(layer.image_registry_config.registry_auth_type == api_pb2.REGISTRY_AUTH_TYPE_AWS for layer in layers)

    image = Image.from_aws_ecr(
        image_tag,
        setup_dockerfile_commands=["RUN apt-get update"],
        secret=Secret.from_dict({"AWS_ACCESS_KEY_ID": "", "AWS_SECRET_ACCESS_KEY": ""}),
    )
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert any(f"FROM {image_tag}" in cmd for cmd in layers[0].dockerfile_commands)
    assert any("RUN apt-get update" in cmd for cmd in layers[0].dockerfile_commands)


@pytest.mark.parametrize(
    ["secret_dict", "expected_auth_type"],
    [
        ({"AWS_ACCESS_KEY_ID": "a", "AWS_SECRET_ACCESS_KEY": "b", "AWS_REGION": "c"}, api_pb2.REGISTRY_AUTH_TYPE_AWS),
        ({"AWS_ROLE_ARN": "a", "AWS_REGION": "b"}, api_pb2.REGISTRY_AUTH_TYPE_AWS),
        ({"SERVICE_ACCOUNT_JSON": "{}"}, api_pb2.REGISTRY_AUTH_TYPE_GCP),
        ({"REGISTRY_USERNAME": "a", "REGISTRY_PASSWORD": "b", "OTHER": "c"}, api_pb2.REGISTRY_AUTH_TYPE_STATIC_CREDS),
    ],
)
def test_from_registry_infers_auth_type(builder_version, servicer, client, secret_dict, expected_auth_type):
    image = Image.from_registry("ghcr.io/my-org/my-image:latest", secret=Secret.from_dict(secret_dict))
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert layers[0].image_registry_config.registry_auth_type == expected_auth_type
    assert layers[0].image_registry_config.secret_id


@pytest.mark.parametrize(
    ["tag", "secret_dict", "match"],
    [
        ("ghcr.io/my-org/my-image:latest", {"TOKEN": "a"}, "must include"),
        (
            "ghcr.io/my-org/my-image:latest",
            {"SERVICE_ACCOUNT_JSON": "{}", "AWS_ROLE_ARN": "a", "AWS_REGION": "b"},
            "more than one",
        ),
        (
            "000000000000.dkr.ecr.us-east-1.amazonaws.com/my-image:latest",
            {"AWS_ROLE_ARN": "a", "AWS_REGION": "b", "REGISTRY_USERNAME": "c", "REGISTRY_PASSWORD": "d"},
            "more than one",
        ),
    ],
)
def test_from_registry_rejects_unresolvable_secret(builder_version, servicer, client, tag, secret_dict, match):
    image = Image.from_registry(tag, secret=Secret.from_dict(secret_dict))
    with pytest.raises(InvalidError, match=match):
        build_image(image, client)


def run_f():
    print("foo!")


def test_image_run_function(builder_version, servicer, client):
    image = (
        Image.debian_slim()
        .pip_install("pandas")
        .run_function(run_f, secrets=[Secret.from_dict({"xyz": "123"})], include_source=False)
    )
    build_image(image, client)
    image_id = image.object_id
    layers = get_image_layers(image_id, servicer)
    assert "foo!" in layers[0].build_function.definition
    assert "Secret.from_dict([xyz])" in layers[0].build_function.definition
    assert layers[0].build_function.globals == b""

    function_id = servicer.image_build_function_ids[image_id]
    assert function_id
    assert servicer.app_functions[function_id].function_name == "run_f"
    assert len(servicer.app_functions[function_id].secret_ids) == 1

    with pytest.raises(InvalidError, match="does not support lambda functions"):
        Image.debian_slim().run_function(lambda x: x)

    with pytest.raises(InvalidError, match="must be a function"):
        Image.debian_slim().run_function([])  # type: ignore  # Testing runtime error for bad type


def test_image_run_function_build_args_are_stable(builder_version, servicer, client):
    # Modal rebuilds a `run_function` layer when its build function definition changes.
    # A change to this line rebuilds every existing `run_function` Image after a client upgrade.
    image = Image.debian_slim().run_function(run_f, include_source=False)
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    definition = layers[0].build_function.definition
    assert definition.splitlines()[-1] == "{'secrets': '[]', 'gpu_config': '[]', 'network_file_systems': '{}'}"


def test_image_run_function_interactivity(builder_version, servicer, client):
    image = Image.debian_slim().pip_install("pandas").run_function(run_f, include_source=False)

    build_image(image, client)
    image_id = image.object_id
    layers = get_image_layers(image_id, servicer)
    assert "foo!" in layers[0].build_function.definition

    function_id = servicer.image_build_function_ids[image_id]
    assert function_id
    assert servicer.app_functions[function_id].function_name == "run_f"
    assert not servicer.app_functions[function_id].pty_info.enabled


VARIABLE_1 = 1
VARIABLE_2 = 3


def run_f_globals():
    print("foo!", VARIABLE_1)


def test_image_run_function_globals(builder_version, servicer, client):
    global VARIABLE_1, VARIABLE_2

    image = Image.debian_slim().run_function(run_f_globals, include_source=False)
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    old_globals = layers[0].build_function.globals
    assert b"VARIABLE_1" in old_globals
    assert b"VARIABLE_2" not in old_globals

    VARIABLE_1 = 3
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert layers[0].build_function.globals != old_globals

    VARIABLE_1 = 1
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert layers[0].build_function.globals == old_globals


VARIABLE_3 = threading.Lock()
VARIABLE_4 = "bar"


def run_f_unserializable_globals():
    print("foo!", VARIABLE_3, VARIABLE_4)


def test_image_run_unserializable_function(builder_version, servicer, client):
    image = Image.debian_slim().run_function(run_f_unserializable_globals, include_source=False)

    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    old_globals = layers[0].build_function.globals
    assert b"VARIABLE_4" in old_globals


def run_f_with_args(arg, *, kwarg):
    print("building!", arg, kwarg)


def test_image_run_function_with_args(builder_version, servicer, client):
    image = Image.debian_slim().run_function(
        run_f_with_args, args=("foo",), kwargs={"kwarg": "bar"}, include_source=False
    )
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    input = layers[0].build_function.input
    assert input.args == serialize((("foo",), {"kwarg": "bar"}))


def test_image_run_function_with_args_allow_pickle_false(builder_version, servicer, client, monkeypatch):
    monkeypatch.setenv("MODAL_ALLOW_PICKLE", "0")
    image = Image.debian_slim().run_function(
        run_f_with_args, args=("foo",), kwargs={"kwarg": "bar"}, include_source=False
    )
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    input = layers[0].build_function.input
    assert input.data_format == api_pb2.DATA_FORMAT_CBOR
    assert input.args == serialize_data_format((("foo",), {"kwarg": "bar"}), api_pb2.DATA_FORMAT_CBOR)


def test_image_run_function_with_region_selection(servicer, client):
    image = Image.debian_slim().run_function(run_f, region="us-east", include_source=False)
    build_image(image, client)
    assert len(servicer.app_functions) == 1
    func_def = next(iter(servicer.app_functions.values()))
    assert func_def.scheduler_placement == api_pb2.SchedulerPlacement(regions=["us-east"])


def test_image_run_function_with_cloud_selection(servicer, client):
    image = Image.debian_slim().run_function(run_f, cloud="oci", include_source=False)
    build_image(image, client)
    assert len(servicer.app_functions) == 1
    func_def = next(iter(servicer.app_functions.values()))
    assert func_def.cloud_provider == api_pb2.CLOUD_PROVIDER_UNSPECIFIED  # No longer set
    assert func_def.cloud_provider_str == "oci"


def test_poetry_files(builder_version, servicer, client):
    path = os.path.join(os.path.dirname(__file__), "supports/pyproject.toml")

    # No lockfile provided and there's no lockfile found
    image = Image.debian_slim().poetry_install_from_file(path)
    with pytest.raises(NotFoundError):
        build_image(image, client)

    # Explicitly ignore lockfile - this should work
    image = Image.debian_slim().poetry_install_from_file(path, ignore_lockfile=True)
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    context_files = {f.filename for layer in layers for f in layer.context_files}
    assert "/.pyproject.toml" in context_files
    assert "/.poetry.lock" not in context_files

    # Provide lockfile explicitly - this should also work
    lockfile_path = os.path.join(os.path.dirname(__file__), "supports/special_poetry.lock")
    image = Image.debian_slim().poetry_install_from_file(path, lockfile_path)
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    context_files = {f.filename for layer in layers for f in layer.context_files}
    if builder_version <= "2024.10":
        assert context_files == {"/.poetry.lock", "/.pyproject.toml", "/modal_requirements.txt"}
    else:
        assert context_files == {"/.poetry.lock", "/.pyproject.toml"}


@pytest.mark.parametrize(
    "groups, extras, frozen",
    [
        (["group1"], None, False),
        (None, ["extra1"], True),
        (["group1", "group2"], ["extra1"], True),
        (["group1"], ["extra1", "extra2"], True),
    ],
)
def test_uv_sync(builder_version, servicer, client, groups, extras, frozen, uv_lock_project_dir):
    image = Image.debian_slim().uv_sync(uv_lock_project_dir, groups=groups, extras=extras, frozen=frozen)

    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    context_files = {f.filename for layer in layers for f in layer.context_files}
    assert "COPY /.pyproject.toml /.uv/pyproject.toml" in layers[0].dockerfile_commands
    assert "COPY /.uv.lock /.uv/uv.lock" in layers[0].dockerfile_commands
    if frozen:
        assert any("--frozen" in cmd for cmd in layers[0].dockerfile_commands)
    if groups is not None:
        group_cmd = " ".join(f"--group={g}" for g in groups)
        assert any(group_cmd in cmd for cmd in layers[0].dockerfile_commands)
    if extras is not None:
        extra_cmd = " ".join(f"--extra={e}" for e in extras)
        assert any(extra_cmd in cmd for cmd in layers[0].dockerfile_commands)

    if builder_version <= "2024.10":
        assert context_files == {"/.uv.lock", "/.pyproject.toml", "/modal_requirements.txt"}
    else:
        assert context_files == {"/.uv.lock", "/.pyproject.toml"}


def test_uv_sync_error_invalid_kwargs(servicer, client, uv_lock_project_dir):
    with pytest.raises(InvalidError, match="groups must be None or a list of strings"):
        Image.debian_slim().uv_sync(uv_lock_project_dir, groups="xyz")  # type: ignore

    with pytest.raises(InvalidError, match="extras must be None or a list of strings"):
        Image.debian_slim().uv_sync(uv_lock_project_dir, extras="xyz")  # type: ignore


def test_uv_sync_just_pyproject(builder_version, servicer, client):
    uv_project_path = os.path.join(os.path.dirname(__file__), "supports", "uv_sync_just_pyproject")
    image = Image.debian_slim().uv_sync(uv_project_path)

    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert "COPY /.pyproject.toml /.uv/pyproject.toml" in layers[0].dockerfile_commands
    assert "COPY /.uv.lock /.uv/uv.lock" not in layers[0].dockerfile_commands
    assert not any("--frozen" in cmd for cmd in layers[0].dockerfile_commands)

    context_files = {f.filename for layer in layers for f in layer.context_files}
    if builder_version <= "2024.10":
        assert context_files == {"/.pyproject.toml", "/modal_requirements.txt"}
    else:
        assert context_files == {"/.pyproject.toml"}


def test_uv_sync_no_modal(builder_version, client, uv_lock_no_modal_dir):
    image = Image.debian_slim().uv_sync(uv_lock_no_modal_dir)

    if builder_version <= "2024.10":
        with pytest.raises(InvalidError, match="requires modal to be specified"):
            build_image(image, client)


@pytest.mark.parametrize("kwargs", [{"groups": ["group1", "group2"]}, {"extras": ["extra1"]}])
def test_uv_sync_modal_in_group_or_extra(builder_version, client, servicer, kwargs, uv_lock_no_modal_dir):
    image = Image.debian_slim().uv_sync(uv_lock_no_modal_dir, **kwargs)

    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    if "groups" in kwargs:
        groups = kwargs["groups"]
        groups_cli = " ".join(f"--group={group}" for group in groups)
        assert any(groups_cli in cmd for cmd in layers[0].dockerfile_commands)
    if "extras" in kwargs:
        extras = kwargs["extras"]
        extras_cli = " ".join(f"--extra={extra}" for extra in extras)
        assert any(extras_cli in cmd for cmd in layers[0].dockerfile_commands)


def test_uv_lock_workspaces_error(builder_version, client, uv_lock_workspace_dir):
    image = Image.debian_slim().uv_sync(uv_lock_workspace_dir)
    with pytest.raises(InvalidError, match="uv workspaces are not supported"):
        build_image(image, client)


def test_uv_sync_error(client, tmp_path):
    image = Image.debian_slim().uv_sync(tmp_path)
    expected_pyproject_file = os.path.join(tmp_path, "pyproject.toml")
    msg = re.escape(f"Expected {expected_pyproject_file} to exist")
    with pytest.raises(InvalidError, match=msg):
        build_image(image, client)


@pytest.mark.parametrize("poetry_version", [None, "latest", "2.1.2"])
def test_poetry_commands(builder_version, servicer, client, poetry_version):
    path = os.path.join(os.path.dirname(__file__), "supports/pyproject.toml")
    image = Image.debian_slim().poetry_install_from_file(
        path,
        ignore_lockfile=True,
        with_=["foo", "bar"],
        without=["buz"],
        poetry_version=poetry_version,
    )
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    dockerfile_commands = " ".join(layers[0].dockerfile_commands)
    if poetry_version is None:
        assert not any("pip install" in cmd for cmd in dockerfile_commands)
    else:
        if builder_version <= "2024.10":
            poetry_spec = "~=1.7" if poetry_version == "latest" else f"=={poetry_version}"
        else:
            poetry_spec = "" if poetry_version == "latest" else f"=={poetry_version}"
        assert f"python -m pip install poetry{poetry_spec}" in dockerfile_commands
    assert "poetry config virtualenvs.create false" in dockerfile_commands
    assert "poetry install --no-root --with foo,bar --without buz" in dockerfile_commands


def test_image_add_local_file_error(tmp_path, client):
    unknown_file = tmp_path / "does-not-exist.txt"
    image = Image.debian_slim().add_local_file(unknown_file, "/file.txt")

    msg = re.escape(f"local file {unknown_file} does not exist")
    with pytest.raises(FileNotFoundError, match=msg):
        build_image(image, client)


def test_image_add_local_dir_err(tmp_path, client):
    unknown_dir = tmp_path / "does-not-exist"
    image = Image.debian_slim().add_local_dir(unknown_dir, "/file.txt")

    msg = re.escape(f"local dir {unknown_dir} does not exist")
    with pytest.raises(FileNotFoundError, match=msg):
        build_image(image, client)


@pytest.mark.parametrize(["copy"], [(True,), (False,)])
@pytest.mark.parametrize(
    ["remote_path", "expected_dest"],
    [
        ("/place/nice.txt", "/place/nice.txt"),
        # Not supported yet, but soon:
        ("/place/", "/place/data.txt"),  # use original basename if destination has a trailing slash
        # ("output.txt", "/proj/output.txt")  # workdir relative target
        # (None, "/proj/data.txt")  # default target - basename in current directory
    ],
)
def test_image_add_local_file(servicer, client, tmp_path_with_content, copy, remote_path, expected_dest):
    if remote_path is None:
        remote_path_kwargs = {}
    else:
        remote_path_kwargs = {"remote_path": remote_path}

    image = (
        Image.from_registry("unknown_image")
        .workdir("/proj")
        .add_local_file(tmp_path_with_content / "data.txt", **remote_path_kwargs, copy=copy)
    )

    build_image(image, client)
    if copy:
        # check that dockerfile commands include COPY . .
        layers = get_image_layers(image.object_id, servicer)
        assert layers[0].dockerfile_commands == ["FROM base", "COPY . /"]
        mount_id = layers[0].context_mount_id
        # and then get the relevant context mount to check
    if not copy:
        assert len(image._mount_layers) == 1
        mount_id = image._mount_layers[0].object_id

    assert set(servicer.mount_contents[mount_id].keys()) == {expected_dest}


@pytest.mark.parametrize(["copy"], [(True,), (False,)])
@pytest.mark.parametrize(
    ["remote_path", "expected_dest"],
    [
        ("/place/", "/place/sub"),  # copy full dir
        ("/place", "/place/sub"),  # removing trailing slash on source makes no difference, unlike shell cp
        # TODO: add support for relative paths:
        # Not supported yet, but soon:
        # ("place", "/proj/place/sub")  # workdir relative target
        # (None, "/proj/sub")  # default target - copy into current directory
    ],
)
def test_image_add_local_dir(servicer, client, tmp_path_with_content, copy, remote_path, expected_dest):
    if remote_path is None:
        remote_path_kwargs = {}
    else:
        remote_path_kwargs = {"remote_path": remote_path}

    image = (
        Image.from_registry("unknown_image")
        .workdir("/proj")
        .add_local_dir(tmp_path_with_content / "data", **remote_path_kwargs, copy=copy)
    )

    build_image(image, client)
    if copy:
        # check that dockerfile commands include COPY . .
        layers = get_image_layers(image.object_id, servicer)
        assert layers[0].dockerfile_commands == ["FROM base", "COPY . /"]
        mount_id = layers[0].context_mount_id
        # and then get the relevant context mount to check
    if not copy:
        assert len(image._mount_layers) == 1
        mount_id = image._mount_layers[0].object_id

        assert set(servicer.mount_contents[mount_id].keys()) == {expected_dest}


@pytest.mark.usefixtures("tmp_cwd")
def test_image_docker_command_no_copy_commands(builder_version, servicer, client):
    # make sure that no mount is created if there are no copy commands
    Path("data.txt").write_text("hello")
    image = Image.debian_slim().dockerfile_commands(["RUN something"])

    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert "RUN something" in layers[0].dockerfile_commands
    context_mount_id = layers[0].context_mount_id
    assert not context_mount_id  # there should be no mount
    assert not servicer.mounts_excluding_published_client()


def test_image_dockerfile_commands_build_args(builder_version, servicer, client):
    image = Image.debian_slim().dockerfile_commands(
        ["ARG MY_ARG", "RUN echo $MY_ARG"],
        build_args={"MY_ARG": "hello"},
    )
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert layers[0].build_args == {"MY_ARG": "hello"}


@pytest.fixture()
def dummy_context_dir(tmp_cwd):
    # create dummy data in current working directory
    rel_top_dir = Path("top")
    rel_top_dir.mkdir()
    (rel_top_dir / "data").mkdir()
    (rel_top_dir / "data" / "sub").write_text("world")
    (rel_top_dir / "module").mkdir()
    (rel_top_dir / "module" / "__init__.py").write_text("foo")
    (rel_top_dir / "module" / "sub.py").write_text("bar")
    (rel_top_dir / "module" / "sub").mkdir()
    (rel_top_dir / "module" / "sub" / "__init__.py").write_text("baz")
    yield
    shutil.rmtree(rel_top_dir)


ALL_DUMMY_FILES = {"/top/data/sub", "/top/module/__init__.py", "/top/module/sub.py", "/top/module/sub/__init__.py"}


@pytest.mark.usefixtures("tmp_cwd", "dummy_context_dir")
@pytest.mark.parametrize(
    ("docker_commands", "expected_mount_files"),
    [
        (["COPY . /"], ALL_DUMMY_FILES),  # common
        (["COPY top /"], ALL_DUMMY_FILES),  # single dir
        (["COPY top/ /"], ALL_DUMMY_FILES),  # trailing slash
        # changing the destination directory shouldn't matter for how the *context mount* looks:
        (["COPY top /dummy"], ALL_DUMMY_FILES),
        (["COPY top/data /"], {"/top/data/sub"}),  # from subdir
        (["COPY top/data/sub /"], {"/top/data/sub"}),  # individual file
        (["COPY ./** /"], ALL_DUMMY_FILES),  # glob
        (
            ["COPY top/data/sub /", "COPY top/module/sub.py /"],
            {"/top/data/sub", "/top/module/sub.py"},
        ),  # multiple copy statements
    ],
)
@pytest.mark.parametrize("use_dockerfile", [False, True])
def test_image_docker_command_copy(
    builder_version, servicer, client, docker_commands, expected_mount_files, use_dockerfile
):
    maybe_dockerfile = None
    if use_dockerfile:
        # auto deleting files appears to break windows ci
        maybe_dockerfile = NamedTemporaryFile("w", delete=False)
        maybe_dockerfile.write("\n".join(docker_commands))
        maybe_dockerfile.close()
        image = Image.from_dockerfile(maybe_dockerfile.name)
        copy_layer_index = 1 if builder_version <= "2025.06" else 0  # Older builders add a Python layer on top
    else:
        image = Image.debian_slim().dockerfile_commands(*docker_commands)
        copy_layer_index = 0

    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    mount_id = layers[copy_layer_index].context_mount_id
    files = set(servicer.mount_contents[mount_id].keys())
    assert files == expected_mount_files

    if maybe_dockerfile:
        Path(maybe_dockerfile.name).unlink()


@pytest.mark.parametrize("use_dockerfile", (True, False))
def test_image_docker_command_eager_validation(builder_version, client, tmp_path, use_dockerfile):
    context_dir = tmp_path / "context"
    context_dir.mkdir()
    (tmp_path / "outside.txt").write_text("outside")
    docker_command = "COPY ../outside.txt /"

    if use_dockerfile:
        dockerfile = context_dir / "Dockerfile"
        dockerfile.write_text(docker_command)
        image = Image.from_dockerfile(dockerfile, context_dir=context_dir)
    else:
        image = Image.debian_slim().dockerfile_commands(docker_command, context_dir=context_dir)

    with pytest.raises(InvalidError, match="outside the build context directory"):
        build_image(image, client)


@skip_windows("Creating symlinks requires additional privileges on Windows")
@pytest.mark.parametrize("use_dockerfile", (True, False))
def test_image_docker_command_eager_validation_symlink(builder_version, client, tmp_path, use_dockerfile):
    context_dir = tmp_path / "context"
    context_dir.mkdir()
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("outside")
    (context_dir / "link.txt").symlink_to(outside_file)
    docker_command = "COPY link.txt /"

    if use_dockerfile:
        dockerfile = context_dir / "Dockerfile"
        dockerfile.write_text(docker_command)
        image = Image.from_dockerfile(dockerfile, context_dir=context_dir)
    else:
        image = Image.debian_slim().dockerfile_commands(docker_command, context_dir=context_dir)

    with pytest.raises(InvalidError, match="outside the build context directory"):
        build_image(image, client)


@skip_windows("Creating symlinks requires additional privileges on Windows")
@pytest.mark.parametrize("use_dockerfile", (True, False))
def test_image_docker_command_ignore_implicit_symlinks(builder_version, servicer, client, tmp_path, use_dockerfile):
    context_dir = tmp_path / "context"
    context_dir.mkdir()
    (context_dir / "inside.txt").write_text("inside")
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("outside")
    (context_dir / "link.txt").symlink_to(outside_file)
    docker_command = "COPY . /"

    if use_dockerfile:
        dockerfile = tmp_path / "Dockerfile"
        dockerfile.write_text(docker_command)
        image = Image.from_dockerfile(dockerfile, context_dir=context_dir)
        copy_layer_index = 1 if builder_version <= "2025.06" else 0
    else:
        image = Image.debian_slim().dockerfile_commands(docker_command, context_dir=context_dir)
        copy_layer_index = 0

    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    mount_id = layers[copy_layer_index].context_mount_id
    assert set(servicer.mount_contents[mount_id]) == {"/inside.txt"}


@pytest.mark.parametrize("use_dockerfile", (True, False))
@pytest.mark.usefixtures("tmp_cwd")
def test_image_dockerfile_copy_auto_dockerignore(builder_version, servicer, client, use_dockerfile):
    rel_top_dir = Path("top")
    rel_top_dir.mkdir()
    (rel_top_dir / "data.txt").write_text("world")
    (rel_top_dir / "file.py").write_text("world")
    dockerfile = rel_top_dir / "Dockerfile"
    dockerfile.write_text(f"FROM python:3.12-slim\nCOPY {rel_top_dir} /dummy\n")

    # automatically find the .dockerignore file
    dockerignore = Path(".") / ".dockerignore"
    dockerignore.write_text("**/*.txt")

    if use_dockerfile:
        image = Image.from_dockerfile(dockerfile)
        layer = 1 if builder_version <= "2025.06" else 0
    else:
        image = Image.debian_slim().dockerfile_commands([f"COPY {rel_top_dir} /dummy"])
        layer = 0

    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert f"COPY {rel_top_dir} /dummy" in layers[layer].dockerfile_commands
    mount_id = layers[layer].context_mount_id
    files = {Path(fn) for fn in servicer.mount_contents[mount_id].keys()}
    assert files == {Path("/") / rel_top_dir / "Dockerfile", Path("/") / rel_top_dir / "file.py"}


@pytest.mark.parametrize("use_dockerfile", (True, False))
@pytest.mark.usefixtures("tmp_cwd")
def test_image_dockerfile_copy_ignore_from_file(builder_version, servicer, client, use_dockerfile):
    rel_top_dir = Path("top")
    rel_top_dir.mkdir()
    (rel_top_dir / "data.txt").write_text("world")
    (rel_top_dir / "file.py").write_text("world")
    dockerfile = rel_top_dir / "Dockerfile"
    dockerfile.write_text(f"FROM python:3.12-slim\nCOPY {rel_top_dir} /dummy\n")

    # explicitly provide the .dockerignore file
    dockerignore = rel_top_dir / "something_special.dockerignore"
    dockerignore.write_text("**/*.py")

    if use_dockerfile:
        image = Image.from_dockerfile(dockerfile, ignore=FilePatternMatcher.from_file(dockerignore))
        layer = 1 if builder_version <= "2025.06" else 0
    else:
        image = Image.debian_slim().dockerfile_commands(
            [f"COPY {rel_top_dir} /dummy"], ignore=FilePatternMatcher.from_file(dockerignore)
        )
        layer = 0

    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert f"COPY {rel_top_dir} /dummy" in layers[layer].dockerfile_commands
    mount_id = layers[layer].context_mount_id
    files = {Path(fn) for fn in servicer.mount_contents[mount_id].keys()}
    assert files == {
        Path("/") / rel_top_dir / "Dockerfile",
        Path("/") / rel_top_dir / "data.txt",
        Path("/") / rel_top_dir / "something_special.dockerignore",
    }


@pytest.mark.parametrize("use_dockerfile", (True, False))
@pytest.mark.usefixtures("tmp_cwd")
def test_image_dockerfile_ignore_context_dir(builder_version, servicer, client, use_dockerfile):
    rel_top_dir = Path("top")
    rel_top_dir.mkdir()
    (rel_top_dir / "data.txt").write_text("world")
    (rel_top_dir / "file.py").write_text("world")

    sub_dir = rel_top_dir / "sub"
    sub_dir.mkdir()
    (sub_dir / "notes.txt").write_text("whatever")

    docker_cmd = "COPY . /dummy"
    dockerfile = rel_top_dir / "Dockerfile"
    dockerfile.write_text(f"FROM python:3.12-slim\n{docker_cmd}\n")

    dockerignore = rel_top_dir / ".dockerignore"
    dockerignore.write_text("*.txt")

    if use_dockerfile:
        image = Image.from_dockerfile(dockerfile, context_dir=rel_top_dir)
        layer = 1 if builder_version <= "2025.06" else 0
    else:
        image = Image.debian_slim().dockerfile_commands([docker_cmd], context_dir=rel_top_dir)
        layer = 0

    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert docker_cmd in layers[layer].dockerfile_commands
    mount_id = layers[layer].context_mount_id
    files = {Path(fn) for fn in servicer.mount_contents[mount_id].keys()}
    assert files == {
        Path("/") / "Dockerfile",
        Path("/") / ".dockerignore",
        Path("/") / "file.py",
        Path("/") / "sub" / "notes.txt",
    }


@pytest.mark.parametrize("exclusion", ("!keep.txt", "!/keep.txt", "/!keep.txt"))
@pytest.mark.parametrize("use_dockerfile", (True, False))
@pytest.mark.usefixtures("tmp_cwd")
def test_image_dockerfile_auto_dockerignore_exclusion(builder_version, servicer, client, use_dockerfile, exclusion):
    rel_top_dir = Path("top")
    rel_top_dir.mkdir()
    (rel_top_dir / "data.txt").write_text("world")
    (rel_top_dir / "keep.txt").write_text("world")

    docker_cmd = "COPY . /dummy"
    dockerfile = rel_top_dir / "Dockerfile"
    dockerfile.write_text(f"FROM python:3.12-slim\n{docker_cmd}\n")
    (rel_top_dir / ".dockerignore").write_text(f"*.txt\n{exclusion}\n")

    if use_dockerfile:
        image = Image.from_dockerfile(dockerfile, context_dir=rel_top_dir)
        layer = 1 if builder_version <= "2025.06" else 0
    else:
        image = Image.debian_slim().dockerfile_commands([docker_cmd], context_dir=rel_top_dir)
        layer = 0

    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    mount_id = layers[layer].context_mount_id
    files = {Path(fn) for fn in servicer.mount_contents[mount_id].keys()}
    assert files == {Path("/") / "Dockerfile", Path("/") / ".dockerignore", Path("/") / "keep.txt"}


@pytest.mark.parametrize("use_callable", (True, False))
@pytest.mark.parametrize("use_dockerfile", (True, False))
@pytest.mark.usefixtures("tmp_cwd")
def test_image_dockerfile_copy_ignore(builder_version, servicer, client, use_callable, use_dockerfile):
    # TODO: combine with test_image_docker_command_copy?
    def cb(x: Path):
        return x.suffix == ".txt"

    ignore: Sequence[str] | Callable[[Path], bool] = cb if use_callable else ["**/*.txt"]

    rel_top_dir = Path("top")
    rel_top_dir.mkdir()
    (rel_top_dir / "data.txt").write_text("world")
    (rel_top_dir / "file.py").write_text("world")
    dockerfile = rel_top_dir / "Dockerfile"
    dockerfile.write_text(f"FROM python:3.12-slim\nCOPY {rel_top_dir} /dummy\n")

    if use_dockerfile:
        image = Image.from_dockerfile(dockerfile, ignore=ignore)
        layer = 1 if builder_version <= "2025.06" else 0
    else:
        image = Image.debian_slim().dockerfile_commands([f"COPY {rel_top_dir} /dummy"], ignore=ignore)
        layer = 0

    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert f"COPY {rel_top_dir} /dummy" in layers[layer].dockerfile_commands
    mount_id = layers[layer].context_mount_id
    files = {Path(fn) for fn in servicer.mount_contents[mount_id].keys()}
    assert files == {Path("/") / rel_top_dir / "Dockerfile", Path("/") / rel_top_dir / "file.py"}


@pytest.mark.usefixtures("tmp_cwd")
def test_dockerfile_context_dir(builder_version, servicer, client):
    # Write a file to a different temporary directory
    with TemporaryDirectory() as context_dir:
        (Path(context_dir) / "data.txt").write_text("hello")
        (Path(context_dir) / "file.py").write_text("world")

        image = Image.debian_slim().dockerfile_commands(["COPY . /"], context_dir=context_dir)
        build_image(image, client)
        layers = get_image_layers(image.object_id, servicer)
        mount_id = layers[0].context_mount_id
        files = {Path(fn) for fn in servicer.mount_contents[mount_id].keys()}
        assert files == {Path("/data.txt"), Path("/file.py")}


def test_image_docker_command_entrypoint(builder_version, servicer, client, tmp_path_with_content):
    image = Image.debian_slim().entrypoint([])
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert "ENTRYPOINT []" in layers[0].dockerfile_commands


def test_image_docker_command_entrypoint_nonempty(builder_version, servicer, client, tmp_path_with_content):
    image = (
        Image.debian_slim()
        .dockerfile_commands(
            [
                "FROM public.ecr.aws/docker/library/alpine:3.19.1",
                'RUN echo $\'#!/usr/bin/env sh\necho "hi"\nexec "$@"\' > /temp.sh',
                "RUN chmod +x /temp.sh",
            ]
        )
        .entrypoint(["/temp.sh"])
    )

    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert 'ENTRYPOINT ["/temp.sh"]' in layers[0].dockerfile_commands


def test_image_docker_command_entrypoint_malformed():
    with pytest.raises(InvalidError, match="must be a list of strings"):
        Image.debian_slim().entrypoint("this is not a list of strings")  # type: ignore
    with pytest.raises(InvalidError, match="must be a list of strings"):
        Image.debian_slim().entrypoint(4711)  # type: ignore


def test_image_docker_command_shell(builder_version, servicer, client, tmp_path_with_content):
    image = Image.debian_slim().shell(["/bin/sh", "-c"])
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert 'SHELL ["/bin/sh", "-c"]' in layers[0].dockerfile_commands


def test_image_docker_command_shell_malformed():
    with pytest.raises(InvalidError, match="must be a list of strings"):
        Image.debian_slim().shell("this is not a list of strings")  # type: ignore
    with pytest.raises(InvalidError, match="must be a list of strings"):
        Image.debian_slim().shell(4711)  # type: ignore


def test_image_env(builder_version, servicer, client):
    image = Image.debian_slim().env({"HELLO": "world!"})
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert any("ENV HELLO=" in cmd and "world!" in cmd for cmd in layers[0].dockerfile_commands)

    # unhappy path, reject invalid input
    with pytest.raises(InvalidError, match="Image ENV variables must be strings."):
        Image.debian_slim().env({"HELLO": 123})  # type: ignore


def test_image_cmd_empty(builder_version, servicer, client, tmp_path_with_content):
    image = Image.debian_slim().cmd([])
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert "CMD []" in layers[0].dockerfile_commands


def test_image_cmd_nonempty(builder_version, servicer, client, tmp_path_with_content):
    image = Image.debian_slim().cmd(["echo", "hello"])
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert 'CMD ["echo", "hello"]' in layers[0].dockerfile_commands


@pytest.mark.parametrize("method,instruction", [("shell", "SHELL"), ("entrypoint", "ENTRYPOINT"), ("cmd", "CMD")])
def test_image_exec_form_commands_escape_arguments(builder_version, servicer, client, method, instruction):
    args = ["sh", "-c", 'echo "hi" C:\\path', "café"]
    image = getattr(Image.debian_slim(), method)(args)
    build_image(image, client)
    commands = get_image_layers(image.object_id, servicer)[0].dockerfile_commands
    [line] = [cmd for cmd in commands if cmd.startswith(instruction)]
    assert json.loads(line.removeprefix(f"{instruction} ")) == args
    assert "café" in line


def test_image_cmd_malformed():
    with pytest.raises(InvalidError, match="must be a list of strings"):
        Image.debian_slim().cmd("this is not a list of strings")  # type: ignore
    with pytest.raises(InvalidError, match="must be a list of strings"):
        Image.debian_slim().cmd(4711)  # type: ignore


def test_image_debian_slim_default_cmd(builder_version, servicer, client, test_dir):
    image = Image.debian_slim()
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    if builder_version > "2024.10":
        assert 'CMD ["sleep", "172800"]' in layers[0].dockerfile_commands
    else:
        assert "CMD" not in layers[0].dockerfile_commands


def test_image_micromamba_default_cmd(builder_version, servicer, client, test_dir):
    image = Image.micromamba()
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    if builder_version > "2024.10":
        assert 'CMD ["sleep", "172800"]' in layers[0].dockerfile_commands
    else:
        assert "CMD" not in layers[0].dockerfile_commands


def test_image_gpu(builder_version, servicer, client):
    image = Image.debian_slim().run_commands("echo 0")
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert not layers[0].gpu_config.gpu_type
    assert not layers[0].gpu_config.count

    image = Image.debian_slim().run_commands("echo 1", gpu="any")
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert layers[0].gpu_config.gpu_type == "ANY"
    assert layers[0].gpu_config.count == 1

    image = Image.debian_slim().run_commands("echo 2", gpu="a10g")
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert layers[0].gpu_config.gpu_type == "A10G"
    assert layers[0].gpu_config.count == 1


@pytest.mark.parametrize("platform", [None, "linux/arm64"])
def test_image_platform(builder_version, servicer, client, tmp_path, platform):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM ubuntu:22.04\nRUN echo hi\n")
    for image in [
        Image.from_registry("ubuntu:22.04", platform=platform),
        Image.from_dockerfile(dockerfile, platform=platform),
        Image.debian_slim(platform=platform),
        Image.micromamba(platform=platform),
    ]:
        image = image.env({"A": "1"})
        build_image(image, client)
        *upper_layers, root_layer = get_image_layers(image.object_id, servicer)
        assert root_layer.platform == (platform or "")
        assert [layer.platform for layer in upper_layers] == [""] * len(upper_layers)

    image = Image.from_scratch(platform=platform)
    build_image(image, client)
    [layer] = get_image_layers(image.object_id, servicer)
    assert layer.platform == (platform or "")


@pytest.mark.parametrize("platform", [None, "linux/arm64"])
def test_image_add_python_arch(builder_version, servicer, client, tmp_path, platform):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM ubuntu:22.04\n")
    for image in [
        Image.from_registry("ubuntu:22.04", add_python="3.12", platform=platform),
        Image.from_dockerfile(dockerfile, add_python="3.12", platform=platform),
    ]:
        build_image(image, client)
        layers = get_image_layers(image.object_id, servicer)
        assert layers[0].context_mount_id == ("mo-py312-aarch64" if platform else "mo-py312")


def test_image_force_build(builder_version, servicer, client):
    image = Image.debian_slim().run_commands("echo 1").pip_install("foo", force_build=True).run_commands("echo 2")
    build_image(image, client)
    assert servicer.force_built_images == ["im-3", "im-4"]

    image = (
        Image.from_gcp_artifact_registry("foo", force_build=True)
        .run_commands("python_packagesecho 1")
        .pip_install("foo", force_build=True)
        .run_commands("echo 2")
    )
    build_image(image, client)
    assert servicer.force_built_images == ["im-3", "im-4", "im-5", "im-6", "im-7", "im-8"]


@pytest.mark.parametrize("force_build", [False, True])
def test_image_from_dockerfile_force_build(builder_version, servicer, client, test_dir, force_build):
    image = Image.from_dockerfile(test_dir / "supports" / "test-dockerfile", force_build=force_build)
    build_image(image, client)
    assert len(servicer.images) == 2
    assert servicer.force_built_images == (sorted(servicer.images) if force_build else [])


def test_workdir(builder_version, servicer, client):
    image = Image.debian_slim().workdir("/foo/bar")
    build_image(image, client)
    layers = get_image_layers(image.object_id, servicer)
    assert any("WORKDIR /foo/bar" in cmd for cmd in layers[0].dockerfile_commands)


def test_hydration_metadata(servicer, client):
    image = Image.debian_slim()
    dummy_metadata = api_pb2.ImageMetadata(
        workdir="/proj",
        python_packages={"fastapi": "0.100.0"},
        python_version_info="Python 3.11.8 (main, Feb 25 2024, 03:55:37) [Clang 17.0.6 ]",
    )
    with servicer.intercept() as ctx:
        ctx.add_response(
            "ImageJoinStreaming",
            api_pb2.ImageJoinStreamingResponse(
                result=api_pb2.GenericResult(status=api_pb2.GenericResult.GENERIC_STATUS_SUCCESS),
                metadata=dummy_metadata,
            ),
        )

        build_image(image, client)
        assert_metadata(image, dummy_metadata)


def test_inside_ctx_unhydrated(client):
    image_1 = Image.debian_slim()
    image_2 = Image.debian_slim()

    with mock.patch.dict(os.environ, {"MODAL_IMAGE_ID": "im-123"}):
        # This should initially swallow the exception
        with image_1.imports():
            raise ImportError("foo")

        # This one too
        with image_2.imports():
            raise ImportError("bar")

        # non-ImportErrors should trigger a warning
        with pytest.warns(match="ImportError"):
            with image_2.imports():
                raise Exception("foo")

        # Hydration of the image should raise the exception
        with pytest.raises(ImportError, match="foo"):
            image_1._hydrate("im-123", client, None)

        # Should not raise since it's a different image
        image_2._hydrate("im-456", client, None)


def test_inside_ctx_hydrated(client):
    image_1 = Image.debian_slim()
    image_2 = Image.debian_slim()

    with mock.patch.dict(os.environ, {"MODAL_IMAGE_ID": "im-123"}):
        # Assign ids before the ctx mgr runs
        image_1._hydrate("im-123", client, None)
        image_2._hydrate("im-456", client, None)

        # Ctx manager should now raise right away
        with pytest.raises(ImportError, match="baz"):
            with image_1.imports():
                raise ImportError("baz")

        # We're not inside this image so this should be swallowed
        with image_2.imports():
            raise ImportError("bar")


@pytest.mark.parametrize("python_version", ["3.11", "3.12", "3.12.1", "3.12.1-gnu"])
def test_get_modal_requirements_path(builder_version, python_version):
    path = _get_modal_requirements_path(builder_version, python_version)
    if builder_version == "2023.12" and python_version.startswith("3.12"):
        assert path.endswith("2023.12.312.txt")
    else:
        assert path.endswith(f"{builder_version}.txt")


def test_image_builder_version(servicer, credentials, test_dir, modal_config):
    image = Image.debian_slim()

    def mock_base_image_config(group, version):
        config = {
            "debian": "bookworm",
            "python": "3.11.0",
            "package_tools": "pip wheel uv",
        }
        return config[group]

    test_requirements = str(test_dir / "supports" / "test-requirements.txt")
    with (
        mock.patch("modal._image._get_modal_requirements_path", lambda *_, **__: test_requirements),
        mock.patch("modal._image._dockerhub_python_version", lambda *_, **__: "3.11.0"),
        mock.patch("modal._image._base_image_config", mock_base_image_config),
        mock.patch("test.conftest.ImageBuilderVersion", Literal["2000.01"]),
        mock.patch("modal._image.ImageBuilderVersion", Literal["2000.01"]),
        Client(servicer.client_addr, api_pb2.CLIENT_TYPE_CLIENT, credentials) as client,
        modal_config(),
    ):
        build_image(image, client)
        assert servicer.image_builder_versions
        for version in servicer.image_builder_versions.values():
            assert version == "2000.01"


def test_image_builder_supported_versions(servicer, credentials):
    image = Image.debian_slim()

    with (
        pytest.raises(VersionError, match=r"This version of the modal client supports.+{'2000.01'}"),
        mock.patch("modal._image.ImageBuilderVersion", Literal["2000.01"]),
        mock.patch("test.conftest.ImageBuilderVersion", Literal["2023.11"]),
        Client(servicer.client_addr, api_pb2.CLIENT_TYPE_CLIENT, credentials) as client,
    ):
        build_image(image, client)


@pytest.fixture
def force_2023_12(modal_config):
    with mock.patch("test.conftest.ImageBuilderVersion", Literal["2023.12"]):
        with modal_config():
            yield


@skip_windows("Different hash values for context file paths")
def test_image_stability_on_2023_12(force_2023_12, servicer, client, test_dir, uv_lock_project_dir):
    def get_hash(image: Image) -> str:
        build_image(image, client)
        layers = get_image_layers(image.object_id, servicer)
        commands = [layer.dockerfile_commands for layer in layers]
        context_files = [[(f.filename, f.data) for f in layer.context_files] for layer in layers]
        return sha256(repr(list(zip(commands, context_files))).encode()).hexdigest()

    if sys.version_info[:2] == (3, 11):
        # Matches my development environment — default is to match Python version from local system
        img = Image.debian_slim()
        assert get_hash(img) == "183b86356d9eb3bd3d78adf70f16b35b63ba9bf4e1816b0cacc549541718e555"

        img = Image.micromamba()
        assert get_hash(img) == "6135a0c58a6f7dc908372ccbbaedfcf80b0fdc8425a89af8a915f38eed9a4b01"

    img = Image.debian_slim(python_version="3.12")
    assert get_hash(img) == "53b6205e1dc2a0ca7ebed862e4f3a5887367587be13e81f65a4ac8f8a1e9be91"

    if sys.version_info[:2] < (3, 12):
        # Client dependencies on 3.12 are different
        img = Image.from_registry("ubuntu:22.04")
        assert get_hash(img) == "b5f1cc544a412d1b23a5ebf9a8859ea9a86975ecbc7325b83defc0ce3fe956d3"

        img = Image.from_dockerfile(test_dir / "supports" / "test-dockerfile")
        assert get_hash(img) == "0aec2f66f28ee7511c1b36604214ae7b40d9bc1fa3e6b8883001e933a966ff78"

    img = Image.micromamba(python_version="3.12")
    assert get_hash(img) == "468befe16f703a3ae1a794dfe54c1a3445ca0ffda233f55f1d66c45ad608e8aa"

    base = Image.debian_slim(python_version="3.12")

    img = base.run_commands("echo 'Hello Modal'", "rm /usr/local/bin/kubectl")
    assert get_hash(img) == "4e1ac62eb33b44dd16940c9d2719eb79f945cee61cbf4641ca99b19cd9e0976d"

    img = base.pip_install("torch~=2.2", "transformers==4.23.0", pre=True, index_url="agi.se")
    assert get_hash(img) == "2a4fa8e3b32c70a41b3a3efd5416540b1953430543f6c27c984e7f969c2ca874"

    img = base.pip_install_from_requirements(test_dir / "supports" / "test-requirements.txt")
    assert get_hash(img) == "69d41e699d4ecef399e51e8460f8857aa0ec57f71f00eca81c8886ec062e5c2b"

    img = base.poetry_install_from_file(
        test_dir / "supports" / "test-pyproject.toml",
        poetry_lockfile=test_dir / "supports" / "special_poetry.lock",
    )
    assert get_hash(img) == "a25dd4cc2e8d88f92bfdaf2e82b9d74144d1928926bf6be2ca1cdfbbf562189e"

    img = base.uv_pip_install("torch~=2.2", "transformers==4.23.0", pre=True, index_url="agi.se")
    assert get_hash(img) == "4255e224cc4b05589efdfe227a06659ca2dc64b053f43e57808d04e34da94738"

    img = base.uv_pip_install(requirements=[test_dir / "supports" / "test-requirements.txt"])
    assert get_hash(img) == "fb1ea2563fad89d3e6d00abf1c91a3835b6ba897693a61cdfe29dc1e5ea01c33"

    img = base.uv_sync(uv_lock_project_dir)
    assert get_hash(img) == "6c9f3debe511508a99ec70212ff79dcfc01ec95be9400c63edfb36c9035be9de"


@pytest.fixture
def force_2024_04(modal_config):
    with mock.patch("test.conftest.ImageBuilderVersion", Literal["2024.04"]):
        with modal_config():
            yield


@skip_windows("Different hash values for context file paths")
def test_image_stability_on_2024_04(force_2024_04, servicer, client, test_dir, uv_lock_project_dir):
    def get_hash(image: Image) -> str:
        build_image(image, client)
        layers = get_image_layers(image.object_id, servicer)
        commands = [layer.dockerfile_commands for layer in layers]
        context_files = [[(f.filename, f.data) for f in layer.context_files] for layer in layers]
        return sha256(repr(list(zip(commands, context_files))).encode()).hexdigest()

    if sys.version_info[:2] == (3, 11):
        # Matches my development environment — default is to match Python version from local system
        img = Image.debian_slim()
        assert get_hash(img) == "b8f887744fa285250c72fccbecbca8b946726ec27b6acb804cd66cb2fe02cc63"

    img = Image.debian_slim(python_version="3.12")
    assert get_hash(img) == "6d01817be6e04444fe2ec8fa13615ec9e2aae4e415c5db2464ecd9f42ed2ed91"

    img = Image.from_registry("ubuntu:22.04")
    assert get_hash(img) == "285272f4049c812a72e1deecd4c98ac41be516670738214d2e7c4eb98a8f1ce8"

    img = Image.from_dockerfile(test_dir / "supports" / "test-dockerfile")
    assert get_hash(img) == "a683ed2a2fd9ca960d818aebd7459932494da63aa27d5d84443c578a5ba3fe05"

    img = Image.micromamba()
    if sys.version_info[:2] == (3, 11):
        assert get_hash(img) == "8c0a30c7d14eb709953161cae39aa7d39afe3bb5014b7c6cf5dd93de56dcb32b"
    elif sys.version_info[:2] == (3, 10):
        # Assert that we follow the local Python, which is a new behavior in 2024.04
        assert get_hash(img) == "4a6e9d94e3b9a15158dd97eeaf0275c8f5a80733f5acfdc8ad1a88094468dd5e"

    img = Image.micromamba(python_version="3.12")
    assert get_hash(img) == "966e1d1f3f652cfc2cd9dd7054b14a9883163d139311429857ecff7a9190b319"

    base = Image.debian_slim(python_version="3.12")

    img = base.run_commands("echo 'Hello Modal'", "rm /usr/local/bin/kubectl")
    assert get_hash(img) == "acd4db6d206ea605f1bad4727acd654fb32c28e1f2fe7e9fe9a602ed54723828"

    img = base.pip_install("torch~=2.2", "transformers==4.23.0", pre=True, index_url="agi.se")
    assert get_hash(img) == "4e8cea916369fc545a5139312a9633691f7624ec2b6d4075014a7602b23584c0"

    img = base.pip_install_from_requirements(test_dir / "supports" / "test-requirements.txt")
    assert get_hash(img) == "78392aca4ea135ab53b9d183eedbb2a7e32f9b3c0cfb42b03a7bd7c4f013f3c8"

    img = base.micromamba_install(
        "torch=2.2",
        "transformers<4.23.0",
        spec_file=test_dir / "supports" / "test-conda-environment.yml",
        channels=["conda-forge", "my-channel"],
    )
    assert get_hash(img) == "f8701ce500d6aa1fecefd9c2869aef4a13c77ab03925333c011d7eca60bbf08a"

    img = base.poetry_install_from_file(
        test_dir / "supports" / "test-pyproject.toml",
        poetry_lockfile=test_dir / "supports" / "special_poetry.lock",
    )
    assert get_hash(img) == "bfce5811c04c1243f12cbb9cca1522cb901f52410986925bcfa3b3c2d7adc7a0"

    img = base.uv_pip_install("torch~=2.2", "transformers==4.23.0", pre=True, index_url="agi.se")
    assert get_hash(img) == "f96d8a1dac1cb5a65f5b83a7f63cc60dce671ee08749f7c12ec9dc13743da0e9"

    img = base.uv_pip_install(requirements=[test_dir / "supports" / "test-requirements.txt"])
    assert get_hash(img) == "1b45416b4a1563a0522047e1faa124c8132fc068720299445c3d7b6204b696f9"

    img = base.uv_sync(uv_lock_project_dir)
    assert get_hash(img) == "925054c1aed3a194de979389eeacb5a842695316f7a9f889e314de5c51a62760"


@pytest.fixture
def force_2024_10(modal_config):
    with mock.patch("test.conftest.ImageBuilderVersion", Literal["2024.10"]):
        with modal_config():
            yield


@skip_windows("Different hash values for context file paths")
def test_image_stability_on_2024_10(force_2024_10, servicer, client, test_dir, uv_lock_project_dir):
    def get_hash(image: Image) -> str:
        build_image(image, client)
        layers = get_image_layers(image.object_id, servicer)
        commands = [layer.dockerfile_commands for layer in layers]
        context_files = [[(f.filename, f.data) for f in layer.context_files] for layer in layers]
        return sha256(repr(list(zip(commands, context_files))).encode()).hexdigest()

    if sys.version_info[:2] == (3, 11):
        # Matches my development environment — default is to match Python version from local system
        img = Image.debian_slim()
        assert get_hash(img) == "f03d3a2bd1a859349320b216311902982aebad30f135b1bef68e3c6cc8a6bfbe"

    img = Image.debian_slim(python_version="3.12")
    assert get_hash(img) == "385413df75dffe57f41d4c8eef45ce6cec6de54dda348f3b93c3b7d36fdf0973"

    img = Image.from_registry("ubuntu:22.04")
    assert get_hash(img) == "aa4b17f73658c5ae09ca8dfce9419cd50c6179ecf015208151cc2c7109ed8e40"

    img = Image.from_dockerfile(test_dir / "supports" / "test-dockerfile")
    assert get_hash(img) == "8997493d8ff7b8d25fc5c1943626d262afacc64f14ad91edbdc4536600528e3d"

    img = Image.micromamba()
    if sys.version_info[:2] == (3, 11):
        assert get_hash(img) == "4a0241417a2e67d995cce36c0ee4907ec249b008e05658eb98ce0a655e7e9861"
    elif sys.version_info[:2] == (3, 10):
        # Assert that we follow the local Python, which is a new behavior in 2024.04
        assert get_hash(img) == "e9d42609633d0e24822bcb77d0ca4de5fc706df1e38a8eebe1b322fb1964dafe"

    img = Image.micromamba(python_version="3.12")
    assert get_hash(img) == "bcccccc3dda15c813f73be58514aaadfe270a0e9a0ecb1817dea630bdb31e357"

    base = Image.debian_slim(python_version="3.12")

    img = base.run_commands("echo 'Hello Modal'", "rm /usr/local/bin/kubectl")
    assert get_hash(img) == "bee3ae0a37ea24925e616d5a90bc7564848b15fac85a3d8d12c2be88038f3011"

    img = base.pip_install("torch~=2.2", "transformers==4.23.0", pre=True, index_url="agi.se")
    assert get_hash(img) == "b3f271b826547d5c2a62a58765e7456ad957c982c2dd2fd0a1d6d472b4a2e928"

    img = base.pip_install_from_requirements(test_dir / "supports" / "test-requirements.txt")
    assert get_hash(img) == "94960315ff71d9521890a0472ea389c4ef3be76b9b439a6bcb28d7e17a4ee7ea"

    img = base.micromamba_install(
        "torch=2.2",
        "transformers<4.23.0",
        spec_file=test_dir / "supports" / "test-conda-environment.yml",
        channels=["conda-forge", "my-channel"],
    )
    assert get_hash(img) == "072e70b2f05327f606c261ad48a68cf8db5e592e7019f6ee7dbaccf28f2ef537"

    img = base.poetry_install_from_file(
        test_dir / "supports" / "test-pyproject.toml",
        poetry_lockfile=test_dir / "supports" / "special_poetry.lock",
    )
    assert get_hash(img) == "78d579f243c21dcaa59e5daf97f732e2453b004bc2122de692617d4d725c6184"

    img = base.uv_pip_install("torch~=2.2", "transformers==4.23.0", pre=True, index_url="agi.se")
    assert get_hash(img) == "e4927f14fcd09e1d3b8a73a17a25392e1988ee4232e5130ea8fddce80b49f5e1"

    img = base.uv_pip_install(requirements=[test_dir / "supports" / "test-requirements.txt"])
    assert get_hash(img) == "166413c4c2a08decd03092a328aca9b34f85b5e77eb50a584aebd8f754523412"

    img = base.uv_sync(uv_lock_project_dir)
    assert get_hash(img) == "2b6cd5b524ac796cafdabe8b95bf626a765f28c909d23f6051fc4329d6edbc0b"


@pytest.fixture
def force_2025_06(modal_config):
    with mock.patch("test.conftest.ImageBuilderVersion", Literal["2025.06"]):
        with modal_config():
            yield


@skip_windows("Different hash values for context file paths")
def test_image_stability_on_2025_06(force_2025_06, servicer, client, test_dir, uv_lock_project_dir):
    def get_hash(image: Image) -> str:
        build_image(image, client)
        layers = get_image_layers(image.object_id, servicer)
        commands = [layer.dockerfile_commands for layer in layers]
        context_files = [[(f.filename, f.data) for f in layer.context_files] for layer in layers]
        return sha256(repr(list(zip(commands, context_files))).encode()).hexdigest()

    if sys.version_info[:2] == (3, 11):
        # Matches my development environment — default is to match Python version from local system
        img = Image.debian_slim()
        assert get_hash(img) == "691f48fbf5211d4d7670962d47da3029c056868df50bb66e01f577badd9dcdfb"

    img = Image.debian_slim(python_version="3.12")
    assert get_hash(img) == "8f5fe3378cd1c4311f9d092776ace022b57745a924843b7b3b394326f6d742ae"

    img = Image.from_registry("ubuntu:22.04")
    assert get_hash(img) == "d13118a015a55282d62b7c93bb20611ea79f8320735c72df57966b5c298b1c3e"

    img = Image.from_dockerfile(test_dir / "supports" / "test-dockerfile")
    assert get_hash(img) == "2cc97f48ac2699c80d7c21363a99e23b4c60e2c3a876d53742b60cb3957fc650"

    img = Image.micromamba()
    if sys.version_info[:2] == (3, 11):
        assert get_hash(img) == "7257e8b6593c75a80301bb899f9c88da157a28ba3f5265b92b144960bd1819e1"
    elif sys.version_info[:2] == (3, 10):
        # Assert that we follow the local Python, which is a new behavior in 2024.04
        assert get_hash(img) == "6522a2426f2f5929eeac50a43141fa1b5fe510b6b66238ad8c0e8c41c9fae4fd"

    img = Image.micromamba(python_version="3.12")
    assert get_hash(img) == "c368b09c8dea84c5a26f97fc0028a52c46ca3a97caf070ceade36d44471547ad"

    base = Image.debian_slim(python_version="3.12")

    img = base.run_commands("echo 'Hello Modal'", "rm /usr/local/bin/kubectl")
    assert get_hash(img) == "9403a725e8b7693b2aec476683e4a4fd75e82e9ca37323948e5d2ffbe7551b3b"

    img = base.pip_install("torch~=2.2", "transformers==4.23.0", pre=True, index_url="agi.se")
    assert get_hash(img) == "ad6696a7ad6e67a48c5cc613f5682bc20e36803e2e22bb9c9e65f93e8af02e14"

    img = base.pip_install_from_requirements(test_dir / "supports" / "test-requirements.txt")
    assert get_hash(img) == "c99a54ef791846d761a93c06f65d2f2a25e088f0790aecaa12e8e702422935a5"

    img = base.micromamba_install(
        "torch=2.2",
        "transformers<4.23.0",
        spec_file=test_dir / "supports" / "test-conda-environment.yml",
        channels=["conda-forge", "my-channel"],
    )
    assert get_hash(img) == "30b1a4375ccd85314366b51cbec09691cbd7222979cefe1d3d6dc01413c54b9a"

    img = base.poetry_install_from_file(
        test_dir / "supports" / "test-pyproject.toml",
        poetry_lockfile=test_dir / "supports" / "special_poetry.lock",
    )
    assert get_hash(img) == "0b1dabc063d6525a0cf21abe5c72f3ac4bffd6d49067ba6e0e7172537963c02b"

    img = base.uv_pip_install("torch~=2.2", "transformers==4.23.0", pre=True, index_url="agi.se")
    assert get_hash(img) == "718e540692f813ee6f71623636ef813648ffff2515e4dfe312abd602ea5bf122"

    img = base.uv_pip_install(requirements=[test_dir / "supports" / "test-requirements.txt"])
    assert get_hash(img) == "1ceaf730b03f1b068e5c66f0fb701ce932eaa555cbc91fa1823c1ed7cc8bc687"

    img = base.uv_sync(uv_lock_project_dir)
    assert get_hash(img) == "60304d4a13826e0a450248cb37bc0192020b83dd20bcb2dbea058e0149d54532"


parallel_app = App(include_source=False)


@parallel_app.function(image=Image.debian_slim().run_commands("sleep 1", "echo hi"))
def f1():
    pass


@parallel_app.function(image=Image.debian_slim().run_commands("sleep 1", "echo bye"))
def f2():
    pass


def test_image_parallel_build(builder_version, servicer, client):
    num_concurrent = 0

    async def MockImageJoinStreaming(self, stream):
        nonlocal num_concurrent
        num_concurrent += 1
        while num_concurrent < 2:
            await asyncio.sleep(0.01)

        await stream.send_message(
            api_pb2.ImageJoinStreamingResponse(
                result=api_pb2.GenericResult(
                    status=api_pb2.GenericResult.GENERIC_STATUS_SUCCESS,
                ),
                metadata=api_pb2.ImageMetadata(image_builder_version="foobar"),
            )
        )

    with servicer.intercept() as ctx:
        ctx.set_responder("ImageJoinStreaming", MockImageJoinStreaming)
        with parallel_app.run(client=client):
            pass


def test_logs(client):
    image = Image.debian_slim().pip_install("foobarbaz")
    build_image(image, client)
    logs = [data for data in image._logs()]
    assert logs == ["build starting\n", "build finished\n"]


def test_add_local_lazy_vs_copy(client, servicer, supports_on_path):
    deb = Image.debian_slim()
    image_with_mount = deb.add_local_python_source("pkg_a")
    build_image(image_with_mount, client)
    assert image_with_mount.object_id == deb.object_id
    assert len(image_with_mount._mount_layers) == 1

    image_additional_mount = image_with_mount.add_local_python_source("pkg_b")
    build_image(image_additional_mount, client)
    assert len(image_additional_mount._mount_layers) == 2  # another mount added to lazy layer
    assert len(image_with_mount._mount_layers) == 1  # original image should not be affected

    # running commands
    image_non_mount = image_with_mount.run_commands("echo 'hello'")
    with pytest.raises(InvalidError, match="copy=True"):
        # error about using non-copy add commands before other build steps
        build_image(image_non_mount, client)

    image_with_copy = deb.add_local_python_source("pkg_a", copy=True)
    build_image(image_with_copy, client)
    assert len(image_with_copy._mount_layers) == 0

    # do the same exact image using copy=True
    image_with_copy_and_commands = deb.add_local_python_source("pkg_a", copy=True).run_commands("echo 'hello'")
    build_image(image_with_copy_and_commands, client)
    assert len(image_with_copy_and_commands._mount_layers) == 0

    layers = get_image_layers(image_with_copy_and_commands.object_id, servicer)

    echo_layer = layers[0]
    assert echo_layer.dockerfile_commands == ["FROM base", "RUN echo 'hello'"]

    copy_layer = layers[1]
    assert copy_layer.dockerfile_commands == ["FROM base", "COPY . /"]
    copied_files = servicer.mount_contents[copy_layer.context_mount_id].keys()
    assert len(copied_files) == 8
    assert all(fn.startswith("/root/pkg_a/") for fn in copied_files)


def f():
    pass


def test_add_locals_are_attached_to_functions(servicer, client, supports_on_path):
    deb_slim = Image.debian_slim()
    img = deb_slim.add_local_python_source("pkg_a")
    app = App("my-app", include_source=False)
    control_fun: modal.Function = app.function(serialized=True, image=deb_slim, name="control")(f)
    fun: modal.Function = app.function(serialized=True, image=img, name="fun")(f)
    deploy_app(app, client=client)

    control_func_mounts = set(servicer.app_functions[control_fun.object_id].mount_ids)
    fun_def = servicer.app_functions[fun.object_id]
    added_mounts = set(fun_def.mount_ids) - control_func_mounts
    assert len(added_mounts) == 1
    assert added_mounts == {img._mount_layers[0].object_id}


def test_add_locals_are_attached_to_classes(servicer, client, supports_on_path):
    deb_slim = Image.debian_slim()
    img = deb_slim.add_local_python_source("pkg_a")
    app = App("my-app", include_source=False)
    control_fun: modal.Function = app.function(serialized=True, image=deb_slim, name="control")(f)

    class A:
        some_arg: str = modal.parameter()

        @modal.method()
        def some_method(self):
            pass

    ACls = app.cls(serialized=True, image=img)(A)  # mounts on image
    deploy_app(app, client=client)

    control_func_mounts = set(servicer.app_functions[control_fun.object_id].mount_ids)
    fun_def = servicer.function_by_name("A.*")  # class service function
    added_mounts = set(fun_def.mount_ids) - control_func_mounts
    assert len(added_mounts) == 1
    assert added_mounts == {img._mount_layers[0].object_id}

    obj = ACls(some_arg="foo")  # type: ignore
    # hacky way to force hydration of the *parameter bound* function (instance service function):
    obj.some_method.autoscaler.update(min_containers=0)  #  type: ignore

    obj_fun_def = servicer.function_by_name("A.*", ((), {"some_arg": "foo"}))  # instance service function
    added_mounts = set(obj_fun_def.mount_ids) - control_func_mounts
    assert len(added_mounts) == 1
    assert added_mounts == {img._mount_layers[0].object_id}


def test_from_local_python_packages_missing_module(servicer, client, test_dir, server_url_env):
    image = Image.debian_slim().add_local_python_source("nonexistent_package")
    with pytest.raises(ModuleNotMountable):
        build_image(image, client)


def test_from_local_python_packages_wrong_type():
    with pytest.raises(InvalidError, match="specified as strings"):
        Image.debian_slim().add_local_python_source(os, sys)  # type: ignore


@skip_windows("servicer sandbox implementation not working on windows")
def test_add_locals_are_attached_to_sandboxes(servicer, client, supports_on_path):
    deb_slim = Image.debian_slim()
    img = deb_slim.add_local_python_source("pkg_a")
    app = App("my-app")
    with app.run(client=client):
        modal.Sandbox.create(image=img, app=app, client=client)
        sandbox_def = servicer.sandbox_defs[0]

    assert sandbox_def.image_id == deb_slim.object_id
    assert sandbox_def.mount_ids == [img._mount_layers[0].object_id]
    copied_files = servicer.mount_contents[sandbox_def.mount_ids[0]]
    assert len(copied_files) == 8
    assert all(fn.startswith("/root/pkg_a/") for fn in copied_files)


def empty_fun():
    pass


def test_add_locals_build_function(servicer, client, supports_on_path):
    deb_slim = Image.debian_slim()
    img = deb_slim.add_local_python_source("pkg_a")
    img_with_build_function = img.run_function(empty_fun, include_source=False)
    with pytest.raises(InvalidError):
        # build functions could still potentially rewrite mount contents,
        # so we still require them to use copy=True
        # TODO(elias): what if someone wants do use an equivalent of `run_function(..., mounts=[...]) ?
        build_image(img_with_build_function, client)

    img_with_copy = deb_slim.add_local_python_source("pkg_a", copy=True)
    build_image(img_with_copy, client)  # this is fine


# TODO: test modal shell w/ lazy mounts
# this works since the image is passed on as is to a sandbox which will load it and
# transfer any virtual mount layers from the image as mounts to the sandbox


def test_image_only_joins_unfinished_steps(servicer, client):
    deb_slim = Image.debian_slim()
    image = deb_slim.pip_install("foobarbaz")
    with servicer.intercept() as ctx:
        # default - image not built, should stream
        build_image(image, client)
        image_gets = ctx.get_requests("ImageGetOrCreate")
        assert len(image_gets) == 2
        image_joins = ctx.get_requests("ImageJoinStreaming")
        assert len(image_joins) == 2

    with servicer.intercept() as ctx:
        # lets mock that deb_slim has been built already

        async def custom_responder(servicer, stream):
            image_get_or_create_request = await stream.recv_message()
            is_base_image = any("FROM python:" in cmd for cmd in image_get_or_create_request.image.dockerfile_commands)
            if is_base_image:
                # base image done
                await stream.send_message(
                    api_pb2.ImageGetOrCreateResponse(
                        image_id="im-123",
                        result=api_pb2.GenericResult(status=api_pb2.GenericResult.GENERIC_STATUS_SUCCESS),
                        metadata=api_pb2.ImageMetadata(),
                    )
                )
            else:
                await stream.send_message(
                    api_pb2.ImageGetOrCreateResponse(
                        image_id="im-124",
                        metadata=api_pb2.ImageMetadata(),
                    )
                )

        ctx.set_responder("ImageGetOrCreate", custom_responder)
        build_image(image, client)
        image_gets = ctx.get_requests("ImageGetOrCreate")
        assert len(image_gets) == 2
        image_joins = ctx.get_requests("ImageJoinStreaming")
        assert len(image_joins) == 1  # should now skip building of second build step
        assert image_joins[0].image_id == "im-124"


@pytest.mark.parametrize("copy", [True, False])
def test_image_local_dir_ignore_patterns(servicer, client, tmp_path_with_content, copy):
    ignore = ["**/*.txt", "**/module", "!**/*.txt", "!**/*.py"]
    expected = {
        "/module/sub.py",
        "/module/sub/sub.py",
        "/data/sub",
        "/module/__init__.py",
        "/data.txt",
        "/module/sub/__init__.py",
    }
    image = (
        Image.from_registry("unknown_image")
        .workdir("/proj")
        .add_local_dir(tmp_path_with_content, "/place/", ignore=ignore, copy=copy)
    )
    build_image(image, client)
    if copy:
        assert len(image._mount_layers) == 0
        layers = get_image_layers(image.object_id, servicer)
        mount_id = layers[0].context_mount_id
    else:
        assert len(image._mount_layers) == 1
        mount_id = image._mount_layers[0].object_id
    assert servicer.mount_contents[mount_id].keys() == {f"/place{f}" for f in expected}


@pytest.mark.parametrize("copy", [True, False])
def test_image_local_dir_ignore_relative(servicer, client, tmp_path_with_content, copy):
    assert (tmp_path_with_content / "data.txt").exists()
    image = Image.from_registry("unknown_image").add_local_dir(
        tmp_path_with_content, "/place", ignore=["*.txt"], copy=copy
    )
    build_image(image, client)
    if copy:
        assert len(image._mount_layers) == 0
        layers = get_image_layers(image.object_id, servicer)
        mount_id = layers[0].context_mount_id
    else:
        assert len(image._mount_layers) == 1
        mount_id = image._mount_layers[0].object_id
    assert "/place/data.txt" not in servicer.mount_contents[mount_id].keys()


@pytest.mark.parametrize("copy", [True, False])
def test_image_add_local_dir_ignore_callable(servicer, client, tmp_path_with_content, copy):
    def ignore(x: Path):
        return str(x) != "data.txt"

    expected = {"/place/data.txt"}
    image = (
        Image.from_registry("unknown_image")
        .workdir("/proj")
        .add_local_dir(tmp_path_with_content, "/place/", ignore=ignore, copy=copy)
    )
    build_image(image, client)
    if copy:
        assert len(image._mount_layers) == 0
        layers = get_image_layers(image.object_id, servicer)
        mount_id = layers[0].context_mount_id
        assert set(servicer.mount_contents[mount_id].keys()) == expected
    else:
        assert len(image._mount_layers) == 1
        mount_id = image._mount_layers[0].object_id
        assert set(servicer.mount_contents[mount_id].keys()) == expected


@pytest.mark.parametrize("copy", [True, False])
def test_image_add_local_dir_ignore_nothing(servicer, client, tmp_path_with_content, copy):
    file_paths = set()
    for root, _, files in os.walk(tmp_path_with_content):
        for file in files:
            file_paths.add(os.path.join(root, file))

    expected = {f"/place/{Path(fn).relative_to(tmp_path_with_content).as_posix()}" for fn in file_paths}
    image = (
        Image.from_registry("unknown_image").workdir("/proj").add_local_dir(tmp_path_with_content, "/place/", copy=copy)
    )
    build_image(image, client)
    if copy:
        assert len(image._mount_layers) == 0
        layers = get_image_layers(image.object_id, servicer)
        mount_id = layers[0].context_mount_id
        assert servicer.mount_contents[mount_id].keys() == expected
    else:
        assert len(image._mount_layers) == 1
        mount_id = image._mount_layers[0].object_id
        assert servicer.mount_contents[mount_id].keys() == expected


@pytest.mark.parametrize("copy", [True, False])
@pytest.mark.usefixtures("tmp_cwd")
def test_image_add_local_dir_ignore_from_file(servicer, client, tmp_path_with_content, copy):
    rel_top_dir = Path("top")
    rel_top_dir.mkdir()
    ignore_file = rel_top_dir / "something_special.ignore_file"
    ignore_file.write_text("**/*.txt")

    expected = {"/place/data.txt"}
    image = (
        Image.from_registry("unknown_image")
        .workdir("/proj")
        .add_local_dir(tmp_path_with_content, "/place/", ignore=~FilePatternMatcher.from_file(ignore_file), copy=copy)
    )
    build_image(image, client)
    if copy:
        assert len(image._mount_layers) == 0
        layers = get_image_layers(image.object_id, servicer)
        mount_id = layers[0].context_mount_id
        assert servicer.mount_contents[mount_id].keys() == expected
    else:
        assert len(image._mount_layers) == 1
        mount_id = image._mount_layers[0].object_id
        assert servicer.mount_contents[mount_id].keys() == expected


def test_hydration_refusal():
    with pytest.raises(ExecutionError, match="Images cannot currently be hydrated on demand"):
        Image.debian_slim().hydrate()


def test_build(servicer, client):
    image = modal.Image.debian_slim().uv_pip_install("scipy", "numpy")

    app = App()
    with servicer.intercept() as ctx:
        with app.run(client=client):
            image.build(app)

    assert len(ctx.get_requests("ImageGetOrCreate")) == 2


def test_build_using_lookup_app(client):
    app = modal.App.lookup("remote-app", client=client, create_if_missing=True)
    image = modal.Image.debian_slim().uv_pip_install("scipy", "numpy")
    image.build(app=app)


def test_build_without_app(servicer, set_env_client):
    image = modal.Image.debian_slim().uv_pip_install("scipy", "numpy")

    with servicer.intercept() as ctx:
        built = image.build()

    assert built.object_id is not None
    (app_create,) = ctx.get_requests("AppCreate")
    assert app_create.description == "modal-image-build"
    assert len(ctx.get_requests("ImageGetOrCreate")) == 2
    assert all(req.app_id == "ap-1" for req in ctx.get_requests("ImageGetOrCreate"))
    assert servicer.app_state_history["ap-1"][-1] == api_pb2.APP_STATE_STOPPED


def test_image_logs_require_build_attempt():
    image = modal.Image.debian_slim()

    with pytest.raises(InvalidError, match="has not been built"):
        list(image.logs.fetch())


def test_build_failure_logs_use_failed_attempt(client, servicer):
    app = modal.App.lookup("remote-app", client=client, create_if_missing=True)
    image = modal.Image.debian_slim().pip_install("does-not-exist").run_commands("echo never-runs")
    image_impl = synchronizer._translate_in(image)
    client_impl = synchronizer._translate_in(client)

    # Model a rebuild of an Image that was previously hydrated with another client.
    image_impl._hydrate("im-previous", mock.Mock(), None)
    image_impl._build_steps = [api_pb2.ImageBuildStep(image_id="im-stale")]

    get_or_create_calls = 0

    async def image_get_or_create_failure(servicer, stream):
        nonlocal get_or_create_calls
        await stream.recv_message()
        get_or_create_calls += 1

        if get_or_create_calls == 1:
            response = api_pb2.ImageGetOrCreateResponse(
                image_id="im-base",
                result=api_pb2.GenericResult(status=api_pb2.GenericResult.GENERIC_STATUS_SUCCESS),
                metadata=api_pb2.ImageMetadata(),
            )
        else:
            response = api_pb2.ImageGetOrCreateResponse(
                image_id="im-failed",
                result=api_pb2.GenericResult(
                    status=api_pb2.GenericResult.GENERIC_STATUS_FAILURE,
                    exception="package installation failed",
                ),
            )
        await stream.send_message(response)

    failed_step = api_pb2.ImageBuildStep(image_id="im-failed")
    with servicer.intercept() as ctx:
        ctx.set_responder("ImageGetOrCreate", image_get_or_create_failure)

        with pytest.raises(ImageBuildError) as exc_info:
            image.build(app)

        assert isinstance(exc_info.value, RemoteError)
        assert exc_info.value.image_id == "im-failed"
        assert get_or_create_calls == 2  # The layer after the failed dependency was never attempted.
        assert image_impl._failed_build_attempt == _FailedBuildAttempt("im-failed", client_impl)
        assert image_impl._build_steps is None

        ctx.add_response("ImageBuildChainGet", api_pb2.ImageBuildChainGetResponse(build_steps=[failed_step]))
        query_data = image._get_log_query_data()

    assert query_data.client is client_impl
    assert query_data.object_id == "im-failed"
    assert query_data.build_steps == [failed_step]
    assert ctx.pop_request("ImageBuildChainGet").image_id == "im-failed"


def test_successful_image_hydration_clears_failed_build_attempt():
    image = modal.Image.debian_slim()
    image_impl = synchronizer._translate_in(image)
    image_impl._failed_build_attempt = _FailedBuildAttempt("im-failed", mock.Mock())
    image_impl._build_steps = [api_pb2.ImageBuildStep(image_id="im-failed")]

    successful_client = mock.Mock()
    image_impl._hydrate("im-success", successful_client, api_pb2.ImageMetadata())

    assert image_impl._failed_build_attempt is None
    assert image_impl._build_steps is None
    assert image_impl.object_id == "im-success"
    assert image_impl.client is successful_client


def test_debian_slim_free_threading_not_supported(servicer, client):
    image = modal.Image.debian_slim(python_version="3.14t")

    app = App()
    msg = "Free threaded Python is not supported with Image.debian_slim"
    with pytest.raises(InvalidError, match=msg):
        with servicer.intercept():
            with app.run(client=client):
                image.build(app)


def test_image_duplicate_volumes(client, servicer):
    """Test that duplicate volumes are detected in image run_commands."""
    from modal import Volume

    vol_a = Volume.from_name("test-vol", create_if_missing=True)
    vol_b = Volume.from_name("test-vol", create_if_missing=True)

    # These are different Python objects but represent the same volume
    assert vol_a is not vol_b

    # Should raise an error when building image with duplicate volumes
    image = modal.Image.debian_slim().run_commands(
        "echo hi",
        volumes={"/a": vol_a, "/b": vol_b},
    )

    app = App()
    with pytest.raises(InvalidError, match="same.*[Vv]olume.*multiple"):
        with app.run(client=client):
            image.build(app)


def test_image_delete(client, servicer):
    image = Image.debian_slim()
    build_image(image, client)

    assert image.object_id in servicer.images
    Image.objects.delete(image.object_id, client=client)
    assert image.object_id not in servicer.images

    with pytest.raises(NotFoundError):
        Image.objects.delete(image.object_id, client=client)


@pytest.mark.asyncio
async def test_image_delete_aio(client, servicer):
    with servicer.intercept() as ctx:
        ctx.add_response("ImageDelete", Empty())
        await Image.objects.delete.aio("im-123", client=client)

    assert ctx.pop_request("ImageDelete").image_id == "im-123"


### Named image tests


def test_image_publish(client, servicer):
    image = Image.debian_slim()
    build_image(image, client)
    image.publish("my-image", client=client)
    # Default tag is "latest".
    assert servicer.image_tags["my-image:latest"] == image.object_id


def test_image_publish_with_tag(client, servicer):
    image = Image.debian_slim()
    build_image(image, client)
    image.publish("my-image:v1", client=client)
    assert servicer.image_tags["my-image:v1"] == image.object_id


def test_image_publish_from_id_publish_without_build(client, servicer):
    image_from_id = Image.from_id("im-123")
    with servicer.intercept() as ctx:
        ctx.add_response("ImagePublish", api_pb2.ImagePublishResponse(image_id="im-123", revision_id="ir-123"))
        image_from_id.publish("my-image", client=client)

    assert ctx.get_requests("ImageFromId") == []


def test_image_publish_requires_hydrated(client):
    image = Image.debian_slim()
    with pytest.raises(InvalidError, match="has not been created"):
        image.publish("my-image", client=client)


@pytest.mark.parametrize("bad_name", ["name with spaces", "a" * 65, "ap-" + "a" * 22, ":latest"])
def test_image_publish_rejects_invalid_names(client, servicer, bad_name):
    image = Image.from_id("im-123")
    with pytest.raises(InvalidError, match="Invalid Image name"):
        image.publish(bad_name, client=client)


def test_image_publish_rejects_im_prefix(client, servicer):
    image = Image.from_id("im-123")
    with pytest.raises(InvalidError, match="cannot start with 'im-'"):
        image.publish("im-looks-like-an-id", client=client)


@pytest.mark.parametrize("bad_tag", ["v1:beta", "with/slash", "tag with spaces", "a" * 65, "ap-" + "a" * 22])
def test_image_publish_rejects_invalid_tag(client, servicer, bad_tag):
    image = Image.from_id("im-123")
    with pytest.raises(InvalidError, match="Invalid Image tag name"):
        image.publish(f"my-image:{bad_tag}", client=client)


def test_image_publish_rejects_empty_tag(client, servicer):
    image = Image.from_id("im-123")
    with pytest.raises(InvalidError, match="Invalid Image tag name"):
        image.publish("my-image:", client=client)


def test_image_publish_tag_can_start_with_im_prefix(client, servicer):
    """The 'im-' rule applies only to names, not tags."""
    image = Image.debian_slim()
    build_image(image, client)
    image.publish("my-image:im-build-1", client=client)
    assert servicer.image_tags["my-image:im-build-1"] == image.object_id


def test_image_publish_environment_name_uses_environment_prefix(client, servicer):
    image = Image.from_id("im-123")

    with servicer.intercept() as ctx:
        ctx.add_response("ImagePublish", api_pb2.ImagePublishResponse(image_id=image.object_id, revision_id="ir-123"))
        image.publish("my-image", environment_name="legacy", client=client)

    req = ctx.pop_request("ImagePublish")
    assert req.tag == "legacy/my-image:latest"
    assert req.environment_name == ""


def test_image_publish_rejects_environment_name_with_environment_prefix(client):
    image = Image.from_id("im-123")
    with pytest.raises(InvalidError, match="environment_name cannot be used"):
        image.publish("dev/my-image", environment_name="other-dev", client=client)


def test_image_publish_experimental_public_option_sets_allow_public(client, servicer):
    image = Image.from_id("im-123")
    with servicer.intercept() as ctx:
        ctx.add_response("ImagePublish", api_pb2.ImagePublishResponse(image_id=image.object_id, revision_id="ir-123"))
        image.publish("public-env/my-image", experimental_options={"is_public": True}, client=client)

    req = ctx.pop_request("ImagePublish")
    assert req.tag == "public-env/my-image:latest"
    assert req.allow_public is True


def test_image_publish_does_not_validate_namespace_prefixes(client, servicer):
    image = Image.from_id("im-123")
    with servicer.intercept() as ctx:
        ctx.add_response("ImagePublish", api_pb2.ImagePublishResponse(image_id=image.object_id, revision_id="ir-123"))
        image.publish("bad workspace/bad env/my-image", client=client)

    req = ctx.pop_request("ImagePublish")
    assert req.tag == "bad workspace/bad env/my-image:latest"


def test_image_from_name(client, servicer):
    # First build and publish an image
    image = Image.debian_slim()
    build_image(image, client)
    original_id = image.object_id
    image.publish("my-image", client=client)

    # Now look it up by name (defaults to tag="latest")
    retrieved = Image.from_name("my-image", client=client)
    build_image(retrieved, client)
    assert retrieved.object_id == original_id


def test_image_from_name_with_tag(client, servicer):
    """Lookup with an explicit tag resolves only that tag."""
    image = Image.debian_slim()
    build_image(image, client)
    image.publish("my-image:v1", client=client)
    image.publish("my-image:v2", client=client)

    retrieved_v1 = Image.from_name("my-image:v1", client=client)
    build_image(retrieved_v1, client)
    assert retrieved_v1.object_id == image.object_id

    # An unpublished tag should fail.
    retrieved_missing = Image.from_name("my-image:nonexistent", client=client)
    with pytest.raises(Exception):
        build_image(retrieved_missing, client)


def test_image_from_name_with_namespace_ref(client, servicer):
    servicer.image_tags["workspace/env/my-image:latest"] = "im-123"
    retrieved = Image.from_name("workspace/env/my-image", client=client)
    build_image(retrieved, client)
    assert retrieved.object_id == "im-123"


@pytest.mark.parametrize(
    ("image_name", "expected_tag"),
    [
        ("my-image", "app-env/my-image:latest"),
        ("image-env/my-image", "image-env/my-image:latest"),
    ],
)
def test_function_with_image_from_name_uses_app_environment_as_default(client, servicer, image_name, expected_tag):
    servicer.image_tags[expected_tag] = "im-123"

    app = App(include_source=False)
    app.function(image=Image.from_name(image_name))(run_f)

    with servicer.intercept() as ctx:
        with app.run(client=client, environment_name="app-env"):
            pass

    image_lookup_req = ctx.pop_request("ImageGetByTag")
    assert image_lookup_req.tag == expected_tag
    assert image_lookup_req.environment_name == ""

    function_create_req = ctx.pop_request("FunctionCreate")
    assert function_create_req.function.image_id == "im-123"


def test_image_from_name_environment_name_translated_to_prefix(client, servicer):
    servicer.image_tags["some-env/my-image:latest"] = "im-123"
    with servicer.intercept() as ctx:
        retrieved = Image.from_name("my-image", environment_name="some-env", client=client)
        build_image(retrieved, client)

    req = ctx.pop_request("ImageGetByTag")
    assert req.tag == "some-env/my-image:latest"
    assert req.environment_name == ""
    assert retrieved.object_id == "im-123"


def test_image_from_name_not_found(client, servicer):
    retrieved = Image.from_name("nonexistent-image", client=client)
    with pytest.raises(Exception):
        build_image(retrieved, client)


@pytest.mark.parametrize("bad_name", ["name with spaces", "a" * 65, "ap-" + "a" * 22, ":latest"])
def test_image_from_name_rejects_invalid_names(bad_name):
    with pytest.raises(InvalidError, match="Invalid Image name"):
        Image.from_name(bad_name)


def test_image_from_name_rejects_im_prefix():
    with pytest.raises(InvalidError, match="cannot start with 'im-'"):
        Image.from_name("im-looks-like-an-id")


@pytest.mark.parametrize("bad_tag", ["v1:beta", "with/slash", "tag with spaces", "a" * 65, "ap-" + "a" * 22])
def test_image_from_name_rejects_invalid_tag(bad_tag):
    with pytest.raises(InvalidError, match="Invalid Image tag name"):
        Image.from_name(f"my-image:{bad_tag}")


def test_image_from_name_rejects_empty_tag():
    with pytest.raises(InvalidError, match="Invalid Image tag name"):
        Image.from_name("my-image:")


def test_image_from_name_rejects_environment_name_with_slash_prefix():
    with pytest.raises(InvalidError, match="environment_name cannot be used"):
        Image.from_name("dev/my-image", environment_name="other-dev")


def test_image_from_name_allows_slash_in_name():
    # Slash in name should be allowed (environment/name syntax)
    image = Image.from_name("my-env/my-image")
    assert image is not None

    image_with_tag = Image.from_name("my-env/my-image:v1")
    assert image_with_tag is not None

    # Multi-slash: workspace/env/name syntax
    image_multi = Image.from_name("my-workspace/my-env/my-image")
    assert image_multi is not None

    image_multi_tag = Image.from_name("my-workspace/my-env/my-image:v2")
    assert image_multi_tag is not None


@pytest.mark.parametrize("bad_name", ["/my-image", "my-env/", "/", "my-workspace/my-env/"])
def test_image_from_name_rejects_empty_parts_in_slash_name(bad_name):
    with pytest.raises(InvalidError, match="must be non-empty"):
        Image.from_name(bad_name)


def test_image_from_name_validates_name_after_slash():
    # The actual name part (after slash) should still be validated as a standard object name
    with pytest.raises(InvalidError, match="Invalid Image name"):
        Image.from_name("my-env/name with spaces")
