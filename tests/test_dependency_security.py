from __future__ import annotations

import tomllib
from importlib.metadata import version
from pathlib import Path

import pytest
import pyvips

from parsemedicalexams.utils import preprocess_page_image, read_page_jpeg

ROOT = Path(__file__).resolve().parents[1]


def test_patched_dependency_versions_are_installed() -> None:
    assert tuple(map(int, version("pyvips").split("."))) >= (3, 2, 0)
    assert tuple(map(int, version("certifi").split("."))) >= (2026, 10, 19)
    assert tuple(map(int, version("filelock").split("."))) >= (4, 2, 1)
    assert tuple(map(int, version("msgpack").split("."))) >= (1, 2, 3)
    assert tuple(map(int, version("python-dotenv").split("."))) >= (1, 2, 2)
    assert tuple(map(int, version("pytest").split("."))) >= (9, 0, 3)
    assert tuple(map(int, version("pygments").split("."))) >= (2, 20, 0)


def test_read_page_accepts_valid_jpeg_and_rejects_malformed_input(tmp_path):
    path = tmp_path / "page.jpg"
    data = pyvips.Image.black(2, 2).jpegsave_buffer()
    path.write_bytes(data)
    image = read_page_jpeg(path)
    assert (image.width, image.height) == (2, 2)
    for malformed in (b"not an image", data[:40], data[:-20]):
        path.write_bytes(malformed)
        with pytest.raises(ValueError):
            read_page_jpeg(path)


@pytest.mark.parametrize("size", [(2000, 1000), (1000, 2000), (100, 50)])
def test_page_preprocessing(size, tmp_path):
    half = pyvips.Image.black(size[0] // 2, size[1], bands=3)
    image = (half + 64).join(half + 128, "horizontal").cast("uchar")
    processed = preprocess_page_image(image)
    ratio = min(1.0, 1000 / max(size))
    assert processed.bands == 1
    assert (processed.width, processed.height) == (int(size[0] * ratio), int(size[1] * ratio))
    assert processed(0, 0)[0] < 64
    assert processed(processed.width - 1, 0)[0] > 128
    output = tmp_path / "result.jpg"
    processed.jpegsave(str(output), Q=80, strip=True)
    reloaded = read_page_jpeg(output)
    assert reloaded.bands == 1
    assert (reloaded.width, reloaded.height) == (processed.width, processed.height)


def test_dependency_manifests_use_registry_sources_only() -> None:
    with (ROOT / "pyproject.toml").open("rb") as file:
        manifest = tomllib.load(file)
    with (ROOT / "uv.lock").open("rb") as file:
        lock = tomllib.load(file)

    declared = list(manifest["project"]["dependencies"])
    for dependencies in manifest["project"].get("optional-dependencies", {}).values():
        declared.extend(dependencies)
    assert not any(
        dependency.lower().startswith(("file:", "git:", "git+", "http:", "https:"))
        for dependency in declared
    )

    for package in lock["package"]:
        source = package.get("source", {})
        if source.get("editable") == ".":
            continue
        assert source == {"registry": "https://pypi.org/simple"}
