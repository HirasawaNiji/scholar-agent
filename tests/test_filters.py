"""Dual-view filter: physical pixel purge + logical ghost-pointer erasure."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from scholar_agent.pipeline.filters import DualViewFilter


def _make_image(directory: Path, name: str, size: tuple[int, int]) -> None:
    Image.new("RGB", size, (255, 0, 0)).save(directory / name)


def test_scan_finds_tiny_images(tmp_path: Path, test_settings):
    images = tmp_path / "images"
    images.mkdir()
    _make_image(images, "tiny.png", (40, 40))
    _make_image(images, "fine.png", (300, 200))
    (images / "broken.png").write_bytes(b"not an image")

    filt = DualViewFilter(settings=test_settings)
    noise = filt.scan_noise_images(images)
    assert noise == {"tiny.png", "broken.png"}


def test_purge_deletes_only_noise(tmp_path: Path, test_settings):
    images = tmp_path / "images"
    images.mkdir()
    _make_image(images, "tiny.png", (50, 50))
    _make_image(images, "fine.png", (300, 200))

    removed = DualViewFilter(settings=test_settings).purge_noise_images(images)
    assert removed == {"tiny.png"}
    assert not (images / "tiny.png").exists()
    assert (images / "fine.png").exists()


def test_scrub_erases_ghost_pointers(test_settings):
    filt = DualViewFilter(settings=test_settings)
    md = "Before ![noise](images/tiny.png) after.\nKeep ![real](images/fine.png) please."
    cleaned = filt.scrub_markdown(md, {"tiny.png"})
    assert "tiny.png" not in cleaned
    assert "fine.png" in cleaned


def test_clean_end_to_end(tmp_path: Path, test_settings):
    images = tmp_path / "images"
    images.mkdir()
    _make_image(images, "tiny.jpg", (60, 60))
    md = "Text ![t](images/tiny.jpg) and ![f](images/ok.jpg) tail."
    # ok.jpg referenced but never exists on disk -> not the filter's concern
    cleaned, removed = DualViewFilter(settings=test_settings).clean(md, images)
    assert removed == {"tiny.jpg"}
    assert "tiny.jpg" not in cleaned
