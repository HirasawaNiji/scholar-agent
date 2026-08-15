"""Dual-view noise filter (thesis section 3.3, productized).

Vision parsers (MinerU) occasionally emit sub-100px decoration fragments as
image files AND leave dangling Markdown references to them ("ghost pointers").
Left alone these cause ``! LaTeX Error: File not found`` or overfull pages.

Two coordinated stages:
1. physical - scan/purge tiny image files on disk (pixel-level evidence);
2. logical  - regex-erase the corresponding ``![..](..)`` pointers from the
   Markdown so the LLM never even sees the noise (context hygiene).

Decoupled from chaptering on purpose: the original prototype interleaved both
concerns inside one loop; the refactor makes each independently testable.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from PIL import Image

from ..config import Settings, get_settings

logger = logging.getLogger(__name__)


class DualViewFilter:
    def __init__(self, threshold_px: int | None = None, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.threshold_px = threshold_px or self.settings.noise_threshold_px

    # ------------------------------------------------------------------
    def scan_noise_images(self, image_dir: Path | str) -> set[str]:
        """Stage 1a: report tiny images without touching the filesystem."""
        noise: set[str] = set()
        image_dir = Path(image_dir)
        if not image_dir.is_dir():
            return noise
        for img_path in image_dir.iterdir():
            if not img_path.is_file():
                continue
            try:
                with Image.open(img_path) as img:
                    w, h = img.size
                if w < self.threshold_px and h < self.threshold_px:
                    noise.add(img_path.name)
            except Exception:  # noqa: BLE001 - unreadable/corrupt files are noise too
                noise.add(img_path.name)
        return noise

    def purge_noise_images(self, image_dir: Path | str) -> set[str]:
        """Stage 1b: delete tiny images from disk, returning their names."""
        removed = self.scan_noise_images(image_dir)
        image_dir = Path(image_dir)
        for name in removed:
            try:
                (image_dir / name).unlink()
            except OSError:
                logger.warning("could not delete %s", name)
        if removed:
            logger.info("physical purge: removed %d noise images", len(removed))
        return removed

    # ------------------------------------------------------------------
    def scrub_markdown(self, markdown_text: str, noise_names: set[str]) -> str:
        """Stage 2: erase ghost pointers referencing the purged images."""
        cleaned = markdown_text
        for name in noise_names:
            pattern = r"!\[[^\]]*\]\([^\)]*" + re.escape(name) + r"\)"
            cleaned = re.sub(pattern, "", cleaned)
        return cleaned

    # ------------------------------------------------------------------
    def clean(self, markdown_text: str, image_dir: Path | str | None) -> tuple[str, set[str]]:
        """Convenience: full pipeline -> (clean_markdown, removed_names)."""
        removed: set[str] = set()
        if image_dir is not None:
            removed = self.purge_noise_images(image_dir)
        return self.scrub_markdown(markdown_text, removed), removed
