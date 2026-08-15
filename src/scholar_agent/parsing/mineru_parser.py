"""MinerU vision parsing backend (formula/table aware, torch-based).

The heavy dependency is optional (``uv sync --extra mineru``); when the
``mineru`` CLI is absent the factory falls back to :class:`PyPDFParser`.
"""

from __future__ import annotations

import glob
import logging
import re
import subprocess
from pathlib import Path

from .base import DocumentParser, ParsedDocument, ProgressCallback

logger = logging.getLogger(__name__)


class MinerUParser(DocumentParser):
    backend_name = "mineru"

    def parse(
        self,
        pdf_path: Path,
        doc_id: str,
        output_dir: Path,
        progress_callback: ProgressCallback | None = None,
    ) -> ParsedDocument:
        pdf_path = Path(pdf_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        cached = self._find_md(output_dir)
        if cached:
            if progress_callback:
                progress_callback(1.0, "cache hit - skipping MinerU parse")
            return ParsedDocument(
                doc_id=doc_id,
                source_name=pdf_path.stem,
                markdown_path=cached,
                images_dir=self._find_images(output_dir),
                backend=self.backend_name,
            )

        cmd = ["mineru", "-p", str(pdf_path), "-o", str(output_dir)]
        if progress_callback:
            progress_callback(0.05, "launching MinerU vision backend...")

        process = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            line = line.strip()
            if not line:
                continue
            pct = re.search(r"(\d{1,3})%", line)
            if pct and progress_callback:
                num = int(pct.group(1))
                progress_callback(0.1 + (num / 100.0) * 0.85, f"vision parsing... {num}%")
            elif progress_callback:
                lowered = line.lower()
                if "classify" in lowered:
                    progress_callback(0.2, "analyzing layout structure...")
                elif "layout" in lowered or "analyze" in lowered:
                    progress_callback(0.4, "segmenting page regions...")
                elif "ocr" in lowered or "parse" in lowered:
                    progress_callback(0.6, "recognizing formulas & text...")
        process.wait()

        if process.returncode != 0:
            raise RuntimeError(f"MinerU exited with code {process.returncode}")

        md = self._find_md(output_dir)
        if not md:
            raise RuntimeError("MinerU finished but no .md output was found")
        if progress_callback:
            progress_callback(1.0, "parse complete")
        return ParsedDocument(
            doc_id=doc_id,
            source_name=pdf_path.stem,
            markdown_path=md,
            images_dir=self._find_images(output_dir),
            backend=self.backend_name,
        )

    @staticmethod
    def _find_md(base: Path) -> Path | None:
        matches = glob.glob(str(base / "**" / "*.md"), recursive=True)
        return Path(matches[0]) if matches else None

    @staticmethod
    def _find_images(base: Path) -> Path | None:
        for candidate in base.rglob("images"):
            if candidate.is_dir():
                return candidate
        return None
