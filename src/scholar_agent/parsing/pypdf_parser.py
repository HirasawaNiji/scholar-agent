"""Lightweight pypdf fallback backend.

Extracts raw text only (no formula/table structure). Used when the torch-based
MinerU backend is unavailable, keeping the demo path functional everywhere.
"""

from __future__ import annotations

import logging
from pathlib import Path

from pypdf import PdfReader

from .base import DocumentParser, ParsedDocument, ProgressCallback

logger = logging.getLogger(__name__)


class PyPDFParser(DocumentParser):
    backend_name = "pypdf"

    def parse(
        self,
        pdf_path: Path,
        doc_id: str,
        output_dir: Path,
        progress_callback: ProgressCallback | None = None,
    ) -> ParsedDocument:
        pdf_path = Path(pdf_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        md_path = output_dir / f"{pdf_path.stem}.md"

        if md_path.exists():
            if progress_callback:
                progress_callback(1.0, "cache hit - skipping pypdf parse")
            return ParsedDocument(doc_id, pdf_path.stem, md_path, None, self.backend_name)

        reader = PdfReader(str(pdf_path))
        total = len(reader.pages)
        parts: list[str] = [f"# {pdf_path.stem}\n"]
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            parts.append(text + "\n")
            if progress_callback and total:
                progress_callback((i + 1) / total, f"extracting page {i + 1}/{total}")
        md_path.write_text("\n".join(parts), encoding="utf-8")

        if progress_callback:
            progress_callback(1.0, "parse complete")
        return ParsedDocument(doc_id, pdf_path.stem, md_path, None, self.backend_name)
