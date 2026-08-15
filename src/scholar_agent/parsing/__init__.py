"""Parser factory with automatic backend selection."""

from __future__ import annotations

import asyncio
import logging
import shutil
from pathlib import Path

from ..config import Settings, get_settings
from .base import DocumentParser, ParsedDocument, ProgressCallback
from .mineru_parser import MinerUParser
from .pypdf_parser import PyPDFParser

logger = logging.getLogger(__name__)

__all__ = ["DocumentParser", "ParsedDocument", "get_parser", "parse_document"]


def get_parser(settings: Settings | None = None) -> DocumentParser:
    settings = settings or get_settings()
    backend = settings.parser_backend

    if backend in ("auto", "mineru"):
        if shutil.which("mineru"):
            return MinerUParser()
        if backend == "mineru":
            logger.warning("mineru backend requested but CLI not found; falling back to pypdf")
    return PyPDFParser()


async def parse_document(
    pdf_path: Path | str,
    doc_id: str,
    output_dir: Path | None = None,
    progress_callback: ProgressCallback | None = None,
    settings: Settings | None = None,
) -> ParsedDocument:
    """Async entry point - runs the blocking parser in a worker thread."""
    settings = settings or get_settings()
    output_dir = Path(output_dir) if output_dir else settings.parsed_dir / doc_id
    parser = get_parser(settings)
    return await asyncio.to_thread(parser.parse, Path(pdf_path), doc_id, output_dir, progress_callback)
