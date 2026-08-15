"""Parser abstraction: any PDF-to-Markdown backend behind one interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

# progress_callback(fraction_0_to_1, human_message)
ProgressCallback = Callable[[float, str], None]


@dataclass
class ParsedDocument:
    doc_id: str
    source_name: str
    markdown_path: Path
    images_dir: Path | None
    backend: str


class DocumentParser(ABC):
    """A synchronous parser; async callers wrap with ``asyncio.to_thread``."""

    backend_name: str = "abstract"

    @abstractmethod
    def parse(
        self,
        pdf_path: Path,
        doc_id: str,
        output_dir: Path,
        progress_callback: ProgressCallback | None = None,
    ) -> ParsedDocument:
        """Parse ``pdf_path`` into Markdown under ``output_dir``."""
        raise NotImplementedError
