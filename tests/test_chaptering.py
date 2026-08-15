"""Physical chapter splitting (the Map side of Map-Reduce)."""

from __future__ import annotations

from scholar_agent.pipeline.chaptering import split_markdown_into_chapters


def test_no_headings_yields_single_preamble():
    chapters = split_markdown_into_chapters("just text\nmore text\n")
    assert len(chapters) == 1
    assert chapters[0].title == "Preamble"


def test_splits_on_h1_and_h2():
    md = "# Intro\nhello\n## Details\nworld\n# Outro\nbye\n"
    chapters = split_markdown_into_chapters(md)
    assert [c.title for c in chapters] == ["Intro", "Details", "Outro"]
    assert "hello" in chapters[0].content
    assert "world" in chapters[1].content
    assert "bye" in chapters[2].content


def test_heading_lines_stay_in_their_chapter():
    md = "# A\nx\n# B\ny\n"
    chapters = split_markdown_into_chapters(md)
    assert chapters[0].content.startswith("# A")
    assert chapters[1].content.startswith("# B")


def test_empty_input():
    assert split_markdown_into_chapters("") == []
