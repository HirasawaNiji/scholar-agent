"""Citation registry: marker extraction, rendering, provenance lookup."""

from __future__ import annotations

from scholar_agent.agent.state import (
    DocumentState,
    Section,
    render_citations,
)


def test_register_and_lookup(doc_state: DocumentState):
    cite = doc_state.citation_registry["doc1-0001"]
    assert cite.doc_id == "doc1"
    assert cite.source_name == "A Great Paper"


def test_markers_in_text(doc_state: DocumentState):
    text = "Claim one [C:doc1-0001]. Claim two [C:doc2-9999]."
    assert doc_state.markers_in_text(text) == ["doc1-0001", "doc2-9999"]


def test_render_registered_marker(doc_state: DocumentState):
    rendered = render_citations("Rate is fast [C:doc1-0001].", doc_state.citation_registry)
    assert "[C:" not in rendered
    assert "A Great Paper" in rendered
    assert "0001" in rendered  # chunk excerpt number visible
    assert "\\footnote" in rendered


def test_render_drops_unregistered_marker(doc_state: DocumentState):
    rendered = render_citations("Keep [C:doc1-0001]. Drop [C:nope-0002].", doc_state.citation_registry)
    assert "nope-0002" not in rendered
    assert "doc1-0001" not in rendered  # rendered to a footnote


def test_section_and_src_paths(doc_state: DocumentState, tmp_path):
    doc_state.sections = [Section(id="s0", title="Intro", tex_filename="chapter_s0.tex")]
    work = doc_state.work_path()
    assert doc_state.section_path("s0") == work / "chapter_s0.tex"
    assert doc_state.src_path("s0") == work / "chapter_s0.tex.src"
    assert doc_state.section_path("s9") is None


def test_outline_summary(doc_state: DocumentState):
    doc_state.sections = [Section(id="s0", title="Intro", tex_filename="chapter_s0.tex", status="drafted")]
    summary = doc_state.outline_summary()
    assert "s0" in summary and "drafted" in summary and "citations=1" in summary
