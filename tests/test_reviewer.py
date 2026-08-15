"""Reviewer faithfulness auditing with a scripted (mock) LLM."""

from __future__ import annotations

from conftest import FakeLLM
from scholar_agent.agent.reviewer import extract_claim_pairs, verify_document, verify_text
from scholar_agent.agent.state import Section


def test_extract_claim_pairs():
    text = "The method converges at rate O(1/t) [C:doc1-0001]. Structural line.\nAlso robust [C:doc1-0002][C:doc2-0003]."
    pairs = extract_claim_pairs(text)
    markers = [m for _, m in pairs]
    assert "doc1-0001" in markers
    assert "doc1-0002" in markers and "doc2-0003" in markers
    claims = [c for c, _ in pairs]
    assert any("converges" in c for c in claims)
    # markers stripped from the claim text itself
    assert all("[C:" not in c for c in claims)


async def test_verify_text_supported_and_unsupported(doc_state):
    llm = FakeLLM(
        responses=[
            '[{"marker": "doc1-0001", "claim": "x", "verdict": "supported", "reason": "direct entailment"}]'
        ]
    )
    findings = await verify_text(
        "The method converges at rate O(1/t) [C:doc1-0001]. Ghost claim [C:ghost-0009].",
        doc_state.citation_registry,
        llm,
    )
    verdicts = {f.marker: f.verdict for f in findings}
    assert verdicts["doc1-0001"] == "supported"
    # unregistered marker must be flagged unsupported without any LLM help
    assert verdicts["ghost-0009"] == "unsupported"


async def test_verify_text_handles_fenced_json(doc_state):
    llm = FakeLLM(
        responses=[
            '```json\n[{"marker": "doc1-0001", "claim": "x", "verdict": "partial", "reason": "weakened"}]\n```'
        ]
    )
    findings = await verify_text("Converges [C:doc1-0001].", doc_state.citation_registry, llm)
    assert findings[0].verdict == "partial"


async def test_verify_document_report(doc_state, tmp_path):
    doc_state.sections = [
        Section(id="s0", title="Intro", tex_filename="chapter_s0.tex", status="drafted")
    ]
    src = doc_state.src_path("s0")
    src.write_text("Rate claim [C:doc1-0001].", encoding="utf-8")

    llm = FakeLLM(
        responses=['[{"marker": "doc1-0001", "claim": "Rate claim", "verdict": "supported", "reason": "ok"}]']
    )
    findings, report = await verify_document(doc_state, llm)
    assert len(findings) == 1
    assert "supported: 1" in report
    assert "all claims verified" in report
