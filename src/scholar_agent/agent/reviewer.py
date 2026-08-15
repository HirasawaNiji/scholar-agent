"""Reviewer agent: citation-level faithfulness auditing.

For every ``[C:...]`` marker the drafter emitted, we re-pair the claim with
the ORIGINAL source chunk and ask a strict judge (temperature 0) for a
verdict: supported / partial / unsupported. The copilot consumes the report
and decides how to repair (typically ``edit_section`` on the offending part)
- judgment stays with the orchestrating LLM, mechanics live in tools.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from ..llm.client import LLMClient
from ..pipeline.prompts import REVIEWER_SYSTEM
from .state import MARKER_RE, Citation, DocumentState

logger = logging.getLogger(__name__)


@dataclass
class Finding:
    marker: str
    claim: str
    verdict: str  # supported | partial | unsupported | unverifiable
    reason: str = ""


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。．.!?！？])\s+")


def extract_claim_pairs(text: str) -> list[tuple[str, str]]:
    """Return (claim_sentence, marker) pairs from raw .tex.src content."""
    pairs: list[tuple[str, str]] = []
    lines = text.splitlines()
    for line in lines:
        if "[" in line and MARKER_RE.search(line):
            sentences = _SENTENCE_SPLIT_RE.split(line)
            for sentence in sentences:
                for match in MARKER_RE.finditer(sentence):
                    claim = MARKER_RE.sub("", sentence).strip()
                    if claim:
                        pairs.append((claim[:400], match.group(1)))
    return pairs


def _parse_verdicts(raw: str) -> list[dict]:
    clean = re.sub(r"```[a-zA-Z]*\n|```", "", raw).strip()
    start, end = clean.find("["), clean.rfind("]")
    if start == -1 or end == -1:
        return []
    try:
        data = json.loads(clean[start : end + 1])
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        logger.warning("reviewer returned unparseable JSON")
        return []


async def verify_text(
    src_text: str, registry: dict[str, Citation], llm: LLMClient
) -> list[Finding]:
    pairs = extract_claim_pairs(src_text)
    if not pairs:
        return []

    payload = []
    for claim, marker in pairs:
        citation = registry.get(marker)
        if citation is None:
            payload.append(
                {"marker": marker, "claim": claim, "source_text": "(UNREGISTERED MARKER)"}
            )
        else:
            payload.append(
                {"marker": marker, "claim": claim, "source_text": citation.source_text[:1500]}
            )

    raw = await llm.chat(
        [
            {"role": "system", "content": REVIEWER_SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=1)},
        ],
        temperature=0.0,
        max_tokens=4000,
    )
    findings: list[Finding] = []
    verdicts = _parse_verdicts(raw)
    by_marker: dict[str, dict] = {}
    for v in verdicts:
        if isinstance(v, dict) and "marker" in v:
            by_marker[v["marker"]] = v

    for claim, marker in pairs:
        v = by_marker.get(marker, {})
        verdict = v.get("verdict", "unverifiable")
        if v.get("source_text") == "(UNREGISTERED MARKER)" or marker not in registry:
            verdict = "unsupported"
        findings.append(
            Finding(
                marker=marker,
                claim=claim,
                verdict=verdict if verdict in ("supported", "partial", "unsupported") else "unverifiable",
                reason=str(v.get("reason", ""))[:300],
            )
        )
    return findings


async def verify_document(
    doc_state: DocumentState, llm: LLMClient, section_id: str | None = None
) -> tuple[list[Finding], str]:
    """Verify one section (by id) or every drafted/revised section."""
    findings: list[Finding] = []
    checked_sections: list[str] = []

    for sec in doc_state.sections:
        if section_id and sec.id != section_id:
            continue
        if sec.status == "planned":
            continue
        src = doc_state.src_path(sec.id)
        if src is None or not Path(src).exists():
            continue
        checked_sections.append(sec.id)
        findings.extend(await verify_text(Path(src).read_text(encoding="utf-8"), doc_state.citation_registry, llm))

    if not findings:
        return [], "No citation-bearing content found to verify."

    counts = {"supported": 0, "partial": 0, "unsupported": 0, "unverifiable": 0}
    for f in findings:
        counts[f.verdict] = counts.get(f.verdict, 0) + 1

    lines = [
        f"Faithfulness report (sections: {', '.join(checked_sections) or 'none'}):",
        f"- total claims checked: {len(findings)}",
        f"- supported: {counts['supported']}, partial: {counts['partial']}, "
        f"unsupported: {counts['unsupported']}, unverifiable: {counts['unverifiable']}",
    ]
    for f in findings:
        if f.verdict in ("unsupported", "unverifiable"):
            lines.append(f"- !! [{f.verdict}] {f.claim[:150]} (marker {f.marker}) {f.reason}")
    if counts["unsupported"] == 0 and counts["unverifiable"] == 0:
        lines.append("- all claims verified against sources.")
    return findings, "\n".join(lines)
