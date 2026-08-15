"""Citation faithfulness evaluation: draft with [C:...] markers, then audit.

For each sampled chapter: retrieve top-k evidence, draft under the citation
protocol (the copilot's DRAFTER path), then run the Reviewer to label every
claim supported / partial / unsupported. The report quantifies how much of
the generated text is actually traceable to sources.

Cost note: ~2 real LLM calls per section (drafter + reviewer).

Usage:
    uv run python benchmark/faithfulness_eval.py [--sections N]
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import re
import shutil
import sys
import time
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"
DATA_DIR = Path(__file__).parent / "data"
PAPERS = {
    "tang_2026": DATA_DIR / "tang_2026",
    "ma_lifting": DATA_DIR / "ma_lifting",
}

_FENCE_RE = re.compile(r"```[a-zA-Z]*\n|```")


async def run_eval(sections: int) -> None:
    from scholar_agent.agent.reviewer import verify_text
    from scholar_agent.agent.state import Citation
    from scholar_agent.config import Settings
    from scholar_agent.llm.client import get_llm_client
    from scholar_agent.pipeline.chaptering import split_markdown_into_chapters
    from scholar_agent.pipeline.filters import DualViewFilter
    from scholar_agent.pipeline.prompts import DRAFTER_SYSTEM
    from scholar_agent.rag.library import Library

    llm = get_llm_client()
    library = Library(settings=Settings(data_dir=RESULTS_DIR / "faith-chroma"))

    rows: list[dict] = []
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = RESULTS_DIR / f"faithfulness-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    for paper, folder in PAPERS.items():
        md_files = sorted(folder.glob("*.md"))
        if not md_files:
            continue
        markdown = md_files[0].read_text(encoding="utf-8")
        filt = DualViewFilter(settings=Settings())
        # clean() physically purges noise images; stage a copy so the
        # tracked dataset under benchmark/data/ stays pristine
        images_dir = folder / "images"
        staged = out_dir / paper / "_images"
        if images_dir.is_dir():
            shutil.copytree(images_dir, staged, dirs_exist_ok=True)
            cleaned, _ = filt.clean(markdown, staged)
        else:
            cleaned, _ = filt.clean(markdown, None)
        chapters = split_markdown_into_chapters(cleaned)[:sections]
        library.add_markdown(md_files[0], paper, paper)

        print(f"== {paper}: {len(chapters)} sections ==")
        for idx, chapter in enumerate(chapters):
            llm.reset_budget()  # budget is per-task; client is reused across sections
            chunks = await asyncio.to_thread(library.search, chapter.title, 6)
            if not chunks:
                print(f"  s{idx}: no evidence retrieved, skip")
                continue
            registry = {}
            blocks = []
            for c in chunks:
                registry[c.chunk_id] = Citation(
                    marker=c.chunk_id, doc_id=c.doc_id, chunk_id=c.chunk_id,
                    source_name=c.source_name, source_text=c.text,
                )
                blocks.append(c.as_context_block())

            user = (
                f"Write a section '{chapter.title}' citing evidence blocks:\n\n"
                + "\n\n".join(blocks)
            )
            draft = _FENCE_RE.sub("", await llm.chat(
                [{"role": "system", "content": DRAFTER_SYSTEM}, {"role": "user", "content": user}]
            ))

            findings = await verify_text(draft, registry, llm)
            counts = {"supported": 0, "partial": 0, "unsupported": 0, "unverifiable": 0}
            for f in findings:
                counts[f.verdict] += 1
            row = {
                "paper": paper, "section": idx, "title": chapter.title[:60],
                "claims": len(findings), **counts,
                "support_rate": round(
                    (counts["supported"] + 0.5 * counts["partial"]) / len(findings), 3
                ) if findings else 0.0,
            }
            rows.append(row)
            (out_dir / paper / f"s{idx:02d}.tex.src").parent.mkdir(parents=True, exist_ok=True)
            (out_dir / paper / f"s{idx:02d}.tex.src").write_text(draft, encoding="utf-8")
            print(f"  s{idx}: claims={len(findings)} support_rate={row['support_rate']}")

    if rows:
        csv_path = out_dir / "faithfulness.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        total_claims = sum(r["claims"] for r in rows)
        total_sup = sum(r["supported"] for r in rows)
        total_par = sum(r["partial"] for r in rows)
        total_uns = sum(r["unsupported"] + r["unverifiable"] for r in rows)
        print(
            f"\nOVERALL: {len(rows)} sections, {total_claims} claims - "
            f"supported {total_sup}, partial {total_par}, unsupported+unverifiable {total_uns}"
        )
        print(f"CSV: {csv_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sections", type=int, default=5, help="sections per paper")
    args = parser.parse_args()
    asyncio.run(run_eval(args.sections))
    return 0


if __name__ == "__main__":
    sys.exit(main())
