"""RAG ablation: top-3 retrieval vs full-context injection vs no context.

Question: does chapter-local top-3 retrieval preserve generation quality
while shrinking the prompt? For each sampled chapter slice we draft LaTeX
under three context regimes, compile, and let an LLM judge score coverage
against the original. Compile pass rate + judge score land in
benchmark/results/.

Cost note: real endpoint; ~3 drafts + 3 judge calls per slice.
Default --max-chapters 6 keeps a full run in the low tens of yuan.

Usage:
    uv run python benchmark/rag_ablation.py [--max-chapters N] [--judge/--no-judge]
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import re
import shutil
import sys
import time
from pathlib import Path

from scholar_agent.latex.compiler import compile_latex, remove_dangling_graphics
from scholar_agent.pipeline.prompts import QUICK_DRAFTER_SYSTEM

RESULTS_DIR = Path(__file__).parent / "results"
DATA_DIR = Path(__file__).parent / "data"
PAPERS = {
    "tang_2026": DATA_DIR / "tang_2026",
    "ma_lifting": DATA_DIR / "ma_lifting",
}

JUDGE_SYSTEM = """You grade a generated LaTeX chapter against the reference source.
Respond ONLY with JSON: {"coverage": 1-5, "accuracy": 1-5, "comment": "one sentence"}
coverage: how much of the reference's key content appears;
accuracy: factual fidelity (5 = no distortions)."""

MINIMAL_MAIN = r"""\documentclass{article}
\usepackage[UTF8]{ctex}
\usepackage{amsmath,amssymb,amsthm,graphicx}
\usepackage[export]{adjustbox}
\usepackage{subcaption,float,geometry,booktabs}
\usepackage[colorlinks=true]{hyperref}
\geometry{a4paper,margin=1in}
\begin{document}
\input{chapter_0}
\end{document}
"""

_CODE_FENCE_RE = re.compile(r"```[a-zA-Z]*\n|```")


async def run_ablation(max_chapters: int, judge: bool) -> None:
    from scholar_agent.config import Settings
    from scholar_agent.llm.client import get_llm_client
    from scholar_agent.pipeline.chaptering import split_markdown_into_chapters
    from scholar_agent.pipeline.filters import DualViewFilter
    from scholar_agent.rag.library import Library

    settings = Settings()
    llm = get_llm_client()
    library = Library(settings=Settings(data_dir=RESULTS_DIR / "ablation-chroma"))

    rows: list[dict] = []
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = RESULTS_DIR / f"rag-ablation-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    for paper, folder in PAPERS.items():
        md_files = sorted(folder.glob("*.md"))
        if not md_files:
            continue
        markdown = md_files[0].read_text(encoding="utf-8")
        filt = DualViewFilter(settings=settings)
        # clean() physically purges noise images; stage a copy so the
        # tracked dataset under benchmark/data/ stays pristine
        images_dir = folder / "images"
        staged = out_dir / paper / "_images"
        if images_dir.is_dir():
            shutil.copytree(images_dir, staged, dirs_exist_ok=True)
            cleaned, _ = filt.clean(markdown, staged)
        else:
            cleaned, _ = filt.clean(markdown, None)
        chapters = split_markdown_into_chapters(cleaned)[:max_chapters]
        library.add_markdown(md_files[0], paper, paper)

        print(f"== {paper}: {len(chapters)} chapters x 3 regimes ==")
        for idx, chapter in enumerate(chapters):
            for mode in ("top3", "full", "none"):
                work = out_dir / paper / f"c{idx:02d}_{mode}"
                work.mkdir(parents=True, exist_ok=True)
                context = await _build_context(mode, library, chapter)
                row = await _run_regime(
                    llm, settings, work, staged, chapter, mode, context, judge
                )
                row.update(paper=paper, chapter=idx, title=chapter.title[:60])
                rows.append(row)
                print(
                    f"  c{idx:02d} {mode:>4}: compile={'OK' if row['compile_ok'] else 'FAIL'}"
                    + (f" judge={row.get('coverage')}/{row.get('accuracy')}" if judge else "")
                )

    csv_path = out_dir / "ablation.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(_summarize(rows))
    print(f"CSV: {csv_path}")


async def _build_context(mode: str, library, chapter) -> str:
    if mode == "none":
        return ""
    if mode == "full":
        return chapter.content[:24000]
    chunks = await asyncio.to_thread(library.search, chapter.title, 3)
    return "\n\n".join(c.text for c in chunks)


async def _run_regime(llm, settings, work: Path, images_dir: Path, chapter, mode, context, judge):
    llm.reset_budget()  # budget is per-task; client is reused across regimes
    if images_dir.is_dir():
        shutil.copytree(images_dir, work / "images", dirs_exist_ok=True)
    (work / "main.tex").write_text(MINIMAL_MAIN, encoding="utf-8")

    user = (
        f"Typeset a chapter titled '{chapter.title}'.\n\n"
        + (f"Reference context:\n{context}\n\n" if context else "(no reference context provided)\n\n")
        + "Produce the chapter_0.tex content now."
    )
    raw = _CODE_FENCE_RE.sub("", await llm.chat(
        [{"role": "system", "content": QUICK_DRAFTER_SYSTEM}, {"role": "user", "content": user}]
    ))
    (work / "chapter_0.tex").write_text(raw.strip() + "\n", encoding="utf-8")

    remove_dangling_graphics(work)
    result = await compile_latex(work, settings=settings)
    row: dict = {
        "mode": mode, "chars_context": len(context), "compile_ok": int(result.success),
        "compile_errors": len(result.errors),
    }

    if judge and context:
        verdict = await llm.chat(
            [
                {"role": "system", "content": JUDGE_SYSTEM},
                {
                    "role": "user",
                    "content": f"Reference:\n{context[:6000]}\n\nGenerated:\n{raw[:6000]}",
                },
            ],
            temperature=0.0,
            max_tokens=300,
        )
        try:
            data = json.loads(re.sub(r"```[a-zA-Z]*\n|```", "", verdict).strip())
            row["coverage"] = data.get("coverage")
            row["accuracy"] = data.get("accuracy")
            row["comment"] = str(data.get("comment", ""))[:160]
        except json.JSONDecodeError:
            row["coverage"] = row["accuracy"] = None
    return row


def _summarize(rows: list[dict]) -> str:
    by_mode: dict[str, list[dict]] = {}
    for r in rows:
        by_mode.setdefault(r["mode"], []).append(r)
    lines = []
    for mode, group in by_mode.items():
        compiles = sum(g["compile_ok"] for g in group)
        scored = [g for g in group if g.get("coverage")]
        cov = sum(g["coverage"] for g in scored) / len(scored) if scored else 0
        acc = sum(g["accuracy"] for g in scored) / len(scored) if scored else 0
        avg_ctx = sum(g["chars_context"] for g in group) / len(group)
        lines.append(
            f"{mode:>4}: compile {compiles}/{len(group)} | avg context {avg_ctx:.0f} chars"
            + (f" | judge coverage {cov:.1f} accuracy {acc:.1f}" if scored else "")
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-chapters", type=int, default=6)
    parser.add_argument("--no-judge", dest="judge", action="store_false")
    args = parser.parse_args()
    asyncio.run(run_ablation(args.max_chapters, args.judge))
    return 0


if __name__ == "__main__":
    sys.exit(main())
