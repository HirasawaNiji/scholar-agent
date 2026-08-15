"""Reflexion compile-repair benchmark - real reproduction of the thesis claim.

Thesis baseline (reflexion_results.csv, 100 slices): first-pass 43%, five
Reflexion rounds lift cumulative success to 93%, mean 0.85 repair rounds.

This script reproduces the MEASUREMENT, not the numbers: every H1/H2 slice
of the sample papers is drafted, compiled, and - on failure - repaired by
the structured-diagnostics Reflexion loop (deterministic ghost purge +
LLM fix), up to ``--max-rounds`` rounds. Per-slice CSV + cumulative table
+ optional matplotlib curve land in benchmark/results/.

Real LLM endpoint required (config via .env). Cost: ~1 call per slice plus
~1-2 per failing repair round. For the two sample papers expect low tens
of yuan at DeepSeek pricing.

Usage:
    uv run python benchmark/reflexion_bench.py [--plot] [--max-slices N]
"""

from __future__ import annotations

import argparse
import asyncio
import csv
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


async def run_benchmark(max_rounds: int, max_slices: int, plot: bool) -> None:
    from scholar_agent.config import Settings
    from scholar_agent.llm.client import get_llm_client
    from scholar_agent.pipeline.chaptering import split_markdown_into_chapters
    from scholar_agent.pipeline.filters import DualViewFilter
    from scholar_agent.pipeline.graph import run_fast_pipeline

    settings = Settings(max_compile_revisions=max_rounds)
    llm = get_llm_client()
    filt = DualViewFilter(settings=settings)

    rows: list[dict] = []
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = RESULTS_DIR / f"reflexion-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    for paper, folder in PAPERS.items():
        md_files = sorted(folder.glob("*.md"))
        if not md_files:
            print(f"[warn] no markdown under {folder}, skipping")
            continue
        markdown = md_files[0].read_text(encoding="utf-8")
        # clean() physically purges noise images; stage a copy so the
        # tracked dataset under benchmark/data/ stays pristine
        images_dir = folder / "images"
        staged = out_dir / paper / "_images"
        if images_dir.is_dir():
            shutil.copytree(images_dir, staged, dirs_exist_ok=True)
            cleaned, _ = filt.clean(markdown, staged)
        else:
            cleaned, _ = filt.clean(markdown, None)
        chapters = split_markdown_into_chapters(cleaned)
        if max_slices > 0:
            chapters = chapters[:max_slices]

        print(f"== {paper}: {len(chapters)} slices ==")
        for idx, chapter in enumerate(chapters):
            slice_dir = out_dir / paper / f"slice_{idx:03d}"
            llm.reset_budget()  # budget is per-task; client is reused across slices
            t0 = time.time()
            try:
                result = await run_fast_pipeline(
                    chapter.content,
                    images_dir=staged,
                    work_dir=slice_dir,
                    llm=llm,
                    settings=settings,
                )
                rows.append(
                    {
                        "paper": paper,
                        "slice": idx,
                        "title": chapter.title[:80],
                        "chars": len(chapter.content),
                        "rounds": result.revision if result.success else -1,
                        "success": int(result.success),
                        "seconds": round(time.time() - t0, 1),
                    }
                )
                print(
                    f"  [{idx:03d}] {'OK ' if result.success else 'FAIL'} "
                    f"rounds={result.revision} ({rows[-1]['seconds']}s) {chapter.title[:48]}"
                )
            except Exception as exc:  # noqa: BLE001
                rows.append(
                    {
                        "paper": paper, "slice": idx, "title": chapter.title[:80],
                        "chars": len(chapter.content), "rounds": -1, "success": 0,
                        "seconds": round(time.time() - t0, 1), "error": str(exc)[:200],
                    }
                )
                print(f"  [{idx:03d}] ERROR {exc}")

    csv_path = out_dir / "slices.csv"
    _write_csv(csv_path, rows)
    summary = _summarize(rows)
    (out_dir / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"per-slice CSV: {csv_path}")

    if plot:
        _plot(rows, out_dir / "cumulative_success.png")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = ["paper", "slice", "title", "chars", "rounds", "success", "seconds"] + (
        ["error"] if any("error" in r for r in rows) else []
    )
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _summarize(rows: list[dict]) -> str:
    total = len(rows)
    if not total:
        return "no slices measured"
    ok_rows = [r for r in rows if r["success"]]
    fixed = [r for r in ok_rows if r["rounds"] > 0]
    lines = [f"slices={total}  success={len(ok_rows)} ({len(ok_rows)/total:.0%})"]
    for bound in (0, 1, 2, 3, 4, 5):
        cum = sum(1 for r in ok_rows if r["rounds"] <= bound)
        lines.append(f"cumulative success after <= {bound} repair rounds: {cum}/{total} = {cum/total:.0%}")
    if fixed:
        mean_rounds = sum(r["rounds"] for r in fixed) / len(ok_rows)
        lines.append(f"mean repair rounds over successful slices: {mean_rounds:.2f}")
    lines.append("thesis baseline (100 slices): 43% first pass -> 93% after 5 rounds, mean 0.85")
    return "\n".join(lines)


def _plot(rows: list[dict], out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing - run: uv sync --extra benchmark")
        return
    total = len(rows)
    ok_rows = [r for r in rows if r["success"]]
    xs = list(range(6))
    ys = [100 * sum(1 for r in ok_rows if r["rounds"] <= x) / total for x in xs]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xs, ys, marker="o", label="ScholarAgent (this repo)")
    ax.plot(xs, [43, 75, 86, 90, 92, 93], marker="s", linestyle="--", label="thesis baseline (100 slices)")
    ax.set_xlabel("Reflexion repair rounds (<=)")
    ax.set_ylabel("cumulative compile success (%)")
    ax.set_title("Reflexion compile self-repair")
    ax.set_xticks(xs)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"plot: {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-rounds", type=int, default=5, help="max Reflexion repair rounds per slice")
    parser.add_argument("--max-slices", type=int, default=0, help="cap slices per paper (0 = all)")
    parser.add_argument("--plot", action="store_true", help="also render the cumulative curve")
    args = parser.parse_args()

    asyncio.run(run_benchmark(args.max_rounds, args.max_slices, args.plot))
    return 0


if __name__ == "__main__":
    sys.exit(main())
