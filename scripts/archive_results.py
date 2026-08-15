"""Build a compact full-detail snapshot of benchmark runs for archival.

Copies per-slice evidence (tex/pdf/logs/CSV) but skips bulky duplicated
image sets, then zips each run into benchmark/results/latest/.
"""

import zipfile
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "benchmark" / "results"
LATEST = RESULTS / "latest"
SKIP_SUFFIX = {".jpg", ".jpeg", ".png", ".bmp"}
SKIP_DIRS = {"images", "_images"}

RUNS = [
    "reflexion-20260815-142916",
    "faithfulness-20260815-145219",
    "rag-ablation-20260815-145743",
]


def pack(run_name: str) -> None:
    src = RESULTS / run_name
    if not src.is_dir():
        print(f"[warn] missing {run_name}")
        return
    zip_path = LATEST / f"{run_name}-detail.zip"
    n_files = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(src.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix.lower() in SKIP_SUFFIX:
                continue
            if any(part in SKIP_DIRS for part in p.relative_to(src).parts):
                continue
            zf.write(p, p.relative_to(src))
            n_files += 1
    print(f"{run_name}: {n_files} files -> {zip_path.name} ({zip_path.stat().st_size // 1024} KB)")


def main() -> None:
    LATEST.mkdir(parents=True, exist_ok=True)
    for run in RUNS:
        pack(run)
    total = sum(p.stat().st_size for p in LATEST.glob("*-detail.zip"))
    print(f"total zips: {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
