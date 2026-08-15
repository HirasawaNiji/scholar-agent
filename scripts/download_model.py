"""One-off helper: fetch the bge embedding model straight from hf-mirror.

The huggingface_hub HEAD-metadata path fails on some networks while plain
GET works; this bypasses the hub cache and lays the files out in the exact
sentence-transformers directory shape, pointed to via EMBEDDING_MODEL.

Usage:
    uv run python scripts/download_model.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import httpx

REPO = "BAAI/bge-small-zh-v1.5"
MIRROR = "https://hf-mirror.com"
DEST = Path("data/models/bge-small-zh-v1.5")

FILES = [
    "modules.json",
    "sentence_bert_config.json",
    "config_sentence_transformers.json",
    "config.json",
    "pytorch_model.bin",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "special_tokens_map.json",
    "1_Pooling/config.json",
]


def _download_one(client: httpx.Client, url: str, tmp: Path) -> None:
    """Resume-friendly download: keep the .part file and retry with Range."""
    for attempt in range(1, 6):
        headers = {}
        existing = tmp.stat().st_size if tmp.exists() else 0
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        try:
            with client.stream("GET", url, headers=headers) as resp:
                if resp.status_code == 416:  # already complete
                    return
                resp.raise_for_status()
                mode = "ab" if resp.status_code == 206 else "wb"
                with tmp.open(mode) as fh:
                    for block in resp.iter_bytes(1 << 20):
                        fh.write(block)
            return
        except httpx.HTTPError as exc:
            print(f"  attempt {attempt} interrupted: {exc}; resuming...")
    raise RuntimeError(f"gave up downloading {url}")


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30, read=300)) as client:
        for name in FILES:
            target = DEST / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.stat().st_size > 0:
                print(f"skip (exists): {name}")
                continue
            url = f"{MIRROR}/{REPO}/resolve/main/{name}"
            print(f"downloading {name} ...")
            tmp = target.with_suffix(target.suffix + ".part")
            _download_one(client, url, tmp)
            tmp.replace(target)
    print(f"\nDone. Set in .env:\nEMBEDDING_MODEL={DEST.resolve().as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
