"""Fetch the MedlinePlus knowledge base and write it to disk."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dermai.config import DATA_ROOT  # noqa: E402
from dermai.rag.build_kb import build  # noqa: E402

if __name__ == "__main__":
    out = DATA_ROOT / "kb" / "medlineplus.jsonl"
    chunks = build(out)
    print(f"\n{len(chunks)} chunks -> {out}")
    urls = {c.url for c in chunks}
    print(f"{len(urls)} distinct MedlinePlus topics")
