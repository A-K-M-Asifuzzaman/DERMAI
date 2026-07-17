"""Re-measure width/height/bytes against the canonical files.

canonicalise.py rewrote the `path` column but carried the raw files' metadata
across, so the canonical manifests describe images that no longer exist. The
provenance probe reads exactly those columns, so without this refresh it would
re-measure the raw fingerprints and report that canonicalisation changed nothing.
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dermai.config import MANIFEST_DIR  # noqa: E402


def _probe(path: str) -> tuple[int, int, int]:
    with Image.open(path) as im:
        w, h = im.size
    return w, h, Path(path).stat().st_size


def refresh(name: str) -> None:
    p = MANIFEST_DIR / name
    df = pd.read_parquet(p)
    with ThreadPoolExecutor(max_workers=16) as ex:
        res = list(tqdm(ex.map(_probe, df["path"]), total=len(df), desc=name))
    df["width"] = [r[0] for r in res]
    df["height"] = [r[1] for r in res]
    df["bytes"] = [r[2] for r in res]
    df.to_parquet(p, index=False)
    print(f"  {name}: {df['width'].nunique()} distinct widths, "
          f"bytes {df['bytes'].min()}..{df['bytes'].max()}")


def main() -> None:
    refresh("disease_raw27_canonical.parquet")
    refresh("gate_canonical.parquet")


if __name__ == "__main__":
    main()
