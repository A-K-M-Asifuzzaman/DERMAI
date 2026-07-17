"""Strip source-dataset fingerprints by rewriting every image to a canonical form.

The provenance probe (scripts/provenance_probe.py) showed a metadata-only model
reaching 39.6% on the 27 diseases (10.7x chance) and 99.0% on skin-vs-non-skin,
because each class was sourced from a dataset with its own resolution and
compression fingerprint. `malignant` was 100% identifiable without loading a pixel.

This pass removes the cue at its root:

  * centre-crop to square, so aspect ratio carries no class signal
  * resize to a single canonical edge for every image in the corpus
  * re-encode as JPEG at one fixed quality, so file size reflects image content
    rather than the source dataset's export settings

What this does NOT remove: a 224x224 source upscaled to 384 stays blurrier than a
1024x1024 source downscaled to 384. Resampling history survives canonicalisation.
That residue is why the taxonomy merge matters too -- merging Melanoma/malignant/
SkinCancer puts several provenances inside one label, so provenance stops being
predictive of the class even where the texture cue survives.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image, ImageFile
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dermai.config import DATA_ROOT, MANIFEST_DIR, ensure_dirs  # noqa: E402

ImageFile.LOAD_TRUNCATED_IMAGES = True

CANON_DIR = DATA_ROOT / "canonical"
CANON_EDGE = 384  # generous: leaves room for RandomResizedCrop to 224/288 at train time
CANON_QUALITY = 90


def _canon_path(src: str, root: Path) -> Path:
    """Mirror the raw tree under canonical/, always as .jpg."""
    rel = Path(src).relative_to(root)
    return CANON_DIR / rel.with_suffix(".jpg")


def _process(args: tuple[str, str]) -> str | None:
    src, dst = args
    dst_path = Path(dst)
    if dst_path.exists():
        return None
    try:
        with Image.open(src) as im:
            im = im.convert("RGB")
            # Centre-crop to square before resizing: preserves the lesion (which is
            # near-centred in every source set) without letterboxing, and makes
            # aspect ratio constant across the corpus.
            w, h = im.size
            side = min(w, h)
            left, top = (w - side) // 2, (h - side) // 2
            im = im.crop((left, top, left + side, top + side))
            im = im.resize((CANON_EDGE, CANON_EDGE), Image.Resampling.BICUBIC)
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            # No EXIF, no ICC profile: metadata is another provenance channel.
            im.save(dst_path, "JPEG", quality=CANON_QUALITY, optimize=True)
        return None
    except Exception as exc:  # noqa: BLE001
        return f"{src}: {exc}"


def canonicalise(manifest_name: str, raw_root: Path) -> None:
    df = pd.read_parquet(MANIFEST_DIR / manifest_name)
    jobs = [(p, str(_canon_path(p, raw_root))) for p in df["path"]]

    errors: list[str] = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for err in tqdm(
            ex.map(_process, jobs, chunksize=64), total=len(jobs), desc=manifest_name
        ):
            if err:
                errors.append(err)

    print(f"  {len(jobs) - len(errors)} written, {len(errors)} failed")
    for e in errors[:5]:
        print(f"    {e}")

    # Rewrite the manifest to point at canonical files, dropping any that failed.
    df["path"] = [str(_canon_path(p, raw_root)) for p in df["path"]]
    df = df[[Path(p).exists() for p in tqdm(df["path"], desc="verify")]]
    out = MANIFEST_DIR / manifest_name.replace(".parquet", "_canonical.parquet")
    df.to_parquet(out, index=False)
    print(f"  manifest -> {out}  ({len(df)} rows)")


def main() -> None:
    ensure_dirs()
    raw_root = DATA_ROOT / "raw"
    print("canonicalising disease images...")
    canonicalise("disease_raw27.parquet", raw_root)
    print("\ncanonicalising gate images...")
    canonicalise("gate.parquet", raw_root)


if __name__ == "__main__":
    main()
