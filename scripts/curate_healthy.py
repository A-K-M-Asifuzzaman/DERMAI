"""Build a trustworthy Healthy class by filtering contaminated sources with the gate.

The problem
-----------
Neither source archive contains healthy skin, so it has to be imported. Both
candidate sources failed visual inspection:

  * shakyadissanayake/oily-dry-and-normal-skin-types-dataset -- rejected outright.
    Beauty-blog and skincare-marketing scrape: cosmetic-ad poses, makeup, studio
    lighting, a caption burnt into the pixels, duplicated frames, and a photograph
    of a face-mask product box. "Healthy" would have meant "a smiling woman in
    good lighting", which is a shortcut, not a diagnosis.

  * youssefmohmmed/human-skin-diseases-image `Normal/` -- roughly half is not skin.
    A random sample of 20 contained a leopard, a banana, a barbecue grill, a shoe
    rack, two flowers and a chameleon. Those are the *same kind of image* as the
    gate's non-skin class, so using the folder as-is would make Healthy collide
    with non-skin and poison both stages at once.

Why not use our own gate to filter
---------------------------------
That was the first plan, and it failed in a way worth recording. The Stage-1 gate
scores genuinely healthy forearms at median p_skin = 0.136 and rejects 96% of the
clean lysaapriani set. The reason: every positive example the gate ever saw was a
diseased close-up, because the vendor's folder is named `skin/` but contains only
pathology. So the gate never learned "skin vs non-skin" -- it learned "dermatological
lesion photo vs everything else", and healthy skin is out-of-distribution for it.

That is also a live product bug: a user photographing healthy skin would be turned
away at Stage 1 with "not skin", which is precisely the case where the product
should answer "this looks healthy". The gate is therefore retrained *after* this
script, with skin = diseases + healthy, so the label means what it claims.

The fix
-------
Filter with CLIP instead: a model trained on general web images, with no exposure
to this corpus and no stake in its labels. Zero-shot scoring against "a close-up
photo of human skin" vs a set of decoy prompts covering the observed contamination
(animals, plants, objects, food). Survivors are then re-inspected by eye -- an
automated filter nobody has looked at is just a different kind of faith.

lysaapriani `normal/` passed inspection cleanly (bare arms, backs, hands, faces;
varied body sites and skin tones) and is kept as a second, independent source, so
Healthy does not inherit one dataset's photographic fingerprint.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dermai.config import (  # noqa: E402
    DATA_ROOT,
    IMAGE_EXTS,
    MANIFEST_DIR,
    REPORT_DIR,
    get_device,
)
from dermai.data.datamodule import eval_transform  # noqa: E402
from dermai.data.manifest import assert_no_group_leakage, grouped_split  # noqa: E402

ImageFile.LOAD_TRUNCATED_IMAGES = True

HEALTHY_SRC = DATA_ROOT / "healthy_src"
CANON_HEALTHY = DATA_ROOT / "canonical" / "healthy"

SOURCES = {
    # tag -> directory of candidate healthy images
    "youssef_normal": [
        HEALTHY_SRC / "human-skin-diseases-image/SkinDisease/train/Normal",
        HEALTHY_SRC / "human-skin-diseases-image/SkinDisease/valid/Normal",
        HEALTHY_SRC / "human-skin-diseases-image/SkinDisease/test/Normal",
    ],
    "lysa_normal": [
        HEALTHY_SRC / "skin-disease-and-normal-skin-dataset/Dataset Gambar Penyakit Kulit + Normal/normal",
    ],
}


class PathDataset(Dataset):
    def __init__(self, paths: list[Path], size: int = 224) -> None:
        self.paths = paths
        self.tf = eval_transform(size)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with Image.open(self.paths[i]) as im:
            return self.tf(im.convert("RGB")), i


def collect(dirs: list[Path]) -> list[Path]:
    out: list[Path] = []
    for d in dirs:
        if not d.exists():
            print(f"  !! missing: {d}")
            continue
        out += [p for p in sorted(d.rglob("*")) if p.suffix.lower() in IMAGE_EXTS]
    return out


# The first prompt is the target; the rest are decoys chosen to cover the actual
# contamination found by eye (leopards, flowers, a banana, a barbecue, a shoe rack,
# a chameleon). p_skin is the softmax over this set, so a decoy that fits better
# than skin drives the score down.
SKIN_PROMPTS = ["a close-up photograph of human skin"]
DECOY_PROMPTS = [
    "a photograph of an animal",
    "a photograph of a plant or flower",
    "a photograph of food",
    "a photograph of an object or furniture",
    "a photograph of a landscape",
    "a diagram, screenshot or text",
]


@torch.no_grad()
def score_skin(paths: list[Path], threshold: float) -> pd.DataFrame:
    """Zero-shot CLIP p(skin) for each candidate."""
    from transformers import CLIPModel, CLIPProcessor  # noqa: PLC0415

    device = get_device()
    name = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(name).to(device).eval()
    processor = CLIPProcessor.from_pretrained(name)

    prompts = SKIN_PROMPTS + DECOY_PROMPTS

    probs: list[float] = []
    batch = 64
    for i in tqdm(range(0, len(paths), batch), desc="clip scoring"):
        chunk = paths[i : i + batch]
        images = []
        for p in chunk:
            with Image.open(p) as im:
                images.append(im.convert("RGB"))
        inputs = processor(
            text=prompts, images=images, return_tensors="pt", padding=True
        ).to(device)
        # logits_per_image is the documented, version-stable output: one row per
        # image, one column per prompt, already scaled by the learned temperature.
        out = model(**inputs)
        p_skin = out.logits_per_image.softmax(dim=-1)[:, 0]  # column 0 == skin prompt
        probs += p_skin.float().cpu().tolist()

    return pd.DataFrame(
        {"path": [str(p) for p in paths], "p_skin": probs, "keep": [p >= threshold for p in probs]}
    )


def montage(paths: list[str], out: Path, cols: int = 10, rows: int = 2, cell: int = 150) -> None:
    grid = Image.new("RGB", (cols * cell, rows * cell), (20, 20, 20))
    for i, p in enumerate(paths[: cols * rows]):
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                w, h = im.size
                s = min(w, h)
                im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
                grid.paste(im.resize((cell, cell)), ((i % cols) * cell, (i // cols) * cell))
        except Exception:
            continue
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out, quality=88)


CANON_EDGE = 384  # must match scripts/canonicalise.py
CANON_QUALITY = 90


def canonicalise_kept(df: pd.DataFrame) -> list[str]:
    """Rewrite survivors into the same canonical form as the rest of the corpus."""
    out_paths = []
    CANON_HEALTHY.mkdir(parents=True, exist_ok=True)
    for src, tag in tqdm(zip(df["path"], df["source"]), total=len(df), desc="canonicalising"):
        dst = CANON_HEALTHY / f"{tag}__{Path(src).stem}.jpg"
        if not dst.exists():
            try:
                with Image.open(src) as im:
                    im = im.convert("RGB")
                    w, h = im.size
                    s = min(w, h)
                    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
                    im = im.resize((CANON_EDGE, CANON_EDGE), Image.Resampling.BICUBIC)
                    im.save(dst, "JPEG", quality=CANON_QUALITY, optimize=True)
            except Exception:
                continue
        out_paths.append(str(dst))
    return out_paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--threshold",
        type=float,
        default=0.9,
        help="minimum gate p(skin) to keep. High by design: Healthy is the class where "
        "a false member is most damaging, and we have more candidates than we need.",
    )
    args = ap.parse_args()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    frames = []
    for tag, dirs in SOURCES.items():
        paths = collect(dirs)
        print(f"\n{tag}: {len(paths)} candidates")
        if not paths:
            continue
        scored = score_skin(paths, args.threshold)
        scored["source"] = tag
        kept = int(scored["keep"].sum())
        print(f"  gate kept {kept}/{len(scored)} ({kept / len(scored):.1%}) at p_skin >= {args.threshold}")
        frames.append(scored)

        montage(
            scored[scored["keep"]].sort_values("p_skin", ascending=False)["path"].tolist(),
            REPORT_DIR / f"healthy_kept_{tag}.jpg",
        )
        montage(
            scored[~scored["keep"]].sort_values("p_skin")["path"].tolist(),
            REPORT_DIR / f"healthy_rejected_{tag}.jpg",
        )

    all_scored = pd.concat(frames, ignore_index=True)
    all_scored.to_csv(REPORT_DIR / "healthy_gate_scores.csv", index=False)

    kept = all_scored[all_scored["keep"]].reset_index(drop=True)
    kept["path"] = canonicalise_kept(kept)
    kept = kept[[Path(p).exists() for p in kept["path"]]].reset_index(drop=True)

    healthy = pd.DataFrame(
        {
            "path": kept["path"],
            "label": "Healthy",
            # Each healthy image is a distinct photo with no augmented siblings, so
            # group == the file itself. Namespaced by source to avoid stem collisions.
            "group": [f"Healthy/{Path(p).stem}" for p in kept["path"]],
            "is_aug": False,
            "width": 384,
            "height": 384,
            "bytes": [Path(p).stat().st_size for p in kept["path"]],
        }
    )
    healthy = grouped_split(healthy)
    assert_no_group_leakage(healthy)
    healthy.to_parquet(MANIFEST_DIR / "healthy_canonical.parquet", index=False)

    print(f"\n=== Healthy class: {len(healthy)} images ===")
    print(healthy["split"].value_counts().to_string())
    print("\nsource mix (matters: a single-source Healthy would be its own shortcut):")
    print(kept["source"].value_counts().to_string())
    print(f"\nmanifest -> {MANIFEST_DIR / 'healthy_canonical.parquet'}")
    print(f"inspect montages in {REPORT_DIR}")


if __name__ == "__main__":
    main()
