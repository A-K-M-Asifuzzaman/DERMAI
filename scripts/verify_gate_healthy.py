"""Verify the gate fix: does v2 actually accept healthy skin?

v1 was trained on a positive class containing only pathology and scored genuine
healthy forearms at median p(skin) = 0.136, rejecting 96% of the clean lysaapriani
set. v2 adds the curated Healthy images and balances on `subgroup` so they get equal
exposure.

A high headline accuracy does not demonstrate the fix -- v1 scored 99.56% while
being broken in exactly this way, because healthy skin was absent from its test set
too. The only thing that settles it is scoring healthy skin directly and comparing
the two checkpoints on the same images.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dermai.config import CHECKPOINT_DIR, MANIFEST_DIR, REPORT_DIR, get_device  # noqa: E402
from dermai.data.datamodule import eval_transform  # noqa: E402
from dermai.train.loop import build_model  # noqa: E402


class Paths(Dataset):
    def __init__(self, paths: list[str], size: int) -> None:
        self.paths, self.tf = paths, eval_transform(size)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with Image.open(self.paths[i]) as im:
            return self.tf(im.convert("RGB")), i


@torch.no_grad()
def p_skin(ckpt_name: str, paths: list[str]) -> np.ndarray:
    device = get_device()
    ckpt = torch.load(CHECKPOINT_DIR / ckpt_name, map_location=device, weights_only=False)
    classes = ckpt["classes"]
    model = build_model(ckpt["cfg"]["backbone"], len(classes), device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    loader = DataLoader(Paths(paths, ckpt["cfg"]["size"]), batch_size=64, num_workers=4)
    out: list[float] = []
    for x, _ in tqdm(loader, desc=ckpt_name, leave=False):
        p = torch.softmax(model(x.to(device)).float(), 1)[:, classes.index("skin")]
        out += p.cpu().tolist()
    return np.array(out)


def main() -> None:
    healthy = pd.read_parquet(MANIFEST_DIR / "healthy_canonical.parquet")
    paths = healthy["path"].tolist()
    print(f"scoring {len(paths)} curated healthy-skin images with both gates\n")

    rows = []
    for name in ("gate_best.pt", "gate_v2_best.pt"):
        if not (CHECKPOINT_DIR / name).exists():
            print(f"  !! {name} missing; skipping")
            continue
        ps = p_skin(name, paths)
        rows.append(
            {
                "checkpoint": name,
                "median_p_skin": round(float(np.median(ps)), 3),
                "mean_p_skin": round(float(ps.mean()), 3),
                "accepted_at_0.5": f"{(ps >= 0.5).mean():.1%}",
                "rejected_at_0.5": f"{(ps < 0.5).mean():.1%}",
            }
        )

    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(REPORT_DIR / "gate_healthy_verification.csv", index=False)

    if len(rows) == 2:
        before, after = rows[0]["median_p_skin"], rows[1]["median_p_skin"]
        print(f"\nmedian p(skin) on healthy skin: {before} -> {after}")
        verdict = "FIXED" if after > 0.5 else "STILL BROKEN"
        print(f"verdict: {verdict}")
        print(
            "\nA healthy forearm must be accepted as skin. If v2 still rejects it, the "
            "product still turns away the users it should reassure."
        )


if __name__ == "__main__":
    main()
