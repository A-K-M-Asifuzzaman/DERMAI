"""Central paths and device selection.

Data lives on the external SSD; only code and small artifacts live in the repo.
Override the data root with the DERMAI_DATA env var (e.g. on Colab).
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]

# Load .env if present, so API keys never have to live in a shell profile or, worse,
# in the source. .env is gitignored; .env.example documents the variables.
try:
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
except ImportError:  # dotenv is an optional extra; env vars still work without it
    pass

DATA_ROOT = Path(os.environ.get("DERMAI_DATA", "/Volumes/Asif ssd (mac)/dermai-data"))
RAW_DIR = DATA_ROOT / "raw"
SKIN_NONSKIN_DIR = RAW_DIR / "skin_nonskin"
IMG_CLASSES_DIR = RAW_DIR / "IMG_CLASSES"

MANIFEST_DIR = DATA_ROOT / "manifests"
CHECKPOINT_DIR = DATA_ROOT / "checkpoints"
REPORT_DIR = REPO_ROOT / "reports"

SEED = 1337
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_device() -> torch.device:
    """Pick the best available accelerator: CUDA (Colab) > MPS (Apple silicon) > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_dirs() -> None:
    for d in (MANIFEST_DIR, CHECKPOINT_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)
