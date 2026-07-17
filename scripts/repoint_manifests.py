"""Rewrite the absolute image paths stored in the manifests.

Manifests record absolute paths from the machine that built them. Moving the corpus
(external SSD -> internal disk, or -> Colab) invalidates every row.

Rewriting the prefix is deliberate and *not* the same as rebuilding: a rebuild would
re-run `grouped_split`, and although the seed is fixed, any change to the file set --
one unreadable image, one extra file -- would reshuffle group assignments and silently
invalidate comparisons against runs made before the move. Rewriting the prefix leaves
split, group and label byte-identical, so the corpus is the same corpus.

Usage:
    uv run python scripts/repoint_manifests.py --old "/Volumes/Asif ssd (mac)/dermai-data" \
                                               --new "/Users/asifzaman/dermai-data"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True, help="path prefix to replace")
    ap.add_argument("--new", required=True, help="replacement prefix")
    ap.add_argument("--dir", default=None, help="manifest dir (default: <new>/manifests)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    manifest_dir = Path(args.dir) if args.dir else Path(args.new) / "manifests"
    files = sorted(manifest_dir.glob("*.parquet"))
    if not files:
        raise SystemExit(f"no manifests in {manifest_dir}")

    skipped = []
    for path in files:
        df = pd.read_parquet(path)
        before = int(df["path"].str.startswith(args.old).sum())
        candidate = df["path"].str.replace(args.old, args.new, regex=False)
        missing = int((~candidate.map(lambda p: Path(p).exists())).sum())

        if missing:
            # Refuse to write a manifest pointing at files that are not there --
            # otherwise a training run dies mid-epoch in a DataLoader worker, which
            # is exactly how we got here. Skip it and leave it pointing where it works.
            # (The raw-image manifests legitimately live elsewhere: only the canonical
            # corpus was moved.)
            skipped.append((path.name, missing))
            print(f"  {path.name:<40} {len(df):>6} rows | SKIPPED -- {missing} paths absent under new root")
            continue

        if not args.dry_run:
            df.to_parquet(path, index=False)
        status = "dry-run" if args.dry_run else "written"
        print(f"  {path.name:<40} {len(df):>6} rows | {before:>6} repointed | {status}")

    if skipped:
        print("\nleft untouched (their images are not under the new root):")
        for name, n in skipped:
            print(f"  {name}  ({n} paths)")

    print(f"\nSet DERMAI_DATA={args.new}")


if __name__ == "__main__":
    main()
