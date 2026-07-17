"""End-to-end smoke test of the cascade against known inputs.

Not a metric -- `scripts/evaluate.py` does that. This answers a different question:
does the assembled product behave sanely on inputs whose answer we already know,
including the ones it is supposed to *refuse*?

The refusal cases matter most. A classifier's accuracy says nothing about what it
does with a photo of a cat, and that is what a real user will eventually upload.
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import dermai.config  # noqa: E402, F401  (loads .env)
from dermai.config import DATA_ROOT  # noqa: E402
from dermai.inference.cascade import Cascade  # noqa: E402

CASES = [
    ("skin_nonskin/skin/Eczema/*.jpg", "Eczema", "skin"),
    ("skin_nonskin/skin/Melanoma/*.jpg", "Melanoma", "skin"),
    ("skin_nonskin/skin/Psoriasis/*.jpg", "Psoriasis", "skin"),
    ("healthy/*.jpg", "Healthy", "skin"),
    ("skin_nonskin/non-skin/cat*.jpg", "cat photo", "reject"),
    ("skin_nonskin/non-skin/dog*.jpg", "dog photo", "reject"),
    ("skin_nonskin/non-skin/000*.jpg", "chest x-ray", "reject"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3, help="images per case")
    args = ap.parse_args()

    cascade = Cascade()
    print(f"gate T={cascade.gate_t:.2f} | classifier T={cascade.clf_t:.2f}"
          f"{'  (1.00 = not yet calibrated; run evaluate.py)' if cascade.clf_t == 1.0 else ''}")
    print(f"gate threshold {cascade.gate_threshold} | abstain below {cascade.abstain_threshold}\n")

    passed = failed = 0
    for pattern, name, expect in CASES:
        files = sorted(glob.glob(str(DATA_ROOT / "canonical" / pattern)))[: args.n]
        if not files:
            print(f"  {name:<14} no files matching {pattern}")
            continue

        for f in files:
            r = cascade.predict(Image.open(f))

            if expect == "reject":
                ok = not r.is_skin
                detail = f"p_skin={r.p_skin:.3f}"
                verdict = "REJECTED by gate" if ok else f"LET THROUGH -> {r.top.label}"
            elif r.abstained and r.is_skin:
                # Abstention is a valid outcome, not a failure: below the confidence
                # floor the product declines rather than guessing. Counted separately
                # so it is never silently scored as a wrong answer.
                ok = None
                verdict = f"ABSTAINED (top {r.top.label} {r.top.probability:.1%})"
                detail = f"p_skin={r.p_skin:.2f}"
            else:
                ok = r.top.label == name
                verdict = f"{r.top.label} {r.top.probability:.1%}"
                detail = f"p_skin={r.p_skin:.2f}, urgency={r.urgency}"

            mark = {True: "PASS", False: "FAIL", None: "----"}[ok]
            if ok is True:
                passed += 1
            elif ok is False:
                failed += 1
            print(f"  [{mark}] {name:<14} -> {verdict:<40} {detail}")
        print()

    print(f"{passed} pass, {failed} fail (abstentions are neither)")
    if failed:
        print("\nA reject case letting an image through is the serious kind of failure:")
        print("it means a non-skin photo reaches a softmax that must answer with a disease.")


if __name__ == "__main__":
    main()
