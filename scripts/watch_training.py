"""Live training dashboard. Run in your own terminal for a real-time bar.

    uv run python scripts/watch_training.py                      # auto-detect
    uv run python scripts/watch_training.py --log logs/train_classifier.log

Parses the tqdm stream the trainer already writes, so it costs the training run
nothing -- no callbacks, no extra IPC, no risk of perturbing the thing it measures.
Safe to start, stop and restart at any time.
"""

from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass
from pathlib import Path

# tqdm rewrites its line with \r, so the file is one long line per epoch.
BAR_RE = re.compile(
    r"(?P<tag>\S+) epoch (?P<ep>\d+)/(?P<eps>\d+):\s+(?P<pct>\d+)%.*?"
    r"(?P<cur>\d+)/(?P<tot>\d+) \[(?P<elapsed>[\d:]+)<(?P<eta>[\d:?]+),\s*(?P<rate>[\d.]+)(?P<unit>it/s|s/it)"
    r"(?:.*?loss=(?P<loss>[\d.]+))?"
)
EPOCH_RE = re.compile(
    r"epoch (?P<ep>\d+): loss (?P<loss>[\d.]+) \| val balanced-acc (?P<ba>[\d.]+) \| "
    r"macro-F1 (?P<f1>[\d.]+) \| (?P<secs>[\d.]+)s"
)

GREEN, DIM, BOLD, RESET, CYAN = "\033[32m", "\033[2m", "\033[1m", "\033[0m", "\033[36m"


@dataclass
class State:
    tag: str = "?"
    epoch: int = 0
    epochs: int = 0
    cur: int = 0
    total: int = 0
    rate: float = 0.0
    loss: float = 0.0
    done: list = None


def parse(path: Path) -> State:
    text = path.read_text(errors="ignore")
    st = State(done=[])

    for m in EPOCH_RE.finditer(text):
        st.done.append(
            {
                "epoch": int(m["ep"]),
                "loss": float(m["loss"]),
                "bal_acc": float(m["ba"]),
                "f1": float(m["f1"]),
                "secs": float(m["secs"]),
            }
        )

    # Last bar wins: tqdm overwrites, so the tail is the current position.
    last = None
    for m in BAR_RE.finditer(text):
        last = m
    if last:
        st.tag = last["tag"]
        st.epoch, st.epochs = int(last["ep"]), int(last["eps"])
        st.cur, st.total = int(last["cur"]), int(last["tot"])
        rate = float(last["rate"])
        st.rate = rate if last["unit"] == "it/s" else (1.0 / rate if rate else 0.0)
        st.loss = float(last["loss"]) if last["loss"] else 0.0
    return st


def bar(frac: float, width: int = 34) -> str:
    filled = int(frac * width)
    return "█" * filled + "░" * (width - filled)


def fmt(seconds: float) -> str:
    if seconds <= 0 or seconds != seconds:
        return "--:--"
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def render(st: State) -> str:
    if not st.total:
        return "waiting for training to start...\n"

    step_frac = st.cur / st.total
    # Overall progress counts completed epochs plus the fraction of the current one.
    overall = ((st.epoch - 1) + step_frac) / st.epochs

    steps_left = (st.total - st.cur) + st.total * (st.epochs - st.epoch)
    eta = steps_left / st.rate if st.rate else 0
    epoch_eta = (st.total - st.cur) / st.rate if st.rate else 0

    out = [
        f"\n  {BOLD}{st.tag}{RESET}  {DIM}epoch {st.epoch}/{st.epochs}{RESET}\n",
        f"  epoch    {GREEN}{bar(step_frac)}{RESET} {step_frac:5.1%}  "
        f"{DIM}{st.cur}/{st.total} · {st.rate:.2f} it/s · eta {fmt(epoch_eta)}{RESET}\n",
        f"  overall  {CYAN}{bar(overall)}{RESET} {overall:5.1%}  "
        f"{DIM}eta {fmt(eta)} · finishes ~{time.strftime('%H:%M', time.localtime(time.time() + eta))}{RESET}\n",
        f"  loss     {st.loss:.3f}\n",
    ]

    if st.done:
        out.append(f"\n  {DIM}completed epochs{RESET}\n")
        out.append(f"  {DIM}{'ep':>3} {'loss':>7} {'bal-acc':>9} {'macro-F1':>9} {'time':>7}{RESET}\n")
        best = max(d["bal_acc"] for d in st.done)
        for d in st.done[-6:]:
            star = f" {GREEN}*best{RESET}" if d["bal_acc"] == best else ""
            out.append(
                f"  {d['epoch']:>3} {d['loss']:>7.3f} {d['bal_acc']:>9.4f} "
                f"{d['f1']:>9.4f} {fmt(d['secs']):>7}{star}\n"
            )
        if len(st.done) >= 2:
            delta = st.done[-1]["bal_acc"] - st.done[-2]["bal_acc"]
            arrow = "improving" if delta > 0 else "flat/declining"
            out.append(f"\n  {DIM}last epoch: {delta:+.4f} bal-acc ({arrow}){RESET}\n")
    return "".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=None)
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--once", action="store_true", help="print one snapshot and exit")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    log = Path(args.log) if args.log else None
    if log is None:
        candidates = sorted((root / "logs").glob("train_*.log"), key=lambda p: p.stat().st_mtime)
        if not candidates:
            raise SystemExit("no logs/train_*.log found")
        log = candidates[-1]

    if args.once:
        print(render(parse(log)))
        return

    print(f"\033[?25l", end="")  # hide cursor
    try:
        while True:
            frame = render(parse(log))
            print("\033[H\033[J" + f"  {DIM}watching {log.name} — ctrl-c to stop{RESET}\n" + frame)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        print("\033[?25h", end="")  # restore cursor


if __name__ == "__main__":
    main()
