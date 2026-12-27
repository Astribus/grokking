"""Overlay test accuracy of several runs -> figures/compare_<name>.png

    python -m grokking.compare --runs main pytorch-init --labels "paper init" "PyTorch default init" --name init
"""
from __future__ import annotations

import argparse
from pathlib import Path

from grokking.plot import metric_updates
from grokking.runs import open_run


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+")
    ap.add_argument("--name", default="runs")
    ap.add_argument("--title", default="Test accuracy over training")
    ap.add_argument("--root", default="runs")
    ap.add_argument("--figures", default="figures")
    a = ap.parse_args(argv)
    labels = a.labels or a.runs
    if len(labels) != len(a.runs):
        ap.error(f"{len(a.runs)} runs but {len(labels)} labels")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, label in zip(a.runs, labels):
        run = open_run(Path(a.root) / name)
        h = run.metrics()
        tr, ev = metric_updates(run, h)
        line, = ax.plot(ev, h["test_acc"], label=f"{label}: test")
        ax.plot(tr, h["train_acc"], ls="--", color=line.get_color(), alpha=0.5, label=f"{label}: train")
    ax.set(xscale="log", xlabel="optimizer updates", ylabel="accuracy", title=a.title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    out = Path(a.figures) / f"compare_{a.name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150, metadata={"Software": None})
    print("saved", out)


if __name__ == "__main__":
    main()
