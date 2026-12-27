"""Training curves of one run -> figures/<run>_curve.png

    python -m grokking.plot --run main
"""
from __future__ import annotations

import argparse
from pathlib import Path

from grokking.runs import open_run


def metric_updates(run, h):
    off = 1 if run.legacy else 0
    return [max(s, 1) for s in h["step"]], [max(s + off, 1) for s in h["step"]]   # log axis cannot show 0


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--root", default="runs")
    ap.add_argument("--figures", default="figures")
    a = ap.parse_args(argv)
    run = open_run(Path(a.root) / a.run)
    h = run.metrics()
    tr, ev = metric_updates(run, h)
    p = run.cfg.p

    fig, (ax_acc, ax_loss, ax_norm) = plt.subplots(1, 3, figsize=(16, 4.5))
    ax_acc.plot(tr, h["train_acc"], label="train")
    ax_acc.plot(ev, h["test_acc"], label="test")
    ax_acc.axhline(1 / p, color="gray", ls=":", lw=1, label=f"chance (1/{p})")
    ax_acc.set(xscale="log", xlabel="optimizer updates", ylabel="accuracy", title="Accuracy")
    ax_loss.plot(tr, h["train_loss"], label="train")
    ax_loss.plot(ev, h["test_loss"], label="test")
    ax_loss.set(xscale="log", yscale="log", xlabel="optimizer updates", ylabel="cross-entropy loss", title="Loss")
    ax_norm.plot(ev, h["weight_norm"], color="tab:green")
    ax_norm.set(xscale="log", xlabel="optimizer updates", ylabel="L2 norm of all parameters",
                title=f"Total weight norm (weight decay = {run.cfg.wd:g})")
    for ax in (ax_acc, ax_loss):
        ax.legend()
    for ax in (ax_acc, ax_loss, ax_norm):
        ax.grid(alpha=0.3)
    fig.suptitle(f"{run.name}: split={run.cfg.split}, init={run.cfg.init}, wd={run.cfg.wd:g}, "
                 f"model seed {run.cfg.model_seed}, data seed {run.cfg.data_seed}", y=1.0)
    out = Path(a.figures) / f"{run.name}_curve.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150, metadata={"Software": None})
    print("saved", out)


if __name__ == "__main__":
    main()
