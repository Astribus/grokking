"""Write config.json for runs trained before configs existed (the November 2026 runs), and verify them.

    python scripts/write_legacy_configs.py [--root runs]

Nothing existing is modified: only a missing config.json is added. Every field is taken from the run's own
metrics.json "args"; anything that had to be inferred is listed in the config's "notes".

Verification: the original loop logged test accuracy for "step s" after update s+1 and saved checkpoint
"step s" at that same moment. So re-scoring checkpoint s on the REBUILT test split must reproduce the
logged test accuracy exactly. A mismatch means the split cannot be rebuilt, and the script fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from grokking.config import RunConfig, save_config
from grokking.data import build_split, check_split
from grokking.runs import open_run

LEGACY_NOTES = [
    "trained by the original train.py (before config.json existed); fields copied from metrics.json args",
    "step accounting: logged train metrics at step s are for the model after s updates; logged test/OOD "
    "metrics and checkpoint stepS are for the model after s+1 updates; final.pt is after steps+1 updates",
    "optimizer AdamW betas (0.9, 0.98), linear warm-up lr*min((u+1)/10, 1): from the code at the time",
]


def legacy_config(run_dir: Path) -> tuple[RunConfig, dict]:
    m = json.loads((run_dir / "metrics.json").read_text())
    a = m["args"]
    notes = list(LEGACY_NOTES)
    init = a.get("init")
    if init is None:
        # The --init flag did not exist yet, so the model kept PyTorch's default initialisation.
        init = "pytorch"
        notes.append("init inferred as 'pytorch': metrics args predate the --init flag (added in the commit that "
                     "introduced init_like_paper); step-0 weight norm "
                     f"{m['weight_norm'][0]:.1f} vs ~37.4 for paper init confirms it")
    if a.get("run") != run_dir.name:
        notes.append(f"metrics args record run name {a.get('run')!r}; the directory was renamed to "
                     f"{run_dir.name!r} after training")
    seed = a["seed"]
    data_seed = a.get("data_seed")
    cfg = RunConfig(p=113, split=a.get("split", "random"), train_frac=a["train_frac"],
                    data_seed=seed if data_seed is None else data_seed, model_seed=seed, init=init,
                    steps=a["steps"], lr=a["lr"], wd=a["wd"], log_every=a["log_every"], ckpt_every=a["ckpt_every"],
                    device=a.get("device", "cpu"), run=run_dir.name, legacy=True, notes=notes).validate()
    return cfg, m


def verify(run_dir: Path, m: dict) -> dict:
    run = open_run(run_dir)
    split = build_split(run.cfg)
    check_split(split, run.cfg.p, run.cfg.split)
    if m.get("split_info", {}) != split["info"]:
        raise AssertionError(f"{run_dir}: rebuilt split info {split['info']} != logged {m.get('split_info')}")
    checked = 0
    for c in run.checkpoints():
        i = m["step"].index(c.label)
        model = run.load(c)
        with torch.no_grad():
            acc = (model(split["test_id"][0]).argmax(-1) == split["test_id"][1]).float().mean().item()
        if abs(acc - m["test_acc"][i]) > 1e-6:
            raise AssertionError(f"{run_dir} {c.path.name}: test acc {acc} != logged {m['test_acc'][i]}")
        checked += 1
    return {"checkpoints_verified": checked}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs")
    a = ap.parse_args()
    ok = True
    for d in sorted(Path(a.root).iterdir()):
        if not (d / "metrics.json").exists():
            continue
        if (d / "config.json").exists():
            print(f"{d.name}: config.json exists, skipping")
            continue
        cfg, m = legacy_config(d)
        save_config(d, cfg, {"status": "legacy", "split_info": m.get("split_info", {})})
        try:
            v = verify(d, m)
            print(f"{d.name}: wrote config.json; {v['checkpoints_verified']} checkpoints reproduce the logged test accuracy")
        except Exception as e:  # leave the file but report loudly
            ok = False
            print(f"{d.name}: VERIFICATION FAILED: {e}", file=sys.stderr)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
