"""Copy the small, reviewable records of runs into results/ and verify how each run started.

    python scripts/export_runs.py --out results/legacy-2026-11 main pytorch-init wd0 ...
    python scripts/export_runs.py --out results/v2 --manifest experiments/structured.json

For every run: config.json and metrics.json are copied to <out>/runs/<run>/, and the initial weights are
rebuilt from the config to record the norm of every parameter tensor at initialisation. The recorded
command line keeps every training option; only the value of --root (a local directory) is replaced by
"<root>", since it has no effect on training and would expose a local path.

For new runs, the rebuilt initialisation is compared with the saved update-0 checkpoint.

For legacy runs (whose configs were reconstructed), the rebuilt initialisation and rebuilt training set are
checked by applying ONE AdamW update and comparing with the first saved checkpoint (which the original loop
wrote after update 1). An exact match confirms the model seed, init scheme, data split and optimizer
settings recorded in the config.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

from grokking.config import write_json_atomic
from grokking.data import build_split
from grokking.experiments import load, run_names
from grokking.model import param_group_norms
from grokking.results import save_result
from grokking.runs import open_run
from grokking.train import build_model, loss_and_acc


def replay_first_update(run) -> bool:
    cfg = run.cfg
    model = build_model(cfg)
    split = build_split(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd, betas=cfg.betas)
    for g in opt.param_groups:
        g["lr"] = cfg.lr * min(1 / max(cfg.warmup_steps, 1), 1.0)
    loss, _ = loss_and_acc(model, *split["train"])
    opt.zero_grad()
    loss.backward()
    opt.step()
    first = run.checkpoints()[0]
    if first.updates != 1:
        raise RuntimeError(f"{run.name}: first checkpoint is after {first.updates} updates, expected 1")
    saved = run.load(first).state_dict()
    return all(torch.equal(v, saved[k]) for k, v in model.state_dict().items())


def portable_config(obj: dict) -> dict:
    argv = list(obj.get("argv") or [])
    for i, arg in enumerate(argv[:-1]):
        if arg == "--root":
            argv[i + 1] = "<root>"
    return {**obj, "argv": argv} if "argv" in obj else obj


def init_matches_checkpoint(run) -> bool:
    first = run.checkpoints()[0]
    if first.updates != 0:
        raise RuntimeError(f"{run.name}: first checkpoint is after {first.updates} updates, expected 0")
    saved = run.load(first).state_dict()
    return all(torch.equal(v, saved[k]) for k, v in build_model(run.cfg).state_dict().items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--manifest", action="append", default=[])
    ap.add_argument("--root", default="runs")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    names = list(a.runs)
    for m in a.manifest:
        names += [n for n in run_names(load(m)) if n not in names]
    if not names:
        ap.error("no runs given")
    out = Path(a.out)
    records, runs, ok = {}, [], True
    for name in names:
        run = open_run(Path(a.root) / name)
        runs.append(run)
        dst = out / "runs" / name
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run.path / "metrics.json", dst / "metrics.json")
        cfg_obj = json.loads((run.path / "config.json").read_text())
        if "--root" in (cfg_obj.get("argv") or []):
            write_json_atomic(dst / "config.json", portable_config(cfg_obj))
        else:
            shutil.copyfile(run.path / "config.json", dst / "config.json")
        rec = {"init_param_norms": param_group_norms(build_model(run.cfg))}
        if run.legacy:
            rec["first_update_replay_matches_checkpoint"] = replay_first_update(run)
            ok &= rec["first_update_replay_matches_checkpoint"]
        else:
            rec["init_matches_update0_checkpoint"] = init_matches_checkpoint(run)
            ok &= rec["init_matches_update0_checkpoint"]
        records[name] = rec
        check = rec.get("first_update_replay_matches_checkpoint", rec.get("init_matches_update0_checkpoint"))
        print(f"{name:20s} exported; {'update-1 replay' if run.legacy else 'init'} matches checkpoint: {check}")
    save_result(out / "init_and_provenance.json", records, runs=runs)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
