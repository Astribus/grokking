"""Experiment manifests: one JSON file lists the runs of an experiment and how to train them.

    python -m grokking.experiments commands experiments/structured.json   # one train.py arg line per run
    python -m grokking.experiments check experiments/structured.json      # which runs exist / are complete

Format: {"name": ..., "description": ..., "defaults": {flag: value}, "runs": [{"run": name, flag: value}, ...]}.
Flags are train.py options without the leading dashes (e.g. "split", "seed", "embed-scale"). A run given as
a bare string (legacy manifests) can be analysed but not trained.
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from grokking.train import parse_args


def load(path) -> dict:
    man = json.loads(Path(path).read_text())
    names = [r if isinstance(r, str) else r["run"] for r in man["runs"]]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: duplicate run names")
    return man


def run_names(man) -> list[str]:
    return [r if isinstance(r, str) else r["run"] for r in man["runs"]]


def train_args(man) -> list[list[str]]:
    out = []
    for r in man["runs"]:
        if isinstance(r, str):
            raise ValueError(f"run {r!r} has no training spec (legacy manifest)")
        spec = {**man.get("defaults", {}), **r}
        args = []
        for k, v in spec.items():
            if v is True:
                args.append(f"--{k}")
            elif v is False or v is None:
                continue
            else:
                args += [f"--{k}", str(v)]
        parse_args(args)                    # validate every run before anything is launched
        out.append(args)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["commands", "check"])
    ap.add_argument("manifest")
    ap.add_argument("--root", default="runs")
    a = ap.parse_args(argv)
    man = load(a.manifest)
    if a.action == "commands":
        for args in train_args(man):
            print(shlex.join(args))
        return
    bad = 0
    for name in run_names(man):
        cfg = Path(a.root) / name / "config.json"
        status = json.loads(cfg.read_text()).get("status", "?") if cfg.exists() else "missing"
        bad += status not in ("complete", "legacy")
        print(f"{name:32s} {status}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
