"""Loading runs and checkpoints safely.

A run directory contains config.json, metrics.json, ckpts/stepNNNNNN.pt and final.pt.

Checkpoint formats:
  * current: a dict {"format": 2, "updates": n, "science_hash": h, "state_dict": ...}. "updates" is the
    number of optimizer updates applied, and the file name's step number equals it.
  * legacy (runs trained before this format): a bare state_dict. The original training loop saved
    "step s" AFTER the (s+1)-th update, so a legacy file named step s holds the model after s + 1 updates.
Every load checks that the checkpoint belongs to the run's config (hash for current files, exact tensor
shapes for both), so checkpoints from different experiments can never be mixed silently. Current files also
record how many updates they hold, and a load fails if that differs from the update count requested (from
the file name, or the run's configured steps for final.pt). Legacy files carry no metadata, so for them the
update count follows only from the file name and the documented step convention.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch

from grokking.config import RunConfig, load_config_file
from grokking.model import Transformer

CKPT_FORMAT = 2
_STEP_RE = re.compile(r"^step(\d{6,})\.pt$")


@dataclass
class Checkpoint:
    path: Path
    label: int          # number in the file name
    updates: int        # optimizer updates applied to these weights


@dataclass
class Run:
    path: Path
    cfg: RunConfig
    meta: dict

    @property
    def name(self) -> str:
        return self.cfg.run

    @property
    def legacy(self) -> bool:
        return self.cfg.legacy

    def status(self) -> str:
        return self.meta.get("status", "unknown")

    def metrics(self) -> dict:
        return json.loads((self.path / "metrics.json").read_text())

    def checkpoints(self) -> list[Checkpoint]:
        out = []
        for f in (self.path / "ckpts").glob("step*.pt"):
            m = _STEP_RE.match(f.name)
            if not m:
                continue
            label = int(m.group(1))
            out.append(Checkpoint(f, label, label + 1 if self.legacy else label))
        out.sort(key=lambda c: c.updates)
        if not out:
            raise FileNotFoundError(f"no checkpoints in {self.path / 'ckpts'}")
        return out

    def checkpoint_at(self, updates: int) -> Checkpoint:
        for c in self.checkpoints():
            if c.updates == updates:
                return c
        raise FileNotFoundError(f"{self.name}: no checkpoint after exactly {updates} updates")

    def final(self) -> Checkpoint:
        f = self.path / "final.pt"
        if not f.exists():
            raise FileNotFoundError(f"{f} missing (run incomplete?)")
        return Checkpoint(f, self.cfg.steps, self.cfg.steps + (1 if self.legacy else 0))

    def load(self, ckpt: Checkpoint | None = None) -> Transformer:
        ckpt = ckpt or self.final()
        return load_weights(ckpt.path, self.cfg, expected_updates=ckpt.updates)


def open_run(path: Path | str, require_complete: bool = True) -> Run:
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"run directory {path} does not exist")
    cfg, meta = load_config_file(path)
    run = Run(path, cfg, meta)
    if require_complete and not cfg.legacy and run.status() != "complete":
        raise RuntimeError(f"run {path} has status {run.status()!r}, not 'complete'")
    return run


def load_weights(path: Path, cfg: RunConfig, expected_updates: int | None = None) -> Transformer:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and obj.get("format") == CKPT_FORMAT:
        if obj["science_hash"] != cfg.science_hash():
            raise ValueError(f"{path} was trained with a different config (hash {obj['science_hash']} "
                             f"!= {cfg.science_hash()}); refusing to mix experiments")
        if expected_updates is not None and obj.get("updates") != expected_updates:
            raise ValueError(f"{path} holds the model after {obj.get('updates')} updates, "
                             f"not the requested {expected_updates}")
        state = obj["state_dict"]
    else:
        if not cfg.legacy:
            raise ValueError(f"{path} is a bare state_dict but the run is not marked legacy")
        state = obj
    model = Transformer.from_config(cfg)
    model.load_state_dict(state, strict=True)       # raises on any missing / extra / mis-shaped tensor
    return model.eval()


def save_checkpoint(path: Path, model: Transformer, cfg: RunConfig, updates: int) -> None:
    tmp = Path(str(path) + ".tmp")
    torch.save({"format": CKPT_FORMAT, "updates": updates, "science_hash": cfg.science_hash(),
                "state_dict": model.state_dict()}, tmp)
    tmp.replace(path)
