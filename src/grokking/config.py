"""Run configuration: the single source of truth for how a model was trained and how its data is rebuilt.

Every run directory holds a `config.json` written by `train.py` before the first optimizer step.
Analysis code rebuilds datasets and models from this file only. Directory names are never parsed.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import platform
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

SPLITS = ("random", "nowrap", "triangle", "holdout_answer", "holdout_a")
INITS = ("paper", "pytorch")
CONFIG_FORMAT = 2
HASH_NEUTRAL_DEFAULTS = {"label_cap": None}
RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass
class RunConfig:
    # task
    p: int = 113
    split: str = "random"
    n_train: int | None = None            # if None: int(train_frac * p * p)
    train_frac: float = 0.3
    data_seed: int = 0
    n_heldout_operands: int = 20          # holdout_a only
    heldout_answer: int | None = None     # holdout_answer only; None = drawn from data_seed
    label_cap: int | None = None          # keep at most this many training pairs per label (n_train then derived)
    # model
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 512
    init: str = "paper"
    embed_scale: float = 1.0              # multiplies the token embedding after init, nothing else
    model_seed: int = 0
    # optimisation
    steps: int = 40_000
    lr: float = 1e-3
    wd: float = 1.0
    betas: tuple[float, float] = (0.9, 0.98)
    warmup_steps: int = 10
    class_balanced: bool = False          # weight the loss by 1 / (training count of the label)
    decay_exempt_answer_row: bool = False  # holdout_answer only: no weight decay on W_U[c0]
    # bookkeeping
    log_every: int = 100
    ckpt_every: int = 1000
    device: str = "cpu"
    run: str = "main"
    # provenance (filled in by train.py; not part of the hash)
    legacy: bool = False
    notes: list[str] = field(default_factory=list)

    # ---- derived quantities ----
    @property
    def equals_token(self) -> int:
        return self.p

    @property
    def vocab_in(self) -> int:
        return self.p + 1

    @property
    def vocab_out(self) -> int:
        return self.p

    def resolved_n_train(self) -> int:
        return self.n_train if self.n_train is not None else int(self.train_frac * self.p * self.p)

    # ---- validation ----
    def validate(self) -> "RunConfig":
        errs = []
        if not isinstance(self.p, int) or self.p < 3:
            errs.append(f"p must be an integer >= 3, got {self.p!r}")
        if self.split not in SPLITS:
            errs.append(f"split must be one of {SPLITS}, got {self.split!r}")
        if self.init not in INITS:
            errs.append(f"init must be one of {INITS}, got {self.init!r}")
        if self.n_train is None and not (0.0 < self.train_frac < 1.0):
            errs.append(f"train_frac must be in (0, 1), got {self.train_frac}")
        if self.n_train is not None and self.n_train < 1:
            errs.append(f"n_train must be >= 1, got {self.n_train}")
        if self.d_model < 1 or self.n_heads < 1 or self.d_mlp < 1:
            errs.append("d_model, n_heads and d_mlp must be positive")
        elif self.d_model % self.n_heads:
            errs.append(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if not self.embed_scale > 0:
            errs.append(f"embed_scale must be > 0, got {self.embed_scale}")
        if self.steps < 0:
            errs.append(f"steps must be >= 0, got {self.steps}")
        if not self.lr > 0:
            errs.append(f"lr must be > 0, got {self.lr}")
        if self.wd < 0:
            errs.append(f"wd must be >= 0, got {self.wd}")
        if len(self.betas) != 2 or not all(0 <= b < 1 for b in self.betas):
            errs.append(f"betas must be two numbers in [0, 1), got {self.betas}")
        if self.warmup_steps < 0:
            errs.append("warmup_steps must be >= 0")
        if self.log_every < 1 or self.ckpt_every < 1:
            errs.append("log_every and ckpt_every must be >= 1")
        if isinstance(self.p, int) and self.p >= 3:
            if self.split == "holdout_a" and not (1 <= self.n_heldout_operands < self.p):
                errs.append(f"n_heldout_operands must be in [1, p), got {self.n_heldout_operands}")
            if self.heldout_answer is not None and not (0 <= self.heldout_answer < self.p):
                errs.append(f"heldout_answer must be in [0, p), got {self.heldout_answer}")
        if self.label_cap is not None:
            if self.label_cap < 1:
                errs.append(f"label_cap must be >= 1, got {self.label_cap}")
            if self.n_train is not None:
                errs.append("label_cap and n_train are exclusive (label_cap determines the training-set size)")
        if self.heldout_answer is not None and self.split != "holdout_answer":
            errs.append("heldout_answer only applies to split=holdout_answer")
        if self.decay_exempt_answer_row and self.split != "holdout_answer":
            errs.append("decay_exempt_answer_row only applies to split=holdout_answer")
        if not RUN_NAME_RE.match(self.run) or ".." in self.run:
            errs.append(f"run name {self.run!r} must be a plain name (letters, digits, . _ -)")
        if errs:
            raise ValueError("invalid config:\n  " + "\n  ".join(errs))
        return self

    # ---- (de)serialisation ----
    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["betas"] = list(self.betas)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        d = dict(d)
        if "betas" in d:
            d["betas"] = tuple(d["betas"])
        return cls(**d)

    def science_hash(self) -> str:
        """Hash of every field that affects the trained weights (not run name, device, logging or notes)."""
        d = self.to_dict()
        for k in ("run", "device", "log_every", "ckpt_every", "legacy", "notes"):
            d.pop(k)
        for k, default in HASH_NEUTRAL_DEFAULTS.items():   # fields added later: omitted at their default so
            if d[k] == default:                              # existing runs keep their hash
                d.pop(k)
        d["n_train"] = None if self.label_cap is not None else self.resolved_n_train()
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def write_json_atomic(path: Path, obj) -> None:
    """Write JSON so that a crash never leaves a half-written file. NaN/inf are rejected (not valid JSON)."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=None))
    os.replace(tmp, path)


def save_config(run_dir: Path, cfg: RunConfig, extra: dict | None = None) -> None:
    obj = {"format": CONFIG_FORMAT, "config": cfg.to_dict(), "science_hash": cfg.science_hash()}
    if extra:
        obj.update(extra)
    write_json_atomic(Path(run_dir) / "config.json", obj)


def load_config_file(run_dir: Path) -> tuple[RunConfig, dict]:
    path = Path(run_dir) / "config.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Every run must have a config.json; for runs trained before configs existed, "
            f"run `python scripts/write_legacy_configs.py` once.")
    obj = json.loads(path.read_text())
    cfg = RunConfig.from_dict(obj["config"]).validate()
    if obj.get("science_hash") != cfg.science_hash():
        raise ValueError(f"{path}: stored science_hash does not match the config contents (edited by hand?)")
    return cfg, obj


def provenance() -> dict:
    """Code version, software versions and hardware, recorded with every run and every result file."""
    import matplotlib
    import numpy
    import torch

    root = Path(__file__).resolve().parents[2]

    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = git("status", "--porcelain", "--", "src", "scripts", "pyproject.toml", "uv.lock")
    return {
        "git_commit": git("rev-parse", "HEAD") or None,
        "git_dirty": bool(status) if status is not None else None,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(terse=True),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
    }
