"""The modular-addition dataset: every (a, b) pair as tokens [a, b, =] with label (a + b) mod p.

Row index of a pair in `all_pairs(p)` is always a * p + b. Every split returns index tensors into that
table, so train / test / OOD sets can be checked for disjointness and rebuilt exactly from a RunConfig.
"""
from __future__ import annotations

import torch

from grokking.config import SPLITS, RunConfig


def all_pairs(p: int) -> tuple[torch.Tensor, torch.Tensor]:
    """x: [p*p, 3] rows [a, b, =] (the '=' token id is p); y: [p*p] = (a + b) mod p."""
    if p < 2:
        raise ValueError(f"p must be >= 2, got {p}")
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    x = torch.stack([a, b, torch.full_like(a, p)], dim=1)
    return x, (a + b) % p


def _check_n_train(n_train: int, pool: int, what: str) -> None:
    if n_train < 1:
        raise ValueError(f"n_train must be >= 1, got {n_train}")
    if n_train >= pool:
        raise ValueError(f"n_train={n_train} leaves no in-distribution test pairs in the {what} pool of {pool}")


def split_indices(kind: str, p: int, n_train: int | None, seed: int, n_heldout_operands: int = 20,
                  heldout_answer: int | None = None, label_cap: int | None = None) -> dict:
    """Return {"train", "test_id", "ood"} as index tensors into all_pairs(p), plus "info".

    random         : uniformly random n_train pairs; the rest is test_id; no OOD set.
    nowrap         : train/test_id drawn from a + b < p; OOD = every pair with a + b >= p.
    triangle       : train/test_id drawn from a <= b;   OOD = every pair with a > b.
    holdout_answer : one answer c0 never a training label; OOD = the p pairs with (a + b) mod p = c0.
    holdout_a      : n_heldout_operands numbers never in the FIRST slot; OOD = every pair with such an a.

    For the structured splits, n_train pairs are drawn at random from the allowed pool and the rest of the
    pool is test_id. The random draws are identical to the original code, so earlier runs rebuild exactly.

    label_cap K (any split): instead of the first n_train pairs of the shuffled pool, keep, for every label,
    its first min(count, K) pairs in the same shuffled order. n_train is then sum_c min(count_c, K); K = 1
    gives one pair per label, the most balanced set possible when some label has a single pair.
    """
    if kind not in SPLITS:
        raise ValueError(f"unknown split {kind!r}; choose from {SPLITS}")
    x, y = all_pairs(p)
    a, b = x[:, 0], x[:, 1]
    gen = torch.Generator().manual_seed(seed)
    info: dict = {}

    if kind == "random":
        order = torch.randperm(p * p, generator=gen)
        if label_cap is not None:
            return _capped(order, y, label_cap, torch.zeros(0, dtype=torch.long), info)
        _check_n_train(n_train, p * p, "full")
        return {"train": order[:n_train], "test_id": order[n_train:],
                "ood": torch.zeros(0, dtype=torch.long), "info": info}

    if kind == "nowrap":
        ood = a + b >= p
    elif kind == "triangle":
        ood = a > b
    elif kind == "holdout_answer":
        drawn = int(torch.randint(p, (1,), generator=gen))      # always drawn, so the RNG stream is fixed
        c0 = drawn if heldout_answer is None else heldout_answer
        if not 0 <= c0 < p:
            raise ValueError(f"heldout_answer must be in [0, p), got {c0}")
        ood, info = y == c0, {"held_out_answer": c0}
    else:  # holdout_a
        if not 1 <= n_heldout_operands < p:
            raise ValueError(f"n_heldout_operands must be in [1, p), got {n_heldout_operands}")
        held = torch.randperm(p, generator=gen)[:n_heldout_operands]
        ood, info = torch.isin(a, held), {"held_out_first_operand": sorted(held.tolist())}

    pool = (~ood).nonzero().flatten()
    if label_cap is not None:
        return _capped(pool[torch.randperm(len(pool), generator=gen)], y, label_cap, ood.nonzero().flatten(), info)
    _check_n_train(n_train, len(pool), kind)
    pool = pool[torch.randperm(len(pool), generator=gen)]
    return {"train": pool[:n_train], "test_id": pool[n_train:], "ood": ood.nonzero().flatten(), "info": info}


def _capped(order: torch.Tensor, y: torch.Tensor, cap: int, ood: torch.Tensor, info: dict) -> dict:
    """Walk the shuffled pool and keep a pair while its label has fewer than `cap` kept pairs."""
    seen = torch.zeros(int(y.max()) + 1, dtype=torch.long)
    keep = torch.zeros(len(order), dtype=torch.bool)
    for i, label in enumerate(y[order].tolist()):
        if seen[label] < cap:
            seen[label] += 1
            keep[i] = True
    if keep.all():
        raise ValueError(f"label_cap={cap} keeps the whole pool; no in-distribution test pairs left")
    return {"train": order[keep], "test_id": order[~keep], "ood": ood, "info": {**info, "label_cap": cap}}


def build_split(cfg: RunConfig) -> dict:
    """Rebuild a run's exact data split from its config: index tensors plus (x, y) tensors per set."""
    n = None if cfg.label_cap is not None else cfg.resolved_n_train()
    idx = split_indices(cfg.split, cfg.p, n, cfg.data_seed,
                        cfg.n_heldout_operands, cfg.heldout_answer, cfg.label_cap)
    x, y = all_pairs(cfg.p)
    out = {"info": idx["info"], "idx": {k: idx[k] for k in ("train", "test_id", "ood")}}
    for k in ("train", "test_id", "ood"):
        out[k] = (x[idx[k]], y[idx[k]])
    return out


def check_split(split: dict, p: int, kind: str | None = None) -> None:
    """Raise if the split is malformed: duplicates, overlapping sets, incomplete cover, wrong labels,
    or (for structured splits) a train/test_id pair that breaks the holdout rule."""
    tr, te, oo = (split["idx"][k] for k in ("train", "test_id", "ood"))
    for name, t in (("train", tr), ("test_id", te), ("ood", oo)):
        if len(torch.unique(t)) != len(t):
            raise AssertionError(f"duplicate pairs inside {name}")
    s_tr, s_te, s_oo = set(tr.tolist()), set(te.tolist()), set(oo.tolist())
    if s_tr & s_te or s_tr & s_oo or s_te & s_oo:
        raise AssertionError("train / test_id / ood overlap")
    if len(s_tr | s_te | s_oo) != p * p:
        raise AssertionError("train + test_id + ood do not cover every pair")
    if not s_tr or not s_te:
        raise AssertionError("empty train or test_id set")
    for k in ("train", "test_id", "ood"):
        x, y = split[k]
        if not torch.equal((x[:, 0] + x[:, 1]) % p, y) or not torch.all(x[:, 2] == p):
            raise AssertionError(f"bad labels or '=' token in {k}")
    if kind is None or kind == "random":
        return
    x_in = torch.cat([split["train"][0], split["test_id"][0]])
    y_in = torch.cat([split["train"][1], split["test_id"][1]])
    a, b = x_in[:, 0], x_in[:, 1]
    bad = {
        "nowrap": (a + b >= p).any(),
        "triangle": (a > b).any(),
        "holdout_answer": (y_in == split["info"].get("held_out_answer", -1)).any(),
        "holdout_a": torch.isin(a, torch.tensor(split["info"].get("held_out_first_operand", []),
                                                dtype=torch.long)).any(),
    }[kind]
    if bad:
        raise AssertionError(f"a {kind} holdout pair leaked into train/test_id")


def label_counts(y: torch.Tensor, p: int) -> torch.Tensor:
    return torch.bincount(y, minlength=p)


def class_balanced_weights(train_y: torch.Tensor, p: int) -> torch.Tensor:
    """Per-class loss weights 1 / count (0 for classes absent from training), for a class-balanced loss.
    With F.cross_entropy(weight=w) the loss is a weighted mean, so every present class counts equally."""
    counts = label_counts(train_y, p).double()
    w = torch.zeros(p, dtype=torch.float64)
    w[counts > 0] = 1.0 / counts[counts > 0]
    return w


if __name__ == "__main__":
    for k in SPLITS:
        cfg = RunConfig(split=k)
        s = build_split(cfg)
        check_split(s, cfg.p, k)
        print(f"{k:15s} train {len(s['train'][1]):5d}  test_id {len(s['test_id'][1]):5d}  "
              f"ood {len(s['ood'][1]):5d}  {s['info']}")
