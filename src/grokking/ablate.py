"""Causal tests on a trained run: delete Fourier components, neurons, or logit components and re-score.

    python -m grokking.ablate --run main [--trials 10]

All scores are on all p^2 pairs unless stated. Key frequencies come from the FINAL model (fourier.py's
rule), so every test that uses them is retrospective: it asks whether this trained model depends on
those frequencies, not whether they could have been predicted in advance.

Two logit-level measures are computed and kept separate:
  * Nanda et al. (2023) restricted / excluded loss. The logit table is written in the 2-D Fourier basis
    over (a, b), separately for every output c. "Restricted" keeps the per-c constant plus the components
    along cos(w_k(a+b)) and sin(w_k(a+b)) for the key k and is scored on all pairs; "excluded" removes
    exactly those components (keeps everything else) and is scored on the training pairs.
  * The 3-D clock-pattern projection (a stricter diagnostic of this repo): project the whole logit tensor
    onto the 2K global patterns cos(w_k(a+b-c)), sin(w_k(a+b-c)), i.e. 2K scalars in total.
"""
from __future__ import annotations

import argparse
import copy
import functools
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F_nn

from grokking.data import all_pairs, build_split
from grokking.fourier import energy_per_frequency, fourier_basis, key_frequencies, neuron_frequencies
from grokking.model import Transformer, batched_parts
from grokking.runs import Run, open_run


def score(logits: torch.Tensor, y: torch.Tensor, idx=None) -> dict:
    if idx is not None:
        logits, y = logits[idx], y[idx]
    if len(y) == 0:
        return {"loss": None, "acc": None, "n": 0}
    L = logits.double()
    return {"loss": F_nn.cross_entropy(L, y).item(), "acc": (L.argmax(-1) == y).double().mean().item(), "n": len(y)}


def freq_mask(freq_of_row: torch.Tensor, freqs, include_const: bool) -> torch.Tensor:
    """Boolean mask over Fourier rows: True for every row (cos and sin) of the given frequencies,
    and for the constant row if include_const."""
    keep = torch.isin(freq_of_row, torch.tensor(list(freqs), dtype=torch.long))
    keep[0] = include_const
    return keep


def with_embedding_rows(model: Transformer, F: torch.Tensor, keep: torch.Tensor) -> Transformer:
    """Copy of the model whose number-token embeddings keep only the Fourier rows where keep is True."""
    p = model.p
    m = copy.deepcopy(model)
    with torch.no_grad():
        coef = F @ m.embed.weight[:p].double()
        coef[~keep] = 0
        m.embed.weight[:p] = (F.T @ coef).float()          # F is orthonormal, so F^-1 = F^T
    return m


# ---------- logit decompositions ----------

def apb_directions(p: int, freqs) -> torch.Tensor:
    return _apb_directions(p, tuple(freqs))


@functools.lru_cache(maxsize=64)
def _apb_directions(p: int, freqs: tuple) -> torch.Tensor:
    """Unit vectors over the (a, b) grid (row index a*p + b): cos(w_k(a+b)) and sin(w_k(a+b)) for each k.
    Zero vectors (sin at the Nyquist frequency of an even p) are dropped. Shape [n_dirs, p*p]."""
    a = torch.arange(p, dtype=torch.float64).repeat_interleave(p)
    b = torch.arange(p, dtype=torch.float64).repeat(p)
    dirs = []
    for k in freqs:
        ang = 2 * math.pi * k * (a + b) / p
        for d in (torch.cos(ang), torch.sin(ang)):
            n = d.norm()
            if n > 1e-9:
                dirs.append(d / n)
    return torch.stack(dirs) if dirs else torch.zeros(0, p * p, dtype=torch.float64)


def nanda_components(L: torch.Tensor, p: int, freqs) -> torch.Tensor:
    """Sum of the components of L [p*p, p] along cos/sin(w_k(a+b)), projected separately per output c."""
    D = apb_directions(p, freqs)                           # [n, p*p], orthonormal
    L = L.double()
    return D.T @ (D @ L)                                   # [p*p, p]


def nanda_restricted_logits(L: torch.Tensor, p: int, freqs) -> torch.Tensor:
    L = L.double()
    return L.mean(dim=0, keepdim=True) + nanda_components(L, p, freqs)


def nanda_excluded_logits(L: torch.Tensor, p: int, freqs) -> torch.Tensor:
    return L.double() - nanda_components(L, p, freqs)


def clock_patterns(p: int, freqs) -> torch.Tensor:
    return _clock_patterns(p, tuple(freqs))


@functools.lru_cache(maxsize=4)
def _clock_patterns(p: int, freqs: tuple) -> torch.Tensor:
    """Unit tensors cos(w_k(a+b-c)), sin(w_k(a+b-c)) over (a, b, c), flattened to [n, p*p*p]."""
    a = torch.arange(p, dtype=torch.float64).view(p, 1, 1)
    b = torch.arange(p, dtype=torch.float64).view(1, p, 1)
    c = torch.arange(p, dtype=torch.float64).view(1, 1, p)
    dirs = []
    for k in freqs:
        ang = 2 * math.pi * k * (a + b - c) / p
        for d in (torch.cos(ang), torch.sin(ang)):
            n = d.norm()
            if n > 1e-9:
                dirs.append((d / n).flatten())
    return torch.stack(dirs) if dirs else torch.zeros(0, p ** 3, dtype=torch.float64)


def clock_projection(L: torch.Tensor, p: int, freqs) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
    """(projected logits, residual, coefficients) for the global clock-pattern projection."""
    D = clock_patterns(p, freqs)
    flat = L.double().flatten()
    coef = D @ flat
    proj = (D.T @ coef).view(p * p, p)
    return proj, L.double() - proj, coef.tolist()


def centered_fve(L: torch.Tensor, approx: torch.Tensor) -> float:
    """Fraction of the variance of the logits (each input's logits centered over c) explained by approx."""
    Lc = L.double() - L.double().mean(-1, keepdim=True)
    Ac = approx - approx.mean(-1, keepdim=True)
    return 1 - (Lc - Ac).pow(2).sum().item() / Lc.pow(2).sum().item()


# ---------- neuron ablations ----------

def logits_with_hidden(model: Transformer, parts: dict, hidden: torch.Tensor) -> torch.Tensor:
    """Recompute final-position logits after replacing the MLP neuron activations. The MLP output bias
    b_out and every other path (embeddings, attention) are left unchanged."""
    with torch.no_grad():
        return model.unembed(parts["resid_mid"] + model.mlp.W_out(hidden))


def analyse_run(run: Run, trials: int = 10, seed: int = 0) -> dict:
    p = run.cfg.p
    F, _, fr = fourier_basis(p)
    model = run.load()
    x, y = all_pairs(p)
    split = build_split(run.cfg)
    tr_idx, te_idx = split["idx"]["train"], split["idx"]["test_id"]
    e_E = energy_per_frequency(model.embed.weight[:p].detach(), F, fr)
    key = key_frequencies(e_E)
    if not key:
        raise RuntimeError(f"{run.name}: no key frequencies found; nothing to ablate")
    K = int(fr.max())
    others = [k for k in range(1, K + 1) if k not in key]
    parts = batched_parts(model, x, keys=("logits", "resid_mid", "hidden"))
    L = parts["logits"]
    res = {"run": run.name, "key_freqs": key, "full": score(L, y)}

    def emb(keep):
        return score(batched_parts(with_embedding_rows(model, F, keep), x)["logits"], y)

    # 1. embedding surgery
    res["embed_keep_key_and_const"] = emb(freq_mask(fr, key, True))
    res["embed_keep_key_no_const"] = emb(freq_mask(fr, key, False))
    res["embed_remove_key"] = emb(~freq_mask(fr, key, False))       # constant and all other freqs kept
    res["embed_remove_const_only"] = emb(~freq_mask(fr, [], True))
    res["embed_remove_one_key"] = {str(k): emb(~freq_mask(fr, [k], False)) for k in key}
    rng = random.Random(seed)
    n_ctrl = min(len(key), len(others))
    ctrl = []
    if n_ctrl:
        for _ in range(trials):
            fs = sorted(rng.sample(others, n_ctrl))
            ctrl.append({"freqs": fs, **emb(~freq_mask(fr, fs, False))})
    res["embed_remove_random_control"] = {
        "n_freqs_removed": n_ctrl, "requested": len(key), "trials": ctrl,
        "acc_min": min(c["acc"] for c in ctrl) if ctrl else None,
        "acc_mean": sum(c["acc"] for c in ctrl) / len(ctrl) if ctrl else None,
        "note": "" if n_ctrl == len(key) else f"only {n_ctrl} non-key frequencies exist"}

    # 2. neuron teams by DOMINANT frequency (zero vs mean ablation; b_out kept)
    nf = neuron_frequencies(parts["hidden"], p, F, fr)
    H = parts["hidden"]
    mean_h = H.mean(dim=0, keepdim=True)
    teams = {}
    for k in key:
        sel = (nf["best_k"] == k)
        if not sel.any():
            teams[str(k)] = {"n_neurons": 0}
            continue
        hz, hm = H.clone(), H.clone()
        hz[:, sel] = 0
        hm[:, sel] = mean_h[:, sel]
        teams[str(k)] = {"n_neurons": int(sel.sum()),
                         "zero": score(logits_with_hidden(model, parts, hz), y),
                         "mean": score(logits_with_hidden(model, parts, hm), y)}
    res["neuron_teams"] = teams
    res["neurons_all"] = {"zero": score(logits_with_hidden(model, parts, torch.zeros_like(H)), y),
                          "mean": score(logits_with_hidden(model, parts, mean_h.expand_as(H)), y)}

    # 3. logits
    r_n = nanda_restricted_logits(L, p, key)
    e_n = nanda_excluded_logits(L, p, key)
    res["nanda_restricted"] = {"all": score(r_n, y), "train": score(r_n, y, tr_idx), "test": score(r_n, y, te_idx)}
    res["nanda_excluded"] = {"train": score(e_n, y, tr_idx), "all": score(e_n, y)}
    proj, resid, coef = clock_projection(L, p, key)
    res["clock_projection"] = {"n_patterns": len(coef), "coefficients": coef,
                               "projected": score(proj, y), "residual": score(resid, y),
                               "centered_fve": centered_fve(L, proj)}
    res["nanda_restricted_centered_fve"] = centered_fve(L, r_n)

    # 4. progress measures over training (final-model key set = retrospective; per-checkpoint key set too)
    prog = {k: [] for k in ("updates", "train_loss", "test_loss", "restricted_all", "excluded_train",
                            "restricted_all_ckpt_keys", "excluded_train_ckpt_keys", "ckpt_keys",
                            "clock_projection_all")}
    for c in run.checkpoints():
        m = run.load(c)
        Lc = batched_parts(m, x)["logits"]
        ck = key_frequencies(energy_per_frequency(m.embed.weight[:p].detach(), F, fr))
        prog["updates"].append(c.updates)
        prog["train_loss"].append(score(Lc, y, tr_idx)["loss"])
        prog["test_loss"].append(score(Lc, y, te_idx)["loss"])
        prog["restricted_all"].append(score(nanda_restricted_logits(Lc, p, key), y)["loss"])
        prog["excluded_train"].append(score(nanda_excluded_logits(Lc, p, key), y, tr_idx)["loss"])
        prog["ckpt_keys"].append(ck)
        prog["restricted_all_ckpt_keys"].append(score(nanda_restricted_logits(Lc, p, ck), y)["loss"] if ck else None)
        prog["excluded_train_ckpt_keys"].append(score(nanda_excluded_logits(Lc, p, ck), y, tr_idx)["loss"] if ck else None)
        prog["clock_projection_all"].append(score(clock_projection(Lc, p, key)[0], y)["loss"])
    res["progress"] = prog
    return res


def figures(res: dict, run: Run, fig_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    key, p = res["key_freqs"], run.cfg.p
    ks = ", ".join(map(str, key))
    rc = res["embed_remove_random_control"]
    bars = [("full model", res["full"]["acc"], "tab:blue"),
            (f"embedding: keep only freqs {{{ks}}} + constant", res["embed_keep_key_and_const"]["acc"], "tab:green"),
            (f"embedding: remove freqs {{{ks}}}", res["embed_remove_key"]["acc"], "tab:red")]
    if rc["acc_min"] is not None:
        bars.append((f"embedding: remove {rc['n_freqs_removed']} random other freqs (worst of {len(rc['trials'])})",
                     rc["acc_min"], "tab:gray"))
    bars += [(f"embedding: remove only freq {k}", v["acc"], "tab:purple") for k, v in res["embed_remove_one_key"].items()]
    for k, v in res["neuron_teams"].items():
        if v["n_neurons"]:
            bars.append((f"MLP: mean-ablate the {v['n_neurons']} neurons dominant in freq {k}", v["mean"]["acc"], "tab:orange"))
    bars += [(f"logits: Nanda restricted (const + cos/sin w(a+b), {len(key)} freqs)", res["nanda_restricted"]["all"]["acc"], "tab:green"),
             ("logits: Nanda excluded (those components removed), train pairs", res["nanda_excluded"]["train"]["acc"], "tab:red")]
    fig, ax = plt.subplots(figsize=(10.5, 0.42 * len(bars) + 1.5))
    ypos = list(range(len(bars)))[::-1]
    ax.barh(ypos, [b[1] for b in bars], color=[b[2] for b in bars])
    for y_, b in zip(ypos, bars):
        ax.text(b[1] + 0.01, y_, f"{b[1]:.1%}", va="center", fontsize=8)
    ax.axvline(1 / p, color="black", ls=":", lw=1, label=f"chance (1/{p})")
    ax.set_yticks(ypos, [b[0] for b in bars], fontsize=8.5)
    ax.set(xlabel=f"accuracy on all {p * p:,} pairs (excluded: training pairs)", xlim=(0, 1.15),
           title=f"{run.name}: ablations (key freqs {key}, chosen from the final model)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / f"{run.name}_ablations.png", dpi=150, metadata={"Software": None})
    plt.close(fig)

    h = res["progress"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(h["updates"], h["train_loss"], label="train loss")
    ax.plot(h["updates"], h["test_loss"], label="test loss")
    ax.plot(h["updates"], h["restricted_all"], label="restricted loss (Nanda et al.), all pairs")
    ax.plot(h["updates"], h["excluded_train"], label="excluded loss (Nanda et al.), train pairs")
    ax.axhline(math.log(p), color="gray", ls=":", lw=1, label=f"uniform guess (ln {p})")
    ax.set(yscale="log", xlabel="optimizer updates", ylabel="cross-entropy loss",
           title=f"Progress measures, key frequencies {key} taken from the final model (retrospective)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / f"{run.name}_progress_measures.png", dpi=150, metadata={"Software": None})
    plt.close(fig)


def main(argv=None):
    from grokking.results import save_result
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="main")
    ap.add_argument("--root", default="runs")
    ap.add_argument("--out", default="results/main")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--trials", type=int, default=10, help="random-frequency control trials")
    a = ap.parse_args(argv)
    if a.trials < 1:
        ap.error("--trials must be >= 1")
    run = open_run(Path(a.root) / a.run)
    res = analyse_run(run, a.trials)
    Path(a.figures).mkdir(parents=True, exist_ok=True)
    figures(res, run, Path(a.figures))
    path = save_result(Path(a.out) / f"{run.name}_ablate.json", res, runs=[run])
    for k in ("full", "embed_keep_key_and_const", "embed_keep_key_no_const", "embed_remove_key", "nanda_restricted",
              "nanda_excluded", "clock_projection", "neurons_all"):
        v = res[k]
        print(f"{k:26s}", {kk: vv for kk, vv in v.items() if kk not in ("coefficients",)} if isinstance(v, dict) else v)
    print("random control acc min/mean:", res["embed_remove_random_control"]["acc_min"],
          res["embed_remove_random_control"]["acc_mean"])
    print("saved", path)


if __name__ == "__main__":
    main()
