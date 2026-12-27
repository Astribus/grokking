"""Fourier analysis of a trained run: which frequencies do the embedding, unembedding and neurons use?

    python -m grokking.fourier --run main [--out results/...]

Conventions (any modulus p >= 3):
  * The real Fourier basis has p orthonormal rows: a constant row, then cos k and sin k for
    k = 1 .. (p-1)//2, plus (only when p is even) a single cos row for the Nyquist frequency k = p/2,
    whose sine is identically zero. `freq_of_row[i]` gives each row's frequency (0 = constant).
  * A "frequency" k means the pair {cos k, sin k}. Energies are summed over both components, and the
    individual cos / sin coefficients are reported separately.
  * Energy shares of a weight matrix W[:p] are shares of its squared Frobenius norm. Unless stated as
    "centered", the constant component is included in the denominator (its share is reported).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from grokking.data import all_pairs
from grokking.model import batched_parts
from grokking.runs import Run, open_run


def fourier_basis(p: int) -> tuple[torch.Tensor, list[str], torch.Tensor]:
    """Return (F [p, p] orthonormal rows, row names, freq_of_row [p])."""
    if p < 3:
        raise ValueError(f"p must be >= 3, got {p}")
    x = torch.arange(p, dtype=torch.float64)
    rows, names, freqs = [torch.ones(p, dtype=torch.float64)], ["const"], [0]
    for k in range(1, (p - 1) // 2 + 1):
        rows += [torch.cos(2 * math.pi * k * x / p), torch.sin(2 * math.pi * k * x / p)]
        names += [f"cos {k}", f"sin {k}"]
        freqs += [k, k]
    if p % 2 == 0:
        rows.append(torch.cos(math.pi * x))               # k = p/2: cos only, sin(pi x) = 0
        names.append(f"cos {p // 2}")
        freqs.append(p // 2)
    F = torch.stack(rows)
    return F / F.norm(dim=1, keepdim=True), names, torch.tensor(freqs)


def n_freqs(p: int) -> int:
    """Number of non-constant frequencies: p // 2."""
    return p // 2


def coefficients(W: torch.Tensor, F: torch.Tensor) -> torch.Tensor:
    """Fourier coefficients of each column of W [p, d]: F @ W, shape [p rows, d]."""
    return F @ W.double()


def energy_per_frequency(W: torch.Tensor, F: torch.Tensor, freq_of_row: torch.Tensor,
                         centered: bool = False) -> torch.Tensor:
    """Share of ||W||^2 at the constant (index 0) and at each frequency k = 1..p//2 (index k).
    centered=True drops the constant from the denominator (and sets index 0 to 0).
    A zero matrix returns all zeros instead of dividing by zero."""
    c = coefficients(W, F).pow(2).sum(dim=1)
    per_k = torch.zeros(int(freq_of_row.max()) + 1, dtype=torch.float64).index_add_(0, freq_of_row, c)
    if centered:
        per_k[0] = 0.0
    total = per_k.sum()
    return per_k / total if total > 0 else torch.zeros_like(per_k)


def key_frequencies(energy: torch.Tensor, threshold_mult: float = 5.0, n_key: int = 0,
                    denominator: str = "total") -> list[int]:
    """Key frequencies: frequencies whose energy share exceeds threshold_mult / (p//2), or the n_key largest
    if n_key > 0. `energy` is the output of energy_per_frequency (index 0 = constant).

    denominator="total" (the rule used for every reported result): shares are of the TOTAL squared norm,
    constant included. denominator="nonconstant": shares of the non-constant energy only (slightly more
    permissive). The threshold is capped at 0.5 for very small p. The result may be empty."""
    nonconst = energy[1:].clone()
    if nonconst.sum() <= 0:
        return []
    if denominator == "nonconstant":
        nonconst = nonconst / nonconst.sum()
    elif denominator != "total":
        raise ValueError(f"denominator must be 'total' or 'nonconstant', got {denominator!r}")
    if n_key:
        if n_key > len(nonconst):
            raise ValueError(f"n_key={n_key} exceeds the {len(nonconst)} available frequencies")
        return sorted((nonconst.argsort(descending=True)[:n_key] + 1).tolist())
    # The threshold is capped at 0.5: for small p (p // 2 <= threshold_mult) the plain rule could never fire.
    thresh = min(threshold_mult / len(nonconst), 0.5)
    return [k + 1 for k in range(len(nonconst)) if nonconst[k] > thresh]


def component_table(W: torch.Tensor, F: torch.Tensor, names: list[str], freq_of_row: torch.Tensor,
                    freqs: list[int]) -> dict:
    """Per selected frequency: squared norm of the cos and sin coefficient rows (summed over columns)."""
    coef = coefficients(W, F)
    out = {}
    for k in freqs:
        rows = (freq_of_row == k).nonzero().flatten().tolist()
        out[str(k)] = {names[r].split()[0]: float(coef[r].pow(2).sum()) for r in rows}
    return out


def neuron_frequencies(hidden: torch.Tensor, p: int, F: torch.Tensor, freq_of_row: torch.Tensor) -> dict:
    """Assign each MLP neuron its dominant frequency.

    hidden: [p*p, n_neurons] activations at "=" with row index a*p + b. For each neuron, the (a, b) map is
    centered (its constant 2-D Fourier term removed) and the remaining variance is split by frequency. A
    frequency k is credited with the 2-D terms that involve only k: (k, 0), (0, k) and (k, k).
    Returns per neuron: best_k, frac (share of the neuron's centered variance in best_k), status
    ("dead" = always 0, "constant" = nonzero but no variance, "ok").
    """
    A = hidden.double().reshape(p, p, -1)
    C = torch.einsum("ia,jb,abn->ijn", F, F, A).pow(2)
    C[0, 0] = 0.0
    total = C.sum(dim=(0, 1))
    fi, fj = freq_of_row.view(-1, 1), freq_of_row.view(1, -1)
    single = (fi == fj) | (fi == 0) | (fj == 0)
    owner = torch.maximum(fi, fj).expand(p, p)
    K = int(freq_of_row.max())
    per_k = torch.zeros(K + 1, C.shape[-1], dtype=torch.float64)
    per_k.index_add_(0, owner[single], C[single])
    dead = hidden.abs().sum(dim=0) == 0
    constant = (~dead) & (total <= 1e-12 * (A.pow(2).sum(dim=(0, 1)) + 1e-30))
    ok = ~(dead | constant)
    frac = torch.where(ok, per_k.max(dim=0).values / total.clamp_min(1e-300), torch.zeros_like(total))
    best_k = torch.where(ok, per_k.argmax(dim=0), torch.full_like(total, -1, dtype=torch.long))
    status = ["dead" if d else "constant" if c else "ok" for d, c in zip(dead.tolist(), constant.tolist())]
    return {"best_k": best_k, "frac": frac, "status": status, "per_k": per_k, "total": total}


def analyse_run(run: Run, out_dir: Path, threshold_mult: float = 5.0, n_key: int = 0,
                make_figures: bool = True) -> dict:
    p = run.cfg.p
    F, names, fr = fourier_basis(p)
    model = run.load()
    W_E = model.embed.weight[:p].detach()
    W_U = model.unembed.weight.detach()
    e_E, e_U = energy_per_frequency(W_E, F, fr), energy_per_frequency(W_U, F, fr)
    key = key_frequencies(e_E, threshold_mult, n_key)
    res = {
        "run": run.name, "p": p, "key_rule": f"embedding energy share (of the total squared norm, constant "
        f"included) > {threshold_mult}/{n_freqs(p)}" if not n_key else f"top {n_key} embedding frequencies",
        "key_freqs": key,
        "key_freqs_nonconstant_rule": key_frequencies(e_E, threshold_mult, n_key, denominator="nonconstant"),
        "key_freqs_unembed": key_frequencies(e_U, threshold_mult, n_key),
        "share_embed_key": float(e_E[key].sum()), "share_unembed_key": float(e_U[key].sum()),
        "share_embed_const": float(e_E[0]), "share_unembed_const": float(e_U[0]),
        "share_embed_key_centered": float(energy_per_frequency(W_E, F, fr, centered=True)[key].sum()),
        "share_unembed_key_centered": float(energy_per_frequency(W_U, F, fr, centered=True)[key].sum()),
        "energy_embed": e_E.tolist(), "energy_unembed": e_U.tolist(),
        "components_embed": component_table(W_E, F, names, fr, key),
        "components_unembed": component_table(W_U, F, names, fr, key),
    }

    # over training (key set fixed from the FINAL model, so this curve is retrospective)
    over = {"updates": [], "key_share": [], "top_share": [], "top_freqs": []}
    for c in run.checkpoints():
        e = energy_per_frequency(run.load(c).embed.weight[:p].detach(), F, fr)
        top = (e[1:].argsort(descending=True)[: max(len(key), 1)] + 1).tolist()
        over["updates"].append(c.updates)
        over["key_share"].append(float(e[key].sum()))
        over["top_share"].append(float(e[top].sum()))
        over["top_freqs"].append(sorted(top))
    res["over_training"] = over

    # neurons
    x, _ = all_pairs(p)
    hidden = batched_parts(model, x, keys=("hidden",))["hidden"]
    nf = neuron_frequencies(hidden, p, F, fr)
    ok = torch.tensor([s == "ok" for s in nf["status"]])
    best, frac = nf["best_k"], nf["frac"]
    res["neurons"] = {
        "n": len(nf["status"]), "dead": nf["status"].count("dead"), "constant": nf["status"].count("constant"),
        "dominant_in_key": int((ok & torch.isin(best, torch.tensor(key, dtype=torch.long))).sum()),
        "dominant_per_key": {str(k): int((ok & (best == k)).sum()) for k in key},
        "dominant_other": int((ok & ~torch.isin(best, torch.tensor(key, dtype=torch.long))).sum()),
        "frac_ge_0.5": int((ok & (frac >= 0.5)).sum()), "frac_ge_0.85": int((ok & (frac >= 0.85)).sum()),
        "frac_quantiles": {q: float(torch.quantile(frac[ok], q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
        if ok.any() else {},
        "frac": frac.tolist(), "best_k": best.tolist(), "status": nf["status"],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    if make_figures:
        _figures(run, res, hidden, nf, out_dir)
    return res


def _figures(run: Run, res: dict, hidden, nf, fig_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p, key, K = res["p"], res["key_freqs"], n_freqs(res["p"])
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True)
    for ax, e, title in [(axes[0], res["energy_embed"], "Token embedding W_E"),
                         (axes[1], res["energy_unembed"], "Unembedding W_U")]:
        ax.bar(range(K + 1), e, color=["tab:red" if k in key else "tab:gray" for k in range(K + 1)])
        ax.axhline((1 - e[0]) / K, color="black", ls=":", lw=1, label="uniform share of the non-constant energy")
        ax.set(ylabel="share of squared norm", title=title)
        ax.legend(loc="upper right")
        ax.grid(alpha=0.3, axis="y")
    axes[1].set_xlabel("frequency k  (0 = constant)")
    fig.suptitle(f"{run.name}: Fourier energy per frequency (key frequencies {key} in red)", y=0.995)
    fig.tight_layout()
    fig.savefig(fig_dir / f"{run.name}_fourier_embed.png", dpi=150, metadata={"Software": None})
    plt.close(fig)

    o = res["over_training"]
    h = run.metrics()
    steps = _metric_updates(run, h)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(o["updates"], o["key_share"], "o-", color="tab:red", ms=3, label=f"share in final-model key freqs {key}")
    ax.plot(o["updates"], o["top_share"], "--", color="tab:orange",
            label=f"share in the top {max(len(key), 1)} freqs at that checkpoint")
    ax.axhline(len(key) / K, color="tab:red", ls=":", lw=1, label=f"uniform baseline ({len(key)}/{K})")
    ax.set(xlabel="optimizer updates", ylabel="share of embedding norm²", ylim=(0, 1.02))
    ax2 = ax.twinx()
    ax2.plot(steps["test"], h["test_acc"], color="tab:blue", alpha=0.6, label="test accuracy")
    ax2.plot(steps["train"], h["train_acc"], color="tab:blue", ls="--", alpha=0.4, label="train accuracy")
    ax2.set(ylabel="accuracy", ylim=(0, 1.02))
    hs, ls = [], []
    for a in (ax, ax2):
        hh, ll = a.get_legend_handles_labels()
        hs += hh
        ls += ll
    ax.legend(hs, ls, loc="center right", fontsize=8)
    ax.set_title("Embedding concentration over training (key set chosen from the final model)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / f"{run.name}_fourier_over_training.png", dpi=150, metadata={"Software": None})
    plt.close(fig)

    # neurons: the most specialised neuron per key frequency (skip frequencies with no qualifying neuron)
    A = hidden.double().reshape(p, p, -1)
    ok = torch.tensor([s == "ok" for s in nf["status"]])
    panels = []
    for k in key:
        cands = (ok & (nf["best_k"] == k)).nonzero().flatten()
        if len(cands):
            n = int(cands[nf["frac"][cands].argmax()])
            panels.append((k, n, float(nf["frac"][n])))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fr_ok = nf["frac"][ok].numpy()
    axes[0].hist(fr_ok, bins=40, color="tab:gray")
    axes[0].axvline(0.85, color="tab:red", ls=":", label="0.85 (Nanda et al.'s threshold)")
    axes[0].set(xlabel="share of a neuron's centered variance in its dominant frequency", ylabel="neurons",
                title=f"Dominant-frequency strength ({int(ok.sum())} active neurons)")
    axes[0].legend(fontsize=8)
    counts = res["neurons"]["dominant_per_key"]
    labels = [str(k) for k in key] + ["other"]
    axes[1].bar(labels, [counts[str(k)] for k in key] + [res["neurons"]["dominant_other"]], color="tab:blue")
    axes[1].set(xlabel="dominant frequency", ylabel="neurons", title="Neurons by dominant frequency")
    fig.tight_layout()
    fig.savefig(fig_dir / f"{run.name}_neuron_specialisation.png", dpi=150, metadata={"Software": None})
    plt.close(fig)
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.4), squeeze=False)
        for ax, (k, n, f) in zip(axes[0], panels):
            ax.imshow(A[:, :, n].numpy(), cmap="viridis", origin="lower")
            ax.set(title=f"neuron {n}: freq {k} ({f:.0%})", xlabel="b", ylabel="a")
        fig.suptitle("Most specialised neuron per key frequency: activation over all inputs (a, b)")
        fig.tight_layout()
        fig.savefig(fig_dir / f"{run.name}_neurons.png", dpi=150, metadata={"Software": None})
        plt.close(fig)


def _metric_updates(run: Run, h: dict) -> dict:
    """Map logged steps to optimizer-update counts. Legacy runs logged train metrics before update s+1
    (model after s updates) but test metrics after it (model after s+1 updates)."""
    if run.legacy:
        return {"train": list(h["step"]), "test": [s + 1 for s in h["step"]]}
    return {"train": list(h["step"]), "test": list(h["step"])}


def main(argv=None):
    from grokking.results import save_result
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="main")
    ap.add_argument("--root", default="runs")
    ap.add_argument("--out", default="results/main", help="directory for the JSON result")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--threshold", type=float, default=5.0, help="key = share > threshold x uniform share")
    ap.add_argument("--n-key", type=int, default=0, help="force this many key frequencies (0 = threshold rule)")
    a = ap.parse_args(argv)
    if a.n_key < 0 or a.threshold <= 0:
        ap.error("--n-key must be >= 0 and --threshold > 0")
    run = open_run(Path(a.root) / a.run)
    res = analyse_run(run, Path(a.figures), a.threshold, a.n_key)
    path = save_result(Path(a.out) / f"{run.name}_fourier.json", res, runs=[run])
    n = res["neurons"]
    print(f"key frequencies {res['key_freqs']}: {res['share_embed_key']:.1%} of embedding, "
          f"{res['share_unembed_key']:.1%} of unembedding (constant: {res['share_embed_const']:.1%} / "
          f"{res['share_unembed_const']:.1%})")
    print(f"neurons: {n['n']} total, {n['dead']} dead, {n['constant']} constant; dominant freq in key set "
          f"{n['dominant_in_key']}; >=50% of variance in one freq {n['frac_ge_0.5']}, >=85% {n['frac_ge_0.85']}")
    print("saved", path)


if __name__ == "__main__":
    main()
