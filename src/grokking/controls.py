"""Analyses of the December 2026 control experiments (manifests in experiments/).

    python -m grokking.controls answer   # never-seen answer: row magnitude, direction, Fourier structure, supervision
    python -m grokking.controls nowrap   # no-wraparound split: label balance, training-set size, sample weighting
    python -m grokking.controls seeds    # model seed vs data seed on the a <= b and first-slot splits
    python -m grokking.controls escale   # token-embedding scale alone vs time to generalize
    python -m grokking.controls all

Each writes results/controls-2026-12/<name>.json. Every number in the README's control sections comes from
these files. Runs are opened through their config.json, so data and models are rebuilt exactly.
"""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F_nn

from grokking.data import all_pairs, build_split, label_counts
from grokking.experiments import load, run_names
from grokking.fourier import energy_per_frequency, fourier_basis, key_frequencies
from grokking.ood import (acc, analyse_run, final_residual, first_reach, fourier_design, metric_updates,
                          rebuild_row)
from grokking.results import save_result
from grokking.runs import Run, open_run

OUT = Path("results/controls-2026-12")


def _open(root: Path, names) -> dict[str, Run]:
    return {n: open_run(root / n) for n in names}


def _key(model, p) -> list[int]:
    F, _, fr = fourier_basis(p)
    return key_frequencies(energy_per_frequency(model.embed.weight[:p].detach(), F, fr))


# ======================= never-seen answer =======================

def fit_subspace(W: torch.Tensor, c0: int, freqs) -> torch.Tensor:
    """Orthonormal basis [d, 2K+1] of the directions the Fourier fit of the other rows can produce: every
    fitted row is a combination of the coefficient vectors (constant, cos_k, sin_k)."""
    p = W.shape[0]
    B = fourier_design(p, freqs)
    known = torch.arange(p) != c0
    coef = torch.linalg.lstsq(B[known], W.double()[known]).solution        # [2K+1, d]
    Q, _ = torch.linalg.qr(coef.T)
    return Q


def span_share(v: torch.Tensor, Q: torch.Tensor) -> float:
    v = v.double()
    return float((Q.T @ v).pow(2).sum() / v.pow(2).sum())


def _cos(u, v) -> float:
    return float(F_nn.cosine_similarity(u.double(), v.double(), dim=0))


def row_only_training(h: torch.Tensor, L_fixed: torch.Tensor, y: torch.Tensor, c0: int, w0: torch.Tensor,
                      steps: int, lr: float, wd: float, betas) -> torch.Tensor:
    """Train only the readout row W_U[c0] (everything else frozen) with full-batch AdamW and cross-entropy.
    h: final residual of the training pairs [n, d]; L_fixed: their logits from the other rows [n, p]."""
    w = w0.detach().clone().double().requires_grad_(True)
    opt = torch.optim.AdamW([w], lr=lr, weight_decay=wd, betas=betas)
    others = L_fixed.clone()
    for _ in range(steps):
        logits = torch.cat([others[:, :c0], (h @ w).unsqueeze(1), others[:, c0 + 1:]], dim=1)
        loss = F_nn.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return w.detach()


def answer_interventions(run: Run, model, key, steps: int = 3000, seed: int = 0) -> dict:
    """Separate four properties of the never-seen answer's readout row on a frozen trained model:
    magnitude, direction, Fourier structure and positive supervision. Accuracy is on the p pairs with
    answer c0 unless noted; 'other_acc' is accuracy on every other pair (does the new row break them?)."""
    cfg = run.cfg
    p = cfg.p
    split = build_split(cfg)
    c0 = split["info"]["held_out_answer"]
    x, y = all_pairs(p)
    parts = final_residual(model, x)
    h = parts["resid_final"].double()
    W = model.unembed.weight.detach().double()
    L = h @ W.T
    is_c0 = y == c0
    others = torch.arange(p) != c0
    n_bar = float(W[others].norm(dim=1).mean())
    r0 = W[c0]
    f = rebuild_row(W, c0, key, [c0])
    Q = fit_subspace(W, c0, key)
    gen = torch.Generator().manual_seed(seed)

    def score(row, sel_c0=None):
        Lr = L.clone()
        Lr[:, c0] = h @ row.double()
        pred = Lr.argmax(1)
        sel = is_c0 if sel_c0 is None else sel_c0
        return {"c0_acc": float((pred[sel] == c0).double().mean()) if sel.any() else None,
                "other_acc": float((pred[~is_c0] == y[~is_c0]).double().mean())}

    def rand_unit(orth_to=None):
        v = torch.randn(W.shape[1], generator=gen, dtype=torch.float64)
        if orth_to is not None:
            u = orth_to / orth_to.norm()
            v = v - (v @ u) * u
        return v / v.norm()

    res = {"c0": c0, "key_freqs": key, "mean_other_row_norm": n_bar, "row_norm_ratio": float(r0.norm()) / n_bar,
           "fit_norm_ratio": float(f.norm()) / n_bar,
           "fourier_subspace_dim": Q.shape[1], "random_vector_expected_span_share": Q.shape[1] / W.shape[1]}
    # --- structure: how much of each row lies in the span of the other rows' Fourier fit ---
    res["structure"] = {
        "trained_row_span_share": span_share(r0, Q),
        "trained_row_cos_to_fit": _cos(r0, f),
        "other_rows_span_share_mean": float(torch.stack([torch.tensor(span_share(W[c], Q))
                                                         for c in range(p) if c != c0]).mean()),
        "init_row_span_share": None, "init_row_cos_to_fit": None, "trained_row_cos_to_init": None,
    }
    first = run.checkpoints()[0]
    if first.updates <= 1:                       # new runs: update 0 is the init; legacy: update 1, close to it
        w_init = run.load(first).unembed.weight.detach().double()[c0]
        res["structure"].update(init_row_span_share=span_share(w_init, Q), init_row_cos_to_fit=_cos(w_init, f),
                                trained_row_cos_to_init=_cos(r0, w_init), init_checkpoint_updates=first.updates)
    # --- magnitude: the trained row's own direction at larger norms ---
    scales = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    res["magnitude_only"] = [{"norm_over_mean_row": s, **score(r0 / r0.norm() * n_bar * s)} for s in scales]
    # --- structure without magnitude: the fitted direction at the trained row's tiny norm and above ---
    fs = sorted({float(r0.norm()) / n_bar, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.35, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9,
                 0.95, 1.0, 1.1, 1.25, 1.5})
    res["fitted_direction_by_norm"] = [{"norm_over_mean_row": s, **score(f / f.norm() * n_bar * s)} for s in fs]
    # --- direction: rows at the fitted norm with a given cosine to the fit (10 random orthogonal parts) ---
    ang = []
    for rho in (0.0, 0.25, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0):
        accs, others_ = [], []
        for _ in range(10):
            v = (rho * f / f.norm() + math.sqrt(max(1 - rho * rho, 0.0)) * rand_unit(f)) * f.norm()
            s_ = score(v)
            accs.append(s_["c0_acc"])
            others_.append(s_["other_acc"])
        ang.append({"cos_to_fit": rho, "c0_acc_mean": sum(accs) / 10, "c0_acc_min": min(accs),
                    "c0_acc_max": max(accs), "other_acc_min": min(others_)})
    res["direction_at_fitted_norm"] = ang
    # --- supervision: retrain only this row, the rest of the network frozen ---
    tr = split["idx"]["train"]
    c0_idx = is_c0.nonzero().flatten()
    starts = {"trained_row": r0, "fitted_row": f, "random_row_mean_norm": rand_unit() * n_bar}
    sup = []
    rng = random.Random(seed)
    for k in (0, 1, 3, 10, 30, len(c0_idx)):
        draws = 1 if k in (0, len(c0_idx)) else 3
        for d in range(draws):
            pos = torch.tensor(sorted(rng.sample(c0_idx.tolist(), k)), dtype=torch.long)
            held = c0_idx[~torch.isin(c0_idx, pos)]
            sel = torch.zeros_like(is_c0)
            sel[held if len(held) else c0_idx] = True
            idx = torch.cat([tr, pos])
            for name, w0 in starts.items():
                if k and name != "trained_row":
                    continue                       # positives: start from the actual trained row only
                w = row_only_training(h[idx], L[idx], y[idx], c0, w0, steps, cfg.lr, cfg.wd, cfg.betas)
                sup.append({"k_positive_pairs": k, "draw": d, "start": name, "positives": pos.tolist(),
                            "evaluated_on": "held-out c0 pairs" if len(held) else "all c0 pairs (all were trained on)",
                            "norm_over_mean_row": float(w.norm()) / n_bar, "cos_to_fit": _cos(w, f),
                            "span_share": span_share(w, Q), "cos_to_start": _cos(w, w0), **score(w, sel)})
    res["row_only_training"] = {"steps": steps, "lr": cfg.lr, "wd": cfg.wd, "rows": sup}
    return res


def answer_trajectory(run: Run, key) -> dict:
    """Per checkpoint: the c0 row's norm, its cosine to the Fourier fit of that checkpoint's other rows (with
    the final model's key frequencies, so retrospective), and accuracy on the c0 pairs if that fit is used."""
    p = run.cfg.p
    split = build_split(run.cfg)
    c0 = split["info"]["held_out_answer"]
    x, y = all_pairs(p)
    sel = y == c0
    others = torch.arange(p) != c0
    out = {k: [] for k in ("updates", "row_norm_over_mean", "row_cos_to_fit", "row_span_share", "fit_norm_over_mean",
                           "repair_c0_acc", "test_id_acc")}
    te = split["idx"]["test_id"]
    for ck in run.checkpoints():
        m = run.load(ck)
        W = m.unembed.weight.detach().double()
        n_bar = float(W[others].norm(dim=1).mean())
        f = rebuild_row(W, c0, key, [c0])
        Q = fit_subspace(W, c0, key)
        h = final_residual(m, x[sel])["resid_final"].double()
        Wr = W.clone()
        Wr[c0] = f
        out["updates"].append(ck.updates)
        out["row_norm_over_mean"].append(float(W[c0].norm()) / n_bar)
        out["row_cos_to_fit"].append(_cos(W[c0], f))
        out["row_span_share"].append(span_share(W[c0], Q))
        out["fit_norm_over_mean"].append(float(f.norm()) / n_bar)
        out["repair_c0_acc"].append(float(((h @ Wr.T).argmax(1) == c0).double().mean()))
        out["test_id_acc"].append(acc(m(x[te]), y[te]))
    return out


def analyse_answer(root: Path, steps: int) -> dict:
    man = load("experiments/answer_row.json")
    legacy = ["holdout_answer_s0", "holdout_answer_s1", "holdout_answer_s2"]
    runs = _open(root, legacy + run_names(man))
    rows = []
    for name, run in runs.items():
        model = run.load(run.final())
        key = _key(model, run.cfg.p)
        h = run.metrics()
        mu = metric_updates(run, h)
        r = {"run": name, "condition": _answer_condition(run), "model_seed": run.cfg.model_seed,
             "updates": run.final().updates, "key_freqs": key,
             "final_train_acc": h["train_acc"][-1], "final_test_id_acc": h["test_acc"][-1],
             "final_ood_acc": h["ood_acc"][-1],
             "train_99_updates": first_reach(mu["train"], h["train_acc"]),
             "test_99_updates": first_reach(mu["eval"], h["test_acc"])}
        if key:
            r["interventions"] = answer_interventions(run, model, key, steps)
            r["trajectory"] = answer_trajectory(run, key)
        if "answer_row" in h:
            r["tracked"] = h["answer_row"]
        rows.append(r)
        s = r.get("interventions", {}).get("structure", {})
        print(f"{name:20s} test {r['final_test_id_acc']:.3f} ood {r['final_ood_acc']:.3f} key {key} "
              f"row/mean {r.get('interventions', {}).get('row_norm_ratio', float('nan')):.3g} "
              f"cos_fit {s.get('trained_row_cos_to_fit', float('nan')):.3f}", flush=True)
    return {"rows": rows, "runs": list(runs.values())}


def _answer_condition(run: Run) -> str:
    c = run.cfg
    if c.legacy:
        return "standard (Nov 2026)"
    if c.run.startswith("holdout_answer_s"):       # the same runs retrained by experiments/structured.json
        return "standard (structured batch)"
    if c.decay_exempt_answer_row:
        return "no weight decay on W_U[c0]"
    if c.wd == 0:
        return "weight decay 0"
    return "standard (tracked)"


# ======================= no wraparound =======================

def _nowrap_condition(run: Run) -> str:
    c = run.cfg
    if c.legacy:
        return "original (3,830 pairs)"
    if c.class_balanced:
        return "class-weighted loss (same 3,830 pairs)"
    if c.label_cap is not None:
        return f"at most {c.label_cap} per label"
    return f"{c.resolved_n_train()} uniform pairs"


def analyse_nowrap_controls(root: Path) -> dict:
    names = ["nowrap_s0", "nowrap_s1", "nowrap_s2"] + run_names(load("experiments/nowrap_controls.json"))
    runs = _open(root, names)
    rows = []
    for name, run in runs.items():
        at = 20001 if run.legacy else None
        r = analyse_run(run, at, trials=1)
        split = build_split(run.cfg)
        p = run.cfg.p
        x, y = all_pairs(p)
        model = run.load(run.checkpoint_at(at) if at is not None else run.final())
        pred = model(x[split["idx"]["ood"]]).argmax(1)
        vals, cnt = torch.unique(pred, return_counts=True)
        order = cnt.argsort(descending=True)[:5]
        tr_x, tr_y = split["train"]
        counts = label_counts(tr_y, p)
        r.update(condition=_nowrap_condition(run),
                 ood_top5_predictions=[[int(vals[i]), float(cnt[i]) / len(pred)] for i in order],
                 ood_n_distinct_predictions=len(vals),
                 train_labels_present=int((counts > 0).sum()),
                 train_label_count_min_max=[int(counts[counts > 0].min()), int(counts.max())],
                 train_mean_sum=float((tr_x[:, 0] + tr_x[:, 1]).double().mean()))
        r.pop("energy_embed", None)
        rows.append(r)
        nw = r["nowrap"]
        print(f"{name:18s} n={r['n_train']:5d} test {r['test_id_acc']:.3f} ood {r['ood_acc']:.4f} "
              f"pred112 {nw['ood_pred_is_top']:.3f} top5 {r['ood_top5_predictions'][:3]}", flush=True)
    return {"rows": rows, "runs": list(runs.values())}


# ======================= seeds =======================

def analyse_seeds(root: Path) -> dict:
    legacy = [f"{s}_s{i}" for s in ("triangle", "holdout_a") for i in range(3)]
    runs = _open(root, legacy + run_names(load("experiments/seed_separation.json")))
    rows = []
    for name, run in runs.items():
        at = 20001 if run.legacy else None
        r = analyse_run(run, at, trials=1)
        r.pop("energy_embed", None)
        rows.append(r)
        print(f"{name:18s} m{r['model_seed']} d{r['data_seed']} test {r['test_id_acc']:.4f} ood {r['ood_acc']:.4f} "
              f"key {r['key_freqs']}", flush=True)
    return {"rows": rows, "runs": list(runs.values())}


# ======================= embedding scale =======================

def analyse_escale(root: Path) -> dict:
    runs = _open(root, run_names(load("experiments/embed_scale.json")))
    rows = []
    for name, run in runs.items():
        h = run.metrics()
        mu = metric_updates(run, h)
        model = run.load(run.final())
        rows.append({"run": name, "embed_scale": run.cfg.embed_scale, "seed": run.cfg.model_seed,
                     "steps": run.cfg.steps, "init_param_norms": run.meta.get("init_param_norms"),
                     "train_99_updates": first_reach(mu["train"], h["train_acc"]),
                     "test_99_updates": first_reach(mu["eval"], h["test_acc"]),
                     "test_50_updates": first_reach(mu["eval"], h["test_acc"], 0.5),
                     "final_test_acc": h["test_acc"][-1], "max_test_acc": max(h["test_acc"]),
                     "final_weight_norm": h["weight_norm"][-1], "key_freqs": _key(model, run.cfg.p)})
        print(f"{name:16s} test99 {rows[-1]['test_99_updates']} final test {rows[-1]['final_test_acc']:.4f}", flush=True)
    # reproducibility: legacy train metrics at step s are the model after s updates, the same as new runs
    checks = {}
    for new, old in (("escale1_s0", "main"), ("escale1_s1", "random_s1"), ("escale1_s2", "random_s2")):
        if new in runs and (root / old / "config.json").exists():
            hn, ho = runs[new].metrics(), open_run(root / old).metrics()
            common = sorted(set(hn["step"]) & set(ho["step"]))
            dn = dict(zip(hn["step"], hn["train_loss"]))
            do = dict(zip(ho["step"], ho["train_loss"]))
            checks[f"{new}_vs_{old}"] = {"common_logged_steps": len(common),
                                         "train_loss_identical": all(dn[s] == do[s] for s in common),
                                         "max_abs_diff": max(abs(dn[s] - do[s]) for s in common)}
    return {"rows": rows, "reproducibility_vs_legacy": checks, "runs": list(runs.values())}


# ======================= main =======================

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["answer", "nowrap", "seeds", "escale", "all", "figures"])
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--root", default="runs")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--row-steps", type=int, default=3000, help="updates for the row-only retraining")
    a = ap.parse_args(argv)
    root, out = Path(a.root), Path(a.out)
    if a.what == "figures":
        figures(out, Path(a.figures))
        return
    todo = ["answer", "nowrap", "seeds", "escale"] if a.what == "all" else [a.what]
    for what in todo:
        res = {"answer": lambda: analyse_answer(root, a.row_steps), "nowrap": lambda: analyse_nowrap_controls(root),
               "seeds": lambda: analyse_seeds(root), "escale": lambda: analyse_escale(root)}[what]()
        runs = res.pop("runs")
        print("saved", save_result(out / f"{what}.json", res, runs=runs))
    figures(out, Path(a.figures))



# ======================= figures =======================

SLOT = ["#257de0", "#f47230", "#00b894"]           # validated categorical slots 1-3 (light surface)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#b9d6f6", "#86b6ec", "#4f93e2", "#257de0", "#174f8f"]   # one hue, light -> dark, for embedding scale
MARK = ["o", "s", "^"]


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", metadata={"Software": None})
    print("wrote", path)


def figures(out: Path, fig_dir: Path):
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "legend.fontsize": 8, "legend.frameon": False})
    R = lambda n: json.loads((out / f"{n}.json").read_text())["result"] if (out / f"{n}.json").exists() else None

    a = R("answer")
    if a:
        conds = ["standard (tracked)", "no weight decay on W_U[c0]", "weight decay 0"]
        fig, axs = plt.subplots(2, 2, figsize=(10, 7.2))
        for r in a["rows"]:
            if r["condition"] not in conds or "trajectory" not in r:
                continue
            i, s = conds.index(r["condition"]), r["model_seed"]
            t = r["trajectory"]
            lab = r["condition"] if s == 0 else None
            axs[0, 0].plot(t["updates"], t["row_norm_over_mean"], color=SLOT[i], lw=1.6, marker=MARK[s], ms=3,
                           markevery=4, label=lab)
            axs[0, 1].plot(t["updates"], t["row_cos_to_fit"], color=SLOT[i], lw=1.6, marker=MARK[s], ms=3,
                           markevery=4, label=lab)
        axs[0, 0].set(yscale="log", xlabel="optimizer updates", ylabel="‖W_U[c₀]‖ / mean ‖other rows‖",
                      title="Size of the never-seen answer's row")
        axs[0, 1].set(xlabel="optimizer updates", ylabel="cosine to the Fourier fit of the other rows",
                      title="Does the row take the clock direction?", ylim=(-0.25, 1.05))
        axs[0, 0].legend(loc="lower left")
        legacy = [r for r in a["rows"] if r["condition"] in ("standard (Nov 2026)", "standard (structured batch)")
                  and "interventions" in r]
        for r in legacy:
            s, iv = r["model_seed"], r["interventions"]
            f = iv["fitted_direction_by_norm"]
            m = iv["magnitude_only"]
            axs[1, 0].plot([d["norm_over_mean_row"] for d in f], [d["c0_acc"] for d in f], color=SLOT[0], lw=1.6,
                           marker=MARK[s], ms=4, label="Fourier-fit direction" if s == 0 else None)
            axs[1, 0].plot([d["norm_over_mean_row"] for d in m], [d["c0_acc"] for d in m], color=SLOT[1], lw=1.6,
                           marker=MARK[s], ms=4, label="the trained row's own direction" if s == 0 else None)
            g = iv["direction_at_fitted_norm"]
            axs[1, 1].plot([d["cos_to_fit"] for d in g], [d["c0_acc_mean"] for d in g], color=SLOT[0], lw=1.6,
                           marker=MARK[s], ms=4, label=f"seed {s} (mean of 10)")
            axs[1, 1].fill_between([d["cos_to_fit"] for d in g], [d["c0_acc_min"] for d in g],
                                   [d["c0_acc_max"] for d in g], color=SLOT[0], alpha=0.12, lw=0)
        axs[1, 0].set(xscale="log", xlim=(0.04, 10), xlabel="row norm / mean norm of the other rows (log)",
                      ylabel="accuracy on the c₀ pairs",
                      title="Magnitude: structured vs unstructured row")
        axs[1, 1].set(xlabel="cosine to the Fourier fit (norm fixed at the fit's)", ylabel="accuracy on the c₀ pairs",
                      title="Direction: how close to the fit is enough")
        axs[1, 0].legend(loc="center left")
        axs[1, 1].legend(loc="upper left")
        for ax in axs.flat:
            _style(ax)
        fig.text(0.01, 0.005, "Markers ○ □ △ = seeds 0, 1, 2. Top: new tracked runs (checkpoints every 500 updates; "
                 "fit uses the final model's key frequencies, so retrospective; the weight-decay-0 runs did not\n"
                 "generalize within 20,000 updates and have no key frequencies, so they are not shown). Bottom: the "
                 "November runs, frozen, with only row c₀ replaced; shaded = min-max over 10 random directions.",
                 fontsize=7, color=INK2)
        fig.tight_layout(rect=(0, 0.035, 1, 1))
        _save(fig, fig_dir / "controls_answer_row.png")
        plt.close(fig)

    n = R("nowrap")
    if n:
        order = ["original (3,830 pairs)", "class-weighted loss (same 3,830 pairs)", "at most 41 per label",
                 "at most 1 per label", "113 uniform pairs"]
        short = ["original\n3,830", "class-\nweighted\n3,830", "≤41 per\nlabel\n3,813", "1 per\nlabel\n113",
                 "uniform\n113"]
        panels = [("test_id_acc", "accuracy on held-out a + b < 113 pairs"),
                  (("nowrap", "ood_pred_is_top"), "wraparound pairs answered 112"),
                  ("ood_acc", "accuracy on wraparound pairs")]
        fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
        for ax, (key, title) in zip(axs, panels):
            for r in n["rows"]:
                v = r[key[0]][key[1]] if isinstance(key, tuple) else r[key]
                i = order.index(r["condition"])
                s = r["model_seed"]
                ax.scatter(i + (s - 1) * 0.12, v, color=SLOT[0], marker=MARK[s], s=36, zorder=3,
                           edgecolor="white", linewidth=0.8, label=f"seed {s}" if i == 0 else None)
            ax.set_xticks(range(len(order)), short, fontsize=7.5)
            ax.set(ylim=(-0.04, 1.04), title=title)
            _style(ax)
        axs[0].legend(loc="lower left")
        fig.tight_layout()
        _save(fig, fig_dir / "controls_nowrap.png")
        plt.close(fig)

    e = R("escale")
    if e:
        import json as _j
        scales = sorted({r["embed_scale"] for r in e["rows"]})
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
        for r in e["rows"]:
            m = _j.loads((Path("runs") / r["run"] / "metrics.json").read_text())
            i = scales.index(r["embed_scale"])
            axs[0].plot(m["step"], m["test_acc"], color=SEQ[i], lw=1.4,
                        label=f"×{r['embed_scale']:g}" if r["seed"] == 0 else None)
        axs[0].set(xlabel="optimizer updates", ylabel="test accuracy", title="Test accuracy, 3 seeds per scale")
        axs[0].legend(title="token embedding", loc="lower right")
        steps = max(r["steps"] for r in e["rows"])
        for r in e["rows"]:
            v = r["test_99_updates"]
            i = scales.index(r["embed_scale"])
            axs[1].scatter(i + (r["seed"] - 1) * 0.12, v if v is not None else steps * 1.05, s=40, zorder=3,
                           marker=MARK[r["seed"]], color=SEQ[i] if v is not None else "white",
                           edgecolor=SEQ[i], linewidth=1.2)
        axs[1].axhline(steps, color=INK2, lw=0.8, ls=":")
        axs[1].text(len(scales) - 0.5, steps * 1.05, f"not reached by {steps:,}", ha="right", va="bottom",
                    fontsize=7, color=INK2)
        axs[1].set_xticks(range(len(scales)), [f"×{s:g}" for s in scales])
        axs[1].set(xlabel="token-embedding scale at init (everything else paper init)",
                   ylabel="updates until test accuracy ≥ 99%", title="Time to generalize (○ □ △ = seeds 0-2)",
                   ylim=(0, steps * 1.15))
        for ax in axs:
            _style(ax)
        fig.tight_layout()
        _save(fig, fig_dir / "controls_embed_scale.png")
        plt.close(fig)

    sd = R("seeds")
    if sd:
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
        for ax, split, title in zip(axs, ("triangle", "holdout_a"),
                                    ("only a ≤ b: accuracy on a > b", "20 numbers never first: accuracy on them")):
            for r in sd["rows"]:
                if r["split"] != split:
                    continue
                m, d = r["model_seed"], r["data_seed"]
                groups = []
                if d == 0:
                    groups.append((0, m, "data seed 0, model seed varies"))
                if m == 0:
                    groups.append((1, d, "model seed 0, data seed varies"))
                if m == d and m > 0:
                    groups.append((2, m, "both vary (original runs)"))
                for gx, s, lab in groups:
                    ax.scatter(gx + (s - 1) * 0.12, r["ood_acc"], color=SLOT[gx], marker=MARK[s], s=40, zorder=3,
                               edgecolor="white", linewidth=0.8)
            ax.set_xticks([0, 1, 2], ["data fixed (d0)\nmodel seed 0/1/2", "model fixed (m0)\ndata seed 0/1/2",
                                      "seed 1, 2 for both\n(original runs)"], fontsize=7.5)
            ax.set(title=title, ylim=(-0.04, 1.04))
            _style(ax)
        axs[0].set_ylabel("accuracy on the held-out kind")
        fig.text(0.01, -0.02, "Markers ○ □ △ = the varied seed 0, 1, 2; seed (0, 0) is the same run in both of the "
                 "first two groups.", fontsize=7, color=INK2)
        fig.tight_layout()
        _save(fig, fig_dir / "controls_seeds.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
