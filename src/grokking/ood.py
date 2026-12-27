"""Structured-holdout analysis: what does a model trained without a whole kind of pair do on that kind?

    python -m grokking.ood --manifest experiments/legacy_structured.json [--at-updates 20001]

Runs are listed in a manifest and grouped by the split recorded in each run's config. A run listed but
missing is an error (or, with --allow-missing, reported and shown as a smaller n in every figure).

Besides accuracy, every run gets mechanism-level measurements, so that an accuracy number is never the
only evidence for a claim:
  * phase coherence per key frequency: for a clock-like readout the logits satisfy
    sum_c L_c e^{i w c} ~ e^{i w (a+b)}. We report mean cos(phase error) (1 = exact, ~0 = unrelated).
  * holdout_answer: the never-seen answer's readout row over training against pure weight decay, the
    cross-entropy gradient it receives, readout-row reconstruction and its controls.
  * nowrap: class-frequency baseline, agreement with min(a+b, p-1), accuracy by region, embedding geometry.
  * triangle: error offsets, accuracy vs |a-b|, a nearest-training-pair ("table lookup") baseline.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F_nn

from grokking.data import all_pairs, build_split, label_counts
from grokking.experiments import run_names
from grokking.fourier import energy_per_frequency, fourier_basis, key_frequencies
from grokking.model import batched_parts
from grokking.runs import Run, open_run

ORDER = ["random", "triangle", "holdout_a", "nowrap", "holdout_answer"]
NICE = {"random": "random 30%\n(normal)", "triangle": "only a ≤ b\n(test a > b)",
        "holdout_a": "some numbers never\nin 1st slot", "nowrap": "only a+b < p\n(test wraparound)",
        "holdout_answer": "one answer c₀\nnever a label"}


# ---------------- generic helpers ----------------

def acc(logits, y):
    return (logits.argmax(-1) == y).double().mean().item() if len(y) else None


def first_reach(updates, values, thresh=0.99):
    for u, v in zip(updates, values):
        if v is not None and v >= thresh:
            return u
    return None


def metric_updates(run: Run, h: dict) -> dict:
    """Optimizer-update count for each logged value. Legacy runs: train metrics at step s were computed
    before update s+1, test/OOD metrics after it."""
    off = 1 if run.legacy else 0
    return {"train": list(h["step"]), "eval": [s + off for s in h["step"]]}


def phase_coherence(logits: torch.Tensor, x: torch.Tensor, p: int, freqs, exclude=None) -> dict:
    """Mean cos(angle(sum_c L_c e^{i w c}) - w (a+b)) per frequency, over the given pairs."""
    if len(x) == 0:
        return {}
    c = torch.arange(p, dtype=torch.float64)
    L = logits.double() - logits.double().mean(-1, keepdim=True)
    if exclude is not None:
        L[:, exclude] = 0.0
    s = (x[:, 0] + x[:, 1]).double()
    out = {}
    for k in freqs:
        w = 2 * math.pi * k / p
        z = torch.complex(L @ torch.cos(w * c), L @ torch.sin(w * c))
        err = torch.angle(z) - w * s
        out[str(k)] = float(torch.cos(err).mean())
    return out


def fourier_design(p: int, freqs) -> torch.Tensor:
    c = torch.arange(p, dtype=torch.float64)
    cols = [torch.ones(p, dtype=torch.float64)]
    for k in freqs:
        cols += [torch.cos(2 * math.pi * k * c / p), torch.sin(2 * math.pi * k * c / p)]
    return torch.stack(cols, 1)


def rebuild_row(W: torch.Tensor, target: int, freqs, unknown) -> torch.Tensor:
    """Least-squares fit of every column of W [p, d] as constant + cos/sin of `freqs` over the known
    answers (all rows except `unknown`), evaluated at `target`."""
    p = W.shape[0]
    B = fourier_design(p, freqs)
    known = torch.ones(p, dtype=torch.bool)
    known[list(unknown)] = False
    coef = torch.linalg.lstsq(B[known], W.double()[known]).solution
    return (B @ coef)[target]


def logits_with_row(parts: dict, W_U: torch.Tensor, row_idx: int, row: torch.Tensor) -> torch.Tensor:
    W = W_U.clone().double()
    W[row_idx] = row.double()
    return parts["resid_final"].double() @ W.T


def final_residual(model, x):
    parts = batched_parts(model, x, keys=("resid_mid", "mlp_out", "logits"))
    return {"resid_final": parts["resid_mid"] + parts["mlp_out"], "logits": parts["logits"]}


# ---------------- per-split analyses ----------------

def analyse_holdout_answer(run: Run, model, split, key, trials=10, seed=0) -> dict:
    p, c0 = run.cfg.p, split["info"]["held_out_answer"]
    x_all, y_all = all_pairs(p)
    parts = final_residual(model, x_all)
    W = model.unembed.weight.detach()
    ood_idx, te_idx, tr_idx = (split["idx"][k] for k in ("ood", "test_id", "train"))
    y_ood = y_all[ood_idx]
    L = parts["logits"].double()
    norms = W.norm(dim=1)
    others = torch.arange(p) != c0
    r = {"c0": c0, "row_norm": float(norms[c0]), "other_rows_mean_norm": float(norms[others].mean()),
         "row_norm_ratio": float(norms[c0] / norms[others].mean())}
    lo = L[ood_idx]
    r["ood_c0_rank_median"] = float((lo > lo[:, c0:c0 + 1]).sum(1).double().median())
    r["ood_pred_offsets"] = ((lo.argmax(-1) - y_ood) % p).tolist()
    r["ood_phase_coherence_excl_c0"] = phase_coherence(L[ood_idx], x_all[ood_idx], p, key, exclude=c0)
    r["test_phase_coherence"] = phase_coherence(L[te_idx], x_all[te_idx], p, key)

    def scores(row):
        Lr = logits_with_row(parts, W, c0, row)
        return {"ood_acc": acc(Lr[ood_idx], y_ood), "test_id_acc": acc(Lr[te_idx], y_all[te_idx]),
                "train_acc": acc(Lr[tr_idx], y_all[tr_idx])}

    fitted = rebuild_row(W, c0, key, [c0])
    B = fourier_design(p, key)
    coef = torch.linalg.lstsq(B[others], W.double()[others]).solution
    fit = B @ coef
    r["repair_fit_r2"] = float(1 - (W.double()[others] - fit[others]).pow(2).sum()
                               / (W.double()[others] - W.double()[others].mean(0)).pow(2).sum())
    r["repair_row_norm_ratio"] = float(fitted.norm() / norms[others].mean())
    r["repair_key"] = scores(fitted)
    key_u = key_frequencies(energy_per_frequency(W, *_basis(p)))
    r["repair_unembed_key_freqs"] = key_u
    r["repair_unembed_key"] = scores(rebuild_row(W, c0, key_u, [c0])) if key_u else None
    # controls
    r["control_neighbor_average"] = scores((W[(c0 - 1) % p] + W[(c0 + 1) % p]) / 2)
    gen = torch.Generator().manual_seed(seed)
    rand_rows = []
    for _ in range(trials):
        v = torch.randn(W.shape[1], generator=gen, dtype=torch.float64)
        rand_rows.append(scores(v / v.norm() * norms[others].mean()))
    r["control_random_row_norm_matched"] = {"ood_acc_max": max(s["ood_acc"] for s in rand_rows),
                                            "test_id_acc_min": min(s["test_id_acc"] for s in rand_rows)}
    K = p // 2
    non_key = [k for k in range(1, K + 1) if k not in key]
    rng = random.Random(seed)
    rf = []
    for _ in range(trials):
        fs = sorted(rng.sample(non_key, min(len(key), len(non_key))))
        rf.append({"freqs": fs, **scores(rebuild_row(W, c0, fs, [c0]))})
    r["control_random_freqs"] = {"trials": rf, "ood_acc_max": max(t["ood_acc"] for t in rf),
                                 "ood_acc_mean": sum(t["ood_acc"] for t in rf) / len(rf)}
    # leave-one-out validation on answers whose true row is known
    loo = []
    for c in rng.sample([i for i in range(p) if i != c0], min(20, p - 1)):
        row = rebuild_row(W, c, key, [c, c0])
        Lr = logits_with_row(parts, W, c, row)
        sel = y_all == c
        loo.append({"c": c, "cos_to_true_row": float(F_nn.cosine_similarity(row, W[c].double(), dim=0)),
                    "acc_on_its_pairs": acc(Lr[sel], y_all[sel]), "acc_all": acc(Lr, y_all)})
    r["leave_one_out"] = {"rows": loo, "acc_on_its_pairs_min": min(t["acc_on_its_pairs"] for t in loo),
                          "cos_min": min(t["cos_to_true_row"] for t in loo),
                          "cos_mean": sum(t["cos_to_true_row"] for t in loo) / len(loo)}
    # the row over training vs pure decoupled weight decay, and the CE gradient it receives
    r["row_over_training"] = answer_row_history(run, split, c0)
    return r


def _basis(p):
    F, _, fr = fourier_basis(p)
    return F, fr


def answer_row_history(run: Run, split, c0) -> dict:
    """Per checkpoint: ||W_U[c0]||, the norm predicted by weight decay alone starting from the first
    checkpoint, cosine to the first checkpoint's row, and ||dL/dW_U[c0]|| (cross-entropy only)."""
    cfg = run.cfg
    x_tr, y_tr = split["train"]
    ck = run.checkpoints()
    first = run.load(ck[0]).unembed.weight[c0].detach().double()

    def lr_at(u):                      # lr used by update number u (1-based)
        return cfg.lr * min(u / max(cfg.warmup_steps, 1), 1.0)

    h = {k: [] for k in ("updates", "row_norm", "pure_decay_norm", "cos_to_first", "ce_grad_norm",
                         "p_c0_train_mean", "other_rows_mean_norm")}
    for c in ck:
        m = run.load(c)
        m.zero_grad()
        logits = m(x_tr).double()
        F_nn.cross_entropy(logits, y_tr).backward()
        W = m.unembed.weight
        row = W[c0].detach().double()
        decay = 1.0
        for u in range(ck[0].updates + 1, c.updates + 1):
            decay *= 1 - lr_at(u) * cfg.wd
        h["updates"].append(c.updates)
        h["row_norm"].append(float(row.norm()))
        h["pure_decay_norm"].append(float(first.norm()) * decay)
        h["cos_to_first"].append(float(F_nn.cosine_similarity(row, first, dim=0)))
        h["ce_grad_norm"].append(float(W.grad[c0].norm()))
        h["p_c0_train_mean"].append(float(logits.detach().softmax(-1)[:, c0].mean()))
        h["other_rows_mean_norm"].append(float(torch.cat([W[:c0], W[c0 + 1:]]).detach().norm(dim=1).mean()))
    return h


def embedding_geometry(W_E: torch.Tensor) -> dict:
    """Is the number embedding a line or a loop? PCA of the p number tokens."""
    p = W_E.shape[0]
    X = W_E.double() - W_E.double().mean(0)
    U, S, _ = torch.linalg.svd(X, full_matrices=False)
    var = S.pow(2) / S.pow(2).sum()
    pc1 = U[:, 0] * S[0]
    ranks = lambda t: t.argsort().argsort().double()
    rho = torch.corrcoef(torch.stack([ranks(pc1), torch.arange(p, dtype=torch.float64)]))[0, 1]
    D = torch.cdist(W_E.double(), W_E.double())
    adj = torch.stack([D[i, i + 1] for i in range(p - 1)]).mean()
    return {"pc_var_share": var[:4].tolist(), "spearman_pc1_vs_token": float(rho.abs()),
            "endpoint_dist_over_max": float(D[0, p - 1] / D.max()),
            "endpoint_dist_over_mean_adjacent": float(D[0, p - 1] / adj)}


def analyse_nowrap(run: Run, model, split, L_all) -> dict:
    p = run.cfg.p
    x, y = all_pairs(p)
    s = x[:, 0] + x[:, 1]
    pred = L_all.argmax(-1)
    ood, te = split["idx"]["ood"], split["idx"]["test_id"]
    counts = label_counts(split["train"][1], p)
    mode = int(counts.argmax())
    sat = torch.clamp(s, max=p - 1)
    r = {"ood_pred_is_top": float((pred[ood] == p - 1).double().mean()),
         "ood_pred_ge_100": float((pred[ood] >= 100).double().mean()) if p == 113 else None,
         "ood_pred_eq_saturating": float((pred[ood] == sat[ood]).double().mean()),
         "test_id_pred_eq_saturating": float((pred[te] == sat[te]).double().mean()),
         "train_label_mode": mode, "train_label_count_corr_with_label": float(torch.corrcoef(
             torch.stack([torch.arange(p).double(), counts.double()]))[0, 1]),
         "baseline_mode_ood_pred_is_top": 1.0 if mode == p - 1 else 0.0,
         "baseline_mode_test_id_acc": float((y[te] == mode).double().mean()),
         "input_independent_logit_argmax": int(L_all.double().mean(0).argmax())}
    # does the OOD prediction still depend on the input?
    lo = L_all[ood].double()
    probs = lo.softmax(-1)
    exp_ans = probs @ torch.arange(p, dtype=torch.float64)
    r["ood_corr_expected_answer_vs_sum"] = float(torch.corrcoef(torch.stack([exp_ans, s[ood].double()]))[0, 1])
    r["ood_top_margin_corr_vs_sum"] = float(torch.corrcoef(torch.stack(
        [lo[:, p - 1] - lo[:, :p - 1].max(1).values, s[ood].double()]))[0, 1])
    # accuracy by region of the in-pool test pairs (sum bins) and by training count of the label
    bins = [(0, 20), (20, 50), (50, 90), (90, 105), (105, p)]
    r["test_id_acc_by_sum"] = {f"{lo_}-{hi - 1}": acc(L_all[te][(s[te] >= lo_) & (s[te] < hi)],
                                                     y[te][(s[te] >= lo_) & (s[te] < hi)]) for lo_, hi in bins}
    r["test_id_mean_abs_error"] = float((pred[te] - y[te]).abs().double().mean())
    r["embedding_geometry"] = embedding_geometry(model.embed.weight[:p].detach())
    return r


def analyse_triangle(run: Run, model, split, L_all) -> dict:
    p = run.cfg.p
    x, y = all_pairs(p)
    pred = L_all.argmax(-1)
    ood = split["idx"]["ood"]
    off = ((pred[ood] - y[ood]) % p)
    wrong = off != 0
    vals, cnts = torch.unique(off[wrong], return_counts=True)
    top = cnts.argsort(descending=True)[:5]
    gap = (x[ood, 0] - x[ood, 1]).double()
    swapped = x[ood, 1] * p + x[ood, 0]            # (b, a): a pair inside the training pool
    r = {"swap_agreement": float((pred[ood] == pred[swapped]).double().mean()),
         "wrong_offset_top5": [[int(vals[i]), int(cnts[i])] for i in top],
         "wrong_offset_top5_share": float(cnts[top].sum() / max(int(wrong.sum()), 1)),
         "mean_gap_correct": float(gap[~wrong].mean()) if (~wrong).any() else None,
         "mean_gap_wrong": float(gap[wrong].mean()) if wrong.any() else None,
         "ood_acc_by_gap": {f"{lo}-{hi - 1}": acc(L_all[ood][(gap >= lo) & (gap < hi)],
                                                  y[ood][(gap >= lo) & (gap < hi)])
                            for lo, hi in [(1, 10), (10, 25), (25, 50), (50, 80), (80, p)]}}
    # table-lookup baseline: answer of the nearest training pair (Euclidean in (a, b)), ties -> first
    tr = split["train"][0][:, :2].double()
    d = torch.cdist(x[ood, :2].double(), tr)
    nn_label = split["train"][1][d.argmin(1)]
    r["nearest_train_baseline_acc"] = float((nn_label == y[ood]).double().mean())
    r["model_agrees_with_nearest_train"] = float((nn_label == pred[ood]).double().mean())
    return r


def analyse_run(run: Run, at_updates: int | None, trials: int) -> dict:
    p = run.cfg.p
    ckpt = run.checkpoint_at(at_updates) if at_updates is not None else run.final()
    model = run.load(ckpt)
    split = build_split(run.cfg)
    x, y = all_pairs(p)
    L_all = batched_parts(model, x)["logits"]
    h = run.metrics()
    mu = metric_updates(run, h)
    F, _, fr = fourier_basis(p)
    eE = energy_per_frequency(model.embed.weight[:p].detach(), F, fr)
    key = key_frequencies(eE)
    r = {"run": run.name, "split": run.cfg.split, "model_seed": run.cfg.model_seed, "data_seed": run.cfg.data_seed,
         "updates": ckpt.updates, "info": split["info"],
         "n_train": len(split["idx"]["train"]), "n_test_id": len(split["idx"]["test_id"]),
         "n_ood": len(split["idx"]["ood"])}
    for k in ("train", "test_id", "ood"):
        idx = split["idx"][k]
        r[f"{k}_acc"] = acc(L_all[idx], y[idx]) if len(idx) else None
    r["all_pairs_acc"] = acc(L_all, y)
    r["train_99_updates"] = first_reach(mu["train"], h["train_acc"])
    r["test_99_updates"] = first_reach(mu["eval"], h["test_acc"])
    r["ood_99_updates"] = first_reach(mu["eval"], h["ood_acc"]) if any(v is not None for v in h.get("ood_acc", [])) else None
    r["key_freqs"], r["key_share"] = key, float(eE[key].sum()) if key else 0.0
    r["energy_embed"] = eE.tolist()
    r["phase_coherence_test_id"] = phase_coherence(L_all[split["idx"]["test_id"]], x[split["idx"]["test_id"]], p, key)
    if len(split["idx"]["ood"]) and run.cfg.split != "holdout_answer":
        r["phase_coherence_ood"] = phase_coherence(L_all[split["idx"]["ood"]], x[split["idx"]["ood"]], p, key)
    if run.cfg.split == "holdout_answer":
        r["holdout_answer"] = analyse_holdout_answer(run, model, split, key, trials)
    elif run.cfg.split == "nowrap":
        r["nowrap"] = analyse_nowrap(run, model, split, L_all)
    elif run.cfg.split == "triangle":
        r["triangle"] = analyse_triangle(run, model, split, L_all)
    elif run.cfg.split == "random":
        r["embedding_geometry"] = embedding_geometry(model.embed.weight[:p].detach())
    return r


# ---------------- figures ----------------

def figures(rows: list[dict], runs: dict, fig_dir: Path, n_missing: int = 0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    splits = [s for s in ORDER if any(r["split"] == s for r in rows)]
    p = next(iter(runs.values())).cfg.p
    meta = {"Software": None}

    # 1. accuracy summary (dots = runs; n shown under each label)
    fig, ax = plt.subplots(figsize=(12, 5.6))
    labels = []
    for i, split in enumerate(splits):
        rs = [r for r in rows if r["split"] == split]
        labels.append(NICE[split] + f"\n(n = {len(rs)} seeds)")
        series = [("test_id_acc", "tab:blue", "held-out pairs of the trained kind"),
                  ("ood_acc", "tab:red", "the held-out kind (never in training)")]
        for j, (k, col, lab) in enumerate(series):
            vals = [r[k] for r in rs if r[k] is not None]
            if not vals:
                continue
            xpos = i + (j - 0.5) * 0.3
            ax.bar(xpos, sum(vals) / len(vals), 0.28, color=col, alpha=0.75, label=lab if i == len(splits) - 1 else None)
            ax.scatter([xpos] * len(vals), vals, color="black", s=12, zorder=3)
            ax.text(xpos, sum(vals) / len(vals) + 0.03, f"{sum(vals) / len(vals):.0%}", ha="center", fontsize=8)
        if split == "holdout_answer":
            vals = [r["holdout_answer"]["repair_key"]["ood_acc"] for r in rs]
            xpos = i + 0.75
            ax.bar(xpos, sum(vals) / len(vals), 0.28, color="gold", edgecolor="black",
                   label="held-out answer after rebuilding its readout row from a Fourier fit (no new data)")
            ax.scatter([xpos] * len(vals), vals, color="black", s=12, zorder=3)
            ax.text(xpos, sum(vals) / len(vals) + 0.03, f"{sum(vals) / len(vals):.0%}", ha="center", fontsize=8)
    ax.axhline(1 / p, color="gray", ls=":", lw=1)
    ax.set_xticks(range(len(splits)), labels, fontsize=8.5)
    steps = sorted({r["updates"] for r in rows})
    ax.set(ylabel=f"accuracy after {', '.join(f'{s:,}' for s in steps)} updates", ylim=(0, 1.15),
           title="Structured holdouts: accuracy on the trained kind vs the held-out kind (dots = seeds)"
           + (f"\nWARNING: {n_missing} run(s) listed in the manifest are missing" if n_missing else ""))
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False)
    ax.set_xlim(-0.6, len(splits) - 0.0)
    fig.tight_layout()
    fig.savefig(fig_dir / "ood_summary.png", dpi=150, bbox_inches="tight", metadata=meta)
    plt.close(fig)

    # 2. curves
    struct = [s for s in splits if s != "random"]
    if struct:
        fig, axes = plt.subplots(1, len(struct), figsize=(4.3 * len(struct), 3.8), sharey=True, squeeze=False)
        for ax, split in zip(axes[0], struct):
            for r in [r for r in rows if r["split"] == split]:
                run = runs[r["run"]]
                h = run.metrics()
                mu = metric_updates(run, h)
                ln, = ax.plot(mu["eval"], h["test_acc"], lw=1.2, label=f"seed {r['model_seed']}: trained kind")
                ax.plot(mu["eval"], [v if v is not None else float("nan") for v in h["ood_acc"]], lw=1.2, ls="--",
                        color=ln.get_color(), label=f"seed {r['model_seed']}: held-out kind")
            ax.set(title=NICE[split].replace("\n", " "), xlabel="optimizer updates")
            ax.grid(alpha=0.3)
        axes[0][0].set_ylabel("accuracy")
        axes[0][0].legend(fontsize=7)
        fig.suptitle("Solid = held-out pairs of the trained kind; dashed = the held-out kind", y=1.0)
        fig.tight_layout()
        fig.savefig(fig_dir / "ood_curves.png", dpi=150, metadata=meta)
        plt.close(fig)

    # 3. answer maps for one seed of each split (the lowest model seed present)
    x, y = all_pairs(p)
    truth = y.reshape(p, p)
    panels = [(f"truth: (a + b) mod {p}", truth, None)]
    for split in ("random", "nowrap", "triangle"):
        rs = sorted([r for r in rows if r["split"] == split], key=lambda r: r["model_seed"])
        if rs:
            run = runs[rs[0]["run"]]
            m = run.load(run.checkpoint_at(rs[0]["updates"]) if rs[0]["updates"] != run.final().updates else None)
            img = batched_parts(m, x)["logits"].argmax(-1).reshape(p, p)
            panels.append((f"{split} (seed {rs[0]['model_seed']})\n{(img == truth).double().mean():.0%} correct "
                           f"over all pairs", img, split))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.3), squeeze=False)
    for ax, (title, img, split) in zip(axes[0], panels):
        ax.imshow(img.numpy(), cmap="twilight", origin="lower", vmin=0, vmax=p - 1)
        if split == "nowrap":
            ax.plot([0, p - 1], [p - 1, 0], color="white", lw=1, ls="--")
        if split == "triangle":
            ax.plot([0, p - 1], [0, p - 1], color="white", lw=1, ls="--")
        ax.set(title=title, xlabel="b", ylabel="a")
        ax.title.set_fontsize(9)
    fig.suptitle("Predicted answer for every (a, b) (cyclic colour map); dashed = edge of the training pool", y=1.0)
    fig.tight_layout()
    fig.savefig(fig_dir / "ood_answer_maps.png", dpi=150, metadata=meta)
    plt.close(fig)

    # 4. never-seen answer row over training vs pure weight decay
    ha = [r for r in rows if r["split"] == "holdout_answer"]
    if ha:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        for r in ha:
            t = r["holdout_answer"]["row_over_training"]
            ln, = axes[0].plot(t["updates"], t["row_norm"], label=f"seed {r['model_seed']}: ‖W_U[c₀]‖")
            axes[0].plot(t["updates"], t["pure_decay_norm"], ls=":", color=ln.get_color(),
                         label=f"seed {r['model_seed']}: weight decay alone")
            axes[1].plot(t["updates"], t["ce_grad_norm"], color=ln.get_color(), label=f"seed {r['model_seed']}")
        axes[0].set(yscale="log", xlabel="optimizer updates", ylabel="row norm",
                    title="Never-seen answer's readout row vs pure decay\n(decay curve starts at the first checkpoint)")
        axes[1].set(yscale="log", xlabel="optimizer updates", ylabel="‖∂ loss / ∂ W_U[c₀]‖",
                    title="Cross-entropy gradient on that row (train set)")
        for a_ in axes:
            a_.grid(alpha=0.3)
            a_.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(fig_dir / "ood_answer_row.png", dpi=150, metadata=meta)
        plt.close(fig)


def main(argv=None):
    from grokking.results import save_result
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="experiments/legacy_structured.json")
    ap.add_argument("--root", default="runs")
    ap.add_argument("--at-updates", type=int, default=None,
                    help="analyse the checkpoint after exactly this many updates in every run (default: final)")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--out", default=None, help="result JSON (default results/<manifest name>/ood.json)")
    ap.add_argument("--figures", default="figures")
    a = ap.parse_args(argv)
    if a.trials < 1 or (a.at_updates is not None and a.at_updates < 0):
        ap.error("--trials must be >= 1 and --at-updates >= 0")
    man = json.loads(Path(a.manifest).read_text())
    runs, missing = {}, []
    for name in run_names(man):
        try:
            runs[name] = open_run(Path(a.root) / name)
        except (FileNotFoundError, RuntimeError) as e:
            missing.append({"run": name, "error": str(e)})
    if missing and not a.allow_missing:
        raise SystemExit("missing or incomplete runs (use --allow-missing to continue):\n"
                         + "\n".join(f"  {m['run']}: {m['error']}" for m in missing))
    if not runs:
        raise SystemExit("no runs to analyse")
    ps = {r.cfg.p for r in runs.values()}
    if len(ps) != 1:
        raise SystemExit(f"runs use different moduli {ps}")
    rows = []
    for name, run in runs.items():
        r = analyse_run(run, a.at_updates, a.trials)
        rows.append(r)
        short = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                 if k in ("run", "split", "model_seed", "updates", "train_acc", "test_id_acc", "ood_acc", "key_freqs",
                          "test_99_updates")}
        print(short, flush=True)
    out = Path(a.out) if a.out else Path("results") / man["name"] / "ood.json"
    save_result(out, {"manifest": man, "at_updates": a.at_updates, "missing": missing, "rows": rows},
                runs=list(runs.values()))
    figures(rows, runs, Path(a.figures), len(missing))
    print("saved", out)


if __name__ == "__main__":
    main()
