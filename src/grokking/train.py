"""Train the transformer on modular addition, logging everything needed to see grokking.

    python -m grokking.train --run main --steps 40000

Step accounting: "step s" always means the model after exactly s optimizer updates. Step 0 is the
untrained model. Train / test / OOD metrics, the weight norm and the checkpoint logged at step s all
come from that same state. Exactly --steps updates are applied, and the final state is always logged
and saved even if --steps is not a multiple of --log-every / --ckpt-every.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from grokking.config import SPLITS, RunConfig, provenance, save_config, write_json_atomic
from grokking.data import build_split, check_split, class_balanced_weights
from grokking.model import Transformer, param_group_norms
from grokking.runs import save_checkpoint


def loss_and_acc(model, x, y, weight=None):
    """Cross-entropy and accuracy. The loss is computed in float64 on CPU: float32 log_softmax rounding
    produces loss spikes once the loss is ~1e-7 (Nanda et al. use float64 for the same reason)."""
    logits = model(x)
    if logits.device.type == "cpu":
        logits = logits.double()
        weight = weight.double() if weight is not None else None
    elif weight is not None:
        weight = weight.float()
    loss = F.cross_entropy(logits, y, weight=weight)
    acc = (logits.argmax(dim=-1) == y).float().mean()
    return loss, acc


def build_model(cfg: RunConfig) -> Transformer:
    torch.manual_seed(cfg.model_seed)
    model = Transformer.from_config(cfg)          # PyTorch default init is drawn here
    if cfg.init == "paper":
        model.init_like_paper()
    if cfg.embed_scale != 1.0:
        with torch.no_grad():
            model.embed.weight.mul_(cfg.embed_scale)   # token embedding only; every other tensor unchanged
    return model


def prepare_run_dir(root: Path, cfg: RunConfig, overwrite: bool) -> Path:
    out = root / cfg.run
    if out.exists() and any(out.iterdir()):
        looks_like_run = (out / "config.json").exists() or (out / "metrics.json").exists()
        if not overwrite:
            raise FileExistsError(f"{out} already exists. Pass --overwrite to delete it and start fresh, "
                                  f"or pick another --run name. Runs are never merged.")
        if not looks_like_run:
            raise FileExistsError(f"{out} exists but does not look like a run directory; not deleting it")
        shutil.rmtree(out)
    (out / "ckpts").mkdir(parents=True, exist_ok=True)
    return out


class AnswerRowTracker:
    """For holdout_answer runs: per logged step, track the never-seen answer's readout row W_U[c0]."""

    def __init__(self, c0: int, init_row: torch.Tensor):
        self.c0 = c0
        self.init_norm = float(init_row.norm())
        self.decay_only = 1.0                        # prod_t (1 - lr_t * wd): pure decoupled weight decay
        self.hist = {k: [] for k in ("step", "row_norm", "row_norm_pure_decay", "row_cos_init", "other_rows_mean_norm",
                                     "ce_grad_norm", "adam_update_norm", "decay_update_norm",
                                     "ood_c0_logit_mean", "ood_c0_rank_median", "ood_max_logit_mean")}
        self.init_row = init_row.clone()
        self.last = {}

    def record_update(self, grad_row, row_before, row_after, lr, wd):
        decay = lr * wd * row_before
        adam = (row_before - decay) - row_after if wd else row_before - row_after
        self.last = {"ce_grad_norm": float(grad_row.norm()), "adam_update_norm": float(adam.norm()),
                     "decay_update_norm": float(decay.norm())}
        self.decay_only *= (1 - lr * wd)

    @torch.no_grad()
    def log(self, step, model, ood_x):
        W = model.unembed.weight
        row = W[self.c0]
        others = torch.cat([W[:self.c0], W[self.c0 + 1:]])
        logits = model(ood_x).double()
        c0_logit = logits[:, self.c0]
        rank = (logits > c0_logit.unsqueeze(1)).sum(1).double()
        vals = {"step": step, "row_norm": float(row.norm()), "row_norm_pure_decay": self.init_norm * self.decay_only,
                "row_cos_init": float(F.cosine_similarity(row, self.init_row, dim=0)),
                "other_rows_mean_norm": float(others.norm(dim=1).mean()),
                "ce_grad_norm": self.last.get("ce_grad_norm"), "adam_update_norm": self.last.get("adam_update_norm"),
                "decay_update_norm": self.last.get("decay_update_norm"),
                "ood_c0_logit_mean": float(c0_logit.mean()), "ood_c0_rank_median": float(rank.median()),
                "ood_max_logit_mean": float(logits.max(1).values.mean())}
        for k, v in vals.items():
            self.hist[k].append(v)


def train(cfg: RunConfig, root: Path = Path("runs"), overwrite: bool = False, threads: int = 0,
          quiet: bool = False) -> Path:
    cfg.validate()
    if threads:
        torch.set_num_threads(threads)
    dev = torch.device(cfg.device)

    split = build_split(cfg)
    check_split(split, cfg.p, cfg.split)
    train_x, train_y = (t.to(dev) for t in split["train"])
    test_x, test_y = (t.to(dev) for t in split["test_id"])
    ood_x, ood_y = (t.to(dev) for t in split["ood"])
    weight = class_balanced_weights(split["train"][1], cfg.p).to(dev) if cfg.class_balanced else None

    model = build_model(cfg).to(dev)
    init_norms = param_group_norms(model)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd, betas=cfg.betas)
    warm = max(cfg.warmup_steps, 1)
    # Linear warm-up: update u (0-based) uses lr * min((u + 1) / warmup, 1).
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda u: min((u + 1) / warm, 1.0))

    out = prepare_run_dir(root, cfg, overwrite)
    meta = {"status": "running", "split_info": split["info"],
            "n_train": len(train_y), "n_test_id": len(test_y), "n_ood": len(ood_y),
            "init_param_norms": init_norms, "provenance": provenance(), "argv": sys.argv[1:],
            "step_semantics": "step s = model after exactly s optimizer updates; step 0 = untrained"}
    save_config(out, cfg, meta)

    c0 = split["info"].get("held_out_answer")
    tracker = AnswerRowTracker(c0, model.unembed.weight[c0].detach()) if c0 is not None else None

    keys = ["step", "train_loss", "train_acc", "test_loss", "test_acc", "ood_loss", "ood_acc", "weight_norm"]
    history = {k: [] for k in keys}
    if cfg.class_balanced:
        history["train_loss_weighted"] = []
    start = time.time()

    def evaluate(step):
        model.eval()
        with torch.no_grad():
            tl, ta = loss_and_acc(model, train_x, train_y)
            vl, va = loss_and_acc(model, test_x, test_y)
            ol, oa = loss_and_acc(model, ood_x, ood_y) if len(ood_y) else (None, None)
            norm = torch.sqrt(sum((q.double() ** 2).sum() for q in model.parameters()))
            row = {"step": step, "train_loss": tl.item(), "train_acc": ta.item(), "test_loss": vl.item(),
                   "test_acc": va.item(), "ood_loss": ol.item() if ol is not None else None,
                   "ood_acc": oa.item() if oa is not None else None, "weight_norm": norm.item()}
            if cfg.class_balanced:
                row["train_loss_weighted"] = loss_and_acc(model, train_x, train_y, weight)[0].item()
        for k, v in row.items():
            history[k].append(v)
        if tracker is not None:
            tracker.log(step, model, ood_x)
        write_json_atomic(out / "metrics.json", {**history, **({"answer_row": tracker.hist} if tracker else {})})
        if not quiet and (step % (cfg.log_every * 10) == 0 or step == cfg.steps):
            ood = f"ood acc {row['ood_acc']:.3f} | " if row["ood_acc"] is not None else ""
            print(f"step {step:6d} | train loss {row['train_loss']:.4g} acc {row['train_acc']:.3f} | "
                  f"test loss {row['test_loss']:.4g} acc {row['test_acc']:.3f} | {ood}"
                  f"|W| {row['weight_norm']:.1f} | {time.time() - start:.0f}s", flush=True)

    for step in range(cfg.steps + 1):
        # 1. record the model as it is after `step` updates
        if step % cfg.log_every == 0 or step == cfg.steps:
            evaluate(step)
        if step % cfg.ckpt_every == 0 or step == cfg.steps:
            save_checkpoint(out / "ckpts" / f"step{step:06d}.pt", model, cfg, step)
        if step == cfg.steps:
            break
        # 2. apply update number step + 1 (full batch)
        model.train()
        loss, _ = loss_and_acc(model, train_x, train_y, weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        lr = opt.param_groups[0]["lr"]
        if tracker is not None or cfg.decay_exempt_answer_row:
            row_before = model.unembed.weight[c0].detach().clone()
            grad_row = model.unembed.weight.grad[c0].detach().clone()
        opt.step()
        if cfg.decay_exempt_answer_row:
            # AdamW applies w <- (1 - lr*wd) w - lr*adam_step. Undo only the decay term on row c0, exactly.
            with torch.no_grad():
                model.unembed.weight[c0] += lr * cfg.wd * row_before
        if tracker is not None:
            eff_wd = 0.0 if cfg.decay_exempt_answer_row else cfg.wd
            tracker.record_update(grad_row, row_before, model.unembed.weight[c0].detach(), lr, eff_wd)
        sched.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss at update {step + 1}")

    save_checkpoint(out / "final.pt", model, cfg, cfg.steps)
    meta.update(status="complete", seconds=round(time.time() - start, 1))
    save_config(out, cfg, meta)
    if not quiet:
        print(f"done in {time.time() - start:.0f}s -> {out}")
    return out


def parse_args(argv=None) -> tuple[RunConfig, argparse.Namespace]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = RunConfig()
    ap.add_argument("--run", default=d.run, help="run name; output goes to <root>/<run>")
    ap.add_argument("--root", default="runs")
    ap.add_argument("--overwrite", action="store_true", help="delete an existing run with this name first")
    ap.add_argument("--p", type=int, default=d.p)
    ap.add_argument("--split", choices=SPLITS, default=d.split)
    ap.add_argument("--train-frac", type=float, default=d.train_frac)
    ap.add_argument("--n-train", type=int, default=None, help="overrides --train-frac")
    ap.add_argument("--label-cap", type=int, default=None,
                    help="keep at most this many training pairs per label (replaces --n-train / --train-frac)")
    ap.add_argument("--seed", type=int, default=0, help="sets both model and data seed unless overridden")
    ap.add_argument("--model-seed", type=int, default=None)
    ap.add_argument("--data-seed", type=int, default=None)
    ap.add_argument("--n-heldout-operands", type=int, default=d.n_heldout_operands)
    ap.add_argument("--heldout-answer", type=int, default=None)
    ap.add_argument("--d-model", type=int, default=d.d_model)
    ap.add_argument("--n-heads", type=int, default=d.n_heads)
    ap.add_argument("--d-mlp", type=int, default=d.d_mlp)
    ap.add_argument("--init", choices=["paper", "pytorch"], default=d.init)
    ap.add_argument("--embed-scale", type=float, default=d.embed_scale,
                    help="multiply the token embedding by this after init (nothing else changes)")
    ap.add_argument("--steps", type=int, default=d.steps)
    ap.add_argument("--lr", type=float, default=d.lr)
    ap.add_argument("--wd", type=float, default=d.wd)
    ap.add_argument("--class-balanced", action="store_true")
    ap.add_argument("--decay-exempt-answer-row", action="store_true")
    ap.add_argument("--log-every", type=int, default=d.log_every)
    ap.add_argument("--ckpt-every", type=int, default=d.ckpt_every)
    ap.add_argument("--device", default=d.device)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch default)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    if a.threads < 0:
        ap.error("--threads must be >= 0")
    cfg = RunConfig(p=a.p, split=a.split, n_train=a.n_train, train_frac=a.train_frac, label_cap=a.label_cap,
                    data_seed=a.seed if a.data_seed is None else a.data_seed,
                    n_heldout_operands=a.n_heldout_operands, heldout_answer=a.heldout_answer,
                    d_model=a.d_model, n_heads=a.n_heads, d_mlp=a.d_mlp, init=a.init, embed_scale=a.embed_scale,
                    model_seed=a.seed if a.model_seed is None else a.model_seed,
                    steps=a.steps, lr=a.lr, wd=a.wd, class_balanced=a.class_balanced,
                    decay_exempt_answer_row=a.decay_exempt_answer_row,
                    log_every=a.log_every, ckpt_every=a.ckpt_every, device=a.device, run=a.run)
    try:
        cfg.validate()
    except ValueError as e:
        ap.error(str(e))
    return cfg, a


def main(argv=None):
    cfg, a = parse_args(argv)
    try:
        train(cfg, Path(a.root), overwrite=a.overwrite, threads=a.threads, quiet=a.quiet)
    except FileExistsError as e:
        raise SystemExit(f"error: {e}")


if __name__ == "__main__":
    main()
