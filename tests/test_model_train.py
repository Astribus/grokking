import json

import pytest
import torch

from grokking.config import RunConfig
from grokking.model import Transformer, batched_parts
from grokking.runs import load_weights, open_run
from grokking.train import build_model, parse_args, train


def test_model_shapes_and_param_count():
    m = Transformer()
    assert sum(t.numel() for t in m.parameters()) == 226_688
    assert m(torch.zeros(5, 3, dtype=torch.long)).shape == (5, 113)
    m = Transformer(p=8, d_model=12, n_heads=3, d_mlp=20)
    parts = m.forward_parts(torch.zeros(4, 3, dtype=torch.long), with_pattern=True)
    assert parts["logits"].shape == (4, 8) and parts["hidden"].shape == (4, 20)
    assert parts["pattern"].shape == (4, 3, 3)
    assert torch.allclose(parts["pattern"].sum(-1), torch.ones(4, 3))


def test_heads_must_divide_d_model():
    with pytest.raises(ValueError):
        Transformer(d_model=10, n_heads=4)


def test_batched_logits_match_full_batch():
    m = Transformer(p=11, d_model=16, n_heads=2, d_mlp=32).eval()
    x = torch.randint(0, 11, (50, 3))
    x[:, 2] = 11
    with torch.no_grad():
        full = m(x)
    assert torch.allclose(batched_parts(m, x, batch_size=7)["logits"], full, atol=1e-6)


def test_embed_scale_changes_only_token_embedding():
    a = build_model(RunConfig(p=11, d_model=16, n_heads=2, d_mlp=32, model_seed=3))
    b = build_model(RunConfig(p=11, d_model=16, n_heads=2, d_mlp=32, model_seed=3, embed_scale=4.0))
    for (na, ta), (nb, tb) in zip(a.named_parameters(), b.named_parameters()):
        if na == "embed.weight":
            assert torch.allclose(tb, 4 * ta)
        else:
            assert torch.equal(ta, tb), na


def test_step_accounting(trained):
    d = trained(steps=7, log_every=3, ckpt_every=4)
    run = open_run(d)
    h = run.metrics()
    assert h["step"] == [0, 3, 6, 7]                    # final step logged although 7 % 3 != 0
    labels = [c.label for c in run.checkpoints()]
    assert labels == [0, 4, 7]                          # final step checkpointed although 7 % 4 != 0
    # step 0 is the untrained model
    assert all(torch.equal(t, s) for t, s in zip(run.load(run.checkpoints()[0]).state_dict().values(),
                                                  build_model(run.cfg).state_dict().values()))
    # logged train and test metrics at step s come from checkpoint s
    from grokking.data import build_split
    split = build_split(run.cfg)
    m4 = run.load(run.checkpoint_at(7))
    with torch.no_grad():
        tr = (m4(split["train"][0]).argmax(-1) == split["train"][1]).float().mean().item()
        te = (m4(split["test_id"][0]).argmax(-1) == split["test_id"][1]).float().mean().item()
    assert tr == pytest.approx(h["train_acc"][-1]) and te == pytest.approx(h["test_acc"][-1])
    # final.pt == last checkpoint; exactly `steps` updates
    assert torch.load(d / "final.pt", weights_only=True)["updates"] == 7
    assert json.loads((d / "config.json").read_text())["status"] == "complete"


def test_exactly_n_updates(tiny_cfg, tmp_path):
    """Training k steps then reading checkpoint k equals training more steps and reading checkpoint k."""
    train(tiny_cfg(steps=4, ckpt_every=1, run="a"), tmp_path, quiet=True)
    train(tiny_cfg(steps=6, ckpt_every=1, run="b"), tmp_path, quiet=True)
    a = open_run(tmp_path / "a").load()
    b = open_run(tmp_path / "b").load(open_run(tmp_path / "b").checkpoint_at(4))
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_zero_steps(trained):
    run = open_run(trained(steps=0))
    assert run.metrics()["step"] == [0]
    assert [c.label for c in run.checkpoints()] == [0]


def test_existing_run_not_overwritten(trained, tiny_cfg, tmp_path):
    trained()
    with pytest.raises(FileExistsError):
        train(tiny_cfg(), tmp_path / "runs", quiet=True)
    train(tiny_cfg(steps=2), tmp_path / "runs", overwrite=True, quiet=True)
    run = open_run(tmp_path / "runs" / "t")
    assert run.cfg.steps == 2 and [c.label for c in run.checkpoints()] == [0, 2]


def test_overwrite_refuses_non_run_dirs(tiny_cfg, tmp_path):
    (tmp_path / "runs" / "t").mkdir(parents=True)
    (tmp_path / "runs" / "t" / "important.txt").write_text("x")
    with pytest.raises(FileExistsError):
        train(tiny_cfg(), tmp_path / "runs", overwrite=True, quiet=True)


def test_checkpoint_config_mismatch_rejected(trained, tiny_cfg):
    d = trained()
    other = tiny_cfg(wd=0.5)
    with pytest.raises(ValueError, match="different config"):
        load_weights(d / "final.pt", other)


def test_incomplete_run_rejected(trained):
    d = trained()
    obj = json.loads((d / "config.json").read_text())
    obj["status"] = "running"
    (d / "config.json").write_text(json.dumps(obj))
    with pytest.raises(RuntimeError):
        open_run(d)


def test_edited_config_rejected(trained):
    d = trained()
    obj = json.loads((d / "config.json").read_text())
    obj["config"]["wd"] = 0.0
    (d / "config.json").write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="science_hash"):
        open_run(d)


def test_metrics_are_standard_json(trained):
    d = trained(split="nowrap", n_train=40)
    text = (d / "metrics.json").read_text()
    assert "NaN" not in text and "Infinity" not in text
    h = json.loads(text)
    assert len(h["ood_acc"]) == len(h["step"]) and all(v is not None for v in h["ood_acc"])
    h = json.loads((trained(run="r")).joinpath("metrics.json").read_text())
    assert all(v is None for v in h["ood_acc"])


def test_answer_row_tracking_and_decay_exemption(trained):
    d = trained(split="holdout_answer", n_train=40, steps=30, log_every=10, wd=1.0, lr=1e-2)
    row = json.loads((d / "metrics.json").read_text())["answer_row"]
    assert row["step"] == [0, 10, 20, 30]
    d2 = trained(split="holdout_answer", n_train=40, steps=30, log_every=10, wd=1.0, lr=1e-2,
                 decay_exempt_answer_row=True, run="ex")
    row2 = json.loads((d2 / "metrics.json").read_text())["answer_row"]
    # with the exemption the pure-decay prediction stays at the initial norm
    assert row2["row_norm_pure_decay"][-1] == pytest.approx(row2["row_norm_pure_decay"][0])
    assert row["row_norm_pure_decay"][-1] < row["row_norm_pure_decay"][0]


def test_decay_exemption_is_exact():
    """With zero gradient on the row, AdamW + exemption must leave the row unchanged."""
    w = torch.nn.Parameter(torch.randn(3, 4))
    opt = torch.optim.AdamW([w], lr=0.1, weight_decay=1.0)
    before = w.detach().clone()
    w.grad = torch.zeros_like(w)
    w.grad[1] = 1.0
    opt.step()
    with torch.no_grad():
        w[0] += 0.1 * 1.0 * before[0]
    assert torch.allclose(w[0], before[0], atol=1e-7)


def test_cli_rejects_bad_args():
    with pytest.raises(SystemExit):
        parse_args(["--d-model", "10", "--n-heads", "4"])
    with pytest.raises(SystemExit):
        parse_args(["--train-frac", "1.5"])
    with pytest.raises(SystemExit):
        parse_args(["--threads", "-1"])
    cfg, _ = parse_args(["--seed", "3", "--data-seed", "5"])
    assert cfg.model_seed == 3 and cfg.data_seed == 5


def test_checkpoint_update_count_verified(trained):
    """A current-format checkpoint must hold exactly the update count it is loaded as."""
    import shutil
    d = trained()
    run = open_run(d)
    cks = {c.updates: c for c in run.checkpoints()}
    assert run.load(cks[4]) is not None and run.load() is not None
    shutil.copyfile(cks[0].path, cks[4].path)          # file named step000004 now holds update 0
    with pytest.raises(ValueError, match="after 0 updates, not the requested 4"):
        run.load(run.checkpoint_at(4))
    shutil.copyfile(cks[0].path, d / "final.pt")       # final.pt must hold cfg.steps updates
    with pytest.raises(ValueError, match="not the requested 7"):
        run.load()


def test_ood_at_updates_zero_uses_initial_checkpoint(trained):
    """--at-updates 0 must select the update-0 checkpoint, not fall through to the final model."""
    from grokking.ood import analyse_run
    run = open_run(trained(split="holdout_answer"))
    assert analyse_run(run, 0, trials=1)["updates"] == 0
    assert analyse_run(run, None, trials=1)["updates"] == 7
