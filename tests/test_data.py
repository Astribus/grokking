import pytest
import torch

from grokking.config import SPLITS, RunConfig
from grokking.data import all_pairs, build_split, check_split, class_balanced_weights, split_indices


@pytest.mark.parametrize("p", [3, 7, 8, 113])
def test_labels_are_modular_sums(p):
    x, y = all_pairs(p)
    assert x.shape == (p * p, 3) and y.shape == (p * p,)
    a, b = x[:, 0], x[:, 1]
    assert torch.equal(y, (a + b) % p)
    assert torch.all(x[:, 2] == p)                     # '=' token id is p
    assert torch.equal(a * p + b, torch.arange(p * p))  # row index convention
    assert len({(int(i), int(j)) for i, j in zip(a, b)}) == p * p


@pytest.mark.parametrize("kind", SPLITS)
@pytest.mark.parametrize("p", [11, 12, 113])
def test_splits_are_disjoint_complete_and_respect_holdouts(kind, p):
    n = int(0.3 * p * p)
    cfg = RunConfig(p=p, split=kind, n_train=n, n_heldout_operands=min(20, p // 3))
    s = build_split(cfg)
    check_split(s, p, kind)                            # raises on any violation
    assert len(s["train"][1]) == n                      # actual training-set size
    if kind == "random":
        assert len(s["ood"][1]) == 0
    else:
        assert len(s["ood"][1]) > 0


def test_structured_holdout_constraints_explicitly():
    p = 113
    s = build_split(RunConfig(split="nowrap"))
    assert (s["train"][0][:, :2].sum(1) < p).all() and (s["ood"][0][:, :2].sum(1) >= p).all()
    s = build_split(RunConfig(split="triangle"))
    assert (s["train"][0][:, 0] <= s["train"][0][:, 1]).all() and (s["ood"][0][:, 0] > s["ood"][0][:, 1]).all()
    s = build_split(RunConfig(split="holdout_answer"))
    c0 = s["info"]["held_out_answer"]
    assert (s["train"][1] != c0).all() and (s["ood"][1] == c0).all() and len(s["ood"][1]) == p
    s = build_split(RunConfig(split="holdout_a"))
    held = torch.tensor(s["info"]["held_out_first_operand"])
    assert len(held) == 20
    assert not torch.isin(s["train"][0][:, 0], held).any()
    assert torch.isin(s["ood"][0][:, 0], held).all()
    assert torch.isin(held, s["train"][0][:, 1]).all()  # held-out numbers still appear in the second slot


def test_deterministic_and_seed_dependent():
    a = split_indices("random", 113, 3830, seed=0)["train"]
    assert torch.equal(a, split_indices("random", 113, 3830, seed=0)["train"])
    assert not torch.equal(a, split_indices("random", 113, 3830, seed=1)["train"])


def test_legacy_split_reconstruction_matches_original_code():
    """The original make_dataset: randperm(p*p) with a seeded generator, first n_train are train."""
    gen = torch.Generator().manual_seed(0)
    order = torch.randperm(113 * 113, generator=gen)
    assert torch.equal(split_indices("random", 113, 3830, 0)["train"], order[:3830])
    assert int(0.3 * 113 * 113) == 3830


def test_heldout_answer_override_and_validation():
    assert split_indices("holdout_answer", 11, 30, 0, heldout_answer=4)["info"]["held_out_answer"] == 4
    with pytest.raises(ValueError):
        split_indices("holdout_answer", 11, 30, 0, heldout_answer=11)


@pytest.mark.parametrize("kw", [dict(n_train=0), dict(n_train=121), dict(p=2), dict(train_frac=1.0),
                                dict(train_frac=0.0), dict(split="bogus"), dict(split="holdout_a", n_heldout_operands=11),
                                dict(d_model=10, n_heads=4), dict(log_every=0), dict(ckpt_every=0), dict(steps=-1),
                                dict(lr=0), dict(wd=-1), dict(embed_scale=0), dict(run="../x"),
                                dict(heldout_answer=3), dict(decay_exempt_answer_row=True)])
def test_invalid_configs_rejected(kw):
    base = dict(p=11)
    base.update(kw)
    with pytest.raises(ValueError):
        cfg = RunConfig(**base).validate()
        build_split(cfg)


def test_nowrap_pool_too_small_rejected():
    with pytest.raises(ValueError):
        split_indices("nowrap", 11, 66, 0)   # pool has 66 pairs -> no test_id left


def test_class_balanced_weights():
    y = torch.tensor([0, 0, 0, 2])
    w = class_balanced_weights(y, 4)
    assert torch.allclose(w, torch.tensor([1 / 3, 0, 1, 0], dtype=torch.float64))


@pytest.mark.parametrize("kind", SPLITS)
@pytest.mark.parametrize("cap", [1, 3])
def test_label_cap_keeps_at_most_cap_pairs_per_label(kind, cap):
    p = 13
    cfg = RunConfig(p=p, split=kind, label_cap=cap, n_heldout_operands=4).validate()
    s = build_split(cfg)
    check_split(s, p, kind)
    tr_counts = torch.bincount(s["train"][1], minlength=p)
    pool_y = torch.cat([s["train"][1], s["test_id"][1]])
    pool_counts = torch.bincount(pool_y, minlength=p)
    assert torch.equal(tr_counts, torch.minimum(pool_counts, torch.tensor(cap)))   # exactly min(count, cap)


def test_label_cap_one_on_nowrap_gives_one_pair_per_label():
    s = build_split(RunConfig(split="nowrap", label_cap=1).validate())
    assert len(s["train"][1]) == 113
    assert torch.equal(torch.bincount(s["train"][1], minlength=113), torch.ones(113, dtype=torch.long))
    # label 0 has a single pair in the nowrap pool, so a balanced set covering every label cannot be larger
    x, y = all_pairs(113)
    assert int(((x[:, 0] + x[:, 1] < 113) & (y == 0)).sum()) == 1


def test_label_cap_does_not_change_existing_hashes():
    cfg = RunConfig(split="nowrap", data_seed=2, model_seed=2, steps=20000)
    assert cfg.science_hash() == RunConfig(**{**cfg.to_dict(), "betas": cfg.betas, "label_cap": None}).science_hash()
    assert RunConfig(split="nowrap", label_cap=41).science_hash() != RunConfig(split="nowrap").science_hash()
    with pytest.raises(ValueError):
        RunConfig(split="nowrap", label_cap=5, n_train=100).validate()
    with pytest.raises(ValueError):
        RunConfig(split="nowrap", label_cap=0).validate()


def test_oversampling_to_balance_equals_class_weighted_loss():
    """Full-batch training on a class-balanced multiset (each label's pairs repeated M / count times) has
    exactly the gradient of the class-weighted loss on the original pairs, so one run covers both."""
    torch.manual_seed(0)
    p = 5
    y = torch.tensor([0, 1, 1, 2, 2, 2, 2, 3, 3, 4, 4, 4, 4])
    logits = torch.randn(len(y), p, dtype=torch.float64, requires_grad=True)
    w = class_balanced_weights(y, p)
    g_weighted, = torch.autograd.grad(torch.nn.functional.cross_entropy(logits, y, weight=w), logits)
    counts = torch.bincount(y, minlength=p)
    reps = (counts.max() // counts)[y]                    # M = 4: every label appears 4 times after repeating
    idx = torch.arange(len(y)).repeat_interleave(reps)
    g_dup, = torch.autograd.grad(torch.nn.functional.cross_entropy(logits[idx], y[idx]), logits)
    assert torch.allclose(g_weighted, g_dup, atol=1e-15)
