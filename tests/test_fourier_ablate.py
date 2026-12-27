import math

import pytest
import torch

from grokking.ablate import (apb_directions, clock_patterns, clock_projection, freq_mask, nanda_excluded_logits,
                             nanda_restricted_logits, with_embedding_rows)
from grokking.fourier import (energy_per_frequency, fourier_basis, key_frequencies, n_freqs,
                              neuron_frequencies)
from grokking.model import Transformer
from grokking.ood import phase_coherence, rebuild_row


@pytest.mark.parametrize("p", [3, 4, 8, 11, 113])
def test_basis_orthonormal(p):
    F, names, fr = fourier_basis(p)
    assert F.shape == (p, p) and len(names) == p
    assert torch.allclose(F @ F.T, torch.eye(p, dtype=torch.float64), atol=1e-10)
    assert int(fr.max()) == n_freqs(p) == p // 2
    for k in range(1, p // 2 + 1):          # every frequency has cos+sin except the Nyquist one
        expected = 1 if (p % 2 == 0 and k == p // 2) else 2
        assert int((fr == k).sum()) == expected


@pytest.mark.parametrize("p", [8, 11])
def test_projection_reconstruction_and_energy(p):
    F, _, fr = fourier_basis(p)
    W = torch.randn(p, 5, dtype=torch.float64)
    assert torch.allclose(F.T @ (F @ W), W, atol=1e-10)                 # lossless rotation
    e = energy_per_frequency(W, F, fr)
    assert e.sum() == pytest.approx(1.0) and (e >= 0).all()             # Parseval
    assert energy_per_frequency(torch.zeros(p, 3), F, fr).sum() == 0     # zero matrix handled


def test_single_frequency_detected_and_components():
    p, k = 11, 3
    x = torch.arange(p, dtype=torch.float64)
    W = torch.stack([torch.cos(2 * math.pi * k * x / p), 2 * torch.sin(2 * math.pi * k * x / p)], 1)
    F, _, fr = fourier_basis(p)
    e = energy_per_frequency(W, F, fr)
    assert e[k] == pytest.approx(1.0)
    assert key_frequencies(e) == [k]
    assert key_frequencies(energy_per_frequency(torch.ones(p, 2), F, fr)) == []   # constant only -> empty
    with pytest.raises(ValueError):
        key_frequencies(e, n_key=p)


def test_embedding_ablation_keeps_and_removes_exact_rows():
    p = 11
    F, _, fr = fourier_basis(p)
    m = Transformer(p=p, d_model=16, n_heads=2, d_mlp=8)
    keep = freq_mask(fr, [2, 4], include_const=True)
    assert int(keep.sum()) == 5                                         # const + 2 x (cos, sin)
    m2 = with_embedding_rows(m, F, keep)
    coef = F @ m2.embed.weight[:p].double()
    assert torch.allclose(coef[~keep], torch.zeros_like(coef[~keep]), atol=1e-6)
    assert torch.allclose(coef[keep], (F @ m.embed.weight[:p].double())[keep], atol=1e-5)
    assert torch.equal(m2.embed.weight[p], m.embed.weight[p])          # '=' token untouched


def test_nanda_decomposition_exact_on_synthetic_logits():
    """Logits made only of a constant + cos(w(a+b-c)) at freq k: restricted keeps them exactly, excluded
    removes everything but the per-c constant."""
    p, k = 11, 3
    a = torch.arange(p, dtype=torch.float64).repeat_interleave(p).view(-1, 1)
    b = torch.arange(p, dtype=torch.float64).repeat(p).view(-1, 1)
    c = torch.arange(p, dtype=torch.float64).view(1, -1)
    L = 0.7 + 5 * torch.cos(2 * math.pi * k * (a + b - c) / p)
    assert torch.allclose(nanda_restricted_logits(L, p, [k]), L, atol=1e-9)
    assert torch.allclose(nanda_excluded_logits(L, p, [k]), torch.full_like(L, 0.7), atol=1e-9)
    proj, resid, coef = clock_projection(L - 0.7, p, [k])
    assert torch.allclose(proj, L - 0.7, atol=1e-9) and len(coef) == 2
    D = apb_directions(p, [1, 2, 3])
    assert torch.allclose(D @ D.T, torch.eye(6, dtype=torch.float64), atol=1e-10)
    C = clock_patterns(p, [1, 2])
    assert torch.allclose(C @ C.T, torch.eye(4, dtype=torch.float64), atol=1e-10)
    assert apb_directions(8, [4]).shape[0] == 1                         # sin at Nyquist dropped


def test_neuron_frequencies_dead_constant_and_specialised():
    p = 11
    F, _, fr = fourier_basis(p)
    a = torch.arange(p, dtype=torch.float64).repeat_interleave(p)
    b = torch.arange(p, dtype=torch.float64).repeat(p)
    h = torch.stack([torch.zeros(p * p, dtype=torch.float64),                    # dead
                     torch.full((p * p,), 2.0, dtype=torch.float64),             # constant
                     3 + torch.cos(2 * math.pi * 4 * (a + b) / p)], 1)           # pure freq 4
    nf = neuron_frequencies(h, p, F, fr)
    assert nf["status"] == ["dead", "constant", "ok"]
    assert nf["best_k"].tolist() == [-1, -1, 4]
    assert nf["frac"][2].item() == pytest.approx(1.0) and nf["frac"][:2].tolist() == [0.0, 0.0]


def test_missing_row_reconstruction_synthetic():
    """W_U columns built from a few waves; one row deleted; the Fourier fit recovers it exactly,
    while a fit with the wrong frequencies does not."""
    p, d = 113, 16
    c = torch.arange(p, dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    W = torch.zeros(p, d, dtype=torch.float64)
    for k in (7, 40):
        W += torch.cos(2 * math.pi * k * c / p).view(-1, 1) * torch.randn(1, d, generator=g, dtype=torch.float64)
        W += torch.sin(2 * math.pi * k * c / p).view(-1, 1) * torch.randn(1, d, generator=g, dtype=torch.float64)
    truth = W[50].clone()
    W[50] = 0
    assert torch.allclose(rebuild_row(W, 50, [7, 40], [50]), truth, atol=1e-8)
    assert not torch.allclose(rebuild_row(W, 50, [8, 41], [50]), truth, atol=1e-2)


def test_phase_coherence_detects_clock_logits():
    p, k = 11, 3
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    x = torch.stack([a, b, torch.full_like(a, p)], 1)
    c = torch.arange(p, dtype=torch.float64).view(1, -1)
    L = torch.cos(2 * math.pi * k * ((a + b).double().view(-1, 1) - c) / p)
    assert phase_coherence(L, x, p, [k])[str(k)] == pytest.approx(1.0)
    shuffled = L[torch.randperm(p * p, generator=torch.Generator().manual_seed(0))]
    assert abs(phase_coherence(shuffled, x, p, [k])[str(k)]) < 0.3


def test_fit_subspace_and_span_share():
    from grokking.controls import fit_subspace, span_share
    from grokking.ood import fourier_design
    torch.manual_seed(0)
    p, d, key = 13, 10, [2, 5]
    B = fourier_design(p, key)
    W = B @ torch.randn(B.shape[1], d, dtype=torch.float64)       # every row exactly Fourier-structured
    Q = fit_subspace(W, 3, key)
    assert Q.shape == (d, 2 * len(key) + 1)
    assert torch.allclose(Q.T @ Q, torch.eye(Q.shape[1], dtype=torch.float64), atol=1e-10)
    assert abs(span_share(W[3], Q) - 1.0) < 1e-10                  # the held-out row lies in the span
    v = torch.randn(d, dtype=torch.float64)
    v = v - Q @ (Q.T @ v)
    assert span_share(v, Q) < 1e-20                                 # an orthogonal vector has share 0


def test_row_only_training_learns_a_positive_class_and_freezes_the_rest():
    from grokking.controls import row_only_training
    torch.manual_seed(0)
    n, d, p, c0 = 200, 6, 4, 2
    h = torch.randn(n, d, dtype=torch.float64)
    W = torch.randn(p, d, dtype=torch.float64)
    y = (h @ W.T).argmax(1)
    L = h @ W.T
    neg = y != c0
    w_neg = row_only_training(h[neg], L[neg], y[neg], c0, torch.zeros(d), steps=200, lr=1e-2, wd=0.0,
                              betas=(0.9, 0.98))
    w_all = row_only_training(h, L, y, c0, torch.zeros(d), steps=2000, lr=1e-2, wd=0.0, betas=(0.9, 0.98))
    acc = lambda w: float(((torch.cat([L[:, :c0], (h @ w)[:, None], L[:, c0 + 1:]], 1)).argmax(1)[y == c0] == c0)
                          .double().mean())
    assert acc(w_all) > 0.9 > acc(w_neg)                        # positives teach the row, negatives alone do not
