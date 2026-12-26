"""A 1-layer transformer (no LayerNorm), written out explicitly.

Shapes for the default config (p = 113):
    batch = examples   pos = 3 token positions [a, b, =]   d_model = 128   heads = 4, d_head = 32
    d_mlp = 512        vocab_in = p + 1 (0..p-1 and "=")     vocab_out = p
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, return_pattern: bool = False):     # x: [batch, pos, d_model]
        batch, pos, d_model = x.shape

        def split_heads(t):                                 # -> [batch, heads, pos, d_head]
            return t.view(batch, pos, self.n_heads, self.d_head).transpose(1, 2)

        q, k, v = split_heads(self.W_Q(x)), split_heads(self.W_K(x)), split_heads(self.W_V(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)       # [batch, heads, pos, pos]
        mask = torch.triu(torch.ones(pos, pos, dtype=torch.bool, device=x.device), diagonal=1)
        pattern = scores.masked_fill(mask, float("-inf")).softmax(dim=-1)  # causal attention
        out = (pattern @ v).transpose(1, 2).reshape(batch, pos, d_model)
        out = self.W_O(out)
        return (out, pattern) if return_pattern else out


class MLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.W_in = nn.Linear(d_model, d_mlp)               # with bias
        self.W_out = nn.Linear(d_mlp, d_model)              # with bias

    def forward(self, x, return_hidden: bool = False):
        hidden = F.relu(self.W_in(x))
        out = self.W_out(hidden)
        return (out, hidden) if return_hidden else out


class Transformer(nn.Module):
    def __init__(self, p: int = 113, d_model: int = 128, n_heads: int = 4, d_mlp: int = 512, n_pos: int = 3):
        super().__init__()
        if p < 2:
            raise ValueError(f"p must be >= 2, got {p}")
        self.p = p
        self.embed = nn.Embedding(p + 1, d_model)           # token id -> vector ("=" is token p)
        self.pos_embed = nn.Embedding(n_pos, d_model)
        self.attn = Attention(d_model, n_heads)
        self.mlp = MLP(d_model, d_mlp)
        self.unembed = nn.Linear(d_model, p, bias=False)    # vector -> one score per answer 0..p-1

    @classmethod
    def from_config(cls, cfg) -> "Transformer":
        return cls(p=cfg.p, d_model=cfg.d_model, n_heads=cfg.n_heads, d_mlp=cfg.d_mlp)

    def init_like_paper(self) -> "Transformer":
        """Nanda et al.'s scheme: normal weights with std 1/sqrt(d_model) for embeddings, attention and MLP-in,
        1/sqrt(fan_in) for MLP-out (so 1/sqrt(d_mlp)), 1/sqrt(vocab_out) for the unembedding, zero biases.

        Two small differences from the released code, kept so existing runs stay reproducible: their W_out uses
        1/sqrt(d_model), and their unembedding has p + 1 rows with std 1/sqrt(p + 1).
        """
        d_model = self.embed.embedding_dim
        with torch.no_grad():
            for emb in (self.embed, self.pos_embed):
                emb.weight.normal_(0, 1 / math.sqrt(d_model))
            for lin in (self.attn.W_Q, self.attn.W_K, self.attn.W_V, self.attn.W_O, self.mlp.W_in, self.mlp.W_out):
                lin.weight.normal_(0, 1 / math.sqrt(lin.in_features))
                if lin.bias is not None:
                    lin.bias.zero_()
            self.unembed.weight.normal_(0, 1 / math.sqrt(self.unembed.out_features))
        return self

    def forward(self, tokens):                              # tokens: [batch, 3]
        return self.forward_parts(tokens)["logits"]

    def forward_parts(self, tokens, with_pattern: bool = False) -> dict:
        """Forward pass that also returns the intermediate pieces at the final ("=") position:
        resid_mid (after attention), hidden (MLP neuron activations), mlp_out (W_out @ hidden + b_out)."""
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        resid = self.embed(tokens) + self.pos_embed(positions)
        attn_out = self.attn(resid, return_pattern=with_pattern)
        if with_pattern:
            attn_out, pattern = attn_out
        resid_mid = resid + attn_out
        mlp_out, hidden = self.mlp(resid_mid, return_hidden=True)
        logits = self.unembed((resid_mid + mlp_out)[:, -1, :])
        out = {"logits": logits, "resid_mid": resid_mid[:, -1, :], "hidden": hidden[:, -1, :],
               "mlp_out": mlp_out[:, -1, :]}
        if with_pattern:
            out["pattern"] = pattern[:, :, -1, :]             # attention from "=" to each position
        return out


def param_group_norms(model: Transformer) -> dict:
    """L2 norm of each parameter tensor (used to record exactly what an init change touched)."""
    return {name: float(t.detach().norm()) for name, t in model.named_parameters()}


@torch.no_grad()
def batched_parts(model: Transformer, x: torch.Tensor, batch_size: int = 4096, keys=("logits",)) -> dict:
    """Run forward_parts in batches (avoids materialising activations for all p^2 inputs at once)."""
    with_pattern = "pattern" in keys
    chunks = {k: [] for k in keys}
    for i in range(0, len(x), batch_size):
        parts = model.forward_parts(x[i:i + batch_size], with_pattern=with_pattern)
        for k in keys:
            chunks[k].append(parts[k])
    return {k: torch.cat(v) if v else torch.zeros(0) for k, v in chunks.items()}


def batched_logits(model: Transformer, x: torch.Tensor, batch_size: int = 4096) -> torch.Tensor:
    return batched_parts(model, x, batch_size)["logits"]
