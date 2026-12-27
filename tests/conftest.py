import pytest

from grokking.config import RunConfig
from grokking.train import train


@pytest.fixture
def tiny_cfg():
    """A small but complete config: p=11, 2 heads, a few updates."""
    def make(**kw):
        base = dict(p=11, d_model=16, n_heads=2, d_mlp=32, steps=7, log_every=3, ckpt_every=4, train_frac=0.4,
                    run="t")
        base.update(kw)
        return RunConfig(**base).validate()
    return make


@pytest.fixture
def trained(tmp_path, tiny_cfg):
    def make(**kw):
        cfg = tiny_cfg(**kw)
        train(cfg, tmp_path / "runs", quiet=True)
        return tmp_path / "runs" / cfg.run
    return make
