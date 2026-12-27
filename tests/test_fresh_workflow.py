"""End-to-end check of the documented from-scratch workflow at toy size.

Trains tiny versions of main / pytorch-init / wd0 and a 5-split structured manifest with the current code, then
runs scripts/reproduce_fresh.sh on them. This checks that the commands fit together (update counts, checkpoint
selection, file layout); it says nothing about the science, which needs the full-size runs.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TINY = {"p": 23, "d-model": 16, "n-heads": 2, "d-mlp": 32, "steps": 4, "train-frac": 0.5, "log-every": 2,
        "ckpt-every": 2, "n-heldout-operands": 4}


def train(root, run, **kw):
    args = [sys.executable, "-m", "grokking.train", "--root", str(root), "--run", run, "--threads", "1"]
    for k, v in {**TINY, **kw}.items():
        args += [f"--{k}", str(v)]
    r = subprocess.run(args, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_fresh_reproduction_workflow(tmp_path):
    runs = tmp_path / "runs"
    # main must actually grok so that the Fourier and ablation steps find key frequencies (the 5x-uniform-share
    # rule needs p large enough; p = 59 groks in about 5 s on one CPU thread with lr 0.01)
    train(runs, "main", **{"p": 59, "steps": 1500, "lr": 0.01, "train-frac": 0.5, "d-model": 32, "d-mlp": 64,
                           "log-every": 100, "ckpt-every": 500})
    train(runs, "pytorch-init", steps=8, init="pytorch")
    train(runs, "wd0", wd=0)
    manifest = tmp_path / "structured.json"
    splits = ["random", "triangle", "holdout_a", "nowrap", "holdout_answer"]
    manifest.write_text(json.dumps({"name": "structured", "defaults": TINY,
                                    "runs": [{"run": f"{s}_s0", "split": s, "seed": 0} for s in splits]}))
    env = {**os.environ, "GROKKING_PYTHON": sys.executable}
    b = subprocess.run(["bash", str(ROOT / "scripts" / "run_batch.sh"), str(manifest), "--root", str(runs), "-j", "2"],
                       env=env, capture_output=True, text=True)
    assert b.returncode == 0, b.stdout + b.stderr
    out, fig = tmp_path / "out", tmp_path / "fig"
    r = subprocess.run(["bash", str(ROOT / "scripts" / "reproduce_fresh.sh"), "--root", str(runs), "--out", str(out),
                        "--figures", str(fig), "--manifest", str(manifest)], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    ood = json.loads((out / "ood.json").read_text())
    rows = ood["result"]["rows"] if "result" in ood else ood["rows"]
    assert sorted(x["run"] for x in rows) == sorted(f"{s}_s0" for s in splits)
    assert all(x["updates"] == 4 for x in rows)                 # final checkpoints, exact counts, no +1 offset
    for f in ("main_fourier.json", "main_ablate.json", "init_and_provenance.json"):
        assert (out / f).exists(), f
    assert any(fig.glob("*.png"))
    prov = json.loads((out / "init_and_provenance.json").read_text())
    assert str(tmp_path) not in json.dumps(prov)               # the local run directory is not exported
