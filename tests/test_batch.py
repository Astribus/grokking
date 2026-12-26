import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_batch.sh"


def manifest(tmp_path, runs):
    m = tmp_path / "m.json"
    m.write_text(json.dumps({"name": "m", "defaults": {"p": 11, "d-model": 16, "n-heads": 2, "d-mlp": 16,
                                                         "steps": 3, "train-frac": 0.4, "root": str(tmp_path / "runs")},
                             "runs": runs}))
    return m


def run_script(tmp_path, m, *args):
    """Run the batch script; --root defaults to tmp_path/runs so neither runs nor logs touch the repo."""
    env = {**os.environ, "GROKKING_PYTHON": "python"}
    if "--root" not in args:
        args = (*args, "--root", str(tmp_path / "runs"))
    return subprocess.run(["bash", str(SCRIPT), str(m), *args], cwd=tmp_path, env=env, capture_output=True, text=True)


def test_batch_success(tmp_path):
    r = run_script(tmp_path, manifest(tmp_path, [{"run": "a", "seed": 0}, {"run": "b", "seed": 1}]), "-j", "2")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "all 2 runs completed" in r.stdout
    for name in "ab":
        assert json.loads((tmp_path / "runs" / name / "config.json").read_text())["status"] == "complete"


def test_batch_failure_propagates(tmp_path):
    m = manifest(tmp_path, [{"run": "a"}, {"run": "a2"}])
    assert run_script(tmp_path, m).returncode == 0
    # running again without --overwrite must fail for every run, and the script must say so
    r = run_script(tmp_path, m, "-j", "1")
    assert r.returncode == 1
    assert "2 of 2 runs FAILED" in r.stderr and "all" not in r.stdout.splitlines()[-1]


def test_batch_rejects_invalid_manifest_before_launch(tmp_path):
    r = run_script(tmp_path, manifest(tmp_path, [{"run": "a", "train-frac": 2.0}]))
    assert r.returncode != 0
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("bad", [["-j", "0"], ["-j", "x"], ["--threads", "0"], ["--nope"]])
def test_batch_rejects_bad_options(tmp_path, bad):
    assert run_script(tmp_path, manifest(tmp_path, [{"run": "a"}]), *bad).returncode == 2


def test_batch_root_option_and_log_location(tmp_path):
    other = tmp_path / "elsewhere" / "runs"
    other.parent.mkdir()
    r = run_script(tmp_path, manifest(tmp_path, [{"run": "a"}]), "--root", str(other))
    assert r.returncode == 0, r.stdout + r.stderr
    assert (other / "a" / "config.json").exists() and not (tmp_path / "runs" / "a").exists()
    assert (tmp_path / "elsewhere" / "logs" / "m" / "a.log").exists()


def test_export_removes_local_root_path_only():
    import importlib.util
    spec = importlib.util.spec_from_file_location("export_runs", ROOT / "scripts" / "export_runs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    obj = {"argv": ["--run", "a", "--root", "/some/local/dir/runs", "--seed", "1"], "config": {"run": "a"}}
    out = mod.portable_config(obj)
    assert out["argv"] == ["--run", "a", "--root", "<root>", "--seed", "1"] and out["config"] == obj["config"]
    assert obj["argv"][3] == "/some/local/dir/runs"                     # input not modified
