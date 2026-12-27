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


def test_batch_rejects_unsafe_run_names_before_launch(tmp_path):
    r = run_script(tmp_path, manifest(tmp_path, [{"run": "ok"}, {"run": "x $(touch pwned)"}]))
    assert r.returncode == 2
    assert not (tmp_path / "runs").exists() and not (tmp_path / "pwned").exists()


def test_batch_starts_each_run_with_an_argument_list(tmp_path, monkeypatch):
    """Each run is one process started from a list of arguments (no shell string to re-parse)."""
    from grokking import batch
    seen = []

    class Done:
        returncode = 0

    def fake_run(cmd, **kw):
        assert isinstance(cmd, list) and "shell" not in kw
        seen.append(cmd)
        return Done()
    monkeypatch.setattr(batch.subprocess, "run", fake_run)
    m = manifest(tmp_path, [{"run": "a", "seed": 3}])
    assert batch.main([str(m), "--root", str(tmp_path / "runs with space"), "--threads", "2"]) == 0
    (cmd,) = seen
    assert cmd[1:3] == ["-m", "grokking.train"]
    assert cmd[cmd.index("--run") + 1] == "a" and cmd[cmd.index("--seed") + 1] == "3"
    assert cmd[cmd.index("--root", cmd.index("--threads")) + 1] == str(tmp_path / "runs with space")


def test_batch_reports_launch_failures(tmp_path, monkeypatch, capsys):
    """A process that cannot be started counts as a failed run (exit 1); it is never silently skipped."""
    from grokking import batch

    def boom(*a, **k):
        raise OSError("no such interpreter")
    monkeypatch.setattr(batch.subprocess, "run", boom)
    m = manifest(tmp_path, [{"run": "a"}, {"run": "b"}])
    assert batch.main([str(m), "--root", str(tmp_path / "runs"), "-j", "2"]) == 1
    err = capsys.readouterr()
    assert "2 of 2 runs FAILED" in err.err and "could not launch" in err.out


def test_batch_unexpected_errors_propagate(tmp_path, monkeypatch):
    """An error outside a run (here: the log directory cannot be created) stops the batch with an exception."""
    from grokking import batch
    (tmp_path / "logs").write_text("not a directory")
    m = manifest(tmp_path, [{"run": "a"}])
    with pytest.raises(OSError):
        batch.main([str(m), "--root", str(tmp_path / "runs")])


def test_cli_dispatch_returns_batch_exit_code(tmp_path):
    m = manifest(tmp_path, [{"run": "a"}])
    ok = subprocess.run([os.sys.executable, "-c", "import sys; from grokking import main; main(sys.argv[1:])", "batch", str(m), "--root", str(tmp_path / "runs")],
                        cwd=tmp_path, capture_output=True, text=True)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    again = subprocess.run([os.sys.executable, "-c", "import sys; from grokking import main; main(sys.argv[1:])", "batch", str(m), "--root", str(tmp_path / "runs")],
                           cwd=tmp_path, capture_output=True, text=True)
    assert again.returncode == 1
