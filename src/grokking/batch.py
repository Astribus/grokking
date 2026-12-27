"""Train every run of an experiment manifest, several at a time.

    python -m grokking.batch experiments/structured.json [-j JOBS] [--threads N] [--root DIR] [--overwrite]

JOBS defaults to the number of CPU cores (or $GROKKING_JOBS); each run uses --threads CPU threads (default 1).
Runs go to DIR/<run> if --root is given (else the manifest's root, else runs/); logs go to
logs/<manifest name>/<run>.log next to DIR (default logs/). Every run spec is validated before anything is
launched. Each run is started as its own process with an argument list (no shell), so run names and values are
passed through exactly. Exit status: 0 if every run completed, 1 if any run failed or could not be started,
2 for bad options or an invalid manifest. Existing run directories are never reused unless --overwrite is given.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from grokking.experiments import load, train_args


def _positive(s: str) -> int:
    try:
        v = int(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {s!r}")
    if v < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {s!r}")
    return v


def parse(argv=None):
    ap = argparse.ArgumentParser(prog="run_batch", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("-j", "--jobs", type=_positive, default=None)
    ap.add_argument("--threads", type=_positive, default=1)
    ap.add_argument("--root", default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    if a.jobs is None:
        try:
            a.jobs = _positive(os.environ.get("GROKKING_JOBS") or str(os.cpu_count() or 2))
        except argparse.ArgumentTypeError as e:
            ap.error(f"GROKKING_JOBS {e}")
    return a


def run_one(args: list[str], log: Path) -> tuple[str, str]:
    """Train one run; returns (status, detail). Never raises: a launch error is reported as a failure."""
    try:
        with open(log, "w") as f:
            rc = subprocess.run([sys.executable, "-m", "grokking.train", *args],
                                stdout=f, stderr=subprocess.STDOUT).returncode
    except OSError as e:                       # could not start the process or open the log
        return "FAILED", f"could not launch: {e}"
    return ("ok", "") if rc == 0 else ("FAILED", f"exit code {rc}, see {log}")


def main(argv=None) -> int:
    a = parse(argv)
    if not Path(a.manifest).is_file():
        print(f"manifest not found: {a.manifest}", file=sys.stderr)
        return 2
    try:
        man = load(a.manifest)
        specs = train_args(man)               # validates every run before anything is launched
    except (ValueError, KeyError) as e:
        print(f"invalid manifest {a.manifest}: {e}", file=sys.stderr)
        return 2
    except SystemExit as e:                   # argparse rejected a run's options
        print(f"invalid manifest {a.manifest}: a run has invalid options", file=sys.stderr)
        return 2
    name = Path(a.manifest).stem
    logdir = (Path(a.root).parent / "logs" / name) if a.root else Path("logs") / name
    logdir.mkdir(parents=True, exist_ok=True)
    extra = ["--threads", str(a.threads)]
    if a.root:
        extra += ["--root", a.root]
    if a.overwrite:
        extra.append("--overwrite")
    jobs = []
    for spec in specs:
        run = spec[spec.index("--run") + 1]
        jobs.append((run, [*spec, *extra], logdir / f"{run}.log"))
    print(f"launching {len(jobs)} runs from {a.manifest}, {a.jobs} at a time, {a.threads} thread(s) each; "
          f"logs in {logdir}/", flush=True)
    failed = []
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        futures = [(run, pool.submit(run_one, args, log)) for run, args, log in jobs]
        for run, fut in futures:
            status, detail = fut.result()     # re-raises anything unexpected instead of hiding it
            print(f"{status:7s} {run}" + (f" ({detail})" if detail else ""), flush=True)
            if status != "ok":
                failed.append(run)
    if failed:
        print(f"{len(failed)} of {len(jobs)} runs FAILED:", file=sys.stderr)
        print("\n".join(failed), file=sys.stderr)
        return 1
    print(f"all {len(jobs)} runs completed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
