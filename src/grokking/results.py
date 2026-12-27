"""Write analysis results with provenance attached.

Every JSON under results/ carries: the analysis code version (git commit + dirty flag), software and
hardware info, and for each run analysed its config, science hash, status and the code version that
trained it. Numbers in the README are copied from these files.
"""
from __future__ import annotations

import math
from pathlib import Path

from grokking.config import provenance, write_json_atomic


def _clean(obj):
    """Replace NaN / inf with None so the output is standard JSON; convert tuples to lists."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def run_record(run) -> dict:
    return {"run": run.name, "config": run.cfg.to_dict(), "science_hash": run.cfg.science_hash(),
            "status": run.meta.get("status", "legacy" if run.legacy else "unknown"),
            "trained_with": run.meta.get("provenance"), "legacy_notes": run.cfg.notes if run.legacy else []}


def save_result(path: Path, result: dict, runs=()) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, _clean({"analysis_provenance": provenance(), "runs": [run_record(r) for r in runs],
                                    "result": result}))
    return path
