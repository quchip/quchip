"""Contracts for benchmark validation and reporting."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.reporting import load_result


METRICS = {
    "cold_build_s": 0.4,
    "build_s": 0.3,
    "first_solve_s": 0.2,
    "warm_solve_s": 0.1,
}


def _document() -> dict[str, object]:
    rows = []
    for family in ("qutip", "dynamiqs"):
        for n in (1, 2):
            for path, scale in (("head", 1.1), ("base", 1.0), ("native", 0.8)):
                row = {
                    "N": n,
                    "levels": 3,
                    "dim": 3**n,
                    "family": family,
                    "path": path,
                    "status": "ok",
                    "parity": 0.0,
                }
                row.update({name: value * scale * n for name, value in METRICS.items()})
                rows.append(row)
    return {
        "schema_version": 3,
        "complete": True,
        "provenance": {
            "head_commit": "a" * 40,
            "base_commit": "b" * 40,
            "parity_tol": 1e-5,
        },
        "rows": rows,
    }


@pytest.mark.parametrize("status", ["parity-fail", "error"])
def test_load_result_rejects_failed_measurements(tmp_path: Path, status: str) -> None:
    """Keep worker failures visible in both the exit status and job summary."""
    document = _document()
    document["complete"] = False
    document["rows"][0].update(status=status, error="failed benchmark cell")  # type: ignore[index]
    path = tmp_path / "result.json"
    path.write_text(json.dumps(document))

    with pytest.raises(ValueError, match=f"qutip/head/N=1: {status}"):
        load_result(path)
    summary = tmp_path / "summary.md"
    result = subprocess.run(
        [sys.executable, str(Path(__file__).parents[1] / "benchmarks/closed_system.py"),
         "report", "--data", str(path), "--summary", str(summary)],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "failed benchmark cell" in summary.read_text()


@pytest.mark.validation
def test_benchmark_solves_current_api_without_state_history() -> None:
    """Benchmark the current storage contract against native population traces."""
    import numpy as np

    from benchmarks.closed_system import (
        PARITY_TOL,
        _build_native_qutip,
        _build_quchip,
        _solve_native_qutip,
        _solve_quchip,
    )

    problem, labels = _build_quchip(1, 3, "qutip")
    assert problem.states == "none"
    measured = _solve_quchip((problem, labels))
    reference = _solve_native_qutip(_build_native_qutip(1, 3))
    np.testing.assert_allclose(measured, reference, atol=PARITY_TOL, rtol=0)
