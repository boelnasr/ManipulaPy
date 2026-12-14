"""Run a CPU-mode test in a child process when this process has a live GPU.

``ManipulaPy.cuda_kernels`` picks its real CUDA implementations or its CPU
stand-ins once, at import time, so a CPU-mode contract cannot be checked in a
process that imported it with a working GPU, and monkeypatching
``CUDA_AVAILABLE`` afterwards does not swap the functions. Such a test re-runs
itself in a child with ``NUMBA_DISABLE_CUDA=1`` instead of skipping: the GPU
jobs fail on any skipped test (issue #86).
"""

from __future__ import annotations

import os
import subprocess  # nosec B404  # runs only this repository's pytest
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]


def run_in_cpu_mode(test_file: str, test_name: str) -> None:
    """Run ``test_file::test_name`` with CUDA disabled and assert it passed."""
    # In the child CUDA must be off; if it is not, fail instead of recursing.
    assert (
        os.environ.get("NUMBA_DISABLE_CUDA") != "1"
    ), "NUMBA_DISABLE_CUDA=1 left CUDA available"
    env = {**os.environ, "NUMBA_DISABLE_CUDA": "1"}
    env.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run(  # nosec B603  # fixed argv, no shell
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-o",
            "addopts=",
            f"{Path(test_file).resolve()}::{test_name}",
        ],
        cwd=_REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    output = result.stdout[-4000:] + result.stderr[-4000:]
    assert result.returncode == 0, output
    assert "1 passed" in result.stdout, output
