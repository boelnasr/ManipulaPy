#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Runtime messages state no speedup figure that a measurement does not back.

The measured GPU paths are not 40x faster than the CPU (docs/benchmarks/), and
a default planner runs on the CPU. Public names that carry the figure, such as
``setup_cuda_environment_for_40x_speedup`` and the ``recommended_for_40x``
config key, stay for compatibility.
"""

import ast
import re
from pathlib import Path

import pytest

from ManipulaPy.cuda_kernels import registry

ROOT = Path(__file__).resolve().parents[1] / "ManipulaPy"
# A speedup figure: "40x", "40x+", "10-20x", but not a name like "cuda12x".
FIGURE = re.compile(r"(?<![\w-])\d+(?:-\d+)?x\b")
# benchmarks.py prints speedups it has just measured, so its figures are data.
MEASURING_MODULES = {ROOT / "planning" / "benchmarks.py"}
# Messages whose figure is a measured ratio: the CPU time of the last CPU run
# over the time this GPU run took.
MEASURED_MESSAGES = {("trajectory.py", "🎯 Achieved 9x speedup over CPU!")}
MESSAGE_CALLS = {"print", "warn", "debug", "info", "warning", "error", "critical"}


def _message_strings(path: Path):
    """String constants passed to print, logging, warnings or a raised error."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        call = None
        if isinstance(node, ast.Call):
            func = node.func
            name = (
                func.attr
                if isinstance(func, ast.Attribute)
                else getattr(func, "id", "")
            )
            if name in MESSAGE_CALLS:
                call = node
        elif isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            call = node.exc
        if call is None:
            continue
        for arg in call.args:
            for part in ast.walk(arg):
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    yield part.lineno, part.value
                elif isinstance(part, ast.JoinedStr):
                    # An f-string, with each formatted value read as a number,
                    # so f"For {target}x speedup" reads "For 9x speedup".
                    yield part.lineno, "".join(
                        v.value if isinstance(v, ast.Constant) else "9"
                        for v in part.values
                    )


@pytest.mark.parametrize(
    "path",
    sorted(
        p
        for folder in ("cuda_kernels", "planning")
        for p in (ROOT / folder).glob("*.py")
        if p not in MEASURING_MODULES
    ),
    ids=lambda p: f"{p.parent.name}/{p.name}",
)
def test_runtime_messages_name_no_speedup_figure(path: Path) -> None:
    claims = [
        f"{path.name}:{line}: {text!r}"
        for line, text in _message_strings(path)
        if FIGURE.search(text) and (path.name, text) not in MEASURED_MESSAGES
    ]
    assert not claims, "\n".join(claims)


@pytest.mark.parametrize(
    ("N", "num_joints"),
    [(20000, 6), (5000, 6), (100, 6)],
    ids=["fills-the-gpu", "partly-fills", "too-small"],
)
def test_performance_recommendations_name_no_speedup_figure(
    monkeypatch, capsys, N: int, num_joints: int
) -> None:
    # Elements per SM, with 10 SMs: 12000, 3000 and 60, one per branch.
    monkeypatch.setattr(registry, "CUDA_AVAILABLE", True)
    monkeypatch.setattr(
        registry, "get_gpu_properties", lambda: {"multiprocessor_count": 10}
    )
    monkeypatch.setattr(registry, "auto_select_optimal_kernel", lambda *a: "standard")
    registry.print_performance_recommendations(N, num_joints)
    out = capsys.readouterr().out
    assert out
    assert not FIGURE.search(out), out


def test_performance_recommendations_without_cuda_name_no_speedup_figure(
    monkeypatch, capsys
) -> None:
    monkeypatch.setattr(registry, "CUDA_AVAILABLE", False)
    registry.print_performance_recommendations(1000, 6)
    out = capsys.readouterr().out
    assert "CUDA not available" in out
    assert not FIGURE.search(out), out
