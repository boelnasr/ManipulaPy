#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Contracts for Benchmark/backend_speed_benchmark.py."""

import importlib.util
import sys
import types
from pathlib import Path

_SCRIPT = (
    Path(__file__).resolve().parents[1] / "Benchmark" / "backend_speed_benchmark.py"
)


def _load_script():
    spec = importlib.util.spec_from_file_location("backend_speed_benchmark", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_torch_sync_waits_on_the_requested_cuda_device(monkeypatch) -> None:
    """With --device cuda:1 the timer must wait for cuda:1, not the current one."""
    synced = []
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(
        synchronize=lambda device=None: synced.append(device)
    )
    monkeypatch.setitem(sys.modules, "torch", torch)

    _load_script().make_sync("torch", "cuda:1")(None)

    assert synced == ["cuda:1"]
