#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The settling time printed by Examples/basic_examples/control_basic_demo.py.

A response that crosses the 2% band while it still oscillates has not settled:
the settling time is the time after which it stays in the band.
"""

import importlib.util
import logging
import shutil
from pathlib import Path

import numpy as np
import pytest

from ManipulaPy.control import ManipulatorController

DEMO = (
    Path(__file__).resolve().parents[1]
    / "Examples"
    / "basic_examples"
    / "control_basic_demo.py"
)


@pytest.fixture
def demo(tmp_path):
    """A demo object without a robot, imported from a copy of the script.

    The script creates its output folder next to itself on import.
    """
    script = shutil.copy(DEMO, tmp_path)
    spec = importlib.util.spec_from_file_location("control_basic_demo_copy", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    instance = object.__new__(module.BasicControlDemo)
    instance.controller = ManipulatorController(None)
    return instance


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        # Passes through the band at 0.1 s, settles at 0.3 s.
        ([0.0, 1.0, 1.3, 1.0, 1.0], "0.300s"),
        # The same step downwards.
        ([0.0, -1.0, -1.3, -1.0, -1.0], "0.300s"),
        # Crosses the band and ends outside it.
        ([0.0, 1.0, 1.3, 1.2, 1.1], "n/a (never settled)"),
    ],
    ids=["overshoot", "negative-step", "never-settles"],
)
def test_settling_time_is_when_the_response_stays_in_the_band(
    demo, caplog, response, expected
) -> None:
    time_hist = np.arange(len(response)) * 0.1
    positions = np.array(response)[:, None]
    target = np.array([np.sign(response[1]) * 1.0])

    with caplog.at_level(logging.INFO):
        demo.analyze_step_response(time_hist, positions, target)

    assert f"Settling time: {expected}" in caplog.text
