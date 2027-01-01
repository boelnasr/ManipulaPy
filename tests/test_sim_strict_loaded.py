#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Verify command order and model checks against a real PyBullet world."""

import math
import re
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from ManipulaPy import ManipulaPy_data
from ManipulaPy.sim import Simulation, _safety
from ManipulaPy.urdf import URDF

ARM = Path(__file__).parent / "urdf_fixtures" / "simple_arm.urdf"
LIMITS = [(-3, 3), (-3, 3)]


@pytest.fixture
def world():
    p = pytest.importorskip("pybullet")
    if not isinstance(p, types.ModuleType):
        pytest.skip("needs the real pybullet")
    client = p.connect(p.DIRECT)
    try:
        yield p, client
    finally:
        if p.isConnected(physicsClientId=client):
            p.disconnect(physicsClientId=client)


def test_strict_commands_and_readings_use_the_selected_world_and_order(world):
    p, untouched = world
    p.createMultiBody(physicsClientId=untouched)
    client = p.connect(p.DIRECT)
    try:
        sim = Simulation(
            str(ARM),
            LIMITS,
            physics_client=client,
            strict=True,
            joint_names=["joint2", "joint1"],
        )
        assert sim.joint_names == ("joint2", "joint1")
        assert sim.non_fixed_joints == [1, 0]
        assert p.getNumBodies(physicsClientId=untouched) == 1
        # The narrower joint2 limit follows its name, even in slot zero.
        with pytest.raises(ValueError, match="position limits"):
            sim.set_joint_positions([2.0, 0.0])
        p.setGravity(0, 0, 0, physicsClientId=client)
        sim.set_joint_positions([0.25, -0.5])
        for _ in range(250):
            p.stepSimulation(physicsClientId=client)
        assert sim.get_joint_positions() == pytest.approx([0.25, -0.5], abs=1e-4)
        joints = p.getJointStates(sim.robot_id, [0, 1], physicsClientId=client)
        assert [j[0] for j in joints] == pytest.approx([-0.5, 0.25], abs=1e-4)
        with pytest.raises(ValueError, match="joint order"):
            sim.initialize_robot()
        assert getattr(sim, "dynamics", None) is None
    finally:
        p.disconnect(physicsClientId=client)


@pytest.mark.parametrize(
    "names", [["joint1", "joint1"], ["joint2"], ["joint2", "typo"]]
)
def test_bad_joint_order_rejected_before_reset(world, names):
    p, client = world
    p.createMultiBody(physicsClientId=client)
    with pytest.raises(ValueError, match="joint_names"):
        Simulation(
            str(ARM), LIMITS, physics_client=client, strict=True, joint_names=names
        )
    assert p.getNumBodies(physicsClientId=client) == 1


def test_strict_binding_removes_robot_when_backend_returns_wrong_name(
    world, monkeypatch
):
    p, client = world
    get_info = p.getJointInfo

    def renamed_joint(body, index, **kwargs):
        info = get_info(body, index, **kwargs)
        return (info[0], b"unexpected", *info[2:]) if index == 0 else info

    monkeypatch.setattr(p, "getJointInfo", renamed_joint)
    with pytest.raises(ValueError, match="unexpected"):
        Simulation(str(ARM), LIMITS, physics_client=client, strict=True)
    assert p.getNumBodies(physicsClientId=client) == 1  # only the ground plane
    assert p.getNumJoints(0, physicsClientId=client) == 0


def test_matching_controller_binds_but_later_index_changes_block_commands(world):
    _, client = world
    sim = Simulation(str(ARM), LIMITS, physics_client=client, strict=True)
    sim.initialize_robot()
    assert sim.dynamics is not None
    sim.non_fixed_joints.reverse()
    with pytest.raises(ValueError, match="order changed"):
        sim.set_joint_positions([0.1, 0.2])


DATA = Path(ManipulaPy_data.__file__).parent


def _load(world, path, **kwargs):
    p, client = world
    robot = URDF.load(path, load_meshes=False).to_serial_manipulator()
    return Simulation(str(path), robot.joint_limits, physics_client=client, **kwargs)


@pytest.fixture
def warnings_seen(monkeypatch):
    seen = []
    monkeypatch.setattr(_safety._logger, "warning", seen.append)
    return seen


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "path",
    [
        "fanuc/lrmate200ib.urdf",  # no effort limits, no mass
        "franka_panda/panda.urdf",  # fingers, and zero outside the joint 4 range
        "kinova/jaco/jaco_6dof.urdf",  # fingers that are not in joint_limits
        "robotiq/robotiq_2f_85.urdf",  # mimic joints
        "universal_robots/ur5/ur5.urdf",
    ],
)
def test_default_mode_keeps_working_with_incomplete_models(world, path):
    p, client = world
    sim = _load(world, DATA / path)
    sim.set_joint_positions(sim.home_position)
    sim.step_simulation()
    sim.initialize_robot()
    assert sim.dynamics is not None
    joints = [
        p.getJointInfo(sim.robot_id, i, physicsClientId=client)
        for i in sim.non_fixed_joints
    ]
    for value, info in zip(sim.home_position, joints):
        assert info[8] > info[9] or info[8] <= value <= info[9]


def _motors(p, monkeypatch):
    calls = []
    real = p.setJointMotorControl2
    monkeypatch.setattr(
        p,
        "setJointMotorControl2",
        lambda *a, **k: (calls.append(k), real(*a, **k))[1],
    )
    return calls


def test_default_mode_clips_to_the_urdf_ratings(world, monkeypatch, warnings_seen):
    p, _ = world
    sim = _load(world, DATA / "universal_robots/ur5/ur5.urdf")
    calls = _motors(p, monkeypatch)
    sim.set_joint_positions([9.0, 0, 0, 0, 0, 0])
    sim.set_joint_positions([9.0, 0, 0, 0, 0, 0])
    assert calls[0]["targetPosition"] == pytest.approx(
        sim._mapping.position_limits[0][1]
    )
    assert [c["force"] for c in calls[:6]] == [150, 150, 150, 28, 28, 28]
    assert [c["maxVelocity"] for c in calls[:6]] == list(sim._mapping.velocity_limits)
    assert len([m for m in warnings_seen if "clipped" in m]) == 1


def test_missing_effort_falls_back_with_a_warning(world, monkeypatch, warnings_seen):
    p, _ = world
    with pytest.warns(UserWarning):
        sim = _load(world, DATA / "fanuc/lrmate200ib.urdf")
        sim.initialize_robot()
    calls = _motors(p, monkeypatch)
    sim.set_joint_positions(sim.home_position)
    assert {c["force"] for c in calls} == {1000.0}
    assert any("torque_limits" in m for m in warnings_seen)
    sim.set_joint_positions(sim.home_position, forces=[5.0] * 6)
    assert {c["force"] for c in calls[6:]} == {5.0}


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_nonfinite_commands_never_reach_a_motor(world, monkeypatch, strict, bad):
    p, _ = world
    sim = _load(world, ARM, strict=strict)
    calls = _motors(p, monkeypatch)
    for command in (sim.set_joint_positions, lambda q: sim.run_trajectory([[0, 0], q])):
        with pytest.raises(ValueError, match="positions"):
            command([0.0, bad])
    with pytest.raises(ValueError, match="forces"):
        sim.set_joint_positions([0.0, 0.0], forces=[1.0, bad])
    assert not calls


def test_float32_rounding_at_a_limit_is_not_an_error(world):
    sim = _load(world, ARM, strict=True)
    upper = np.nextafter(np.float32(sim._mapping.position_limits[0][1]), np.float32(9))
    sim.set_joint_positions(np.array([upper, 0], dtype=np.float32))


@pytest.mark.parametrize(
    "path",
    [
        "fanuc/crx5ia_support/crx5ia.urdf",
        "kinova/gen3/gen3.urdf",
        "universal_robots/ur5e/ur5e.urdf",
        "xarm/xarm6_robot.urdf",
    ],
)
def test_complete_models_pass_strict_mode(world, path):
    matches = list(DATA.rglob(Path(path).name))
    assert len(matches) == 1
    sim = _load(world, matches[0], strict=True)
    sim.initialize_robot()
    sim.set_joint_positions(sim.home_position)


def _arm_variant(tmp_path, old, new, name="arm.urdf"):
    text = ARM.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / name
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    return path


def _simulation(world, path, **kwargs):
    return Simulation(str(path), LIMITS, physics_client=world[1], **kwargs)


def test_inverted_urdf_limits_mean_unlimited_as_in_pybullet(
    world, tmp_path, monkeypatch, warnings_seen
):
    text = ARM.read_text(encoding="utf-8")
    limit = re.search(r"<limit[^>]*>", text).group()
    inverted = re.sub(r'upper="[^"]*"', 'upper="-1"', limit)
    inverted = re.sub(r'lower="[^"]*"', 'lower="0"', inverted)
    path = _arm_variant(tmp_path, limit, inverted)
    sim = _simulation(world, path)
    calls = _motors(world[0], monkeypatch)
    sim.set_joint_positions([0.5, 0.0])
    assert calls[0]["targetPosition"] == 0.5
    assert any("lower > upper" in m for m in warnings_seen)
    with pytest.raises(ValueError):
        _simulation(world, path, strict=True)


def test_file_that_cannot_be_checked_loads_only_without_strict(
    world, tmp_path, warnings_seen
):
    path = _arm_variant(tmp_path, "</robot>", "</robot>", "arm.xacro.urdf")
    sim = _simulation(world, path)
    sim.set_joint_positions([0.1, 0.1])
    assert any("not applied" in m for m in warnings_seen)
    with pytest.raises(ValueError):
        _simulation(world, path, strict=True)


@pytest.mark.parametrize("name", ["effort", "velocity"])
def test_negative_urdf_rating_counts_as_missing(world, tmp_path, name):
    text = ARM.read_text(encoding="utf-8")
    old = re.search(rf'{name}="[^"]*"', text).group()
    path = _arm_variant(tmp_path, old, f'{name}="-1"')
    _simulation(world, path).set_joint_positions([0.1, 0.1])
    with pytest.raises(ValueError):
        _simulation(world, path, strict=True)


def test_torque_limits_are_checked_on_command_in_default_mode(world, monkeypatch):
    p, _ = world
    calls = _motors(p, monkeypatch)
    sim = _simulation(world, ARM, torque_limits=[(-1, 1)])
    with pytest.raises(ValueError, match="torque_limits"):
        sim.set_joint_positions([0.1, 0.1])
    assert not calls
    sim.torque_limits = [(0, 0), (0, 0.5)]
    sim.set_joint_positions([0.1, 0.1])
    assert [c["force"] for c in calls] == [0, 0.5]
    with pytest.raises(ValueError, match="torque_limits"):
        _simulation(world, ARM, torque_limits=[(0, 0), (0, 0.5)], strict=True)


def test_none_limit_keeps_the_other_limits(world, monkeypatch):
    p, client = world
    sim = Simulation(str(ARM), [(-0.2, 0.2), (None, None)], physics_client=client)
    calls = _motors(p, monkeypatch)
    sim.set_joint_positions([1.0, 0.5])
    assert [c["targetPosition"] for c in calls] == [0.2, 0.5]


def test_sliders_start_inside_the_limits(world, monkeypatch):
    p, client = world
    limits = [(0.5, 1.0), (-1.0, -0.5)]
    sim = Simulation(str(ARM), limits, physics_client=client, strict=True)
    starts = []
    monkeypatch.setattr(
        p, "addUserDebugParameter", lambda n, lo, hi, x, **k: starts.append(x) or 1
    )
    sim.add_joint_parameters()
    assert starts == [0.5, -0.5]


def _slider_sim(limits):
    """A simulation without a mapping: only joint_limits bound the sliders."""
    return types.SimpleNamespace(
        joint_limits=limits, non_fixed_joints=list(range(len(limits)))
    )


@pytest.mark.parametrize(
    "limit, expected",
    [
        ((10, 20), [10, 20]),
        ((-20, -10), [-20, -10]),
        ((-9.0, 9.0), [-9.0, 9.0]),
        ((10, np.inf), [10, 10 + 2 * np.pi]),
        ((-np.inf, -10), [-10 - 2 * np.pi, -10]),
        ((-1, np.inf), [-1, 2 * np.pi]),
        ((None, 1), [-2 * np.pi, 1]),
        ((-np.inf, np.inf), [-2 * np.pi, 2 * np.pi]),
    ],
)
def test_slider_ranges_keep_finite_limits(limit, expected):
    assert _safety.slider_ranges(_slider_sim([limit])) == [expected]


def test_slider_ranges_without_any_limits():
    sim = _slider_sim([(0, 1)])
    sim.joint_limits = None
    assert _safety.slider_ranges(sim) == [[-2 * np.pi, 2 * np.pi]]


def test_widget_ranges_stay_finite_and_ordered_in_float32():
    ranges = _safety.widget_ranges([(-1e308, 1e308), (0, 0), (10, 10 + 1e-10)])
    for low, high in ranges:
        low, high = np.float32(low), np.float32(high)
        assert np.isfinite([low, high]).all() and low < high
    assert _safety.widget_ranges([]) == []


def _float32_sliders(p, monkeypatch):
    """The PyBullet GUI keeps slider values as float32. DIRECT mode has none."""
    sliders = []

    def add(name, low, high, start, **kwargs):
        sliders.append(tuple(float(np.float32(v)) for v in (low, high, start)))
        return len(sliders) - 1

    monkeypatch.setattr(p, "addUserDebugParameter", add)
    return sliders


@pytest.mark.parametrize(
    "lower, upper",
    # None of 100.1, 200.3 and 0.7 is a float32.
    [(10, 20), (100.1, 200.3), (-200.3, -100.1), (0.1, 0.7)],
)
def test_strict_commands_accept_the_whole_slider(
    world, tmp_path, monkeypatch, lower, upper
):
    p, client = world
    text = ARM.read_text(encoding="utf-8")
    text = text.replace('type="revolute"', 'type="prismatic"', 1)
    text = re.sub(r'lower="[^"]*"', f'lower="{lower}"', text, count=1)
    text = re.sub(r'upper="[^"]*"', f'upper="{upper}"', text, count=1)
    path = tmp_path / "prismatic.urdf"
    path.write_text(text, encoding="utf-8")
    sim = Simulation(str(path), [(None, None)] * 2, physics_client=client, strict=True)
    sliders = _float32_sliders(p, monkeypatch)
    sim.add_joint_parameters()
    low, high, start = sliders[0]
    # The GUI crashes unless min < max.
    assert low < high
    assert low <= start <= high
    assert low == pytest.approx(lower, abs=2e-5)
    assert high == pytest.approx(upper, abs=2e-5)
    for value in (low, high, start):
        sim.set_joint_positions([value, sliders[1][2]])


def test_locked_joint_gets_a_usable_slider(world, monkeypatch):
    p, client = world
    limits = [(0.5, 0.5), (None, None)]
    sim = Simulation(str(ARM), limits, physics_client=client, strict=True)
    sliders = _float32_sliders(p, monkeypatch)
    sim.add_joint_parameters()
    low, high, start = sliders[0]
    assert low == start == 0.5 < high
    sim.set_joint_positions([high, sliders[1][2]])


@pytest.mark.parametrize("value", [100.0, 100.1, -100.1, 3.1])
def test_locked_joint_command_is_exact_for_the_whole_slider(world, monkeypatch, value):
    """No float32 lies within the position tolerance of 100.1."""
    p, client = world
    sim = Simulation(str(ARM), [(None, None)] * 2, physics_client=client)
    sim.joint_limits = [(value, value), (-1.0, 1.0)]
    sim._mapping = None
    sliders = _float32_sliders(p, monkeypatch)
    sim.add_joint_parameters()
    for column in range(3):
        monkeypatch.setattr(
            p, "readUserDebugParameter", lambda i, **kw: sliders[i][column]
        )
        command = sim.get_joint_parameters()
        assert command[0] == value
        assert -1.0 <= command[1] <= 1.0


@pytest.mark.parametrize("value", [1e308, -1e308])
def test_widget_ranges_are_finite_for_a_huge_locked_joint(value):
    low, high = np.float32(_safety.widget_ranges([(value, value)])[0])
    assert np.isfinite([low, high]).all() and low < high


def test_interpreter_exit_is_quiet():
    if not isinstance(pytest.importorskip("pybullet"), types.ModuleType):
        pytest.skip("needs the real pybullet")
    code = (
        "import pybullet as p; from ManipulaPy.sim import Simulation; "
        f"s = Simulation({str(ARM)!r}, {LIMITS!r}, physics_client=p.connect(p.DIRECT))"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr
    assert "Traceback" not in done.stderr
