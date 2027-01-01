#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Inverse dynamics of a whole trajectory against the call for each sample.

Units: rad (m for prismatic joints), rad/s, rad/s^2, N m (N), gravity m/s^2,
the tip wrench ``[moment; force]`` in the space frame.

Copyright (c) 2025 Mohamed Aboelnasr
Licensed under the GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)
"""

import logging
import warnings
from unittest.mock import Mock

import numpy as np
import pytest

from ManipulaPy.dynamics import ManipulatorDynamics, rnea
from ManipulaPy.ManipulaPy_data import get_robot_urdf, list_robots
from ManipulaPy.path_planning import OptimizedTrajectoryPlanning
from ManipulaPy.planning import trajectory_dynamics
from ManipulaPy.urdf_processor import URDFToSerialManipulator

_BLOCK = 512  # rnea._BLOCK, spelled out so that the test fails first
RTOL = 1e-10
G = np.array([1.3, -4.0, -8.7])  # not along an axis
FTIP = np.array([0.3, -0.2, 0.1, 2.0, -1.0, 0.5])


def _skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def _pose(rng) -> np.ndarray:
    T = np.eye(4)
    axis = rng.normal(size=3)
    K = _skew(axis / np.linalg.norm(axis))
    angle = rng.uniform(-3, 3)
    T[:3, :3] += np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
    T[:3, 3] = rng.uniform(-0.5, 0.5, 3)
    return T


def _synthetic() -> ManipulatorDynamics:
    """Revolute, prismatic, revolute, prismatic, revolute; frames anywhere."""
    rng = np.random.default_rng(7)
    screws, frames, inertias = [], [], []
    for i in range(5):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        point = rng.uniform(-0.5, 0.5, 3)
        if i % 2:
            screws.append(np.r_[np.zeros(3), axis])
        else:
            screws.append(np.r_[axis, -np.cross(axis, point)])
        frames.append(_pose(rng))
        A = rng.normal(size=(3, 3))
        G_i = np.zeros((6, 6))
        G_i[:3, :3] = A @ A.T + np.eye(3)
        G_i[3:, 3:] = rng.uniform(0.2, 3.0) * np.eye(3)
        inertias.append(G_i)
    S = np.array(screws).T
    return ManipulatorDynamics(
        M_list=_pose(rng),
        omega_list=S[:3],
        r_list=np.zeros((3, 5)),
        b_list=np.zeros((3, 5)),
        S_list=S,
        B_list=S,
        Glist=inertias,
        Mlist_per_link=frames,
    )


def _motion(n: int, count: int, dtype=np.float64, seed: int = 0):
    rng = np.random.default_rng(seed)
    return tuple(
        rng.uniform(-limit, limit, size=(count, n)).astype(dtype)
        for limit in (3.0, 2.0, 5.0)
    )


def _single(dyn, q, dq, ddq, g=G, Ftip=FTIP) -> np.ndarray:
    rows = [dyn.inverse_dynamics(*row, g, Ftip) for row in zip(q, dq, ddq)]
    return np.array(rows, dtype=np.float64).reshape(q.shape)


def _assert_close(actual, expected) -> None:
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=1e-12)


@pytest.mark.parametrize("name", list_robots())
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_bundled_robot_torques(name, dtype) -> None:
    logger = logging.getLogger("ManipulaPy")
    level = logger.level
    logger.setLevel(logging.ERROR)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            processor = URDFToSerialManipulator(get_robot_urdf(name), load_meshes=False)
    finally:
        logger.setLevel(level)
    dyn = processor.dynamics
    limits = np.array(processor.serial_manipulator.joint_limits, dtype=float)
    limits[~np.isfinite(limits).all(axis=1)] = (-np.pi, np.pi)
    rng = np.random.default_rng(1)
    q = rng.uniform(*limits.T, size=(20, len(limits))).astype(dtype)
    _, dq, ddq = _motion(len(limits), 20, dtype)

    batch = rnea._inverse_dynamics_batch(dyn, q, dq, ddq, G, FTIP)

    assert batch.dtype == np.float64
    _assert_close(batch, _single(dyn, q, dq, ddq))


@pytest.mark.parametrize(
    "g, Ftip",
    [
        (G, FTIP),
        (np.array([9.81, 0.0, 0.0]), np.zeros(6)),
        (np.zeros(3), FTIP.astype(np.float32)),
    ],
)
def test_prismatic_joints_any_gravity_and_wrench(g, Ftip) -> None:
    dyn = _synthetic()
    q, dq, ddq = _motion(5, 30)

    _assert_close(
        rnea._inverse_dynamics_batch(dyn, q, dq, ddq, g, Ftip),
        _single(dyn, q, dq, ddq, g, Ftip),
    )


# --- the planner ---------------------------------------------------------------


def _planner(dyn, limit: float = np.inf) -> OptimizedTrajectoryPlanning:
    planner = OptimizedTrajectoryPlanning.__new__(OptimizedTrajectoryPlanning)
    planner.dynamics = dyn
    planner.torque_limits = np.array([[-limit, limit]] * 5, dtype=np.float32)
    planner.performance_stats = {"cpu_calls": 0, "total_cpu_time": 0.0}
    return planner


def _loop_of_1_5_2(dyn, q, dq, ddq, g, Ftip, limit=np.inf):
    """The old loop: torques and the warnings' indices."""
    rows, failed = [], []
    for i in range(q.shape[0]):
        try:
            torques = dyn.inverse_dynamics(q[i], dq[i], ddq[i], g, Ftip)
            rows.append(np.asarray(torques, dtype=np.float32))
        except Exception:
            failed.append(i)
            rows.append(np.zeros(q.shape[1], dtype=np.float32))
    rows = np.stack(rows) if rows else np.zeros(q.shape, dtype=np.float32)
    return np.clip(rows, -limit, limit), failed


def _run(planner, q, dq, ddq, g=G, Ftip=FTIP):
    logger = Mock()
    original = trajectory_dynamics._runtime.logger
    trajectory_dynamics._runtime.logger = logger
    try:
        result = planner.inverse_dynamics_trajectory(q, dq, ddq, g, Ftip)
    finally:
        trajectory_dynamics._runtime.logger = original
    failed = [
        int(call.args[0].split("at point ")[1].split(":")[0])
        for call in logger.warning.call_args_list
    ]
    return result, failed


def _assert_same_as_loop(planner, dyn, q, dq, ddq, limit=np.inf, Ftip=FTIP):
    result, failed = _run(planner, q, dq, ddq, Ftip=Ftip)
    expected, expected_failed = _loop_of_1_5_2(dyn, q, dq, ddq, G, Ftip, limit)
    assert result.dtype == np.float32 and result.shape == expected.shape
    np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)
    assert failed == expected_failed
    return result, failed


@pytest.mark.parametrize("count", [0, 1, _BLOCK - 1, _BLOCK, _BLOCK + 1])
def test_block_boundaries(count) -> None:
    assert rnea._BLOCK == _BLOCK
    dyn = _synthetic()
    q, dq, ddq = _motion(5, count, np.float32)

    _assert_same_as_loop(_planner(dyn), dyn, q, dq, ddq)


def test_plain_dynamics_is_not_called_for_each_sample(monkeypatch) -> None:
    dyn = _synthetic()
    calls = []
    original = rnea._inverse_dynamics_batch

    def record(*args):
        calls.append(len(args[1]))
        return original(*args)

    monkeypatch.setattr(rnea, "_inverse_dynamics_batch", record)

    _run(_planner(dyn), *_motion(5, _BLOCK + 3))

    assert calls == [_BLOCK, 3]


def test_torques_are_clipped_to_the_limits() -> None:
    dyn = _synthetic()
    result, _ = _assert_same_as_loop(_planner(dyn, 5.0), dyn, *_motion(5, 20), 5.0)
    assert np.abs(result).max() == 5.0


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("which", [0, 1, 2])
def test_one_non_finite_sample_keeps_the_others(which, bad) -> None:
    dyn = _synthetic()
    motion = _motion(5, 9)
    motion[which][4, 2] = bad

    with np.errstate(all="ignore"):
        result, failed = _assert_same_as_loop(_planner(dyn), dyn, *motion)

    assert not failed and np.isfinite(np.delete(result, 4, axis=0)).all()


@pytest.mark.parametrize("bad", [np.inf, 1e200])
def test_a_sample_that_raises_gets_zeros_and_its_index(bad) -> None:
    dyn = _synthetic()
    q, dq, ddq = _motion(5, 9)
    dq[4, 2] = bad

    with np.errstate(all="raise", under="ignore"):
        result, failed = _assert_same_as_loop(_planner(dyn), dyn, q, dq, ddq)

    assert failed == [4]
    assert not result[4].any() and result[3].any() and result[5].any()


@pytest.mark.parametrize("short", [1, 2])
def test_unequal_lengths_warn_for_the_missing_samples(short) -> None:
    dyn = _synthetic()
    motion = list(_motion(5, 6))
    motion[short] = motion[short][:4]

    _, failed = _assert_same_as_loop(_planner(dyn), dyn, *motion)

    assert failed == [4, 5]


@pytest.mark.parametrize("Ftip", [np.zeros(5), [0.0] * 7, [0, [0, 0], 0, 0, 0, 0]])
def test_a_bad_wrench_warns_for_every_sample(Ftip) -> None:
    dyn = _synthetic()

    _, failed = _assert_same_as_loop(_planner(dyn), dyn, *_motion(5, 3), Ftip=Ftip)

    assert failed == [0, 1, 2]


def test_non_finite_gravity_is_the_old_loop() -> None:
    dyn = _synthetic()
    q, dq, ddq = _motion(5, 3)
    g = np.array([0.0, np.nan, -9.81])

    with np.errstate(all="ignore"):
        result, _ = _run(_planner(dyn), q, dq, ddq, g=g)
        expected, _ = _loop_of_1_5_2(dyn, q, dq, ddq, g, FTIP)

    np.testing.assert_array_equal(result, expected)


class _Asked:
    def __init__(self) -> None:
        self.samples = []

    def __call__(self, q, *_):
        self.samples.append(np.array(q))
        return np.full(5, len(self.samples), dtype=float)


def _mock(asked, monkeypatch):
    return Mock(inverse_dynamics=Mock(side_effect=asked))


def _spec_mock(asked, monkeypatch):
    dyn = Mock(spec=ManipulatorDynamics)
    dyn.inverse_dynamics.side_effect = asked
    return dyn


def _subclass(asked, monkeypatch):
    class Sub(ManipulatorDynamics):
        def inverse_dynamics(self, *args):
            return asked(*args)

    dyn = _synthetic()
    dyn.__class__ = Sub
    return dyn


def _patched_instance(asked, monkeypatch):
    dyn = _synthetic()
    dyn.inverse_dynamics = asked
    return dyn


def _patched_class(asked, monkeypatch):
    monkeypatch.setattr(
        ManipulatorDynamics, "inverse_dynamics", lambda self, *a: asked(*a)
    )
    return _synthetic()


@pytest.mark.parametrize(
    "build", [_mock, _spec_mock, _subclass, _patched_instance, _patched_class]
)
def test_own_inverse_dynamics_is_called_for_each_sample(build, monkeypatch) -> None:
    asked = _Asked()
    planner = _planner(build(asked, monkeypatch))
    q, dq, ddq = _motion(5, 4)

    result, _ = _run(planner, q, dq, ddq)

    np.testing.assert_array_equal(asked.samples, q)
    np.testing.assert_array_equal(result[:, 0], [1, 2, 3, 4])


@pytest.mark.parametrize("name", ["jacobian", "_rnea"])
def test_replaced_parts_of_inverse_dynamics_are_used(name) -> None:
    dyn = _synthetic()
    q, dq, ddq = _motion(5, 4)
    original = getattr(dyn, name)
    setattr(dyn, name, Mock(side_effect=lambda *a: 2.0 * original(*a)))

    _assert_same_as_loop(_planner(dyn), dyn, q, dq, ddq)
    assert getattr(dyn, name).call_count == 8


def test_model_without_per_link_data_is_the_old_loop() -> None:
    dyn = _synthetic()
    dyn.Mlist_per_link = None
    q, dq, ddq = _motion(5, 3)

    _assert_same_as_loop(_planner(dyn), dyn, q, dq, ddq)


def test_a_model_that_cannot_be_examined_warns_for_every_sample() -> None:
    dyn = _synthetic()
    dyn.Glist = None

    _, failed = _assert_same_as_loop(_planner(dyn), dyn, *_motion(5, 3))

    assert failed == [0, 1, 2]
