#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Inverse kinematics solves for the end-effector point and the true axis.

The space Jacobian is ``[J_w; J_v]``, and its ``J_v`` rows give the velocity of
the body point at the space-frame origin. The IK position error is the
end-effector point's, so the solver needs rows that move that point,
``J_v + omega x p``. A half-turn orientation error must use the true rotation
axis, not the coordinate axis nearest to it. Reference Jacobians come from
central differences of forward kinematics, so no convention is assumed.
"""

import numpy as np
import pytest

from ManipulaPy.backend import get_backend, use_backend
from ManipulaPy.kinematics import SerialManipulator, ik, ik_helpers, trac_ik
from ManipulaPy.utils import MatrixExp3, TransInv, VecToso3, adjoint_transform

STEP = 1e-6  # rad, central-difference step
CONFIGS = (
    np.array([0.3, -0.4, 0.5, 0.2, -0.6, 0.1]),
    np.array([-1.2, 0.8, -0.3, 1.1, 0.4, -2.0]),
    np.array([2.0, -1.5, 1.2, -0.7, 1.9, 0.6]),
)  # rad


def _ur5() -> SerialManipulator:
    """UR5 of Modern Robotics, Example 4.5: space screws ``[omega; v]``, in m."""
    w1, w2, l1, l2, h1, h2 = 0.109, 0.082, 0.425, 0.392, 0.089, 0.095
    home = np.array(
        [
            [-1.0, 0.0, 0.0, l1 + l2],
            [0.0, 0.0, 1.0, w1 + w2],
            [0.0, 1.0, 0.0, h1 - h2],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    s_list = np.array(
        [
            [0, 0, 1, 0, 0, 0],
            [0, 1, 0, -h1, 0, 0],
            [0, 1, 0, -h1, 0, l1],
            [0, 1, 0, -h1, 0, l1 + l2],
            [0, 0, -1, -w1, l1 + l2, 0],
            [0, 1, 0, h2 - h1, 0, l1 + l2],
        ],
        dtype=float,
    ).T
    return SerialManipulator(
        M_list=home,
        omega_list=s_list[:3],
        S_list=s_list,
        B_list=adjoint_transform(TransInv(home)) @ s_list,
        joint_limits=[(None, None)] * 6,
    )


def _fd_tip_jacobian(robot: SerialManipulator, q: np.ndarray) -> np.ndarray:
    """``[J_w; J_v]`` of the end-effector frame by central differences.

    ``J_w`` is the space-frame angular velocity, ``J_v`` the velocity of the
    end-effector origin, both in space-frame axes.
    """
    rotation = robot.forward_kinematics(q)[:3, :3]
    columns = []
    for i in range(q.size):
        dq = np.zeros_like(q)
        dq[i] = STEP
        plus = robot.forward_kinematics(q + dq)
        minus = robot.forward_kinematics(q - dq)
        omega_hat = (plus[:3, :3] - minus[:3, :3]) / (2 * STEP) @ rotation.T
        omega = np.array([omega_hat[2, 1], omega_hat[0, 2], omega_hat[1, 0]])
        velocity = (plus[:3, 3] - minus[:3, 3]) / (2 * STEP)
        columns.append(np.concatenate((omega, velocity)))
    return np.array(columns).T


@pytest.mark.parametrize("q", CONFIGS)
def test_tip_jacobian_matches_finite_differences(q: np.ndarray) -> None:
    robot = _ur5()
    J_space = robot.jacobian(q, frame="space")
    position = robot.forward_kinematics(q)[:3, 3]
    expected = _fd_tip_jacobian(robot, q)
    np.testing.assert_allclose(
        ik_helpers._tip_jacobian(J_space, position), expected, atol=1e-6
    )
    # The space Jacobian's own linear rows move another point.
    assert np.max(np.abs(J_space[3:] - expected[3:])) > 1e-2


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    return MatrixExp3(VecToso3(axis * angle))


@pytest.mark.parametrize(
    "axis",
    [(1.0, 1.0, 0.0), (0.0, -1.0, 2.0), (3.0, 1.0, -1.0), (0.0, 0.0, 1.0)],
)
def test_half_turn_error_uses_the_true_axis(axis) -> None:
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    current = _ur5().forward_kinematics(CONFIGS[0])
    target = current.copy()
    target[:3, :3] = current[:3, :3] @ _rotation(axis, np.pi)

    error, rot_err, trans_err = ik._geometric_error(get_backend(), current, target)

    omega = np.asarray(error[:3])
    space_axis = current[:3, :3] @ axis
    assert rot_err == pytest.approx(np.pi, abs=1e-9)
    assert trans_err == pytest.approx(0.0, abs=1e-12)
    # A half turn about n equals one about -n, so only the line is fixed.
    np.testing.assert_allclose(abs(omega @ space_axis), np.pi, atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(omega), np.pi, atol=1e-9)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("axis", [(1.0, 1.0, 0.0), (3.0, 1.0, -1.0), (0.0, -1.0, 2.0)])
@pytest.mark.parametrize("wobble", ["along_axis", "across_axis"])
def test_half_turn_step_ignores_the_sign_of_rounding_noise(
    backend, axis, wobble
) -> None:
    # At a half turn n and -n are one rotation, and vee(R - R^T) there is
    # rounding noise (~1e-16 on CPU, a few 1e-8 on a TPU). A 1e-9 turn of
    # either sign stands in for it; the error direction must not follow it.
    if backend == "jax":
        pytest.importorskip("jax")
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    across = np.cross(axis, (0.0, 0.0, 1.0))
    direction = axis if wobble == "along_axis" else across / np.linalg.norm(across)
    half_turn = _rotation(axis, np.pi)
    steps = []
    with use_backend(backend):
        for sign in (1.0, -1.0):
            target = np.eye(4)
            target[:3, :3] = half_turn @ _rotation(direction, sign * 1e-9)
            omega = ik._geometric_error(get_backend(), np.eye(4), target)[0][:3]
            steps.append(np.asarray(omega, dtype=float))
    np.testing.assert_allclose(steps[0], steps[1], atol=1e-7)
    np.testing.assert_allclose(np.linalg.norm(steps[0]), np.pi, atol=1e-7)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("axis", [(0.0, 0.0, 1.0), (3.0, 1.0, -1.0)])
def test_half_turn_step_takes_the_shortest_direction_above_noise(backend, axis) -> None:
    # 1e-7 short of a half turn vee(R - R^T) = 2e-7 n is real, not noise, and
    # the step must follow it: a negative turn about n steps along -n.
    if backend == "jax":
        pytest.importorskip("jax")
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    target = np.eye(4)
    target[:3, :3] = _rotation(axis, -(np.pi - 1e-7))
    with use_backend(backend):
        omega = ik._geometric_error(get_backend(), np.eye(4), target)[0][:3]
    np.testing.assert_allclose(np.asarray(omega, dtype=float), -np.pi * axis, atol=1e-6)


def test_ik_reaches_a_target_just_short_of_a_half_turn_within_limits() -> None:
    # One z joint limited to [-pi, 0]: only -z is feasible, so a step along +z
    # would clip back to 0 on every iteration.
    robot = SerialManipulator(
        M_list=np.eye(4),
        omega_list=np.array([[0.0], [0.0], [1.0]]),
        S_list=np.array([[0.0], [0.0], [1.0], [0.0], [0.0], [0.0]]),
        B_list=np.array([[0.0], [0.0], [1.0], [0.0], [0.0], [0.0]]),
        joint_limits=[(-np.pi, 0.0)],
    )
    target = np.eye(4)
    target[:3, :3] = _rotation((0.0, 0.0, 1.0), -(np.pi - 1e-7))
    eomg = 1e-6  # rad
    theta, success, _ = robot.iterative_inverse_kinematics(
        target, [0.0], eomg=eomg, ev=1e-6, max_iterations=20
    )
    assert success
    assert theta[0] == pytest.approx(-(np.pi - 1e-7), abs=eomg)


def _targets(robot: SerialManipulator, count: int, seed: int):
    """Reachable targets with a start 0.6 rad (per joint, at most) away.

    Near-singular targets are skipped: there the damping, not the Jacobian,
    sets the convergence rate, which would hide what these tests measure.
    """
    rng = np.random.default_rng(seed)
    found = 0
    while found < count:
        q_true = rng.uniform(-np.pi, np.pi, 6)
        start = q_true + rng.uniform(-0.6, 0.6, 6)
        J = robot.jacobian(q_true, frame="space")
        if np.linalg.svd(J, compute_uv=False)[-1] < 0.05:
            continue
        found += 1
        yield robot.forward_kinematics(q_true), start


def _solve(robot: SerialManipulator, target: np.ndarray, start: np.ndarray) -> int:
    np.random.seed(0)  # the stagnation recovery draws np.random
    eomg = 1e-6  # rad
    theta, success, iters = robot.iterative_inverse_kinematics(
        target, start, eomg=eomg, ev=1e-6, max_iterations=500
    )
    assert success
    reached = robot.forward_kinematics(theta)
    np.testing.assert_allclose(reached[:3, 3], target[:3, 3], atol=1e-6)
    cos_err = (np.trace(reached[:3, :3].T @ target[:3, :3]) - 1) / 2
    assert np.arctan2(np.sqrt(max(1 - cos_err**2, 0.0)), cos_err) < eomg
    return iters


def test_iterative_ik_converges_in_few_iterations() -> None:
    robot = _ur5()
    iterations = [_solve(robot, *case) for case in _targets(robot, 20, seed=7)]
    # Measured on this batch (2026-12-16): median 11.5 iterations against the
    # space Jacobian's origin rows, 8 against the end-effector rows.
    assert np.median(iterations) <= 9.5


def test_orientation_only_targets_converge_in_few_iterations() -> None:
    # Against the origin rows, a pure turn also drags the end effector off its
    # position, which later iterations must undo.
    robot = _ur5()
    rng = np.random.default_rng(3)
    iterations = []
    while len(iterations) < 20:
        start = rng.uniform(-np.pi, np.pi, 6)
        J = robot.jacobian(start, frame="space")
        if np.linalg.svd(J, compute_uv=False)[-1] < 0.05:
            continue
        target = robot.forward_kinematics(start)
        target[:3, :3] = target[:3, :3] @ _rotation(rng.normal(size=3), 0.4)
        iterations.append(_solve(robot, target, start))
    # Measured (2026-12-16): median 8 iterations before the fix, 5 after.
    assert np.median(iterations) <= 6.5


@pytest.mark.parametrize(
    "weights",
    [
        dict(weight_position=5.0),
        dict(weight_position=10.0),
        dict(weight_orientation=5.0),
    ],
    ids=["position-5", "position-10", "orientation-5"],
)
def test_weighted_ik_converges(weights) -> None:
    # The weights scale the Jacobian's rows with the error's (weighted least
    # squares). Scaling the error alone asked for w times the motion the error
    # needs: with these weights the solver converged on none of these targets
    # in 2000 iterations (2026-12-16); now each takes about 7.
    robot = _ur5()
    for target, start in _targets(robot, 10, seed=7):
        np.random.seed(0)
        _, success, _ = robot.iterative_inverse_kinematics(
            target, start, eomg=1e-6, ev=1e-6, max_iterations=200, **weights
        )
        assert success


def test_trac_ik_solve_gives_the_solver_the_tip_jacobian(monkeypatch) -> None:
    robot = _ur5()
    captured = {}

    def fake_solve(self, *args, **kwargs):
        captured["jacobian_func"] = self.jacobian_func
        return np.zeros(6), True, 0.0

    monkeypatch.setattr(trac_ik.TracIKSolver, "solve", fake_solve)
    trac_ik.trac_ik_solve(robot, robot.forward_kinematics(CONFIGS[0]), CONFIGS[1])

    q = CONFIGS[2]
    np.testing.assert_allclose(
        np.asarray(captured["jacobian_func"](q)), _fd_tip_jacobian(robot, q), atol=1e-6
    )
