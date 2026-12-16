#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""End-effector Jacobian blocks in cartesian control and the ellipsoid (#116).

ManipulaPy orders the space Jacobian as ``[omega; v]``, and its ``v`` rows are
the velocity of the point at the space-frame origin, not of the end effector.
The reference Jacobians here come from central differences of forward
kinematics, so the tests do not rely on either convention.
"""

import types

import numpy as np
import pytest

from ManipulaPy import backend as be
from ManipulaPy.control import ManipulatorController
from ManipulaPy.kinematics import SerialManipulator
from ManipulaPy.singularity import Singularity
from ManipulaPy.utils import TransInv, adjoint_transform

Q = np.array([0.3, -0.4, 0.5, 0.2, -0.6, 0.1])  # rad
QD = np.array([0.5, -0.2, 0.3, 0.1, 0.4, -0.3])  # rad/s
STEP = 1e-6  # rad, central-difference step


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


def _finite_difference_jacobians(robot, q):
    """Return ``(J_omega, J_v)`` of the end-effector frame, space frame.

    ``J_omega`` maps joint rates to the angular velocity (rad/s) from
    ``[omega]x = dR/dt R^T``; ``J_v`` maps them to the velocity (m/s) of the
    end-effector origin.
    """
    J_omega = np.zeros((3, len(q)))
    J_v = np.zeros((3, len(q)))
    rotation = robot.forward_kinematics(q)[:3, :3]
    for i in range(len(q)):
        dq = np.zeros(len(q))
        dq[i] = STEP
        T_plus = robot.forward_kinematics(q + dq)
        T_minus = robot.forward_kinematics(q - dq)
        J_v[:, i] = (T_plus[:3, 3] - T_minus[:3, 3]) / (2 * STEP)
        W = (T_plus[:3, :3] - T_minus[:3, :3]) / (2 * STEP) @ rotation.T
        J_omega[:, i] = [W[2, 1], W[0, 2], W[1, 0]]
    return J_omega, J_v


class _NullAxis:
    """Axis stand-in that accepts the ellipsoid plot calls and draws nothing."""

    def plot_surface(self, *args, **kwargs) -> None:
        pass

    def set_title(self, title) -> None:
        pass


def test_cartesian_space_control_uses_the_end_effector_linear_jacobian():
    robot = _ur5()
    _, J_v = _finite_difference_jacobians(robot, Q)
    position = robot.forward_kinematics(Q)[:3, 3]
    desired = position + np.array([0.1, -0.05, 0.2])
    Kp = np.diag([2.0, 3.0, 4.0])
    Kd = np.diag([0.5, 1.0, 2.0])

    tau = ManipulatorController(robot).cartesian_space_control(desired, Q, QD, Kp, Kd)

    expected = J_v.T @ (Kp @ (desired - position) - Kd @ (J_v @ QD))
    np.testing.assert_allclose(tau, expected, rtol=0, atol=1e-8)


def test_manipulability_ellipsoid_uses_the_end_effector_jacobian_blocks(
    monkeypatch,
):
    robot = _ur5()
    blocks = []
    original = Singularity._ellipsoid_axes

    def _record(backend, jacobian_part):
        blocks.append(backend.to_numpy(jacobian_part))
        return original(backend, jacobian_part)

    monkeypatch.setattr(Singularity, "_ellipsoid_axes", staticmethod(_record))

    Singularity(robot).manipulability_ellipsoid(Q, ax=_NullAxis())

    J_omega, J_v = _finite_difference_jacobians(robot, Q)
    linear, angular = blocks
    np.testing.assert_allclose(linear, J_v, rtol=0, atol=1e-8)
    np.testing.assert_allclose(angular, J_omega, rtol=0, atol=1e-8)


@pytest.mark.parametrize("name", ["torch", "jax"])
def test_cartesian_space_control_matches_numpy_on_other_backends(name):
    # Without torch, conftest puts a stand-in object in sys.modules, which
    # importorskip accepts; only the real module is a ModuleType.
    if not isinstance(pytest.importorskip(name), types.ModuleType):
        pytest.skip(f"{name} is not installed")
    robot = _ur5()
    args = (
        np.array([0.4, 0.1, 0.5]),
        Q,
        QD,
        np.array([2.0, 3.0, 4.0]),
        np.array([0.5, 1.0, 2.0]),
    )
    expected = ManipulatorController(robot).cartesian_space_control(*args)

    with be.use_backend(name) as backend:
        tau = ManipulatorController(robot).cartesian_space_control(
            *(backend.asarray(arg) for arg in args)
        )
        tau = backend.to_numpy(tau)

    np.testing.assert_allclose(tau, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("shape", [(3, 6), (3, 2)])
def test_ellipsoid_radii_are_the_singular_values(shape) -> None:
    # The velocity ellipsoid {J qd : |qd| <= 1} has semi-axes sigma_i along
    # U_i (J v_i = sigma_i u_i); a block with fewer columns than rows is flat
    # along the missing axes.
    rng = np.random.default_rng(5)
    J = rng.normal(size=shape)
    U, radii = Singularity._ellipsoid_axes(be.get_backend(), J)
    U, radii = np.asarray(U), np.asarray(radii)
    _, sigma, Vh = np.linalg.svd(J, full_matrices=True)
    expected = np.zeros(3)
    expected[: sigma.size] = sigma
    np.testing.assert_allclose(radii, expected, rtol=1e-12, atol=1e-15)
    for i in range(sigma.size):
        np.testing.assert_allclose(J @ Vh[i], radii[i] * U[:, i], atol=1e-12)
