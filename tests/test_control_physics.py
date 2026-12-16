# SPDX-License-Identifier: AGPL-3.0-or-later
"""Analytic controller checks independent of a particular URDF."""

import numpy as np
import pytest

from ManipulaPy import backend
from ManipulaPy.control import ManipulatorController


class Plant:
    def mass_matrix(self, q):
        return np.eye(len(q))

    def velocity_quadratic_forces(self, q, v):
        return v * 0.0

    def gravity_forces(self, q, g):
        return q * 0.0

    def jacobian(self, q):
        return np.zeros((6, len(q)))

    def inverse_dynamics(self, q, v, a, g, f):
        return a

    def forward_dynamics(self, q, v, tau, g, f):
        return tau - 2 * q - 3 * v


@pytest.fixture
def controller():
    return ManipulatorController(Plant())


@pytest.mark.parametrize("name", ["numpy", "torch", "jax"])
def test_ekf_linearizes_the_same_dynamics_used_for_the_mean(controller, name):
    if name != "numpy":
        import types

        if not isinstance(pytest.importorskip(name), types.ModuleType):
            pytest.skip(f"{name} unavailable")
    with backend.use_backend(name) as b:
        controller.kalman_filter_predict(
            [1.0], [2.0], [0.0], [0.0] * 3, [0.0] * 6, 0.1, np.zeros((2, 2))
        )
        F = np.array([[1.0, 0.1], [-0.2, 0.7]])
        np.testing.assert_allclose(b.to_numpy(controller.x_hat), [1.2, 1.2], atol=1e-6)
        np.testing.assert_allclose(b.to_numpy(controller.P), F @ F.T, atol=1e-6)
        controller.kalman_filter_update([0.0, 0.0], np.eye(2))
        P = b.to_numpy(controller.P)
        np.testing.assert_allclose(
            P, np.linalg.inv(np.linalg.inv(F @ F.T) + np.eye(2)), atol=1e-6
        )
        np.testing.assert_allclose(P, P.T, atol=1e-10)


def test_matrix_gains_act_on_joint_vectors(controller):
    z = np.zeros(2)
    desired = np.array([1.0, 2.0])
    K = np.array([[3.0, 1.0], [1.0, 2.0]])
    expected = K @ desired
    for tau in (
        controller.pd_control(desired, z, z, z, K, 0),
        controller.pid_control(desired, z, z, z, 0.1, K, 0, 0),
        controller.joint_space_control(desired, z, z, K, 0),
        controller.computed_torque_control(
            desired, z, z, z, z, np.zeros(3), 0.1, K, 0, 0
        ),
    ):
        np.testing.assert_array_equal(tau, expected)


def test_integrators_are_transactional_and_reset_on_mode_change(controller):
    z, e = np.zeros(2), np.ones(2)
    pid = (e, z, z, z, 0.1, 0, 1, 0)
    ct = (e, z, z, z, z, np.zeros(3), 0.1, 0, 1, 0)
    for law, args in [
        (controller.pid_control, pid),
        (controller.computed_torque_control, ct),
    ]:
        np.testing.assert_allclose(law(*args), [0.1, 0.1])
        with pytest.raises(ValueError):
            law(*args, i_clamp=-1)
        np.testing.assert_allclose(controller.eint, [0.1, 0.1])
        np.testing.assert_allclose(law(*args), [0.2, 0.2])


def test_adaptation_scales_with_elapsed_time_and_joint_gain(controller):
    z = np.zeros(2)
    args = (z, z, z, np.zeros(3), np.zeros(6), [1.0, -1.0], [2.0, 4.0])
    for _ in range(2):
        tau = controller.adaptive_control(*args, dt=0.25)
    np.testing.assert_allclose(tau, [1.0, -2.0])


def test_signed_step_response_metrics(controller):
    assert controller.calculate_rise_time([0, 1, 2, 3], [0, -0.1, -0.9, -1], -1) == 1
    assert controller.calculate_rise_time([0, 1, 2, 3], [2, 3, 11, 12], 12) == 1
    assert controller.calculate_percent_overshoot([0, -1.2, -1], -1) == pytest.approx(
        20
    )
    assert controller.calculate_percent_overshoot([0, 0.8], 1) == 0


def test_parallel_pi_gains(controller):
    assert controller.ziegler_nichols_tuning(10, 2, "PI") == pytest.approx(
        (4.5, 2.7, 0)
    )


def test_tuner_requires_sustained_cycles_and_preserves_state(controller):
    controller.eint = np.array([0.75])
    with pytest.raises(RuntimeError, match="sustained"):
        controller.find_ultimate_gain_and_period([0.0], [1.0], 0.01, 20)
    np.testing.assert_array_equal(controller.eint, [0.75])


def test_tuner_measures_full_signed_cycles(controller):
    # Unit mass with no damping. Semi-implicit Euler has cos(w*dt) = 1 - Kp*dt²/2.
    dt = 0.1
    ku, tu, gains, errors = controller.find_ultimate_gain_and_period(
        [0.0], [1.0], dt, 250
    )
    assert ku == gains[-1]
    assert len(gains) == len(errors)
    period = 2 * np.pi * dt / np.arccos(1 - ku * dt**2 / 2)
    assert tu == pytest.approx(period, abs=dt)
