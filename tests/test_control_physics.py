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
    # Decay, then growth, with no sustained trial between them. Capped at 20
    # samples there is not even one complete cycle to classify.
    trials = _gain_trials([1, 3])
    args = ([0.0], [1.0], 0.01)
    with pytest.raises(RuntimeError, match="No unambiguous sustained oscillation"):
        controller.find_ultimate_gain_and_period(*args, 20, gain_trials=trials)
    np.testing.assert_array_equal(controller.eint, [0.75])
    trials = _gain_trials([1, 2, 3])
    ku, _, _, _ = controller.find_ultimate_gain_and_period(*args, gain_trials=trials)
    assert ku == pytest.approx(2.0)


def test_undamped_rigid_joint_has_no_unique_ultimate_gain(controller):
    with pytest.raises(RuntimeError, match="ultimate gain"):
        controller.find_ultimate_gain_and_period([0.0], [1.0], 0.1, 250)


def test_tuner_requires_decay_then_sustained_then_growth_on_same_joint(controller):
    t = np.arange(600) * 0.01
    wave = np.cos(2 * np.pi * t)
    trials = {k: (1 - wave * np.exp((k - 2) * 0.2 * t))[:, None] for k in (1, 2, 3)}
    args = ([0.0], [1.0], 0.01)
    ku, tu, gains, errors = controller.find_ultimate_gain_and_period(
        *args, gain_trials=trials
    )
    assert (ku, tu) == pytest.approx((2.0, 1.0))
    assert gains == [1, 2, 3]
    np.testing.assert_allclose(errors[1], abs(wave), atol=1e-14)
    for bad in ({k: trials[2] for k in trials}, {1: trials[1], 2: trials[2]}):
        with pytest.raises(RuntimeError):
            controller.find_ultimate_gain_and_period(*args, gain_trials=bad)


def _gain_trials(gains, samples=600, dt=0.01):
    """A one-second oscillation with zero envelope growth only at gain 2."""
    t = np.arange(samples) * dt
    wave = np.cos(2 * np.pi * t)
    return {k: (1 - wave * np.exp((k - 2) * 0.2 * t))[:, None] for k in gains}


def test_dense_gain_grid_selects_least_drift_within_sustained_region(controller):
    # Uneven grid so neither taking the first candidate nor averaging works.
    trials = _gain_trials([3, 2.08, 2.05, 2.03, 2, 1.94, 1])
    ku, tu, gains, _ = controller.find_ultimate_gain_and_period(
        [0], [1], 0.01, gain_trials=trials
    )
    assert (ku, tu) == pytest.approx((2, 1))
    assert gains == sorted(trials)


def test_tuner_rejects_indistinguishable_or_conflicting_boundaries(controller):
    trials = _gain_trials([1, 2, 3])
    for extra in ({2.1: trials[2]}, {4: trials[1], 5: trials[2], 6: trials[3]}):
        with pytest.raises(RuntimeError):
            controller.find_ultimate_gain_and_period(
                [0], [1], 0.01, gain_trials={**trials, **extra}
            )


def test_tuner_uses_all_samples_for_slow_cycles(controller):
    trials = _gain_trials([1, 2, 3], samples=6000, dt=0.001)
    ku, tu, _, errors = controller.find_ultimate_gain_and_period(
        [0], [1], 0.001, gain_trials=trials
    )
    assert (ku, tu) == pytest.approx((2, 1))
    assert [len(error) for error in errors] == [6000] * 3


def test_tuner_rejects_oscillation_that_stops_after_first_thousand_samples(controller):
    trials = _gain_trials([1, 2, 3], samples=2000)
    trials[2][1000:] = 1.0
    with pytest.raises(RuntimeError):
        controller.find_ultimate_gain_and_period([0], [1], 0.01, gain_trials=trials)
    ku, tu, _, errors = controller.find_ultimate_gain_and_period(
        [0], [1], 0.01, max_steps=1000, gain_trials=trials
    )
    assert (ku, tu) == pytest.approx((2, 1))
    assert [len(error) for error in errors] == [1000] * 3


@pytest.mark.parametrize("limit", [0, -1, 1.5, True])
def test_tuner_sample_limit_requires_a_positive_integer(controller, limit):
    with pytest.raises(ValueError, match="max_steps"):
        controller.find_ultimate_gain_and_period(
            [0], [1], 0.01, max_steps=limit, gain_trials=_gain_trials([1, 2, 3])
        )


def test_zero_target_settling_uses_step_size_and_last_excursion(controller):
    t = np.arange(5)
    assert controller.calculate_settling_time(t, [2, 0.03, -0.05, 0.039, 0.01], 0) == 3
    assert controller.calculate_settling_time(t, [0, 0.1, 0.003, 0.001, -0.001], 0) == 3
    assert controller.calculate_settling_time(t, np.zeros(5), 0) == 0
    assert np.isinf(controller.calculate_settling_time(t, [1, 0, 0.3, 0, 0.1], 0))


def test_computed_torque_applies_space_tip_wrench():
    class LoadedPlant(Plant):
        def inverse_dynamics(self, q, v, a, g, f):
            return a + np.array([f[1] + 2 * f[3], f[5]])

    c = ManipulatorController(LoadedPlant())
    z = np.zeros(2)
    args = (z, z, [1.0, 2.0], z, z, np.zeros(3), 0.01, 0.0, 0.0, 0.0)
    np.testing.assert_array_equal(c.computed_torque_control(*args), [1.0, 2.0])
    torque = c.computed_torque_control(*args, Ftip=[0.0, 0.5, 0.0, 3.0, 0.0, -2.0])
    np.testing.assert_array_equal(torque, [7.5, 0.0])
    with pytest.raises(ValueError, match="Ftip"):
        c.computed_torque_control(*args, Ftip=[1.0, 2.0])


def test_controller_stops_only_outward_motion(controller):
    v = np.array([-1.0, 1.0, 1.0, -1.0, 3.0, -2.0, 2.0])
    bounds = [(-1.0, 1.0)] * len(v)
    q, dq, tau = controller.enforce_limits(
        [-1.0, 1.0, -2.0, 2.0, 0.0, -2.0, 2.0], v, v, bounds, bounds
    )
    np.testing.assert_array_equal(q, [-1.0, 1.0, -1.0, 1.0, 0.0, -1.0, 1.0])
    np.testing.assert_array_equal(dq, [0.0, 0.0, 1.0, -1.0, 3.0, 0.0, 0.0])
    np.testing.assert_array_equal(tau, [-1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0])
    np.testing.assert_array_equal(v, [-1.0, 1.0, 1.0, -1.0, 3.0, -2.0, 2.0])


def test_robust_feedback_saturates_outside_the_boundary_layer(controller):
    z = np.zeros(2)
    args = (z, z, z, np.zeros(3), np.zeros(6), z, 1.0)
    with pytest.raises(ValueError, match="velocity_error"):
        controller.robust_control(*args, position_error=z)
    result = controller.robust_control(
        *args,
        position_error=[0.025, -0.5],
        velocity_error=z,
        tracking_rate=2.0,
        disturbance_bound=0.4,
        boundary_layer=0.1,
    )
    # s = [0.05, -1]. Nominal feedback [0.1, -2] plus [0.2, -0.4].
    np.testing.assert_allclose(result, [0.3, -2.4])


@pytest.mark.parametrize("name", ["numpy", "torch", "jax"])
def test_robust_feedback_uses_per_joint_bounds_and_layers(controller, name):
    if name != "numpy":
        import types

        if not isinstance(pytest.importorskip(name), types.ModuleType):
            pytest.skip(f"{name} unavailable")
    with backend.use_backend(name) as b:
        z = np.zeros(2)
        torque = controller.robust_control(
            z,
            z,
            z,
            np.zeros(3),
            np.zeros(6),
            z,
            1.0,
            position_error=[0.25, -0.5],
            velocity_error=z,
            disturbance_bound=b.asarray([0.6, 0.8]),
            boundary_layer=[0.5, 0.25],
        )
        # Unit inertia, s = e. The first joint is linear, the second saturated.
        assert b.is_backend_array(torque)
        np.testing.assert_allclose(b.to_numpy(torque), [0.55, -1.3], atol=1e-7)


@pytest.mark.parametrize("field", ["disturbance_bound", "boundary_layer"])
@pytest.mark.parametrize("bad", [[1], [[1], [1]], [1, 0], [1, -1], [1, np.inf], np.nan])
def test_robust_tracking_rejects_invalid_bounds_and_layers(controller, field, bad):
    z = np.zeros(2)
    params = dict(disturbance_bound=1.0, boundary_layer=0.5)
    params[field] = bad
    with pytest.raises(ValueError, match=field):
        controller.robust_control(
            z,
            z,
            z,
            np.zeros(3),
            np.zeros(6),
            z,
            1.0,
            position_error=z,
            velocity_error=z,
            **params,
        )


def test_legacy_adaptation_only_integrates_error_after_leaving_tracking(controller):
    z = np.zeros(1)
    args = (z, z, z, np.zeros(3), np.zeros(6), [1.0], 2.0)
    controller.adaptive_control(*args, dt=0.1, velocity_error=z)
    # A mode switch discards the tracking estimate. No proportional or
    # damping term is supplied by the legacy integral correction.
    np.testing.assert_allclose(controller.adaptive_control(*args, dt=0.1), [0.2])
    np.testing.assert_allclose(controller.adaptive_control(*args, dt=0.1), [0.4])


def test_tracking_rejects_bad_gains_and_resets_legacy_state(controller):
    z = np.zeros(2)
    args = (z, z, z, np.zeros(3), np.zeros(6), [1.0, -1.0])
    controller.adaptive_control(*args, 1.0)
    with pytest.raises(ValueError, match="dt"):
        controller.adaptive_control(*args, 1.0, velocity_error=z)
    for gain in (-1.0, [1.0, 0.0], [[1.0, 1.0], [1.0, 1.0]], [np.inf, 1.0]):
        with pytest.raises(ValueError, match="positive definite"):
            controller.adaptive_control(*args, gain, dt=0.01, velocity_error=z)
    np.testing.assert_array_equal(controller.parameter_estimate, [1.0, -1.0])
    controller.adaptive_control(*args, np.eye(2), dt=0.01, velocity_error=z)
    np.testing.assert_allclose(controller.parameter_estimate, [0.01, -0.01])


@pytest.mark.parametrize("law", ["robust", "adaptive"])
def test_tracking_rejects_an_unknown_load_on_coupled_joints(law):
    class Coupled(Plant):
        def mass_matrix(self, q):
            return np.array([[2.0, 0.5], [0.5, 1.0]])

    c = ManipulatorController(Coupled())
    mass = c.dynamics.mass_matrix(None)
    load = np.array([0.6, -0.35])
    q, v = np.array([0.7, -0.4]), np.zeros(2)
    dt = 0.005
    for _ in range(1600):
        common = (q, v, np.zeros(2), np.zeros(3), np.zeros(6))
        if law == "adaptive":
            u = c.adaptive_control(
                *common, -q, 32.0, dt=dt, velocity_error=-v, tracking_rate=4.0
            )
        else:
            u = c.robust_control(
                *common,
                np.zeros(2),
                1.0,
                position_error=-q,
                velocity_error=-v,
                tracking_rate=4.0,
                disturbance_bound=1.0,
                boundary_layer=0.02,
            )
        a = np.linalg.solve(mass, u - load)
        q, v = q + dt * v + 0.5 * dt**2 * a, v + dt * a
    assert np.linalg.norm(q) < 0.005
    assert np.linalg.norm(v) < 0.001
    if law == "adaptive":
        np.testing.assert_allclose(c.parameter_estimate, load, atol=0.001)


def test_staircase_without_reversal_is_not_a_cycle(controller):
    from ManipulaPy.control.metrics import _cycle_trend

    staircase = np.repeat(np.arange(30.0), 5)
    assert _cycle_trend(staircase, 0.01) is None


def test_tuner_ignores_nonfinite_samples_past_max_steps(controller):
    trials = _gain_trials([1, 2, 3])
    for q in trials.values():
        q[550:] = np.nan
    ku, _, _, errors = controller.find_ultimate_gain_and_period(
        [0.0], [1.0], 0.01, 500, gain_trials=trials
    )
    assert ku == pytest.approx(2.0)
    assert all(len(e) == 500 for e in errors)
    with pytest.raises(ValueError, match="finite"):
        controller.find_ultimate_gain_and_period(
            [0.0], [1.0], 0.01, 600, gain_trials=trials
        )


@pytest.mark.parametrize("field", ["position_error", "velocity_error"])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("law", ["robust", "adaptive"])
def test_tracking_rejects_nonfinite_errors(controller, law, field, bad):
    z = np.zeros(2)
    errors = {"position_error": z, "velocity_error": z}
    errors[field] = np.array([bad, 0.0])
    common = (z, z, z, np.zeros(3), np.zeros(6))
    with pytest.raises(ValueError, match="finite"):
        if law == "robust":
            controller.robust_control(
                *common,
                z,
                1.0,
                disturbance_bound=1.0,
                boundary_layer=0.1,
                **errors,
            )
        else:
            controller.adaptive_control(
                *common,
                errors["position_error"],
                1.0,
                dt=0.01,
                velocity_error=errors["velocity_error"],
            )


def test_tracking_applies_the_symmetrised_adaptation_gain(controller):
    # Asymmetric within np.allclose defaults: the check must not pass a matrix
    # the law then applies unsymmetrised.
    gain = np.array([[200.0, 100.0], [100.0009, 200.0]])
    z = np.zeros(2)
    controller.adaptive_control(
        z, z, z, np.zeros(3), np.zeros(6), [1.0, 0.0], gain, dt=1.0, velocity_error=z
    )
    sym = (gain + gain.T) / 2
    np.testing.assert_allclose(
        controller.parameter_estimate, sym @ [1.0, 0.0], rtol=1e-12
    )


def test_legacy_applies_the_symmetrised_adaptation_gain(controller):
    # Same rule as tracking mode: a matrix gain acts as (G + G.T) / 2.
    gain = np.array([[200.0, 100.0], [100.5, 200.0]])
    z = np.zeros(2)
    args = (z, z, z, np.zeros(3), np.zeros(6), [1.0, 0.0])
    tau = controller.adaptive_control(*args, gain)
    sym = (gain + gain.T) / 2
    np.testing.assert_allclose(tau, sym @ [1.0, 0.0], rtol=1e-12)


def test_legacy_symmetric_matrix_gain_is_unchanged(controller):
    gain = np.array([[200.0, 100.0], [100.0, 200.0]])
    z = np.zeros(2)
    tau = controller.adaptive_control(
        z, z, z, np.zeros(3), np.zeros(6), [1.0, 0.0], gain
    )
    np.testing.assert_allclose(tau, gain @ [1.0, 0.0], rtol=1e-12)


def test_legacy_adaptation_applies_a_per_joint_gain(controller):
    z = np.zeros(2)
    tau = controller.adaptive_control(
        z, z, z, np.zeros(3), np.zeros(6), [1.0, 1.0], [1.0, 2.0]
    )
    np.testing.assert_allclose(tau, [1.0, 2.0])
