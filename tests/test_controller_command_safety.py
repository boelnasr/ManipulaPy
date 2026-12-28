#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Command bounds must be explicit, finite and applied before joint stops."""

import types

import numpy as np
import pytest

from ManipulaPy import backend
from ManipulaPy.control import ManipulatorController

enforce = ManipulatorController.enforce_limits


@pytest.fixture
def command():
    return {
        "thetalist": np.array([-1.2, 1.2]),
        "dthetalist": np.array([3.0, -4.0]),
        "tau": np.array([-4.0, 5.0]),
        "joint_limits": np.array([[-1.0, 1.0], [-1.0, 1.0]]),
        "torque_limits": np.array([[-3.0, 4.0], [-2.0, 2.0]]),
        "velocity_limits": np.array([0.3, 0.6]),
    }


COMMANDS = ["thetalist", "dthetalist", "tau"]
BOUNDS = ["joint_limits", "torque_limits", "velocity_limits"]


@pytest.mark.parametrize(
    "name,bad",
    [(name, bad) for name in COMMANDS for bad in (np.nan, np.inf, -np.inf)]
    + [(name, np.nan) for name in BOUNDS],
)
def test_nonfinite_commands_and_nan_bounds_are_rejected(command, name, bad):
    command[name].flat[0] = bad
    with pytest.raises(ValueError, match=name):
        enforce(**command)


def test_infinite_bounds_mean_no_limit(command):
    command["joint_limits"] = command["torque_limits"] = [[-np.inf, np.inf]] * 2
    command["velocity_limits"] = [np.inf, 0.6]
    q, dq, tau = enforce(**command)
    np.testing.assert_array_equal(q, command["thetalist"])
    np.testing.assert_array_equal(dq, [3.0, -0.6])
    np.testing.assert_array_equal(tau, command["tau"])


def test_locked_joint_and_passive_motor(command):
    command["joint_limits"][0] = [0.4, 0.4]
    command["torque_limits"][0] = [0.0, 0.0]
    q, dq, tau = enforce(**command)
    assert (q[0], dq[0], tau[0]) == (0.4, 0.0, 0.0)


def test_trajectory_of_commands(command):
    path = {name: np.stack([command[name]] * 3) for name in COMMANDS}
    for got, row in zip(enforce(**{**command, **path}), enforce(**command)):
        np.testing.assert_array_equal(got, [row] * 3)


def test_enforce_limits_works_under_jit(command):
    jax = pytest.importorskip("jax")
    if not isinstance(jax, types.ModuleType):
        pytest.skip("jax unavailable")
    with backend.use_backend("jax") as active:
        command = {key: active.asarray(value) for key, value in command.items()}
        for got, eager in zip(
            jax.jit(lambda c: enforce(**c))(command), enforce(**command)
        ):
            np.testing.assert_allclose(got, eager)


@pytest.mark.parametrize(
    "name,value",
    [
        ("thetalist", []),
        ("thetalist", 0.0),
        ("thetalist", [[1.0], [2.0]]),
        ("dthetalist", [0.0]),
        ("tau", [[1.0, 2.0]]),
        ("tau", [1.0, 2.0, 3.0]),
        ("joint_limits", [-1.0, 1.0]),
        ("torque_limits", [[-1.0, 1.0]]),
        ("joint_limits", [[1.0, -1.0], [-1.0, 1.0]]),
        ("torque_limits", [[1.0, 0.0], [-1.0, 1.0]]),
        ("velocity_limits", 1.0),
        ("velocity_limits", [0.1]),
        ("velocity_limits", [0.1, 0.0]),
        ("velocity_limits", [0.1, -0.3]),
        ("velocity_limits", [[1.0], [2.0]]),
        ("velocity_limits", [[1.0, -1.0], [-1.0, 1.0]]),
        ("velocity_limits", [[1.0, 2.0], [-1.0, 1.0]]),
        ("velocity_limits", [[-2.0, -1.0], [-1.0, 1.0]]),
    ],
)
def test_shape_and_range_errors_name_the_input(command, name, value):
    command[name] = value
    with pytest.raises(ValueError, match=name):
        enforce(**command)


def test_velocity_magnitudes_preserve_inward_motion_and_inputs(command):
    original = {key: value.copy() for key, value in command.items()}
    q, dq, tau = enforce(**command)
    np.testing.assert_array_equal(q, [-1.0, 1.0])
    np.testing.assert_array_equal(dq, [0.3, -0.6])
    np.testing.assert_array_equal(tau, [-3.0, 2.0])
    for key, value in original.items():
        np.testing.assert_array_equal(command[key], value)


def test_asymmetric_velocity_and_stop_projection(command):
    command["velocity_limits"] = [[-0.1, 0.5], [-0.4, 0.0]]
    np.testing.assert_array_equal(enforce(**command)[1], [0.5, -0.4])
    command["dthetalist"] = [-3.0, 3.0]
    np.testing.assert_array_equal(enforce(**command)[1], [0.0, 0.0])
    command["thetalist"] = [0.0, 0.0]
    np.testing.assert_array_equal(enforce(**command)[1], [-0.1, 0.0])


def test_limits_stay_on_backend(command, monkeypatch):
    with backend.use_backend("numpy"):
        active = backend.get_backend()
        monkeypatch.setattr(active, "to_numpy", lambda _: pytest.fail("host transfer"))
        command["velocity_limits"] = np.array([1, 2], dtype=np.uint8)
        q, dq, tau = enforce(**command)
        assert all(active.is_backend_array(value) for value in (q, dq, tau))
        np.testing.assert_array_equal(dq, [1.0, -2.0])


@pytest.mark.parametrize("name", ["torch", "jax"])
def test_eager_device_arrays_and_validation(command, name):
    if not isinstance(pytest.importorskip(name), types.ModuleType):
        pytest.skip(f"{name} unavailable")
    with backend.use_backend(name) as active:
        command = {key: active.asarray(value) for key, value in command.items()}
        outputs = enforce(**command)
        assert all(active.is_backend_array(value) for value in outputs)
        np.testing.assert_allclose(active.to_numpy(outputs[1]), [0.3, -0.6])
        command["tau"] = active.asarray([0.0, np.nan])
        with pytest.raises(ValueError, match="tau"):
            enforce(**command)
