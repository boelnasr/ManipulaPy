#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""PD and PID controller concerns."""

from __future__ import annotations

from typing import Any, Optional

from . import manipulator_controller as _runtime

BackendArray = Any


def _gain(gain, vector):
    """Apply a scalar, a per-axis gain or a coupled gain matrix."""
    if vector.ndim == 1 and gain.shape == (len(vector), len(vector)):
        return _runtime.get_backend().matmul(gain, vector)
    if gain.ndim == 0 or gain.shape == (1,) or gain.shape == vector.shape:
        return gain * vector
    raise ValueError(f"Gain shape {gain.shape} is incompatible with {vector.shape}")


def _integral_candidate(controller, mode, error, dt, i_clamp):
    """Compute a candidate without advancing state on a rejected command."""
    limit = _runtime._validate_i_clamp(i_clamp)
    backend = _runtime.get_backend()
    old = controller._normalize_state("eint")
    if old is not None and old.shape != error.shape:
        _runtime.logger.debug(
            "Controller state shape mismatch (%s vs %s), resetting integral.",
            old.shape,
            error.shape,
        )
    if (
        old is None
        or old.shape != error.shape
        or getattr(controller, "_integral_mode", mode) != mode
    ):
        old = backend.zeros(error.shape, dtype=backend.float64)
    candidate = old + error * dt
    if limit is not None:
        candidate = backend.clip(candidate, -limit, limit)
    return candidate


class _PidConcern:
    """Descriptor container for the pd and pid controller concerns."""

    def pd_control(
        self,
        desired_position: BackendArray,
        desired_velocity: BackendArray,
        current_position: BackendArray,
        current_velocity: BackendArray,
        Kp: BackendArray,
        Kd: BackendArray,
    ) -> BackendArray:
        """
        PD Control.

        Inputs follow the active backend selected by the caller.

        Parameters:
            desired_position: Desired joint positions.
            desired_velocity: Desired joint velocities.
            current_position: Current joint positions.
            current_velocity: Current joint velocities.
            Kp: Proportional gain.
            Kd: Derivative gain.

        Returns:
            NDArray: PD signal (NumPy array under the default backend).
        """
        desired_position = _runtime._as_backend_array(desired_position)
        desired_velocity = _runtime._as_backend_array(desired_velocity)
        current_position = _runtime._as_backend_array(current_position)
        current_velocity = _runtime._as_backend_array(current_velocity)
        Kp = _runtime._as_backend_array(Kp)
        Kd = _runtime._as_backend_array(Kd)

        e = desired_position - current_position
        edot = desired_velocity - current_velocity
        pd_signal = _gain(Kp, e) + _gain(Kd, edot)
        return pd_signal

    def pid_control(
        self,
        thetalistd: BackendArray,
        dthetalistd: BackendArray,
        thetalist: BackendArray,
        dthetalist: BackendArray,
        dt: float,
        Kp: BackendArray,
        Ki: BackendArray,
        Kd: BackendArray,
        i_clamp: Optional[float] = None,
    ) -> BackendArray:
        """
        PID Control.

        Inputs follow the active backend selected by the caller.

        Parameters:
            thetalistd: Desired joint angles.
            dthetalistd: Desired joint velocities.
            thetalist: Current joint angles.
            dthetalist: Current joint velocities.
            dt: Time step.
            Kp: Proportional gain.
            Ki: Integral gain.
            Kd: Derivative gain.

        Returns:
            NDArray: PID signal (NumPy array under the default backend).
        """
        thetalistd = _runtime._as_backend_array(thetalistd)
        dthetalistd = _runtime._as_backend_array(dthetalistd)
        thetalist = _runtime._as_backend_array(thetalist)
        dthetalist = _runtime._as_backend_array(dthetalist)
        Kp = _runtime._as_backend_array(Kp)
        Ki = _runtime._as_backend_array(Ki)
        Kd = _runtime._as_backend_array(Kd)

        e = thetalistd - thetalist
        integral = _integral_candidate(self, "pid", e, dt, i_clamp)
        e_dot = dthetalistd - dthetalist
        tau = _gain(Kp, e) + _gain(Ki, integral) + _gain(Kd, e_dot)
        self._set_state("eint", integral)
        self._integral_mode = "pid"
        return tau
