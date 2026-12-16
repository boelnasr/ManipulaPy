#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Robust and adaptive controller concerns."""

from __future__ import annotations

from typing import Any

from . import manipulator_controller as _runtime
from .pid import _gain

BackendArray = Any


class _RobustAdaptiveConcern:
    """Descriptor container for the robust and adaptive controller concerns."""

    def robust_control(
        self,
        thetalist: BackendArray,
        dthetalist: BackendArray,
        ddthetalist: BackendArray,
        g: BackendArray,
        Ftip: BackendArray,
        disturbance_estimate: BackendArray,
        adaptation_gain: BackendArray,
    ) -> BackendArray:
        """
        Robust Control.

        Inputs and guarded dynamics results follow the active backend.

        Parameters:
            thetalist: Current joint angles.
            dthetalist: Current joint velocities.
            ddthetalist: Desired joint accelerations.
            g: Gravity vector.
            Ftip: External forces applied at the end effector.
            disturbance_estimate: Additional joint torque required to counter the load.
            adaptation_gain: Gain for the adaptation term.

        Returns:
            NDArray: Robust torque (NumPy array under the default backend).
        """
        thetalist = _runtime._as_backend_array(thetalist)
        dthetalist = _runtime._as_backend_array(dthetalist)
        ddthetalist = _runtime._as_backend_array(ddthetalist)
        g = _runtime._as_backend_array(g)
        Ftip = _runtime._as_backend_array(Ftip)
        disturbance_estimate = _runtime._as_backend_array(disturbance_estimate)
        adaptation_gain = _runtime._as_backend_array(adaptation_gain)

        M = _runtime._as_backend_array(self.dynamics.mass_matrix(thetalist))
        c = _runtime._as_backend_array(
            self.dynamics.velocity_quadratic_forces(thetalist, dthetalist)
        )
        g_forces = _runtime._as_backend_array(
            self.dynamics.gravity_forces(thetalist, g)
        )
        J_transpose = _runtime._as_backend_array(self.dynamics.jacobian(thetalist)).T
        tau = (
            M @ ddthetalist
            + c
            + g_forces
            + J_transpose @ Ftip
            + _gain(adaptation_gain, disturbance_estimate)
        )
        return tau

    def adaptive_control(
        self,
        thetalist: BackendArray,
        dthetalist: BackendArray,
        ddthetalist: BackendArray,
        g: BackendArray,
        Ftip: BackendArray,
        measurement_error: BackendArray,
        adaptation_gain: BackendArray,
        *,
        dt: float = 1.0,
    ) -> BackendArray:
        """
        Integrate a joint-space torque correction from measurement error.

        Inputs follow the active backend selected by the caller.

        Parameters:
            thetalist: Current joint angles.
            dthetalist: Current joint velocities.
            ddthetalist: Desired joint accelerations.
            g: Gravity vector.
            Ftip: External forces applied at the end effector.
            measurement_error: Error in measurement.
            adaptation_gain: Scalar, per-joint or matrix adaptation gain.
            dt: Sample period in seconds. The default keeps per-call gains.

        Returns:
            NDArray: Adaptive torque (NumPy array under the default backend).
        """
        thetalist = _runtime._as_backend_array(thetalist)
        dthetalist = _runtime._as_backend_array(dthetalist)
        ddthetalist = _runtime._as_backend_array(ddthetalist)
        g = _runtime._as_backend_array(g)
        Ftip = _runtime._as_backend_array(Ftip)
        measurement_error = _runtime._as_backend_array(measurement_error)
        adaptation_gain = _runtime._as_backend_array(adaptation_gain)

        backend = _runtime.get_backend()
        if not _runtime.np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        self._normalize_state("parameter_estimate")
        # Element count via ``reshape``: ``.size`` is an int attribute on NumPy
        # but a *method* on Torch tensors, which would silently bind here.
        n = thetalist.reshape(-1).shape[0]
        err = measurement_error.reshape(-1)
        if err.shape != (n,):
            raise ValueError("Expected one measurement error per joint")
        previous = self.parameter_estimate
        if previous is None or previous.shape != (n,):
            previous = backend.zeros((n,), dtype=backend.float64)
        estimate = previous + dt * _gain(adaptation_gain, err)

        M = _runtime._as_backend_array(self.dynamics.mass_matrix(thetalist))
        c = _runtime._as_backend_array(
            self.dynamics.velocity_quadratic_forces(thetalist, dthetalist)
        )
        g_forces = _runtime._as_backend_array(
            self.dynamics.gravity_forces(thetalist, g)
        )
        J_transpose = _runtime._as_backend_array(self.dynamics.jacobian(thetalist)).T

        tau = M @ ddthetalist + c + g_forces + J_transpose @ Ftip + estimate
        self._set_state("parameter_estimate", estimate)
        return tau
