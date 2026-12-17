#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Robust and adaptive controller concerns."""

from __future__ import annotations

from typing import Any, Optional

from . import manipulator_controller as _runtime
from .pid import _gain

BackendArray = Any


def _tracking_errors(q, position_error, velocity_error, rate):
    """Desired-minus-actual errors and the filtered error s = edot + rate * e."""
    if not _runtime.np.isfinite(rate) or rate <= 0:
        raise ValueError("tracking_rate must be positive and finite")
    if position_error is None or velocity_error is None:
        raise ValueError("Tracking requires both position_error and velocity_error")
    e = _runtime._as_backend_array(position_error)
    edot = _runtime._as_backend_array(velocity_error)
    if q.ndim != 1 or e.shape != q.shape or edot.shape != q.shape:
        raise ValueError("Tracking errors must be joint vectors")
    if not (
        _runtime.np.isfinite(_runtime._to_host_array(e)).all()
        and _runtime.np.isfinite(_runtime._to_host_array(edot)).all()
    ):
        raise ValueError("Tracking errors must be finite")
    return edot, edot + rate * e


def _positive_joint_parameter(value, name, n):
    """Validate a shared scalar or one positive value per joint."""
    np = _runtime.np
    data = _runtime._to_host_array(value)
    if (
        data.shape not in ((), (n,))
        or data.dtype.kind not in "iuf"
        or not np.isfinite(data).all()
        or np.any(data <= 0)
    ):
        raise ValueError(
            f"{name} must be a positive finite scalar or a vector of "
            f"{n} positive finite values"
        )
    return _runtime._as_backend_array(value)


def _check_adaptive_gain(gain, n):
    """Validate the adaptation gain and return the gain the law must apply.

    A matrix gain is symmetrised, so the matrix that was checked for positive
    definiteness is the one applied, however small its asymmetry.
    """
    np = _runtime.np
    value = _runtime._to_host_array(gain)
    if not np.isfinite(value).all():
        raise ValueError(
            "Tracking adaptation_gain must be finite and positive definite"
        )
    symmetric = value.shape == (n, n)
    if value.shape in ((), (1,), (n,)):
        positive = np.all(value > 0)
    elif symmetric:
        positive = (
            np.allclose(value, value.T)
            and np.linalg.eigvalsh((value + value.T) / 2)[0] > 0
        )
    else:
        positive = False
    if not positive:
        raise ValueError("Tracking adaptation_gain must be positive definite")
    return (gain + gain.T) / 2 if symmetric else gain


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
        *,
        position_error: Optional[BackendArray] = None,
        velocity_error: Optional[BackendArray] = None,
        tracking_rate: float = 1.0,
        disturbance_bound: Optional[BackendArray] = None,
        boundary_layer: Optional[BackendArray] = None,
    ) -> BackendArray:
        """
        Compensate a known load, optionally adding robust tracking feedback.

        Supply both errors, a bound and a boundary layer for feedback.
        Omitting them retains feedforward compensation only.

        Inputs and guarded dynamics results follow the active backend.

        Parameters:
            thetalist: Current joint angles.
            dthetalist: Current joint velocities.
            ddthetalist: Desired joint accelerations.
            g: Gravity vector.
            Ftip: External forces applied at the end effector.
            disturbance_estimate: Additional joint torque required to counter the load.
            adaptation_gain: Gain applied to the estimated load torque.
            position_error: Desired minus measured joint position.
            velocity_error: Desired minus measured joint velocity.
            tracking_rate: Positive error decay rate in inverse seconds.
            disturbance_bound: Positive finite residual acceleration bound,
                either a scalar or a vector of shape (n,).
            boundary_layer: Positive finite width in filtered joint velocity
                units, either a scalar or a vector of shape (n,).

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

        backend = _runtime.get_backend()
        if any(
            value is not None
            for value in (
                position_error,
                velocity_error,
                disturbance_bound,
                boundary_layer,
            )
        ):
            edot, sliding = _tracking_errors(
                thetalist, position_error, velocity_error, tracking_rate
            )
            disturbance_bound = _positive_joint_parameter(
                disturbance_bound, "disturbance_bound", len(thetalist)
            )
            boundary_layer = _positive_joint_parameter(
                boundary_layer, "boundary_layer", len(thetalist)
            )
            correction = disturbance_bound * backend.clip(
                sliding / boundary_layer, -1.0, 1.0
            )
            ddthetalist = ddthetalist + tracking_rate * (edot + sliding) + correction

        M = _runtime._as_backend_array(self.dynamics.mass_matrix(thetalist))
        c = _runtime._as_backend_array(
            self.dynamics.velocity_quadratic_forces(thetalist, dthetalist)
        )
        g_forces = _runtime._as_backend_array(
            self.dynamics.gravity_forces(thetalist, g)
        )
        J_transpose = _runtime._as_backend_array(self.dynamics.jacobian(thetalist)).T
        tau = (
            backend.matmul(M, ddthetalist)
            + c
            + g_forces
            + backend.matmul(J_transpose, Ftip)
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
        dt: Optional[float] = None,
        velocity_error: Optional[BackendArray] = None,
        tracking_rate: float = 1.0,
    ) -> BackendArray:
        """
        Estimate a constant unknown joint load with tracking feedback.

        Pass velocity_error and dt for tracking. Switching between tracking
        and legacy modes resets the stored load estimate.

        .. warning::
            Omitting velocity_error selects the legacy integral correction.
            Used alone, it is unstable on an undamped rigid joint. Use it only
            inside an independently stabilized loop. Passing dt alone still
            selects legacy mode.

        Inputs follow the active backend selected by the caller.

        Parameters:
            thetalist: Current joint angles.
            dthetalist: Current joint velocities.
            ddthetalist: Desired joint accelerations.
            g: Gravity vector.
            Ftip: External forces applied at the end effector.
            measurement_error: Desired minus measured joint position.
            adaptation_gain: Scalar, per-joint or matrix adaptation gain; a
                matrix ``G`` is applied as ``(G + G.T) / 2`` in both modes.
            dt: Sample period in seconds. Required for tracking. Omit for
                per-call gains in the original integral correction.
            velocity_error: Desired minus measured joint velocity.
            tracking_rate: Positive error decay rate in inverse seconds.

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
        tracking = velocity_error is not None
        if dt is None:
            if tracking:
                raise ValueError("Tracking requires an explicit dt")
            dt = 1.0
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
        if (
            previous is None
            or previous.shape != (n,)
            or getattr(self, "_adaptive_tracking", False) != tracking
        ):
            previous = backend.zeros((n,), dtype=backend.float64)

        M = _runtime._as_backend_array(self.dynamics.mass_matrix(thetalist))
        if tracking:
            edot, sliding = _tracking_errors(
                thetalist, err, velocity_error, tracking_rate
            )
            adaptation_gain = _check_adaptive_gain(adaptation_gain, n)
            ddthetalist = ddthetalist + tracking_rate * (edot + sliding)
            # Map the filtered velocity error into the dual coordinates
            # of the unknown joint torque, including off-diagonal inertia.
            err = backend.solve(M.T, sliding)
        elif adaptation_gain.shape == (n, n):
            adaptation_gain = (adaptation_gain + adaptation_gain.T) / 2
        estimate = previous + dt * _gain(adaptation_gain, err)

        c = _runtime._as_backend_array(
            self.dynamics.velocity_quadratic_forces(thetalist, dthetalist)
        )
        g_forces = _runtime._as_backend_array(
            self.dynamics.gravity_forces(thetalist, g)
        )
        J_transpose = _runtime._as_backend_array(self.dynamics.jacobian(thetalist)).T

        tau = (
            backend.matmul(M, ddthetalist)
            + c
            + g_forces
            + backend.matmul(J_transpose, Ftip)
            + estimate
        )
        self._set_state("parameter_estimate", estimate)
        self._adaptive_tracking = tracking
        return tau
