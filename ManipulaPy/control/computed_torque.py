#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Computed torque, feedforward, limit, and space-control concerns."""

from __future__ import annotations

from typing import Any, Optional, Tuple

from .._joint_limits import _stop_velocity
from . import manipulator_controller as _runtime
from .pid import _gain, _integral_candidate

BackendArray = Any


class _ComputedTorqueConcern:
    """Computed torque, feedforward, limit, and space-control descriptors."""

    def computed_torque_control(
        self,
        thetalistd: BackendArray,
        dthetalistd: BackendArray,
        ddthetalistd: BackendArray,
        thetalist: BackendArray,
        dthetalist: BackendArray,
        g: BackendArray,
        dt: float,
        Kp: BackendArray,
        Ki: BackendArray,
        Kd: BackendArray,
        i_clamp: Optional[float] = None,
        *,
        Ftip: Optional[BackendArray] = None,
    ) -> BackendArray:
        """
        Computed Torque Control.

        Inputs and guarded dynamics results follow the active backend.

        Parameters:
            thetalistd: Desired joint angles.
            dthetalistd: Desired joint velocities.
            ddthetalistd: Desired joint accelerations.
            thetalist: Current joint angles.
            dthetalist: Current joint velocities.
            g: Gravity vector.
            dt: Time step.
            Kp: Proportional gain.
            Ki: Integral gain.
            Kd: Derivative gain.
            Ftip: Optional space wrench, moment about the space origin
                followed by force, as in inverse_dynamics. Defaults to zero.

        Returns:
            NDArray: Torque command (NumPy array under the default backend).
        """
        thetalistd = _runtime._as_backend_array(thetalistd)
        dthetalistd = _runtime._as_backend_array(dthetalistd)
        ddthetalistd = _runtime._as_backend_array(ddthetalistd)
        thetalist = _runtime._as_backend_array(thetalist)
        dthetalist = _runtime._as_backend_array(dthetalist)
        g = _runtime._as_backend_array(g)
        Kp = _runtime._as_backend_array(Kp)
        Ki = _runtime._as_backend_array(Ki)
        Kd = _runtime._as_backend_array(Kd)
        backend = _runtime.get_backend()
        if Ftip is None:
            Ftip = backend.zeros((6,), dtype=backend.float64)
        else:
            Ftip = _runtime._as_backend_array(Ftip)
            if Ftip.shape != (6,):
                raise ValueError("Ftip must have shape (6,)")

        e = thetalistd - thetalist
        integral = _integral_candidate(self, "computed_torque", e, dt, i_clamp)
        M = _runtime._as_backend_array(self.dynamics.mass_matrix(thetalist))
        feedback = (
            _gain(Kp, e) + _gain(Ki, integral) + _gain(Kd, dthetalistd - dthetalist)
        )
        tau = backend.matmul(M, feedback)
        tau = tau + _runtime._as_backend_array(
            self.dynamics.inverse_dynamics(
                thetalist,
                dthetalist,
                ddthetalistd,
                g,
                Ftip,
            )
        )

        self._set_state("eint", integral)
        self._integral_mode = "computed_torque"
        return tau

    def feedforward_control(
        self,
        desired_position: BackendArray,
        desired_velocity: BackendArray,
        desired_acceleration: BackendArray,
        g: BackendArray,
        Ftip: BackendArray,
    ) -> BackendArray:
        """
        Feedforward Control.

        Inputs follow the active backend selected by the caller.

        Parameters:
            desired_position: Desired joint positions.
            desired_velocity: Desired joint velocities.
            desired_acceleration: Desired joint accelerations.
            g: Gravity vector.
            Ftip: External forces applied at the end effector.

        Returns:
            NDArray: Feedforward torque (NumPy array under the default backend).
        """
        desired_position = _runtime._as_backend_array(desired_position)
        desired_velocity = _runtime._as_backend_array(desired_velocity)
        desired_acceleration = _runtime._as_backend_array(desired_acceleration)
        g = _runtime._as_backend_array(g)
        Ftip = _runtime._as_backend_array(Ftip)

        tau = _runtime._as_backend_array(
            self.dynamics.inverse_dynamics(
                desired_position,
                desired_velocity,
                desired_acceleration,
                g,
                Ftip,
            )
        )
        return tau

    def pd_feedforward_control(
        self,
        desired_position: BackendArray,
        desired_velocity: BackendArray,
        desired_acceleration: BackendArray,
        current_position: BackendArray,
        current_velocity: BackendArray,
        Kp: BackendArray,
        Kd: BackendArray,
        g: BackendArray,
        Ftip: BackendArray,
    ) -> BackendArray:
        """
        PD Feedforward Control.

        Inputs follow the active backend selected by the caller.

        Parameters:
            desired_position: Desired joint positions.
            desired_velocity: Desired joint velocities.
            desired_acceleration: Desired joint accelerations.
            current_position: Current joint positions.
            current_velocity: Current joint velocities.
            Kp: Proportional gain.
            Kd: Derivative gain.
            g: Gravity vector.
            Ftip: External forces applied at the end effector.

        Returns:
            NDArray: Control signal (NumPy array under the default backend).
        """
        # pd_control and feedforward_control now handle conversion internally
        pd_signal = self.pd_control(
            desired_position,
            desired_velocity,
            current_position,
            current_velocity,
            Kp,
            Kd,
        )
        ff_signal = self.feedforward_control(
            desired_position, desired_velocity, desired_acceleration, g, Ftip
        )
        control_signal = pd_signal + ff_signal
        return control_signal

    @staticmethod
    def enforce_limits(
        thetalist: BackendArray,
        dthetalist: BackendArray,
        tau: BackendArray,
        joint_limits: BackendArray,
        torque_limits: BackendArray,
        *,
        velocity_limits: Optional[BackendArray] = None,
    ) -> Tuple[BackendArray, BackendArray, BackendArray]:
        """
        Enforce joint, torque and optional velocity limits.

        Inputs follow the active backend. Under ``jax.jit`` only the shapes are
        checked, because a traced function has no values yet.

        Parameters:
            thetalist: Joint angles of shape (n,) or (..., n).
            dthetalist: Joint velocities, same shape.
            tau: Torques, same shape.
            joint_limits: Joint angle limits as (n, 2) lower and upper pairs.
            torque_limits: Torque limits as (n, 2) lower and upper pairs.
            velocity_limits: Optional positive magnitudes of shape (n,) or
                (n, 2) lower and upper pairs containing zero. Omitting these
                bounds still removes outward velocity at joint stops.

        Raises:
            ValueError: For nonfinite commands, invalid shapes, or limits that
                are NaN or not ordered. Infinite limits mean no limit.

        Returns:
            tuple: Clipped angles, velocities with outward motion removed at
                joint stops, and clipped torques (NumPy by default).
        """
        thetalist = _runtime._as_backend_array(thetalist)
        dthetalist = _runtime._as_backend_array(dthetalist)
        tau = _runtime._as_backend_array(tau)
        joint_limits = _runtime._as_backend_array(joint_limits)
        torque_limits = _runtime._as_backend_array(torque_limits)

        backend = _runtime.get_backend()
        if joint_limits.ndim != 2 or not joint_limits.shape[0]:
            raise ValueError("joint_limits must have shape (n, 2)")
        n = joint_limits.shape[0]
        if not thetalist.ndim or thetalist.shape[-1] != n:
            raise ValueError(f"thetalist must have {n} joints in its last axis")
        checks = []

        def check_array(
            name: str, value: BackendArray, *shapes: Tuple[int, ...]
        ) -> None:
            if tuple(value.shape) not in shapes:
                raise ValueError(
                    f"{name} must have shape {' or '.join(map(str, shapes))}"
                )
            if getattr(value.dtype, "kind", "f") not in "iuf" or getattr(
                value.dtype, "is_complex", False
            ):
                raise ValueError(f"{name} must contain real numbers")

        def check_limits(
            name: str, value: BackendArray, *shapes: Tuple[int, ...]
        ) -> None:
            # Infinite bounds mean no limit. Comparisons with NaN are false.
            check_array(name, value, *shapes)
            if value.ndim == 2:
                ordered = backend.all(value[:, 0] <= value[:, 1])
                checks.append((ordered, f"{name} requires lower <= upper, not NaN"))

        shape = tuple(thetalist.shape)
        for name, value in (
            ("thetalist", thetalist),
            ("dthetalist", dthetalist),
            ("tau", tau),
        ):
            check_array(name, value, shape)
            checks.append(
                (backend.all(backend.isfinite(value)), f"{name} must be finite")
            )
        check_limits("joint_limits", joint_limits, (n, 2))
        check_limits("torque_limits", torque_limits, (n, 2))
        if velocity_limits is not None:
            velocity_limits = _runtime._as_backend_array(velocity_limits)
            check_limits("velocity_limits", velocity_limits, (n,), (n, 2))
            if velocity_limits.ndim == 1:
                positive = backend.all(velocity_limits > 0)
                checks.append((positive, "velocity_limits must be positive"))
            else:
                lower, upper = velocity_limits[:, 0], velocity_limits[:, 1]
                allows_stop = backend.all((lower <= 0) & (upper >= 0))
                checks.append((allows_stop, "velocity_limits must include zero"))

        # Synchronize only one scalar on the valid path, even on accelerators.
        try:
            valid = bool(backend.all(backend.stack([ok for ok, _ in checks])))
        except TypeError:
            valid = True  # traced by jax.jit: there are no values to check yet
        if not valid:
            for ok, message in checks:
                if not ok:
                    raise ValueError(message)

        thetalist = backend.clip(thetalist, joint_limits[:, 0], joint_limits[:, 1])
        if velocity_limits is not None:
            if velocity_limits.ndim == 1:
                # Multiplication by a floating scalar avoids unsigned negation.
                lower, upper = -1.0 * velocity_limits, velocity_limits
            else:
                lower, upper = velocity_limits[:, 0], velocity_limits[:, 1]
            dthetalist = backend.clip(dthetalist, lower, upper)
        dthetalist = _stop_velocity(
            backend, thetalist, dthetalist, joint_limits[:, 0], joint_limits[:, 1]
        )
        tau = backend.clip(tau, torque_limits[:, 0], torque_limits[:, 1])
        return thetalist, dthetalist, tau

    def joint_space_control(
        self,
        desired_joint_angles: BackendArray,
        current_joint_angles: BackendArray,
        current_joint_velocities: BackendArray,
        Kp: BackendArray,
        Kd: BackendArray,
    ) -> BackendArray:
        """
        Joint Space Control.

        Inputs follow the active backend selected by the caller.

        Parameters:
            desired_joint_angles: Desired joint angles.
            current_joint_angles: Current joint angles.
            current_joint_velocities: Current joint velocities.
            Kp: Proportional gain.
            Kd: Derivative gain.

        Returns:
            NDArray: Control torque (NumPy array under the default backend).
        """
        desired_joint_angles = _runtime._as_backend_array(desired_joint_angles)
        current_joint_angles = _runtime._as_backend_array(current_joint_angles)
        current_joint_velocities = _runtime._as_backend_array(current_joint_velocities)
        Kp = _runtime._as_backend_array(Kp)
        Kd = _runtime._as_backend_array(Kd)

        e = desired_joint_angles - current_joint_angles
        edot = 0 - current_joint_velocities
        tau = _gain(Kp, e) + _gain(Kd, edot)
        return tau

    def cartesian_space_control(
        self,
        desired_position: BackendArray,
        current_joint_angles: BackendArray,
        current_joint_velocities: BackendArray,
        Kp: BackendArray,
        Kd: BackendArray,
    ) -> BackendArray:
        """
        Cartesian Space Control.

        Computes ``tau = J_v^T (Kp e - Kd J_v qdot)``, where ``e`` is the
        end-effector position error in the space frame (m) and ``J_v`` maps
        joint rates to the velocity of the end-effector point (m/s).

        Inputs follow the active backend selected by the caller.

        Parameters:
            desired_position: Desired end-effector position.
            current_joint_angles: Current joint angles.
            current_joint_velocities: Current joint velocities.
            Kp: Proportional gain.
            Kd: Derivative gain.

        Returns:
            NDArray: Control torque (NumPy array under the default backend).
        """
        desired_position = _runtime._as_backend_array(desired_position)
        current_joint_angles = _runtime._as_backend_array(current_joint_angles)
        current_joint_velocities = _runtime._as_backend_array(current_joint_velocities)
        Kp = _runtime._as_backend_array(Kp)
        Kd = _runtime._as_backend_array(Kd)

        current_position = _runtime._as_backend_array(
            self.dynamics.forward_kinematics(current_joint_angles)
        )[:3, 3]
        e = desired_position - current_position
        # Position-only control needs the end-effector point's linear Jacobian.
        # The space Jacobian is [omega; v], and its v rows move the point at the
        # space origin; the end effector moves at v + omega x p.
        J = _runtime._as_backend_array(self.dynamics.jacobian(current_joint_angles))
        backend = _runtime.get_backend()
        J_v = J[3:, :] + backend.cross(J[:3, :].T, current_position[None, :]).T
        cartesian_velocity = J_v @ current_joint_velocities
        Kp_term = Kp @ e if Kp.ndim == 2 else Kp * e
        Kd_term = Kd @ cartesian_velocity if Kd.ndim == 2 else Kd * cartesian_velocity
        tau = J_v.T @ (Kp_term - Kd_term)
        return tau
