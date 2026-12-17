# SPDX-License-Identifier: AGPL-3.0-or-later
"""Receding-horizon joint control with a locally frozen dynamics model."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from ManipulaPy.backend import get_backend

from . import _to_host_array


@dataclass(frozen=True)
class MPCResult:
    """Predictions in active-backend arrays of shape (horizon, joints).

    Positions and velocities are end-of-interval states. Accelerations and
    torques apply during the corresponding intervals.
    """

    positions: Any
    velocities: Any
    accelerations: Any
    torques: Any

    @property
    def torque(self):
        """Command for the first interval. Replan after that interval."""
        return self.torques[0]


def _array(value, name, *shapes):
    a = np.asarray(_to_host_array(value), dtype=np.float64)
    if shapes and a.shape not in shapes:
        raise ValueError(f"{name} must have one of the shapes {shapes}, got {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    return a


class MPCController:
    """Joint-space model predictive controller for a fully actuated robot.

    Supply a dynamics object with mass_matrix and inverse_dynamics, a sample
    period dt in seconds and a positive integer horizon. Scalar weights
    penalize squared position error, velocity error and acceleration at each
    step. The acceleration weight must be positive.

    Each optional limit is a finite (joints, 2) array of lower/upper pairs.
    Limits apply at predicted samples only. No limits are inferred from the
    model. The optimizer runs eagerly on the CPU, outside autodiff and JIT.
    """

    def __init__(
        self,
        dynamics,
        *,
        dt,
        horizon=10,
        position_weight=100.0,
        velocity_weight=1.0,
        acceleration_weight=0.01,
        joint_limits=None,
        velocity_limits=None,
        torque_limits=None,
    ):
        if (
            isinstance(horizon, bool)
            or not isinstance(horizon, (int, np.integer))
            or horizon < 1
        ):
            raise ValueError("horizon must be a positive integer")
        self.dynamics = dynamics
        self.horizon = int(horizon)
        self.dt = float(_array(dt, "dt", ()))
        self._wq = float(_array(position_weight, "position_weight", ()))
        self._wv = float(_array(velocity_weight, "velocity_weight", ()))
        wa = float(_array(acceleration_weight, "acceleration_weight", ()))
        if self.dt <= 0 or wa <= 0:
            raise ValueError("dt and acceleration_weight must be positive")
        if min(self._wq, self._wv) < 0 or self._wq + self._wv == 0:
            raise ValueError(
                "Tracking weights must be nonnegative with at least one positive"
            )

        self._limits = {}
        for name, value in (
            ("position", joint_limits),
            ("velocity", velocity_limits),
            ("torque", torque_limits),
        ):
            if value is not None:
                bounds = _array(value, name)
                if (
                    bounds.ndim != 2
                    or bounds.shape[1] != 2
                    or np.any(bounds[:, 0] >= bounds[:, 1])
                ):
                    raise ValueError(
                        f"Expected ordered (lower, upper) pairs for {name} limits"
                    )
                self._limits[name] = bounds.copy()

        # Exact integration of piecewise constant accelerations, time along rows.
        steps = np.arange(1, self.horizon + 1)
        self._times = steps[:, None] * self.dt
        self._V = self.dt * np.tri(self.horizon)
        self._P = self.dt**2 * np.tril(steps[:, None] - steps + 0.5)
        self._H = (
            self._wq * (self._P.T @ self._P)
            + self._wv * (self._V.T @ self._V)
            + wa * np.eye(self.horizon)
        )

    def solve(
        self,
        position,
        velocity,
        desired_position,
        desired_velocity=None,
        *,
        g=(0.0, 0.0, -9.81),
        Ftip=(0.0,) * 6,
    ) -> MPCResult:
        """Plan from measured joint vectors and return the first torque and plan.

        References are vectors or (horizon, joints) previews starting one
        sample ahead. Desired velocity defaults to zero. Gravity and tip
        wrench follow the dynamics object's inverse_dynamics convention.
        Inertia and bias are evaluated at the measurement and held fixed
        over this solve. Raises RuntimeError if constrained optimization fails.
        """
        q = _array(position, "position")
        n = q.size
        if q.ndim != 1 or not n:
            raise ValueError("position must be a nonempty joint vector")
        v = _array(velocity, "velocity", (n,))
        qd = _array(desired_position, "desired_position", (n,), (self.horizon, n))
        vd = (
            np.zeros(n)
            if desired_velocity is None
            else _array(desired_velocity, "desired_velocity", (n,), (self.horizon, n))
        )
        if any(len(bounds) != n for bounds in self._limits.values()):
            raise ValueError("Expected one limit pair per joint")

        b = get_backend()
        qb = b.asarray(q, dtype=b.float64)
        mass = _array(self.dynamics.mass_matrix(qb), "mass matrix", (n, n))
        if (
            not np.allclose(mass, mass.T, atol=1e-10, rtol=1e-8)
            or np.linalg.eigvalsh(mass)[0] <= 0
        ):
            raise ValueError("mass matrix must be symmetric positive definite")
        load = self.dynamics.inverse_dynamics(
            qb,
            b.asarray(v, dtype=b.float64),
            b.zeros((n,), dtype=b.float64),
            b.asarray(_array(g, "g", (3,)), dtype=b.float64),
            b.asarray(_array(Ftip, "Ftip", (6,)), dtype=b.float64),
        )
        bias = _array(load, "bias", (n,))
        coast = q + self._times * v
        rhs = self._wq * (self._P.T @ (qd - coast)) + self._wv * (
            self._V.T @ np.broadcast_to(vd - v, coast.shape)
        )
        a = np.linalg.solve(self._H, rhs)
        if self._limits:
            a = self._constrain(a, coast, v, mass, bias)
        plan = (coast + self._P @ a, v + self._V @ a, a, a @ mass.T + bias)
        if not all(np.isfinite(x).all() for x in plan):
            raise RuntimeError("MPC produced a nonfinite prediction")
        return MPCResult(*(b.asarray(x, dtype=b.float64) for x in plan))

    def _constrain(self, a, coast, v, mass, bias):
        # Flatten in time-major order. Torque constraints couple all joints.
        identity = np.eye(v.size)
        rows, lower, upper = [], [], []
        for name, bounds in self._limits.items():
            if name == "position":
                matrix, offset = np.kron(self._P, identity), coast
            elif name == "velocity":
                matrix, offset = np.kron(self._V, identity), v
            else:
                matrix, offset = np.kron(np.eye(self.horizon), mass), bias
            rows.append(matrix)
            lower.append(np.broadcast_to(bounds[:, 0] - offset, a.shape).ravel())
            upper.append(np.broadcast_to(bounds[:, 1] - offset, a.shape).ravel())
        C = np.vstack(rows)
        predicted = C @ a.ravel()
        lo, hi = np.concatenate(lower) - predicted, np.concatenate(upper) - predicted
        if np.all(lo <= 0) and np.all(hi >= 0):
            return a

        from scipy.optimize import LinearConstraint, minimize

        # Complete the square about the unconstrained optimum a. With
        # H = L L.T and delta_a = L^-T z, the extra cost is ||z||^2.
        L = np.linalg.cholesky(self._H)
        transform = np.linalg.solve(L.T, np.eye(self.horizon))
        D = C @ np.kron(transform, identity)
        # Normalize constraint rows and the size of the required move. A
        # distant reference can put the free optimum far outside the limits.
        norms = np.linalg.norm(D, axis=1)
        move = max(1.0, np.max(lo / norms), np.max(-hi / norms))
        scale = norms * move
        result = minimize(
            lambda z: (0.5 * (z @ z), z),
            np.zeros(a.size),
            jac=True,
            method="SLSQP",
            constraints=LinearConstraint(D / norms[:, None], lo / scale, hi / scale),
            options={"ftol": 1e-10},
        )
        z = move * result.x
        delta = D @ z
        if not result.success or np.any(delta < lo - 1e-7) or np.any(delta > hi + 1e-7):
            raise RuntimeError(f"MPC could not satisfy limits: {result.message}")
        return a + transform @ z.reshape(a.shape)
