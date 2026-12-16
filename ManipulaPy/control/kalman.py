#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Kalman filter controller concerns."""

from __future__ import annotations

from typing import Any, Tuple

from . import manipulator_controller as _runtime

BackendArray = Any


class _KalmanConcern:
    """Descriptor container for the kalman filter controller concerns."""

    def kalman_filter_predict(
        self,
        thetalist: BackendArray,
        dthetalist: BackendArray,
        taulist: BackendArray,
        g: BackendArray,
        Ftip: BackendArray,
        dt: float,
        Q: BackendArray,
    ) -> None:
        """
        Extended Kalman prediction using the Euler state-transition Jacobian.

        Central differences use four additional forward dynamics calls per joint.

        Inputs follow the active backend selected by the caller.

        Parameters:
            thetalist: Current joint angles.
            dthetalist: Current joint velocities.
            taulist: Applied torques.
            g: Gravity vector.
            Ftip: External forces applied at the end effector.
            dt: Time step.
            Q: Process noise covariance.

        Returns:
            None
        """
        thetalist = _runtime._as_backend_array(thetalist)
        dthetalist = _runtime._as_backend_array(dthetalist)
        taulist = _runtime._as_backend_array(taulist)
        g = _runtime._as_backend_array(g)
        Ftip = _runtime._as_backend_array(Ftip)
        Q = _runtime._as_backend_array(Q)
        backend = _runtime.get_backend()
        self._normalize_state("x_hat")
        self._normalize_state("P")
        n = self.x_hat.shape[0] if self.x_hat is not None else len(thetalist) * 2
        if Q.shape != (n, n):
            raise ValueError(f"Q must have shape ({n}, {n}), got {Q.shape}")

        if thetalist.shape != (n // 2,) or dthetalist.shape != thetalist.shape or n % 2:
            raise ValueError("Joint vectors must match the filter state dimension")
        if self.P is not None and self.P.shape != (n, n):
            raise ValueError(f"P must have shape ({n}, {n})")
        state = self.x_hat
        if state is None:
            state = backend.concatenate((thetalist, dthetalist))
        state = backend.asarray(state, dtype=backend.float64)
        identity = backend.eye(n, dtype=state.dtype)
        covariance = (
            identity if self.P is None else backend.asarray(self.P, dtype=state.dtype)
        )
        dof = n // 2

        def acceleration(x):
            return backend.asarray(
                self.dynamics.forward_dynamics(x[:dof], x[dof:], taulist, g, Ftip),
                dtype=state.dtype,
            )

        # Linearize the same explicit Euler transition as the mean. Only
        # the acceleration block depends on the supplied robot model.
        predicted = state + dt * backend.concatenate((state[dof:], acceleration(state)))
        steps = 6e-6 * (1.0 + backend.abs(state))
        columns = []
        for i in range(n):
            delta = identity[i] * steps[i]
            columns.append(
                (acceleration(state + delta) - acceleration(state - delta))
                / (2 * steps[i])
            )
        derivatives = backend.stack(columns, axis=1)
        F = identity + dt * backend.concatenate((identity[dof:], derivatives), axis=0)
        P = F @ covariance @ F.T + Q
        self._set_state("P", (P + P.T) * 0.5)
        self._set_state("x_hat", predicted)

    def kalman_filter_update(self, z: BackendArray, R: BackendArray) -> None:
        """
        Kalman Filter Update.

        Inputs follow the active backend selected by the caller.

        Parameters:
            z: Measurement vector.
            R: Measurement noise covariance.

        Returns:
            None
        """
        z = _runtime._as_backend_array(z)
        R = _runtime._as_backend_array(R)
        if self.x_hat is None:
            raise ValueError(
                "kalman_filter_update called before kalman_filter_predict; "
                "x_hat has not been initialized"
            )
        backend = _runtime.get_backend()
        self._normalize_state("x_hat")
        n = self.x_hat.shape[0]
        if self.P is None:
            raise ValueError(
                f"P must be initialized with shape ({n}, {n}) before update; "
                "got None"
            )
        self._normalize_state("P")
        if getattr(self.P, "shape", None) != (n, n):
            raise ValueError(
                f"P must be initialized with shape ({n}, {n}) before update; "
                f"got {self.P.shape}"
            )
        if z.shape != (n,):
            raise ValueError(f"z must have shape ({n},) to match x_hat, got {z.shape}")
        if R.shape != (n, n):
            raise ValueError(f"R must have shape ({n}, {n}), got {R.shape}")

        # Full-state observations (H = I). Solve for the gain and use the
        # Joseph form to keep roundoff from eroding covariance symmetry.
        P = backend.asarray(self.P, dtype=backend.float64)
        R = backend.asarray(R, dtype=P.dtype)
        K = backend.solve((P + R).T, P.T).T
        residual = backend.asarray(z - self.x_hat, dtype=P.dtype)
        A = backend.eye(n, dtype=P.dtype) - K
        updated = A @ P @ A.T + K @ R @ K.T
        self._set_state("x_hat", self.x_hat + K @ residual)
        self._set_state("P", (updated + updated.T) * 0.5)

    def kalman_filter_control(
        self,
        thetalistd: BackendArray,
        dthetalistd: BackendArray,
        thetalist: BackendArray,
        dthetalist: BackendArray,
        taulist: BackendArray,
        g: BackendArray,
        Ftip: BackendArray,
        dt: float,
        Q: BackendArray,
        R: BackendArray,
    ) -> Tuple[BackendArray, BackendArray]:
        """
        Estimate joint position and velocity from full-state measurements.

        Desired values are retained for call compatibility. They do not
        enter the state estimator.

        Inputs follow the active backend selected by the caller.

        Parameters:
            thetalistd: Desired joint angles.
            dthetalistd: Desired joint velocities.
            thetalist: Current joint angles.
            dthetalist: Current joint velocities.
            taulist: Applied torques.
            g: Gravity vector.
            Ftip: External forces applied at the end effector.
            dt: Time step.
            Q: Process noise covariance.
            R: Measurement noise covariance.

        Returns:
            tuple: Estimated angles and velocities (NumPy arrays by default).
        """
        thetalist = _runtime._as_backend_array(thetalist)
        dthetalist = _runtime._as_backend_array(dthetalist)

        self.kalman_filter_predict(thetalist, dthetalist, taulist, g, Ftip, dt, Q)
        self.kalman_filter_update(
            _runtime.get_backend().concatenate((thetalist, dthetalist)), R
        )
        return self.x_hat[: len(thetalist)], self.x_hat[len(thetalist) :]
