#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Velocity- and gravity-force computation for manipulator dynamics."""

from typing import List, Optional, Union

import numpy as np
from numpy.typing import NDArray

from . import manipulator_dynamics as _runtime


class _ForcesConcern:
    """Generalized-force methods installed on the public dynamics class."""

    def partial_derivative(
        self, i: int, j: int, k: int, thetalist: Union[NDArray[np.float64], List[float]]
    ) -> float:
        """
        Keep public API but serve results from the cached tensor so a
        single derivative never re-triggers mass matrix evaluation.
        """
        dM = self._mass_matrix_derivatives(thetalist)
        return dM[i, j, k]

    def velocity_quadratic_forces(
        self,
        thetalist: Union[NDArray[np.float64], List[float]],
        dthetalist: Union[NDArray[np.float64], List[float]],
    ) -> NDArray[np.float64]:
        """
        Compute Coriolis and centripetal generalized forces.

        Args:
            thetalist: Joint angles.
            dthetalist: Joint velocities.

        Returns:
            Joint-space velocity quadratic force vector.
        """
        backend = _runtime.get_backend()
        n = len(thetalist)
        if self.Mlist_per_link is not None:
            # Recursive Newton-Euler with zero acceleration and zero gravity is
            # exactly this term, without the 2n mass-matrix evaluations of the
            # finite-difference Christoffel sum below.
            zero = backend.zeros((n,), dtype=backend.float64)
            no_gravity = backend.zeros((3,), dtype=backend.float64)
            return self._rnea(thetalist, dthetalist, zero, no_gravity)
        dtheta = backend.asarray(dthetalist, dtype=backend.float64)

        dM = self._mass_matrix_derivatives(thetalist)
        eye_n = backend.eye(n, dtype=backend.float64)

        # c_i = dtheta^T Gamma_i dtheta with the Christoffel matrix
        # Gamma_i[j, k] = 0.5 (dM[i, j, k] + dM[i, k, j] - dM[j, k, i]).
        # This is the quadratic-form of the original triple sum; at zero
        # velocity every term vanishes, so the old zero-velocity short circuit
        # is unnecessary and would branch on tensor values.
        c = backend.zeros((n,), dtype=backend.float64)
        for i in range(n):
            dM_i = dM[i]
            gamma_i = 0.5 * (dM_i + dM_i.T - dM[:, :, i])
            c_i = backend.matmul(dtheta, backend.matmul(gamma_i, dtheta))
            c = c + c_i * eye_n[i]
        return c

    def gravity_forces(
        self,
        thetalist: Union[NDArray[np.float64], List[float]],
        g: Optional[Union[NDArray[np.float64], List[float]]] = None,
    ) -> NDArray[np.float64]:
        """
        Compute joint torques needed to compensate gravity.

        Args:
            thetalist: Joint angles.
            g: Gravity vector. Defaults to ``[0, 0, -9.81]``.

        Returns:
            Joint-space gravity compensation torques.
        """
        backend = _runtime.get_backend()
        if g is None:
            g = [0.0, 0.0, -9.81]
        g = backend.asarray(g, dtype=backend.float64)
        n = len(thetalist)

        if self.Mlist_per_link is None:
            # Legacy fallback for callers that build ManipulatorDynamics
            # manually without per-link CoM data. Mirrors mass_matrix.
            import warnings

            warnings.warn(
                "gravity_forces called without Mlist_per_link — using legacy "
                "approximation (incorrect for non-trivial robots). Construct "
                "ManipulatorDynamics via URDFToSerialManipulator to get accurate "
                "gravity compensation.",
                stacklevel=2,
            )
            return self._gravity_forces_legacy(thetalist, g)

        # Recursive Newton-Euler at rest with the base accelerated by -g
        # (Modern Robotics §8.3): link k's wrench G_k [0; R_k^T (-g)] is the
        # CoM force m_k R_k^T (-g) of the former sum Σ_k J_k^T F_k.
        zero = backend.zeros((n,), dtype=backend.float64)
        return self._rnea(thetalist, zero, zero, g)

    def _gravity_forces_legacy(
        self,
        thetalist: Union[NDArray[np.float64], List[float]],
        g: Union[NDArray[np.float64], List[float]],
    ) -> NDArray[np.float64]:
        """Legacy gravity approximation (incorrect, kept for backward compat)."""
        backend = _runtime.get_backend()
        n = len(thetalist)
        G = backend.asarray(g, dtype=backend.float64)
        eye_n = backend.eye(n, dtype=backend.float64)
        grav = backend.zeros((n,), dtype=backend.float64)
        for i in range(n):
            AdT = _runtime.ad(self.forward_kinematics(thetalist[: i + 1], "space"))
            G_i = backend.asarray(self.Glist[i])
            val = backend.matmul(
                backend.matmul(AdT.T[:3, :3], G[:3]),
                backend.sum(G_i[:3, :3], axis=0),
            )
            grav = grav + val * eye_n[i]
        return grav
