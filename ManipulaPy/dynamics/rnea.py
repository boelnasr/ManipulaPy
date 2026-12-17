#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recursive Newton-Euler inverse dynamics for manipulator dynamics."""

from typing import Any, List, Union

import numpy as np
from numpy.typing import NDArray

from ..utils import TransInv, VecToso3, transform_from_twist
from . import manipulator_dynamics as _runtime


def _twist_adjoint(backend: Any, V: Any) -> Any:
    """Return the 6x6 Lie-bracket matrix ``[ad_V]`` of a twist ``V = [omega; v]``.

    ``[ad_V] = [[omega^, 0], [v^, omega^]]``, so ``[ad_V] W`` is the Lie
    bracket ``[V, W]``, as in Modern Robotics' Newton-Euler equations.
    """
    omega_hat = VecToso3(V[:3])
    v_hat = VecToso3(V[3:])
    zero = backend.zeros((3, 3), dtype=omega_hat.dtype)
    return backend.concatenate(
        (
            backend.concatenate((omega_hat, zero), axis=1),
            backend.concatenate((v_hat, omega_hat), axis=1),
        ),
        axis=0,
    )


class _RecursiveNewtonEulerConcern:
    """Recursive Newton-Euler method installed on the public dynamics class."""

    def _rnea(
        self,
        thetalist: Union[NDArray[np.float64], List[float]],
        dthetalist: Union[NDArray[np.float64], List[float]],
        ddthetalist: Union[NDArray[np.float64], List[float]],
        g: Union[NDArray[np.float64], List[float]],
    ) -> NDArray[np.float64]:
        """Return ``M(q) ddq + c(q, dq) + g(q)`` without the tip wrench.

        Modern Robotics ``InverseDynamics`` (§8.3) on the model ``mass_matrix``
        uses: frame {i} sits at link i's CoM with home pose
        ``M_i = Mlist_per_link[i]`` in the space frame (``M_0 = I``), so
        ``T_0i(q) = exp([S_1] q_1) ... exp([S_i] q_i) M_i`` and ``Glist[i]`` is
        link i's spatial inertia in {i}. Joint i's screw in {i} is
        ``A_i = Ad(M_i^-1) S_i``. The base accelerates by ``-g``, which is
        gravity; the tip wrench is zero (``inverse_dynamics`` adds
        ``J_s^T Ftip``). Twists are ``[omega; v]``, wrenches ``[moment; force]``.

        Args:
            thetalist: Joint positions, rad (m for prismatic joints).
            dthetalist: Joint velocities, rad/s (m/s).
            ddthetalist: Joint accelerations, rad/s^2 (m/s^2).
            g: Gravity in the space frame, m/s^2.

        Returns:
            Joint torques (forces for prismatic joints), shape ``(n,)``.
        """
        backend = _runtime.get_backend()
        theta = backend.asarray(thetalist, dtype=backend.float64)
        dtheta = backend.asarray(dthetalist, dtype=backend.float64)
        ddtheta = backend.asarray(ddthetalist, dtype=backend.float64)
        g = backend.asarray(g, dtype=backend.float64)
        S_list = backend.asarray(self.S_list, dtype=backend.float64)
        n = theta.shape[0]

        # Outward pass: twist V_i and its rate dV_i of frame {i}, expressed in
        # {i}. Python lists hold the per-link values so no backend array is
        # written in place (JAX tracing, torch autograd).
        V = backend.zeros((6,), dtype=backend.float64)
        dV = backend.concatenate((backend.zeros((3,), dtype=backend.float64), -g))
        M_prev = backend.eye(4, dtype=backend.float64)
        screws, adjoints, twists, ad_twists, accelerations = [], [], [], [], []
        for i in range(n):
            M_i = backend.asarray(self.Mlist_per_link[i], dtype=backend.float64)
            M_i_inv = TransInv(M_i)
            A_i = backend.matmul(_runtime.ad(M_i_inv), S_list[:, i])
            # T_{i,i-1} = exp(-[A_i] q_i) M_{i-1,i}^-1, M_{i-1,i}^-1 = M_i^-1 M_{i-1}.
            # transform_from_twist is the exponential forward_kinematics uses.
            T_i_prev = backend.matmul(
                transform_from_twist(A_i, -theta[i]), backend.matmul(M_i_inv, M_prev)
            )
            Ad_i = _runtime.ad(T_i_prev)
            V = backend.matmul(Ad_i, V) + A_i * dtheta[i]
            ad_V = _twist_adjoint(backend, V)
            dV = (
                backend.matmul(Ad_i, dV)
                + A_i * ddtheta[i]
                + backend.matmul(ad_V, A_i) * dtheta[i]
            )
            screws.append(A_i)
            adjoints.append(Ad_i)
            twists.append(V)
            ad_twists.append(ad_V)
            accelerations.append(dV)
            M_prev = M_i

        # Inward pass: wrench F_i on link i through joint i, in {i}; the
        # wrench of link i + 1 maps back with Ad(T_{i+1,i})^T.
        taus = [None] * n
        F = None
        for i in range(n - 1, -1, -1):
            G_i = backend.asarray(self.Glist[i], dtype=backend.float64)
            F_i = backend.matmul(G_i, accelerations[i]) - backend.matmul(
                ad_twists[i].T, backend.matmul(G_i, twists[i])
            )
            if F is not None:
                F_i = F_i + backend.matmul(adjoints[i + 1].T, F)
            F = F_i
            taus[i] = backend.matmul(F, screws[i])
        return backend.stack(taus)
