#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recursive Newton-Euler inverse dynamics for manipulator dynamics."""

from typing import Any, List, Union

import numpy as np
from numpy.typing import NDArray

from ..utils import TransInv, VecToso3, transform_from_twist
from . import manipulator_dynamics as _runtime

_BLOCK = 512  # samples computed at once, which bounds the memory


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


def _skew_batch(w: NDArray) -> NDArray:
    """``VecToso3`` of each row of ``w`` (N, 3)."""
    x, y, z = w.T
    o = np.zeros_like(x)
    return np.stack((o, -z, y, z, o, -x, -y, x, o), axis=1).reshape(-1, 3, 3)


def _blocks(diagonal: NDArray, lower: NDArray) -> NDArray:
    """(N, 6, 6) matrices ``[[diagonal, 0], [lower, diagonal]]``."""
    zero = np.zeros_like(diagonal)
    return np.block([[diagonal, zero], [lower, diagonal]])


def _adjoint_batch(T: NDArray) -> NDArray:
    """``adjoint_transform`` of each transform of ``T`` (N, 4, 4)."""
    R = T[:, :3, :3]
    return _blocks(R, _skew_batch(T[:, :3, 3]) @ R)


def _transform_batch(S: NDArray, theta: NDArray) -> NDArray:
    """``transform_from_twist(S, t)`` for each ``t`` of ``theta`` (N,).

    The sines and cosines are taken in the precision of ``theta``, as there.
    """
    omega_hat = VecToso3(S[:3])
    omega_hat2 = omega_hat @ omega_hat
    theta = theta[:, None, None]
    sin, versine = np.sin(theta), 1 - np.cos(theta)
    T = np.zeros((len(theta), 4, 4))
    T[:, :3, :3] = np.eye(3) + sin * omega_hat + versine * omega_hat2
    G = np.eye(3) * theta + versine * omega_hat + (theta - sin) * omega_hat2
    T[:, :3, 3] = G @ S[3:]
    T[:, 3, 3] = 1.0
    return T


def _inverse_dynamics_batch(
    dynamics: Any,
    thetalist: NDArray,
    dthetalist: NDArray,
    ddthetalist: NDArray,
    g: NDArray,
    Ftip: NDArray,
) -> NDArray[np.float64]:
    """``inverse_dynamics`` of each row of (N, n) arrays, on NumPy.

    The formulas and frames of ``_rnea`` below, plus ``J_s^T Ftip`` with the
    space Jacobian. For a model with ``Mlist_per_link`` only. The arguments are
    q in rad (m for prismatic joints), dq in rad/s, ddq in rad/s^2, gravity
    (3,) in m/s^2 and the tip wrench (6,) ``[moment; force]`` in the space frame.

    Returns:
        (N, n) joint torques (forces for prismatic joints) in float64.
    """
    theta = np.asarray(thetalist)
    if theta.dtype.kind != "f":
        theta = theta.astype(np.float64)
    q = theta.astype(np.float64)
    dq = np.asarray(dthetalist, dtype=np.float64)
    ddq = np.asarray(ddthetalist, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    S = np.asarray(dynamics.S_list, dtype=np.float64)
    N, n = q.shape

    # Outward pass, see _rnea; every sample has its own twists.
    V = np.zeros((N, 6, 1))
    dV = np.broadcast_to(np.concatenate((np.zeros(3), -g))[:, None], (N, 6, 1))
    M_prev = np.eye(4)
    screws, adjoints, twists, ad_twists, accelerations = [], [], [], [], []
    for i in range(n):
        M_i = np.asarray(dynamics.Mlist_per_link[i], dtype=np.float64)
        M_i_inv = TransInv(M_i)
        A_i = _runtime.ad(M_i_inv) @ S[:, i]
        Ad_i = _adjoint_batch(_transform_batch(A_i, -q[:, i]) @ (M_i_inv @ M_prev))
        V = Ad_i @ V + A_i[:, None] * dq[:, i, None, None]
        omega, v = V[:, :3, 0], V[:, 3:, 0]
        ad_V = _blocks(_skew_batch(omega), _skew_batch(v))
        dV = (
            Ad_i @ dV
            + A_i[:, None] * ddq[:, i, None, None]
            + ad_V @ A_i[:, None] * dq[:, i, None, None]
        )
        screws.append(A_i)
        adjoints.append(Ad_i)
        twists.append(V)
        ad_twists.append(ad_V)
        accelerations.append(dV)
        M_prev = M_i

    # Inward pass.
    taus = np.empty((N, n))
    F = None
    for i in range(n - 1, -1, -1):
        G_i = np.asarray(dynamics.Glist[i], dtype=np.float64)
        F_i = G_i @ accelerations[i] - ad_twists[i].swapaxes(1, 2) @ (G_i @ twists[i])
        if F is not None:
            F_i = F_i + adjoints[i + 1].swapaxes(1, 2) @ F
        F = F_i
        taus[:, i] = F[..., 0] @ screws[i]

    # J_s^T Ftip, as in SerialManipulator.jacobian.
    J = np.empty((N, 6, n))
    T = np.broadcast_to(np.eye(4, dtype=theta.dtype), (N, 4, 4))
    for i in range(n):
        J[:, :, i] = _adjoint_batch(T) @ S[:, i]
        T = T @ _transform_batch(S[:, i], theta[:, i])
    return taus + J.swapaxes(1, 2) @ np.asarray(Ftip)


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
