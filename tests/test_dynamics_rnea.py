#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recursive Newton-Euler inverse dynamics against the 1.4 formulation.

In 1.5.0 ``ManipulatorDynamics._rnea`` replaced the mass matrix plus
finite-difference Christoffel sum behind ``inverse_dynamics``,
``forward_dynamics``, ``velocity_quadratic_forces`` and ``gravity_forces``.
The reference here is the 1.4 formulation, copied into this file so the
production methods are free to change: ``M(q) ddq`` from ``mass_matrix``, the
Coriolis term as the Christoffel quadratic form over the central-difference
``_mass_matrix_derivatives`` (step 1e-6), and gravity as the per-link CoM sum
``sum_k J_k^T [0; m_k R_k^T (-g)]``.

Units: joint angles rad (m for the Panda's prismatic finger), velocities rad/s,
accelerations rad/s^2, torques N m (N for a prismatic joint), gravity m/s^2,
the tip wrench ``[moment; force]`` in the space frame.

Copyright (c) 2025 Mohamed Aboelnasr
Licensed under the GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)
"""

import logging
import types
import warnings
from typing import Callable, List, Tuple

import numpy as np
import pytest

from ManipulaPy.backend import use_backend
from ManipulaPy.dynamics import ManipulatorDynamics
from ManipulaPy.ManipulaPy_data import get_robot_urdf
from ManipulaPy.urdf_processor import URDFToSerialManipulator
from ManipulaPy.utils import adjoint_transform

ROBOTS = ("panda", "ur5")
G_VEC = np.array([0.0, 0.0, -9.81])
# Nonzero in every component so each column of J_s^T contributes.
FTIP = np.array([0.3, -0.2, 0.1, 2.0, -1.0, 0.5])
SEED = 20261215
N_RANDOM = 4

# The old Coriolis term divides the mass matrix's rounding error by its 1e-6
# step, which bounds how closely any exact method can agree with it: measured
# at most 1.5e-10 of max|tau| on these cases.
RTOL_VS_OLD = 1e-9
# JAX and torch agree with NumPy to about 5e-16 of max|tau|, and the
# fourth-order differences below with autodiff to about 5e-13 of max|J|.
RTOL_BACKEND = 1e-10

Case = Tuple[np.ndarray, np.ndarray, np.ndarray]


def _real_torch_available() -> bool:
    """True only for real PyTorch, not conftest's stand-in (which is no module)."""
    try:
        import torch
    except Exception:
        return False
    return isinstance(torch, types.ModuleType)


requires_torch = pytest.mark.skipif(
    not _real_torch_available(), reason="PyTorch is not installed"
)


def _joint_limits(serial_manipulator, n: int) -> Tuple[np.ndarray, np.ndarray]:
    limits = getattr(serial_manipulator, "joint_limits", None) or []
    lo = np.full(n, -np.pi)
    hi = np.full(n, np.pi)
    for i, (low, high) in enumerate(limits[:n]):
        lo[i] = -np.pi if low is None else float(low)
        hi[i] = np.pi if high is None else float(high)
    return lo, hi


@pytest.fixture(scope="module", params=ROBOTS)
def robot(request) -> Tuple[ManipulatorDynamics, List[Case]]:
    """Each bundled robot loaded once, with q = 0 and seeded random cases."""
    urdf_logger = logging.getLogger("ManipulaPy.urdf")
    level = urdf_logger.level
    urdf_logger.setLevel(logging.ERROR)
    try:
        processor = URDFToSerialManipulator(
            get_robot_urdf(request.param), load_meshes=False
        )
    finally:
        urdf_logger.setLevel(level)
    dyn = processor.dynamics
    n = np.asarray(dyn.S_list).shape[1]
    lo, hi = _joint_limits(processor.serial_manipulator, n)
    rng = np.random.default_rng(SEED)
    thetas = [np.zeros(n)] + [rng.uniform(lo, hi) for _ in range(N_RANDOM)]
    cases = [(q, rng.uniform(-1.0, 1.0, n), rng.uniform(-1.0, 1.0, n)) for q in thetas]
    return dyn, cases


# --- the 1.4 formulation, kept as the reference -------------------------------
def _old_coriolis(dyn, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
    """c_i = dq^T Gamma_i dq with the Christoffel matrix of the FD dM/dq.

    ``Gamma_i[j, k] = (dM_ij/dq_k + dM_ik/dq_j - dM_jk/dq_i) / 2``.
    """
    dM = np.asarray(dyn._mass_matrix_derivatives(q))
    return np.array(
        [dq @ (0.5 * (dM[i] + dM[i].T - dM[:, :, i])) @ dq for i in range(len(q))]
    )


def _old_gravity(dyn, q: np.ndarray, g: np.ndarray) -> np.ndarray:
    """sum_k J_k^T [0; m_k R_k^T (-g)], J_k the body Jacobian of link k's CoM."""
    n = len(q)
    J_s = np.asarray(dyn.jacobian(q, frame="space"))
    grav = np.zeros(n)
    for k in range(n):
        T_com = (
            np.asarray(dyn.forward_kinematics(q[: k + 1]))
            @ np.linalg.inv(np.asarray(dyn.forward_kinematics(np.zeros(k + 1))))
            @ np.asarray(dyn.Mlist_per_link[k])
        )
        J_k = np.zeros((6, n))
        J_k[:, : k + 1] = adjoint_transform(np.linalg.inv(T_com)) @ J_s[:, : k + 1]
        m_k = np.asarray(dyn.Glist[k])[3, 3]
        wrench = np.concatenate((np.zeros(3), m_k * T_com[:3, :3].T @ -g))
        grav = grav + J_k.T @ wrench
    return grav


def _old_rnea_terms(dyn, q, dq, ddq, g) -> np.ndarray:
    return (
        np.asarray(dyn.mass_matrix(q)) @ ddq
        + _old_coriolis(dyn, q, dq)
        + _old_gravity(dyn, q, g)
    )


def _old_inverse_dynamics(dyn, q, dq, ddq, g, ftip) -> np.ndarray:
    return _old_rnea_terms(dyn, q, dq, ddq, g) + np.asarray(dyn.jacobian(q)).T @ ftip


def _assert_close_to_scale(actual, expected, rtol: float, scale: float) -> None:
    """Every entry within ``rtol * scale`` of the reference."""
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=0, atol=rtol * scale)


def _central_jacobian(fn: Callable, x: np.ndarray, h: float = 1e-3) -> np.ndarray:
    """Fourth-order central difference of ``fn`` at ``x``; column k is d/dx_k.

    Truncation is h^4/30 |f^(5)| and rounding about 1.5 eps |f| / h (about
    1e-11 for |f| ~ 50 N m), so the stencil resolves an exact gradient to
    better than 1e-10 of its scale; a second-order difference does not (about
    3e-10 at h = 1e-6).
    """
    cols = []
    for k in range(len(x)):
        e = np.zeros_like(x)
        e[k] = h
        cols.append(
            (-fn(x + 2 * e) + 8 * fn(x + e) - 8 * fn(x - e) + fn(x - 2 * e)) / (12 * h)
        )
    return np.stack(cols, axis=-1)


# --- RNEA against the old formulation -----------------------------------------
def test_rnea_matches_the_old_formulation(robot):
    dyn, cases = robot
    for q, dq, ddq in cases:
        expected = _old_rnea_terms(dyn, q, dq, ddq, G_VEC)
        actual = dyn._rnea(q, dq, ddq, G_VEC)
        assert isinstance(actual, np.ndarray)
        assert actual.dtype == np.float64 and actual.shape == (len(q),)
        _assert_close_to_scale(actual, expected, RTOL_VS_OLD, np.max(np.abs(expected)))


def test_rnea_matches_the_old_formulation_at_zero_velocity_and_acceleration(robot):
    """Review focus: each zero input drops exactly its own old term."""
    dyn, cases = robot
    for q, dq, ddq in cases:
        zero = np.zeros_like(q)
        M = np.asarray(dyn.mass_matrix(q))
        c = _old_coriolis(dyn, q, dq)
        grav = _old_gravity(dyn, q, G_VEC)
        scale = np.max(np.abs(M @ ddq + c + grav))
        for actual, expected in (
            (dyn._rnea(q, zero, ddq, G_VEC), M @ ddq + grav),
            (dyn._rnea(q, dq, zero, G_VEC), c + grav),
            (dyn._rnea(q, dq, ddq, np.zeros(3)), M @ ddq + c),
        ):
            _assert_close_to_scale(actual, expected, RTOL_VS_OLD, scale)


def test_velocity_quadratic_forces_match_the_old_christoffel_sum(robot):
    dyn, cases = robot
    for q, dq, ddq in cases:
        scale = np.max(np.abs(_old_rnea_terms(dyn, q, dq, ddq, G_VEC)))
        _assert_close_to_scale(
            dyn.velocity_quadratic_forces(q, dq),
            _old_coriolis(dyn, q, dq),
            RTOL_VS_OLD,
            scale,
        )


def test_gravity_forces_match_the_old_per_link_sum(robot):
    dyn, cases = robot
    for q, _, _ in cases:
        expected = _old_gravity(dyn, q, G_VEC)
        _assert_close_to_scale(
            dyn.gravity_forces(q, G_VEC), expected, 1e-12, np.max(np.abs(expected))
        )
        # The default gravity is still [0, 0, -9.81].
        np.testing.assert_array_equal(
            dyn.gravity_forces(q), dyn.gravity_forces(q, G_VEC)
        )


def test_zero_velocity_and_zero_gravity_give_exactly_zero_terms(robot):
    dyn, cases = robot
    for q, dq, _ in cases:
        zero = np.zeros_like(q)
        np.testing.assert_array_equal(dyn.velocity_quadratic_forces(q, zero), zero)
        np.testing.assert_array_equal(dyn.gravity_forces(q, np.zeros(3)), zero)
        np.testing.assert_array_equal(dyn._rnea(q, zero, zero, np.zeros(3)), zero)


def test_inverse_dynamics_with_a_tip_wrench_matches_the_old_formulation(robot):
    dyn, cases = robot
    for q, dq, ddq in cases:
        expected = _old_inverse_dynamics(dyn, q, dq, ddq, G_VEC, FTIP)
        actual = dyn.inverse_dynamics(q, dq, ddq, G_VEC, FTIP)
        assert isinstance(actual, np.ndarray)
        assert actual.dtype == np.float64 and actual.shape == (len(q),)
        _assert_close_to_scale(actual, expected, RTOL_VS_OLD, np.max(np.abs(expected)))


def test_forward_dynamics_inverts_inverse_dynamics(robot):
    dyn, cases = robot
    for q, dq, ddq in cases:
        tau = dyn.inverse_dynamics(q, dq, ddq, G_VEC, FTIP)
        recovered = dyn.forward_dynamics(q, dq, tau, G_VEC, FTIP)
        assert recovered.dtype == np.float64
        np.testing.assert_allclose(recovered, ddq, rtol=0, atol=1e-8)


# --- other backends -----------------------------------------------------------
def test_jax_jit_vmap_and_jacrev_match_numpy(robot):
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    dyn, cases = robot
    q0, dq, ddq = cases[1]

    def tau_numpy(q):
        return np.asarray(dyn.inverse_dynamics(q, dq, ddq, G_VEC, FTIP))

    expected = tau_numpy(q0)
    expected_batch = np.stack([tau_numpy(q) for q, _, _ in cases[1:]])
    expected_jacobian = _central_jacobian(tau_numpy, q0)

    with use_backend("jax"):

        def tau_jax(q):
            return dyn.inverse_dynamics(
                q,
                jnp.asarray(dq),
                jnp.asarray(ddq),
                jnp.asarray(G_VEC),
                jnp.asarray(FTIP),
            )

        jitted = np.asarray(jax.jit(tau_jax)(jnp.asarray(q0)))
        batch = np.asarray(
            jax.vmap(tau_jax)(jnp.asarray(np.stack([q for q, _, _ in cases[1:]])))
        )
        jacobian = np.asarray(jax.jacrev(tau_jax)(jnp.asarray(q0)))

    assert batch.shape == (N_RANDOM, len(q0))
    scale = np.max(np.abs(expected_batch))
    _assert_close_to_scale(jitted, expected, RTOL_BACKEND, scale)
    _assert_close_to_scale(batch, expected_batch, RTOL_BACKEND, scale)
    _assert_close_to_scale(
        jacobian, expected_jacobian, RTOL_BACKEND, np.max(np.abs(expected_jacobian))
    )


@requires_torch
def test_torch_values_and_autograd_match_numpy(robot):
    import torch

    dyn, cases = robot
    q0, dq, ddq = cases[2]

    def tau_numpy(q):
        return np.asarray(dyn.inverse_dynamics(q, dq, ddq, G_VEC, FTIP))

    expected = tau_numpy(q0)
    expected_gradient = _central_jacobian(lambda q: np.sum(tau_numpy(q)), q0)

    with use_backend("torch"):
        q = torch.tensor(q0, dtype=torch.float64, requires_grad=True)
        tau = dyn.inverse_dynamics(
            q,
            torch.tensor(dq, dtype=torch.float64),
            torch.tensor(ddq, dtype=torch.float64),
            torch.tensor(G_VEC, dtype=torch.float64),
            torch.tensor(FTIP, dtype=torch.float64),
        )
        (gradient,) = torch.autograd.grad(tau.sum(), q)

    assert tau.dtype == torch.float64
    _assert_close_to_scale(
        tau.detach().cpu().numpy(), expected, RTOL_BACKEND, np.max(np.abs(expected))
    )
    _assert_close_to_scale(
        gradient.cpu().numpy(),
        expected_gradient,
        RTOL_BACKEND,
        np.max(np.abs(expected_gradient)),
    )


# --- robots built without Mlist_per_link keep the legacy path -----------------
_MASS_WARNING = "mass_matrix called without Mlist_per_link"
_GRAVITY_WARNING = "gravity_forces called without Mlist_per_link"


def _legacy_copy(dyn: ManipulatorDynamics) -> ManipulatorDynamics:
    return ManipulatorDynamics(
        M_list=dyn.M_list,
        omega_list=dyn.omega_list,
        r_list=dyn.r_list,
        b_list=dyn.b_list,
        S_list=dyn.S_list,
        B_list=dyn.B_list,
        Glist=dyn.Glist,
    )


def _warning_messages(call: Callable) -> Tuple[object, List[str]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    return result, [str(w.message) for w in caught]


def _legacy_reference(legacy, q, dq, ddq, g, ftip):
    """Today's legacy terms, from the legacy methods the public ones fall back to."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        M = np.asarray(legacy._mass_matrix_legacy(q))
        dM = np.asarray(legacy._mass_matrix_derivatives(q))
    c = np.array(
        [dq @ (0.5 * (dM[i] + dM[i].T - dM[:, :, i])) @ dq for i in range(len(q))]
    )
    grav = np.asarray(legacy._gravity_forces_legacy(q, g))
    tip = np.asarray(legacy.jacobian(q)).T @ ftip
    return M, c, grav, tip


def test_legacy_robot_keeps_its_results_and_warnings(robot):
    dyn, cases = robot
    q, dq, ddq = cases[1]
    n = len(q)

    # Warnings on a fresh instance: every mass-matrix evaluation of the
    # finite-difference Coriolis term warns, then gravity warns once.
    tau, messages = _warning_messages(
        lambda: _legacy_copy(dyn).inverse_dynamics(q, dq, ddq, G_VEC, FTIP)
    )
    assert len(messages) == 2 * n + 2
    assert all(_MASS_WARNING in m for m in messages[:-1])
    assert _GRAVITY_WARNING in messages[-1]

    _, messages = _warning_messages(
        lambda: _legacy_copy(dyn).forward_dynamics(q, dq, tau, G_VEC, FTIP)
    )
    assert len(messages) == 2 * n + 2
    assert all(_MASS_WARNING in m for m in messages[:-1])
    assert _GRAVITY_WARNING in messages[-1]

    _, messages = _warning_messages(
        lambda: _legacy_copy(dyn).velocity_quadratic_forces(q, dq)
    )
    assert len(messages) == 2 * n
    assert all(_MASS_WARNING in m for m in messages)

    _, messages = _warning_messages(lambda: _legacy_copy(dyn).gravity_forces(q, G_VEC))
    assert len(messages) == 1 and _GRAVITY_WARNING in messages[0]

    # Values: the legacy terms, combined as before. The reference uses its own
    # instance so no cached derivative is shared with the calls under test.
    M, c, grav, tip = _legacy_reference(_legacy_copy(dyn), q, dq, ddq, G_VEC, FTIP)
    legacy = _legacy_copy(dyn)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.testing.assert_allclose(
            legacy.velocity_quadratic_forces(q, dq), c, rtol=1e-12, atol=0
        )
        np.testing.assert_allclose(
            legacy.gravity_forces(q, G_VEC), grav, rtol=1e-12, atol=0
        )
        tau = legacy.inverse_dynamics(q, dq, ddq, G_VEC, FTIP)
        np.testing.assert_allclose(tau, M @ ddq + c + grav + tip, rtol=1e-12, atol=0)
        np.testing.assert_allclose(
            legacy.forward_dynamics(q, dq, tau, G_VEC, FTIP),
            np.linalg.solve(M, tau - c - grav - tip),
            rtol=1e-12,
            atol=0,
        )
