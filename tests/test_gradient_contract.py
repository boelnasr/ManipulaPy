#!/usr/bin/env python3
"""Feasibility checks for the planned differentiable array backends.

These tests intentionally use test-local functional Torch and JAX prototypes.
They prove that the branchless core formulas can support autodiff; they do not
claim that ManipulaPy's production backend dispatch supports either framework.
"""

import math
import types

import numpy as np
import pytest

from ManipulaPy import utils
from ManipulaPy.backend import get_backend, use_backend
from ManipulaPy.dynamics import ManipulatorDynamics

from tests._tpu_tolerance import assert_close, log_tier, on_tpu
from tests._tpu_tolerance import on_tpu as _real_tpu


def _to_host(value):
    """Host NumPy view of a backend-native array.

    ``np.asarray`` reaches a CUDA-resident tensor through ``__array__`` and
    raises; the active backend knows how to cross its own device boundary.
    """
    return get_backend().to_numpy(value)



def _real_torch_available() -> bool:
    """True only when the *real* PyTorch package is importable.

    The suite's conftest installs a lightweight ``torch`` stand-in in
    ``sys.modules`` when PyTorch is absent, so ``importorskip`` would wrongly
    succeed on a base install and then fail the autograd calls. The stand-in is
    a plain object rather than a real module, so an import plus a module-type
    check distinguishes it from genuine PyTorch (matching the predicate in
    ``tests/test_backend_dispatch.py``).
    """
    try:
        import torch
    except Exception:
        return False
    return isinstance(torch, types.ModuleType)


_HAS_TORCH = _real_torch_available()
requires_torch = pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch is not installed")


def _torch_or_skip():
    """Return the real PyTorch module, or skip the calling test.

    ``pytest.importorskip("torch")`` cannot be used for this. The conftest
    stand-in described in ``_real_torch_available`` makes the import *succeed*
    on a base install, so the test would proceed against the mock and fail
    with an unrelated ``TypeError`` deep inside the prototype instead of
    skipping.
    """
    if not _HAS_TORCH:
        pytest.skip("PyTorch is not installed")
    import torch

    return torch


SCREWS = np.array(
    [
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, -0.3, 0.0, 0.2],
        [1.0, 0.0, 0.0, 0.0, 0.4, -0.1],
    ],
    dtype=np.float64,
).T
HOME = np.array(
    [
        [1.0, 0.0, 0.0, 0.7],
        [0.0, 1.0, 0.0, 0.2],
        [0.0, 0.0, 1.0, 0.5],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
CONFIGURATIONS = (
    pytest.param(np.zeros(3), id="zero"),
    pytest.param(np.full(3, np.pi / 2), id="pi-over-two"),
    pytest.param(np.full(3, np.pi), id="pi"),
    pytest.param(np.array([0.31, -1.17, 2.24]), id="fixed-random-a"),
    pytest.param(np.array([-2.71, 0.83, -0.42]), id="fixed-random-b"),
)
LOG_CASES = (
    pytest.param(np.array([1.0, 0.0, 0.0]), 0.0, id="x-zero"),
    pytest.param(np.array([0.0, 0.0, 1.0]), 0.0, id="z-zero"),
    pytest.param(np.array([1.0, 0.0, 0.0]), np.pi, id="x-pi"),
    pytest.param(np.array([0.0, 0.0, 1.0]), np.pi, id="z-pi"),
)
SMOOTH_LOG_CASES = (
    pytest.param(np.array([1.0, 0.0, 0.0]), 0.2, id="x-low"),
    pytest.param(np.array([0.0, 0.0, 1.0]), np.pi / 2, id="z-mid"),
    pytest.param(
        np.array([1.0, 2.0, -1.0]) / np.sqrt(6.0), np.pi - 0.2,
        id="arbitrary-high",
    ),
)


def _numpy_fk(q):
    """Reference product of exponentials through the production NumPy API."""
    transform = np.eye(4)
    for index, theta in enumerate(q):
        transform = transform @ utils.transform_from_twist(SCREWS[:, index], theta)
    return transform @ HOME


def _central_jacobian(function, q, step=1e-6):
    """Return a central-difference Jacobian of a flattened array function."""
    columns = []
    for index in range(q.size):
        delta = np.zeros_like(q)
        delta[index] = step
        columns.append((function(q + delta).reshape(-1) - function(q - delta).reshape(-1)) / (2 * step))
    return np.stack(columns, axis=1)


def _central_derivative(function, x, step):
    """Central-difference derivative of a host function of one scalar."""
    return (np.asarray(function(x + step)) - np.asarray(function(x - step))) / (
        2 * step
    )


def _numpy_rotvec(axis, angle):
    """Host rotation vector ``vee(log(exp(axis * angle)))`` under the NumPy backend.

    Finite-difference references are computed here, never on the backend under
    test, so a TPU run compares autodiff against a float64 host value.
    """
    with use_backend("numpy"):
        return utils.skew_symmetric_to_vector(
            utils.MatrixLog3(utils.MatrixExp3(utils.VecToso3(axis * angle)))
        )


def _expected_log(axis, angle):
    """Return production NumPy axis, angle, and matrix-log values."""
    rotation = _numpy_fk_rotation(axis, angle)
    out_axis, out_angle = utils.rotation_logm(rotation)
    return np.asarray(out_axis), out_angle, utils.MatrixLog3(rotation)


def _numpy_fk_rotation(axis, angle):
    screw = np.concatenate((axis, np.zeros(3)))
    return utils.transform_from_twist(screw, angle)[:3, :3]


def _torch_functions(torch):
    """Build trace-safe Torch prototypes without production backend dispatch."""
    dtype = torch.float64
    screws = torch.as_tensor(SCREWS, dtype=dtype)
    home = torch.as_tensor(HOME, dtype=dtype)

    def skew(vector):
        zero = vector[0] * 0
        return torch.stack(
            (
                torch.stack((zero, -vector[2], vector[1])),
                torch.stack((vector[2], zero, -vector[0])),
                torch.stack((-vector[1], vector[0], zero)),
            )
        )

    def transform(screw, theta):
        omega, velocity = screw[:3], screw[3:]
        omega_hat = skew(omega)
        omega_hat2 = omega_hat @ omega_hat
        identity = torch.eye(3, dtype=dtype, device=theta.device)
        rotation = identity + torch.sin(theta) * omega_hat + (1 - torch.cos(theta)) * omega_hat2
        g_matrix = identity * theta + (1 - torch.cos(theta)) * omega_hat + (theta - torch.sin(theta)) * omega_hat2
        position = g_matrix @ velocity
        bottom = torch.stack((theta * 0, theta * 0, theta * 0, theta * 0 + 1)).reshape(1, 4)
        return torch.cat((torch.cat((rotation, position.reshape(3, 1)), dim=1), bottom), dim=0)

    def fk(configuration):
        result = torch.eye(4, dtype=dtype, device=configuration.device)
        for index in range(3):
            result = result @ transform(screws[:, index], configuration[index])
        return result @ home

    def rotation(axis, angle):
        screw = torch.cat((axis, torch.zeros(3, dtype=dtype, device=angle.device)))
        return transform(screw, angle)[:3, :3]

    def rotation_log(rotation_matrix):
        cosine = torch.clamp((torch.trace(rotation_matrix) - 1) / 2, -1.0, 1.0)
        angle = torch.arccos(cosine)
        vee = torch.stack(
            (
                rotation_matrix[2, 1] - rotation_matrix[1, 2],
                rotation_matrix[0, 2] - rotation_matrix[2, 0],
                rotation_matrix[1, 0] - rotation_matrix[0, 1],
            )
        )
        generic = vee / torch.clamp(2 * torch.sin(angle), min=1e-12)
        candidates = (
            torch.stack((1 + rotation_matrix[0, 0], rotation_matrix[1, 0], rotation_matrix[2, 0])),
            torch.stack((rotation_matrix[0, 1], 1 + rotation_matrix[1, 1], rotation_matrix[2, 1])),
            torch.stack((rotation_matrix[0, 2], rotation_matrix[1, 2], 1 + rotation_matrix[2, 2])),
        )
        use2 = 1 + rotation_matrix[2, 2] >= 1e-6
        use1 = (1 + rotation_matrix[1, 1] >= 1e-6) & ~use2
        candidate = torch.where(use2, candidates[2], torch.where(use1, candidates[1], candidates[0]))
        half_turn = candidate / torch.clamp(torch.linalg.norm(candidate), min=1e-12)
        axis = torch.where(angle > math.pi - 1e-6, half_turn, generic)
        axis = torch.where(angle < 1e-6, torch.zeros_like(axis), axis)
        return axis, angle

    return dtype, fk, rotation, rotation_log, skew


@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_torch_fk_full_jacobian_matches_finite_difference(configuration):
    """Torch feasibility prototype matches the full finite-difference FK Jacobian."""
    torch = _torch_or_skip()
    dtype, fk, _, _, _ = _torch_functions(torch)
    q = torch.tensor(configuration, dtype=dtype, requires_grad=True)

    traced_fk = torch.jit.trace(fk, q, check_trace=False)
    actual = torch.autograd.functional.jacobian(
        lambda value: traced_fk(value).reshape(-1), q
    )
    expected = _central_jacobian(_numpy_fk, configuration)

    np.testing.assert_allclose(fk(q).detach().numpy(), _numpy_fk(configuration), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual.detach().numpy(), expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("axis, angle", LOG_CASES)
def test_torch_log_singular_endpoints_have_forward_parity(axis, angle):
    """Torch feasibility keeps exact log endpoints forward-only by contract."""
    torch = _torch_or_skip()
    dtype, _, rotation, rotation_log, skew = _torch_functions(torch)
    axis_tensor = torch.tensor(axis, dtype=dtype)
    angle_tensor = torch.tensor(angle, dtype=dtype)
    out_axis, out_angle = rotation_log(rotation(axis_tensor, angle_tensor))
    expected_axis, expected_angle, expected_matrix = _expected_log(axis, angle)

    np.testing.assert_allclose(out_axis.numpy(), expected_axis, rtol=0, atol=1e-7)
    np.testing.assert_allclose(out_angle.numpy(), expected_angle, rtol=0, atol=1e-7)
    np.testing.assert_allclose((skew(out_axis * out_angle)).numpy(), expected_matrix, rtol=0, atol=1e-7)


@pytest.mark.parametrize("axis, angle", SMOOTH_LOG_CASES)
def test_torch_log_gradient_matches_finite_difference_in_smooth_interior(axis, angle):
    """Torch log gradients agree away from the identity and half-turn singularities."""
    torch = _torch_or_skip()
    dtype, _, rotation, rotation_log, _ = _torch_functions(torch)
    axis_tensor = torch.tensor(axis, dtype=dtype)
    theta = torch.tensor(angle, dtype=dtype, requires_grad=True)

    def rotvec(value):
        out_axis, out_angle = rotation_log(rotation(axis_tensor, value))
        return out_axis * out_angle

    actual = torch.autograd.functional.jacobian(rotvec, theta).detach().numpy()
    step = 1e-6
    expected = (rotvec(theta.detach() + step) - rotvec(theta.detach() - step)).numpy() / (2 * step)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)


def _jax_functions(jax, jnp):
    """Build trace-safe JAX prototypes without production backend dispatch."""
    screws = jnp.asarray(SCREWS, dtype=jnp.float64)
    home = jnp.asarray(HOME, dtype=jnp.float64)

    def skew(vector):
        zero = vector[0] * 0
        return jnp.stack(
            (
                jnp.stack((zero, -vector[2], vector[1])),
                jnp.stack((vector[2], zero, -vector[0])),
                jnp.stack((-vector[1], vector[0], zero)),
            )
        )

    def transform(screw, theta):
        omega, velocity = screw[:3], screw[3:]
        omega_hat = skew(omega)
        omega_hat2 = omega_hat @ omega_hat
        identity = jnp.eye(3, dtype=jnp.float64)
        rotation = identity + jnp.sin(theta) * omega_hat + (1 - jnp.cos(theta)) * omega_hat2
        g_matrix = identity * theta + (1 - jnp.cos(theta)) * omega_hat + (theta - jnp.sin(theta)) * omega_hat2
        top = jnp.concatenate((rotation, (g_matrix @ velocity).reshape(3, 1)), axis=1)
        return jnp.concatenate((top, jnp.array([[0.0, 0.0, 0.0, 1.0]], dtype=jnp.float64)), axis=0)

    def fk(configuration):
        result = jnp.eye(4, dtype=jnp.float64)
        for index in range(3):
            result = result @ transform(screws[:, index], configuration[index])
        return result @ home

    def rotation(axis, angle):
        return transform(jnp.concatenate((axis, jnp.zeros(3, dtype=jnp.float64))), angle)[:3, :3]

    def rotation_log(rotation_matrix):
        cosine = jnp.clip((jnp.trace(rotation_matrix) - 1) / 2, -1.0, 1.0)
        vee = jnp.stack((rotation_matrix[2, 1] - rotation_matrix[1, 2], rotation_matrix[0, 2] - rotation_matrix[2, 0], rotation_matrix[1, 0] - rotation_matrix[0, 1]))
        if on_tpu():
            # A 0-d arccos above pi/2 is only float32-accurate on a TPU
            # (finding D5, case A); atan2 of the sine, as production does.
            sine = jnp.sqrt(jnp.maximum(jnp.sum(vee * vee), 1e-30)) / 2
            angle = jnp.arctan2(sine, cosine)
        else:
            angle = jnp.arccos(cosine)
        generic = vee / jnp.maximum(2 * jnp.sin(angle), 1e-12)
        c0 = jnp.stack((1 + rotation_matrix[0, 0], rotation_matrix[1, 0], rotation_matrix[2, 0]))
        c1 = jnp.stack((rotation_matrix[0, 1], 1 + rotation_matrix[1, 1], rotation_matrix[2, 1]))
        c2 = jnp.stack((rotation_matrix[0, 2], rotation_matrix[1, 2], 1 + rotation_matrix[2, 2]))
        use2 = 1 + rotation_matrix[2, 2] >= 1e-6
        use1 = (1 + rotation_matrix[1, 1] >= 1e-6) & ~use2
        candidate = jnp.where(use2, c2, jnp.where(use1, c1, c0))
        half_turn = candidate / jnp.maximum(jnp.linalg.norm(candidate), 1e-12)
        axis = jnp.where(angle > jnp.pi - 1e-6, half_turn, generic)
        return jnp.where(angle < 1e-6, jnp.zeros(3), axis), angle

    return fk, rotation, rotation_log, skew


@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_jax_fk_full_jacobian_matches_finite_difference(configuration):
    """JAX feasibility prototype matches the full finite-difference FK Jacobian."""
    jax = pytest.importorskip("jax", exc_type=ImportError)
    jax.config.update("jax_enable_x64", True)
    jnp = pytest.importorskip("jax.numpy", exc_type=ImportError)
    fk, _, _, _ = _jax_functions(jax, jnp)
    q = jnp.asarray(configuration, dtype=jnp.float64)

    compiled_jacobian = jax.jit(jax.jacrev(lambda value: fk(value).reshape(-1)))
    actual = np.asarray(compiled_jacobian(q))
    assert_close(
        np.asarray(jax.jit(fk)(q)),
        _numpy_fk(configuration),
        tier="standard",
        rtol=1e-12,
        atol=1e-12,
    )
    assert_close(
        actual,
        _central_jacobian(_numpy_fk, configuration),
        tier="log_grad",
        rtol=1e-5,
        atol=1e-7,
    )


@pytest.mark.parametrize("axis, angle", LOG_CASES)
def test_jax_log_singular_endpoints_have_forward_parity(axis, angle):
    """JAX feasibility keeps exact log endpoints forward-only by contract."""
    jax = pytest.importorskip("jax", exc_type=ImportError)
    jax.config.update("jax_enable_x64", True)
    jnp = pytest.importorskip("jax.numpy", exc_type=ImportError)
    _, rotation, rotation_log, skew = _jax_functions(jax, jnp)
    out_axis, out_angle = rotation_log(rotation(jnp.asarray(axis), jnp.asarray(angle)))
    expected_axis, expected_angle, expected_matrix = _expected_log(axis, angle)

    tier = log_tier(angle)
    assert_close(np.asarray(out_axis), expected_axis, tier=tier, rtol=0, atol=1e-7)
    assert_close(np.asarray(out_angle), expected_angle, tier=tier, rtol=0, atol=1e-7)
    assert_close(
        np.asarray(skew(out_axis * out_angle)),
        expected_matrix,
        tier=tier,
        rtol=0,
        atol=1e-7,
    )


@pytest.mark.parametrize("axis, angle", SMOOTH_LOG_CASES)
def test_jax_log_gradient_matches_finite_difference_in_smooth_interior(axis, angle):
    """JAX log gradients agree away from the identity and half-turn singularities."""
    jax = pytest.importorskip("jax", exc_type=ImportError)
    jax.config.update("jax_enable_x64", True)
    jnp = pytest.importorskip("jax.numpy", exc_type=ImportError)
    _, rotation, rotation_log, _ = _jax_functions(jax, jnp)
    axis_array = jnp.asarray(axis, dtype=jnp.float64)

    def rotvec(value):
        out_axis, out_angle = rotation_log(rotation(axis_array, value))
        return out_axis * out_angle

    actual = np.asarray(jax.jacrev(rotvec)(jnp.asarray(angle)))
    expected = _central_derivative(
        lambda value: _numpy_rotvec(np.asarray(axis, dtype=float), value), angle, 1e-6
    )
    assert_close(actual, expected, tier=log_tier(angle), rtol=1e-5, atol=1e-7)


def _primitive_names(jaxpr):
    """Every primitive name in ``jaxpr``, nested ``jit`` sub-jaxprs included."""
    names = set()
    for eqn in jaxpr.eqns:
        names.add(eqn.primitive.name)
        for param in eqn.params.values():
            for sub in param if isinstance(param, (list, tuple)) else (param,):
                sub = getattr(sub, "jaxpr", sub)
                if hasattr(sub, "eqns"):
                    names |= _primitive_names(sub)
    return names


def test_jax_prototype_log_angle_is_atan2_on_tpu(monkeypatch):
    """On a TPU the prototype's angle is ``atan2(|vee|/2, cos)``, not ``arccos``.

    A 0-d ``arccos`` with a result above pi/2 is only float32-accurate on a
    TPU, and the axis normalisation amplifies it past the log_grad tier at
    pi - 0.2 (finding D5, case A). The prototype is this file's own reference
    implementation, so its reformulation lives here, behind ``on_tpu``.
    """
    jax = pytest.importorskip("jax", exc_type=ImportError)
    jax.config.update("jax_enable_x64", True)
    jnp = pytest.importorskip("jax.numpy", exc_type=ImportError)
    _, _, rotation_log, _ = _jax_functions(jax, jnp)

    def primitives(tpu):
        monkeypatch.setitem(globals(), "on_tpu", lambda: tpu)
        # A fresh function per route: make_jaxpr caches traces per function.
        jaxpr = jax.make_jaxpr(lambda R: rotation_log(R))(jnp.eye(3))
        return _primitive_names(jaxpr.jaxpr)

    cpu_route, tpu_route = primitives(False), primitives(True)
    assert "acos" in cpu_route and "atan2" not in cpu_route
    assert "atan2" in tpu_route and "acos" not in tpu_route


@pytest.mark.parametrize("axis, angle", LOG_CASES + SMOOTH_LOG_CASES)
def test_jax_prototype_tpu_angle_matches_the_cpu_log(monkeypatch, axis, angle):
    """On the TPU route the prototype's log agrees with the CPU one to rounding.

    Values at the singular endpoints and in the smooth interior are compared
    with the host NumPy log that the forward-parity test uses. In the interior,
    where the derivative exists, the derivative of ``axis * angle`` is compared
    with its exact value ``axis``. Both references are host values, so on a TPU
    the test still compares against float64.
    """
    jax = pytest.importorskip("jax", exc_type=ImportError)
    jax.config.update("jax_enable_x64", True)
    jnp = pytest.importorskip("jax.numpy", exc_type=ImportError)
    monkeypatch.setitem(globals(), "on_tpu", lambda: True)
    _, rotation, rotation_log, skew = _jax_functions(jax, jnp)
    axis_array = jnp.asarray(axis, dtype=jnp.float64)
    out_axis, out_angle = rotation_log(rotation(axis_array, jnp.asarray(angle)))
    expected_axis, expected_angle, expected_matrix = _expected_log(axis, angle)

    tier = log_tier(angle)
    assert_close(np.asarray(out_axis), expected_axis, tier=tier, rtol=0, atol=1e-12)
    assert_close(np.asarray(out_angle), expected_angle, tier=tier, rtol=0, atol=1e-12)
    assert_close(
        np.asarray(skew(out_axis * out_angle)),
        expected_matrix,
        tier=tier,
        rtol=0,
        atol=1e-12,
    )
    if 0 < angle < np.pi:

        def rotvec(value):
            out_axis, out_angle = rotation_log(rotation(axis_array, value))
            return out_axis * out_angle

        grad = np.asarray(jax.jacrev(rotvec)(jnp.asarray(angle)))
        assert_close(grad, axis, tier=tier, rtol=0, atol=1e-12)


# --------------------------------------------------------------------------- #
# Production-dispatch gradient contract (Torch backend, is_concrete=False).
#
# Unlike the feasibility spikes above (which differentiate test-local
# prototypes), these tests drive the *real* SerialManipulator /
# ManipulatorDynamics methods under ``use_backend("torch")`` and check that
# torch.autograd matches central finite differences -- i.e. the core math is
# trace-safe (correct gradients), including at the zero-angle configuration.
# --------------------------------------------------------------------------- #

_RNG = np.random.default_rng(0)
FK_CONFIGS = (
    pytest.param(np.zeros(2), id="zero"),
    pytest.param(np.array([np.pi / 2, np.pi / 2]), id="pi-over-two"),
    pytest.param(_RNG.uniform(-np.pi, np.pi, size=2), id="random-a"),
    pytest.param(_RNG.uniform(-np.pi, np.pi, size=2), id="random-b"),
    pytest.param(_RNG.uniform(-np.pi, np.pi, size=2), id="random-c"),
)


def _planar_2r_dynamics():
    """2R planar arm rig (matches test_v132_regressions mass-matrix test)."""
    L1 = L2 = 1.0
    omega_list = np.array([[0, 0, 1], [0, 0, 1]]).T
    r_list = np.array([[0, 0, 0], [L1, 0, 0]]).T
    M_list = np.eye(4)
    M_list[0, 3] = L1 + L2
    M_link1 = np.eye(4)
    M_link1[0, 3] = L1
    M_link2 = np.eye(4)
    M_link2[0, 3] = L1 + L2
    Glist = np.array(
        [np.diag([0.0, 0.0, 0.0, m, m, m]) for m in (1.0, 1.0)]
    )
    return ManipulatorDynamics(
        M_list=M_list,
        omega_list=omega_list,
        r_list=r_list,
        b_list=None,
        S_list=None,
        B_list=None,
        Glist=Glist,
        Mlist_per_link=[M_link1, M_link2],
    )


@requires_torch
class TestProductionGradientContract:
    """torch.autograd through production dispatch matches finite differences."""

    @pytest.mark.parametrize("configuration", FK_CONFIGS)
    def test_forward_kinematics_jacobian_matches_finite_difference(self, configuration):
        import torch

        dyn = _planar_2r_dynamics()
        with use_backend("torch"):
            q = torch.tensor(configuration, dtype=torch.float64, requires_grad=True)
            actual = torch.autograd.functional.jacobian(
                lambda v: dyn.forward_kinematics(v).reshape(-1), q
            ).detach().numpy()

            def fk_flat(x):
                t = torch.tensor(x, dtype=torch.float64)
                return dyn.forward_kinematics(t).detach().numpy().reshape(-1)

            expected = _central_jacobian(fk_flat, configuration)
        max_err = np.max(np.abs(actual - expected))
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)
        assert np.isfinite(max_err)

    @pytest.mark.parametrize("configuration", FK_CONFIGS)
    def test_inverse_dynamics_jacobian_zero_velocity(self, configuration):
        import torch

        dyn = _planar_2r_dynamics()
        with use_backend("torch"):
            q = torch.tensor(configuration, dtype=torch.float64, requires_grad=True)
            dq = torch.zeros(2, dtype=torch.float64)
            ddq = torch.tensor([0.05, 0.1], dtype=torch.float64)
            g = torch.tensor([0.0, -9.81, 0.0], dtype=torch.float64)
            Ftip = torch.tensor([0.0, 0.0, 0.3, 1.0, -0.5, 0.0], dtype=torch.float64)

            def idf(v):
                return dyn.inverse_dynamics(v, dq, ddq, g, Ftip)

            actual = torch.autograd.functional.jacobian(idf, q).detach().numpy()

            def idf_np(x):
                t = torch.tensor(x, dtype=torch.float64)
                return idf(t).detach().numpy()

            expected = _central_jacobian(idf_np, configuration)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)

    def test_inverse_dynamics_jacobian_nonzero_velocity(self):
        import torch

        configuration = np.array([0.31, -1.17])
        dyn = _planar_2r_dynamics()
        with use_backend("torch"):
            q = torch.tensor(configuration, dtype=torch.float64, requires_grad=True)
            dq = torch.tensor([0.1, 0.2], dtype=torch.float64)
            ddq = torch.tensor([0.05, 0.1], dtype=torch.float64)
            g = torch.tensor([0.0, -9.81, 0.0], dtype=torch.float64)
            Ftip = torch.tensor([0.0, 0.0, 0.3, 1.0, -0.5, 0.0], dtype=torch.float64)

            def idf(v):
                return dyn.inverse_dynamics(v, dq, ddq, g, Ftip)

            actual = torch.autograd.functional.jacobian(idf, q).detach().numpy()

            def idf_np(x):
                t = torch.tensor(x, dtype=torch.float64)
                return idf(t).detach().numpy()

            expected = _central_jacobian(idf_np, configuration)
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)

    def test_mass_matrix_cache_is_bypassed_under_torch(self):
        import torch

        dyn = _planar_2r_dynamics()
        assert dyn._mass_matrix_cache == {}
        assert dyn._mass_matrix_derivative_cache == {}

        with use_backend("torch"):
            q = torch.tensor([0.31, -1.17], dtype=torch.float64, requires_grad=True)
            M = dyn.mass_matrix(q)
            dyn._mass_matrix_derivatives(q)
            # is_concrete=False: neither cache is read nor populated.
            assert dyn._mass_matrix_cache == {}
            assert dyn._mass_matrix_derivative_cache == {}
            assert M.requires_grad
            M.sum().backward()
            assert q.grad is not None
            assert torch.isfinite(q.grad).all()

        # Pin the is_concrete gate the other way: NumPy DOES populate the cache.
        with use_backend("numpy"):
            dyn.mass_matrix(np.array([0.31, -1.17]))
            assert len(dyn._mass_matrix_cache) == 1

    def test_matrix_exp3_gradient_is_correct_at_exactly_zero_angle(self):
        import torch

        with use_backend("torch"):
            theta = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
            zero = theta * 0
            so3 = utils.VecToso3(torch.stack((zero, zero, theta)))
            (grad,) = torch.autograd.grad(utils.MatrixExp3(so3)[1, 0], theta)
        assert torch.isfinite(grad)
        np.testing.assert_allclose(float(grad), 1.0, rtol=0, atol=1e-9)

    def test_matrix_log3_gradient_is_correct_at_exactly_zero_angle(self):
        import torch

        def rz(angle):
            zero = angle * 0
            one = angle * 0 + 1
            return torch.stack(
                (
                    torch.stack((torch.cos(angle), -torch.sin(angle), zero)),
                    torch.stack((torch.sin(angle), torch.cos(angle), zero)),
                    torch.stack((zero, zero, one)),
                )
            )

        with use_backend("torch"):
            theta = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
            (grad,) = torch.autograd.grad(utils.MatrixLog3(rz(theta))[1, 0], theta)
        assert torch.isfinite(grad)
        np.testing.assert_allclose(float(grad), 1.0, rtol=0, atol=1e-9)

    # -- Finding 1: MatrixLog3 gradient must be correct across the near-pi band -- #
    # The SO(3) log is smooth on theta in (0, pi); only theta = pi exactly is a
    # branch point. For a fixed axis n and R = exp(theta*[n]x), the rotation vector
    # is theta*n, so d(rotvec)/dtheta is exactly the (constant) axis n.
    _LOG3_PI_AXIS = np.array([0.3, -0.4, 0.8660254])
    _LOG3_PI_AXIS = _LOG3_PI_AXIS / np.linalg.norm(_LOG3_PI_AXIS)

    @staticmethod
    def _log3_rotvec(torch, axis_np, theta_tensor):
        axis = torch.as_tensor(axis_np, dtype=torch.float64)
        R = utils.MatrixExp3(utils.VecToso3(axis * theta_tensor))
        m = utils.MatrixLog3(R)
        return torch.stack((m[2, 1], m[0, 2], m[1, 0]))

    @pytest.mark.parametrize("gap", [1e-3, 1e-5, 1e-7])
    def test_matrix_log3_gradient_near_pi_matches_finite_difference(self, gap):
        import torch

        axis = self._LOG3_PI_AXIS
        theta_val = np.pi - gap
        with use_backend("torch"):
            actual = torch.autograd.functional.jacobian(
                lambda t: self._log3_rotvec(torch, axis, t),
                torch.tensor(theta_val, dtype=torch.float64),
            ).detach().numpy()

            # Central FD on a detached reference; step kept below the gap so the
            # stencil never straddles the theta = pi branch point.
            step = min(1e-6, gap / 10.0)

            def rotvec_np(t):
                return self._log3_rotvec(
                    torch, axis, torch.tensor(t, dtype=torch.float64)
                ).detach().numpy()

            expected = (rotvec_np(theta_val + step) - rotvec_np(theta_val - step)) / (2 * step)

        assert np.all(np.isfinite(actual))
        # The exact derivative is the constant axis; verify against both the true
        # value and the finite-difference reference.
        np.testing.assert_allclose(actual, axis, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)

    @pytest.mark.parametrize("gap", [1e-3, 1e-5, 1e-7])
    def test_rotation_logm_angle_gradient_near_pi_matches_finite_difference(self, gap):
        """``rotation_logm`` recovers the angle with an exact derivative near pi.

        It shares ``MatrixLog3``'s conditioning hazard -- recovering theta from
        the trace via ``arccos`` loses half its digits near a half turn (d theta /
        d cos theta = 1 / sin theta blows up), which showed up as d theta / d theta
        = 1.061 at gap 1e-7 instead of 1.0. This is the angle IK differentiates,
        so it is pinned separately from the ``MatrixLog3`` rotation vector.
        """
        import torch

        axis = self._LOG3_PI_AXIS
        theta_val = np.pi - gap
        with use_backend("torch"):
            t = torch.tensor(theta_val, dtype=torch.float64, requires_grad=True)
            axis_t = torch.as_tensor(axis, dtype=torch.float64)
            R = utils.MatrixExp3(utils.VecToso3(axis_t * t))
            _, theta_out = utils.rotation_logm(R)
            grad = torch.autograd.grad(theta_out, t)[0].detach().numpy()

        assert np.all(np.isfinite(grad))
        # theta_out IS the input angle here, so d(theta_out)/d(theta) == 1 exactly.
        np.testing.assert_allclose(grad, 1.0, rtol=1e-5, atol=1e-7)

    # Coordinate axes matter here: a half turn about x/y/z (the joint axes of
    # virtually every URDF) makes cos_theta land on EXACTLY -1.0, whereas a
    # general axis rounds an ulp above it. Only the exact -1.0 case exposes an
    # unclamped arccos in the inactive generic branch, whose infinite derivative
    # ``where`` turns into 0 * inf = NaN in the selected branch.
    _PI_AXES = (
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [2.0**-0.5, 2.0**-0.5, 0.0],
        list(_LOG3_PI_AXIS),
    )

    @pytest.mark.parametrize("axis", _PI_AXES)
    def test_matrix_log3_gradient_is_finite_at_exactly_pi(self, axis):
        import torch

        axis = np.asarray(axis, dtype=float)
        with use_backend("torch"):
            actual = torch.autograd.functional.jacobian(
                lambda t: self._log3_rotvec(torch, axis, t),
                torch.tensor(np.pi, dtype=torch.float64),
            ).detach().numpy()
        # theta = pi is a genuine branch point; only require a finite gradient.
        assert np.all(np.isfinite(actual))

    @pytest.mark.parametrize("axis", _PI_AXES)
    def test_rotation_logm_gradient_is_finite_at_exactly_pi(self, axis):
        import torch

        axis_np = np.asarray(axis, dtype=float)
        with use_backend("torch"):
            t = torch.tensor(np.pi, dtype=torch.float64, requires_grad=True)
            axis_t = torch.as_tensor(axis_np, dtype=torch.float64)
            R = utils.MatrixExp3(utils.VecToso3(axis_t * t))
            ax, theta_out = utils.rotation_logm(R)
            ax_grad = torch.autograd.grad(ax.sum(), t, retain_graph=True)[0]
            th_grad = torch.autograd.grad(theta_out, t)[0]
        assert np.isfinite(ax_grad.detach().numpy()).all()
        assert np.isfinite(th_grad.detach().numpy()).all()

    @pytest.mark.parametrize("gap", [2e-6, 1e-5, 1e-3])
    def test_rotation_logm_axis_gradient_near_pi_is_stationary(self, gap):
        """The axis is mathematically constant in theta, so its derivative is 0.

        ``vee/(2 sin theta)`` is a vanishing/vanishing cancellation as theta -> pi
        and its derivative degrades well before the singularity (~1e-5 error at
        pi - 2e-6), so the stable ``_pi_axis`` form must cover this band.
        """
        import torch

        axis_np = np.asarray(self._LOG3_PI_AXIS, dtype=float)
        with use_backend("torch"):
            t = torch.tensor(np.pi - gap, dtype=torch.float64, requires_grad=True)
            axis_t = torch.as_tensor(axis_np, dtype=torch.float64)
            R = utils.MatrixExp3(utils.VecToso3(axis_t * t))
            ax, _ = utils.rotation_logm(R)
            grad = np.stack([
                torch.autograd.grad(ax[i], t, retain_graph=True)[0].detach().numpy()
                for i in range(3)
            ])
        assert np.all(np.isfinite(grad))
        np.testing.assert_allclose(grad, 0.0, atol=1e-9)

    # -- Finding 2: exp Taylor cutoff must cover the region where the exact -- #
    # backward is unstable. Sweep spans [1e-8, 1e-2] incl. the old 1e-6 cutoff.
    _EXP_THETAS = (1e-8, 1e-6, 1.001e-6, 1e-5, 1e-4, 1e-3, 1e-2)

    @pytest.mark.parametrize("theta_val", _EXP_THETAS)
    def test_matrix_exp6_translation_gradient_sweep_matches_finite_difference(self, theta_val):
        import torch

        z = np.array([0.0, 0.0, 1.0])
        v = np.array([1.0, 2.0, 3.0])

        def translation(torch, t):
            K = utils.VecToso3(torch.as_tensor(z, dtype=torch.float64) * t)
            top = torch.cat((K, torch.as_tensor(v, dtype=torch.float64).reshape(3, 1)), dim=1)
            se3 = torch.cat((top, torch.zeros((1, 4), dtype=torch.float64)), dim=0)
            return utils.MatrixExp6(se3)[:3, 3]

        with use_backend("torch"):
            actual = torch.autograd.functional.jacobian(
                lambda t: translation(torch, t),
                torch.tensor(theta_val, dtype=torch.float64),
            ).detach().numpy()

            step = 1e-6

            def trans_np(t):
                return translation(torch, torch.tensor(t, dtype=torch.float64)).detach().numpy()

            expected = (trans_np(theta_val + step) - trans_np(theta_val - step)) / (2 * step)

        assert np.all(np.isfinite(actual))
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)

    @pytest.mark.parametrize("theta_val", _EXP_THETAS)
    def test_matrix_exp3_gradient_sweep_matches_finite_difference(self, theta_val):
        import torch

        axis = np.array([0.0, 0.0, 1.0])

        def rotation(torch, t):
            return utils.MatrixExp3(
                utils.VecToso3(torch.as_tensor(axis, dtype=torch.float64) * t)
            ).reshape(-1)

        with use_backend("torch"):
            actual = torch.autograd.functional.jacobian(
                lambda t: rotation(torch, t),
                torch.tensor(theta_val, dtype=torch.float64),
            ).detach().numpy()

            step = 1e-6

            def rot_np(t):
                return rotation(torch, torch.tensor(t, dtype=torch.float64)).detach().numpy()

            expected = (rot_np(theta_val + step) - rot_np(theta_val - step)) / (2 * step)

        assert np.all(np.isfinite(actual))
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)


# A transform whose translation does NOT scale with the rotation angle. The
# round-trip family below multiplies a screw by t, so its translation shrinks
# with theta and the translational error shrinks as theta^2 -- which hid a real
# defect under a 1e-12 tolerance. Holding p at O(1) while theta -> 0 keeps the
# error first order and therefore visible.
_FIXED_P = np.array([0.4, -1.2, 2.3])
_LOG6_AXIS = np.array([0.0, 0.0, 1.0])


def _fixed_translation_transform(theta_val):
    """4x4 transform: rotation of ``theta_val`` about z, translation ``_FIXED_P``."""
    cos_t, sin_t = np.cos(theta_val), np.sin(theta_val)
    transform = np.eye(4)
    transform[:3, :3] = np.array(
        [[cos_t, -sin_t, 0.0], [sin_t, cos_t, 0.0], [0.0, 0.0, 1.0]]
    )
    transform[:3, 3] = _FIXED_P
    return transform


@pytest.mark.parametrize("backend_name", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("api", ["MatrixLog6", "logm"])
@pytest.mark.parametrize(
    "theta_val",
    [
        0.0, 5e-7, 9.99e-7, 1e-6, 1.01e-6, 1e-3, 0.01, 0.0999, 0.1, 0.1001,
        1.0, 2.0, 3.0,
    ],
)
def test_se3_log_translation_matches_scipy_with_fixed_translation(
    backend_name, api, theta_val
):
    """The translational log is correct when p does not shrink with theta.

    ``theta * G^-1`` was built from ``rotation_logm``'s axis, which is zeroed
    below theta = 1e-6, flattening the whole expression to the identity there
    and returning ``p`` unchanged instead of ``p - (theta/2) w_hat p + ...``.
    The angles bracket the old 1e-6 axis threshold and the Taylor switch at 0.1,
    and continue into the exact branch.

    Both public entry points are covered: they wire the same helpers
    independently, so testing only one leaves the other free to regress.
    ``theta`` stops short of pi because ``scipy.linalg.logm`` is itself
    inaccurate at the branch point (~1e-8 error at pi - 1e-8); near-pi accuracy
    is pinned against an exact construction in
    :func:`test_se3_log_is_exact_near_pi_with_fixed_translation`.
    """
    scipy_linalg = pytest.importorskip("scipy.linalg")
    if backend_name == "torch":
        _torch_or_skip()
    if backend_name == "jax":
        jax = pytest.importorskip("jax", exc_type=ImportError)
        jax.config.update("jax_enable_x64", True)

    transform = _fixed_translation_transform(theta_val)
    expected_matrix = np.real(scipy_linalg.logm(transform))
    expected = (
        expected_matrix
        if api == "MatrixLog6"
        else np.concatenate(
            (
                [expected_matrix[2, 1], expected_matrix[0, 2], expected_matrix[1, 0]],
                expected_matrix[:3, 3],
            )
        )
    )

    with use_backend(backend_name):
        observed = _to_host(getattr(utils, api)(transform))

    assert_close(observed, expected, tier=log_tier(theta_val), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("backend_name", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("api", ["MatrixLog6", "logm"])
@pytest.mark.parametrize("gap", [1e-8, 1e-4, 0.0])
def test_se3_log_is_exact_near_pi_with_fixed_translation(backend_name, api, gap):
    """Near and at pi the log is checked by SciPy's exponential, not its log.

    ``scipy.linalg.logm`` loses roughly seven digits at the branch point, so it
    cannot arbitrate here. Round-tripping through ManipulaPy's own ``MatrixExp6``
    would not either: a pair of mutually inverse but wrongly scaled conventions
    (exp writing ``2 rho`` while log returns ``p / 2``) satisfies it. Feeding the
    result to ``scipy.linalg.expm`` breaks that pairing, since the check no
    longer shares any code with what it is checking, and ``expm`` stays
    well conditioned exactly where ``logm`` does not.
    """
    scipy_linalg = pytest.importorskip("scipy.linalg")
    if backend_name == "torch":
        _torch_or_skip()
    if backend_name == "jax":
        jax = pytest.importorskip("jax", exc_type=ImportError)
        jax.config.update("jax_enable_x64", True)

    theta_val = np.pi - gap
    screw = np.concatenate((_LOG6_AXIS * theta_val, _FIXED_P))
    transform = np.asarray(utils.MatrixExp6(utils.VecTose3(screw)))

    with use_backend(backend_name):
        observed = _to_host(getattr(utils, api)(transform))
    observed_matrix = (
        observed
        if api == "MatrixLog6"
        else np.block(
            [
                [
                    np.array(
                        [
                            [0.0, -observed[2], observed[1]],
                            [observed[2], 0.0, -observed[0]],
                            [-observed[1], observed[0], 0.0],
                        ]
                    ),
                    observed[3:].reshape(3, 1),
                ],
                [np.zeros((1, 4))],
            ]
        )
    )

    # Independent oracle: exponentiating the log must reproduce the transform.
    assert_close(
        scipy_linalg.expm(observed_matrix),
        transform,
        tier=log_tier(theta_val),
        rtol=1e-10,
        atol=1e-12,
    )
    # ...and the result must be the PRINCIPAL branch, which pins the scale.
    rotation_norm = np.linalg.norm([observed_matrix[2, 1], observed_matrix[0, 2],
                                    observed_matrix[1, 0]])
    assert rotation_norm <= np.pi + 1e-9, f"not the principal branch: {rotation_norm}"


@pytest.mark.parametrize("backend_name", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("theta_val", [0.0, 5e-7, 1e-6, 1e-5, 1e-3, 1.0])
def test_matrix_log6_round_trip_is_exact_at_small_angles(backend_name, theta_val):
    """``log6(exp6(S t))`` returns ``S t`` on every backend, including tiny t.

    This is a value regression, not a gradient one, and it was never
    JAX-specific: ``MatrixLog6`` selected a pure-translation result whenever the
    angle fell below 1e-6, so a screw with a real 5e-7 rotation came back with
    its angular part zeroed on NumPy, Torch and JAX alike.
    """
    if backend_name == "torch":
        _torch_or_skip()
    if backend_name == "jax":
        jax = pytest.importorskip("jax", exc_type=ImportError)
        jax.config.update("jax_enable_x64", True)

    screw = np.array([0.0, 0.0, 1.0, 1.0, 2.0, 3.0])
    with use_backend(backend_name):
        observed = _to_host(
            utils.se3ToVec(
                utils.MatrixLog6(utils.MatrixExp6(utils.VecTose3(screw * theta_val)))
            )
        )
        via_logm = _to_host(
            utils.logm(utils.MatrixExp6(utils.VecTose3(screw * theta_val)))
        )

    tier = log_tier(theta_val)
    assert_close(observed, screw * theta_val, tier=tier, rtol=1e-7, atol=1e-12)
    assert_close(via_logm, screw * theta_val, tier=tier, rtol=1e-7, atol=1e-12)
    # On TPU the near-singular atol (1e-4) exceeds the whole angular block at
    # these angles, so a zeroed rotation would pass the checks above: check
    # the angle against theta itself (the v5e error at 5e-7 was 8.5e-22).
    if theta_val:
        for out in (observed, via_logm):
            assert abs(out[2] - theta_val) <= 1e-5 * theta_val


def _numpy_log6_vec(theta):
    """Host log6 vector of a z rotation by ``theta`` with translation ``_FIXED_P``."""
    with use_backend("numpy"):
        rot = utils.MatrixExp3(utils.VecToso3(_LOG6_AXIS * theta))
        transform = np.eye(4)
        transform[:3, :3] = rot
        transform[:3, 3] = _FIXED_P
        return np.asarray(utils.se3ToVec(utils.MatrixLog6(transform)))


def _jax_log6_vec(theta, axis=_LOG6_AXIS):
    """The JAX counterpart of ``_numpy_log6_vec``; call it under the JAX backend."""
    import jax.numpy as jnp

    rot = utils.MatrixExp3(utils.VecToso3(jnp.asarray(axis, dtype=jnp.float64) * theta))
    top = jnp.concatenate([rot, jnp.asarray(_FIXED_P).reshape(3, 1)], axis=1)
    transform = jnp.concatenate([top, jnp.asarray([[0.0, 0.0, 0.0, 1.0]])], axis=0)
    return utils.se3ToVec(utils.MatrixLog6(transform))


def _numpy_exp3_flat(theta):
    """Host flattened ``MatrixExp3`` of a z rotation by ``theta``."""
    with use_backend("numpy"):
        return np.asarray(
            utils.MatrixExp3(utils.VecToso3(np.array([0.0, 0.0, 1.0]) * theta))
        ).reshape(-1)


def _requires_jax():
    """Import JAX with x64 enabled, or skip.

    The backend enables x64 itself when it is registered, but these tests build
    JAX arrays directly, so the flag is set here too: without it JAX silently
    computes in float32 and the finite-difference comparisons below would be
    measuring float32 noise rather than the gradient contract.
    """
    jax = pytest.importorskip("jax", exc_type=ImportError)
    jax.config.update("jax_enable_x64", True)
    return jax, pytest.importorskip("jax.numpy", exc_type=ImportError)


def _simulate_tpu_flush(monkeypatch, on_tpu):
    """Flush the JAX backend's float constants as a TPU does, and record them.

    TPU float64 keeps float32's exponent range: anything below float32's
    smallest normal (about 1.2e-38) is 0 there, 1e-300 included (finding D4).
    Every floor in the log code reaches the device through
    ``JaxBackend.asarray``, so flushing its Python-float arguments reproduces
    that on CPU. ``on_tpu`` sets the TPU check the code reads. Returns the
    list the constants are recorded in, before the flush.
    """
    from ManipulaPy.backend import jax_backend

    monkeypatch.setattr(jax_backend, "_on_tpu", lambda: on_tpu)
    tiny = float(np.finfo(np.float32).tiny)
    constants = []
    real_asarray = jax_backend.JaxBackend.asarray

    def asarray(self, obj, dtype=None):
        if isinstance(obj, float):
            constants.append(obj)
            if abs(obj) < tiny:
                obj = 0.0
        return real_asarray(self, obj, dtype=dtype)

    monkeypatch.setattr(jax_backend.JaxBackend, "asarray", asarray)
    return constants


_D4_SCREW = np.array([0.0, 0.0, 1.0, 1.0, 2.0, 3.0])
# jacrev at t = 0 of each _d4_functions entry and the (rtol, atol) of the test
# it comes from; at the identity w_hat p is axis x p.
_D4_EXPECTED = {
    "log3": (_LOG6_AXIS, 1e-9, 1e-9),
    "log6_screw": (_D4_SCREW, 1e-6, 1e-7),
    "log6_fixed_p": (
        np.concatenate([_LOG6_AXIS, -0.5 * np.cross(_LOG6_AXIS, _FIXED_P)]),
        1e-9,
        1e-12,
    ),
    "extrapolate": (0.5 * _D4_SCREW, 1e-6, 1e-7),
}


def _d4_functions(jnp):
    """The functions of the angle t behind finding D4's five TPU failures.

    They are those of the near-identity log3 test, the screw test, the two
    fixed-translation tests (finite-difference and closed-form) and the
    extrapolate test, which all failed with NaN gradients at t = 0 on TPU.
    """
    from ManipulaPy.kinematics.ik_helpers import extrapolate_from_current

    axis = jnp.asarray(_LOG6_AXIS, dtype=jnp.float64)
    screw = jnp.asarray(_D4_SCREW, dtype=jnp.float64)

    def fixed_p(t):
        rot = utils.MatrixExp3(utils.VecToso3(axis * t))
        top = jnp.concatenate([rot, jnp.asarray(_FIXED_P).reshape(3, 1)], axis=1)
        return jnp.concatenate([top, jnp.asarray([[0.0, 0.0, 0.0, 1.0]])], axis=0)

    def exp6(t):
        return utils.MatrixExp6(utils.VecTose3(screw * t))

    return {
        "log3": lambda t: utils.skew_symmetric_to_vector(
            utils.MatrixLog3(utils.MatrixExp3(utils.VecToso3(axis * t)))
        ),
        "log6_screw": lambda t: utils.se3ToVec(utils.MatrixLog6(exp6(t))),
        "log6_fixed_p": lambda t: utils.se3ToVec(utils.MatrixLog6(fixed_p(t))),
        "extrapolate": lambda t: extrapolate_from_current(
            jnp.zeros(6, dtype=jnp.float64),
            jnp.eye(4, dtype=jnp.float64),
            exp6(t),
            lambda q: jnp.eye(6, dtype=jnp.float64),
            [(None, None)] * 6,
            alpha=0.5,
        ),
    }


def _model_tpu_transcendentals(monkeypatch, jax, jnp):
    """Give the JAX backend's 0-d transcendentals the TPU's float32-level error.

    The diagnostic run (finding D5) measured that on 0-d operands TPU ``cos``,
    and ``arccos``/``arctan2`` with a result above pi/2, are only
    float32-accurate, while ``sin``, ``sqrt``, division and the derivative
    rules are float64. The model rounds those values to float32, keeps the
    derivative rules exact and uses the modelled ``cos`` in ``sin``'s
    derivative, as the TPU does. It tracks the TPU's log-gradient errors
    within about 3.5x.
    """
    from ManipulaPy.backend import jax_backend

    def float32_valued(value, inaccurate):
        rounded = value.astype(jnp.float32).astype(value.dtype)
        return jnp.where(inaccurate, rounded, value) if value.ndim == 0 else value

    @jax.custom_jvp
    def cos(x):
        return float32_valued(jnp.cos(x), True)

    @jax.custom_jvp
    def sin(x):
        return jnp.sin(x)

    @jax.custom_jvp
    def arccos(x):
        value = jnp.arccos(x)
        return float32_valued(value, value > np.pi / 2)

    @jax.custom_jvp
    def arctan2(y, x):
        value = jnp.arctan2(y, x)
        return float32_valued(value, value > np.pi / 2)

    cos.defjvp(lambda p, t: (cos(p[0]), -jnp.sin(p[0]) * t[0]))
    sin.defjvp(lambda p, t: (sin(p[0]), cos(p[0]) * t[0]))
    arccos.defjvp(lambda p, t: (arccos(p[0]), -t[0] / jnp.sqrt(1 - p[0] * p[0])))
    arctan2.defjvp(
        lambda p, t: (
            arctan2(*p),
            (p[1] * t[0] - p[0] * t[1]) / (p[0] * p[0] + p[1] * p[1]),
        )
    )
    backend = jax_backend.JaxBackend
    monkeypatch.setattr(backend, "cos", lambda self, x: cos(self.asarray(x)))
    monkeypatch.setattr(backend, "sin", lambda self, x: sin(self.asarray(x)))
    monkeypatch.setattr(backend, "arccos", lambda self, x: arccos(self.asarray(x)))
    monkeypatch.setattr(
        backend,
        "arctan2",
        lambda self, y, x: arctan2(self.asarray(y), self.asarray(x)),
    )


# Every component of vee(R - R.T) is nonzero about this axis.
_TPU_ROUTE_AXIS = np.array([1.0, 2.0, -1.0]) / np.sqrt(6.0)
# Angles of the log tests, near 0 and near pi included. Above about 0.01 rad
# at least one reformulated coefficient is active (theta / sin theta below
# pi - 0.01, the Phi^2 one above 0.1).
_TPU_ROUTE_ANGLES = (
    (0.0, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2)
    + (0.0999, 0.1, 0.1001, 0.5, np.pi / 2, 1.5, 3.0, 3.1)
    + (np.pi - 0.2, np.pi - 1e-2, np.pi - 1e-4, np.pi - 1e-8, np.pi)
)


def _log6_derivative_closed_form(n, theta):
    """``d/dtheta`` of the log6 vector of ``(exp(n^ theta), _FIXED_P)``.

    ``n`` is a unit axis and theta is in ``[0, pi)``. The angular part is
    ``n``. The translational part is ``(-N/2 + c N^2) p`` with ``N = n^`` and
    ``c = d/dtheta (1 - (theta/2) cot(theta/2)) = (theta - sin theta) /
    (4 sin^2(theta/2))``. Below 0.1 rad the series ``theta/6 + theta^3/180 +
    theta^5/5040 + theta^7/151200`` (good to 1e-14 there) replaces the
    cancelling ``theta - sin theta``.
    """
    n_hat = np.array([[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]], [-n[1], n[0], 0.0]])
    if theta < 0.1:
        c = theta / 6 + theta**3 / 180 + theta**5 / 5040 + theta**7 / 151200
    else:
        c = (theta - math.sin(theta)) / (4 * math.sin(theta / 2) ** 2)
    return np.concatenate([n, (-0.5 * n_hat + c * n_hat @ n_hat) @ _FIXED_P])


class TestJaxProductionGradientContract:
    """jax.grad/jacrev through production dispatch matches finite differences.

    The mirror of :class:`TestProductionGradientContract`. The JAX tests
    earlier in this file differentiate test-local prototypes; these go through
    ``use_backend("jax")`` and the real ManipulaPy entry points, so they pin the
    differentiable contract on the shipped code rather than on a re-derivation
    of it.
    """

    @pytest.mark.parametrize("configuration", FK_CONFIGS)
    def test_forward_kinematics_jacobian_matches_finite_difference(self, configuration):
        jax, jnp = _requires_jax()

        dyn = _planar_2r_dynamics()
        with use_backend("jax"):
            q = jnp.asarray(configuration, dtype=jnp.float64)
            actual = np.asarray(
                jax.jacrev(lambda v: dyn.forward_kinematics(v).reshape(-1))(q)
            )

        with use_backend("numpy"):
            expected = _central_jacobian(
                lambda x: np.asarray(dyn.forward_kinematics(x)).reshape(-1),
                configuration,
            )

        assert np.all(np.isfinite(actual))
        assert_close(actual, expected, tier="log_grad", rtol=1e-5, atol=1e-7)

    @pytest.mark.parametrize("configuration", FK_CONFIGS)
    def test_inverse_dynamics_jacobian_zero_velocity(self, configuration):
        jax, jnp = _requires_jax()

        dyn = _planar_2r_dynamics()
        dq = np.zeros(2)
        ddq = np.array([0.05, 0.1])
        g = np.array([0.0, -9.81, 0.0])
        Ftip = np.array([0.0, 0.0, 0.3, 1.0, -0.5, 0.0])
        with use_backend("jax"):
            q = jnp.asarray(configuration, dtype=jnp.float64)

            def idf(v):
                return dyn.inverse_dynamics(
                    v,
                    jnp.asarray(dq),
                    jnp.asarray(ddq),
                    jnp.asarray(g),
                    jnp.asarray(Ftip),
                )

            actual = np.asarray(jax.jacrev(idf)(q))

        with use_backend("numpy"):
            expected = _central_jacobian(
                lambda x: np.asarray(dyn.inverse_dynamics(x, dq, ddq, g, Ftip)),
                configuration,
            )

        assert np.all(np.isfinite(actual))
        assert_close(actual, expected, tier="log_grad", rtol=1e-5, atol=1e-7)

    def test_inverse_dynamics_jacobian_nonzero_velocity(self):
        jax, jnp = _requires_jax()

        configuration = np.array([0.31, -1.17])
        dyn = _planar_2r_dynamics()
        dq = np.array([0.1, 0.2])
        ddq = np.array([0.05, 0.1])
        g = np.array([0.0, -9.81, 0.0])
        Ftip = np.array([0.0, 0.0, 0.3, 1.0, -0.5, 0.0])
        with use_backend("jax"):
            q = jnp.asarray(configuration, dtype=jnp.float64)

            def idf(v):
                return dyn.inverse_dynamics(
                    v,
                    jnp.asarray(dq),
                    jnp.asarray(ddq),
                    jnp.asarray(g),
                    jnp.asarray(Ftip),
                )

            actual = np.asarray(jax.jacrev(idf)(q))

        with use_backend("numpy"):
            expected = _central_jacobian(
                lambda x: np.asarray(dyn.inverse_dynamics(x, dq, ddq, g, Ftip)),
                configuration,
            )

        assert np.all(np.isfinite(actual))
        assert_close(actual, expected, tier="log_grad", rtol=1e-5, atol=1e-7)

    def test_inverse_dynamics_jit_and_jacrev_on_the_tpu_route(self, monkeypatch):
        """jit and jacrev of inverse dynamics are finite and right on the TPU route.

        Since 1.5.0 inverse dynamics is recursive Newton-Euler, so on TPU it no
        longer takes ``jax.jacfwd`` of the mass matrix (the TPU branch of
        ``_mass_matrix_derivatives``, which ``partial_derivative`` still uses);
        the spy proves no jacfwd ran. The route is forced here by patching
        ``_on_tpu``. Inputs and the Jacobian tolerance are the nonzero-velocity
        test's above; the torques use the core-math parity tolerance, and
        jit-vs-eager the FK jit test's.
        """
        jax, jnp = _requires_jax()
        from ManipulaPy.backend import jax_backend

        monkeypatch.setattr(jax_backend, "_on_tpu", lambda: True)
        differentiated = []
        real_jacfwd = jax.jacfwd

        def spy(fun, *args, **kwargs):
            differentiated.append(fun)
            return real_jacfwd(fun, *args, **kwargs)

        monkeypatch.setattr(jax, "jacfwd", spy)

        configuration = np.array([0.31, -1.17])
        dyn = _planar_2r_dynamics()
        dq = np.array([0.1, 0.2])
        ddq = np.array([0.05, 0.1])
        g = np.array([0.0, -9.81, 0.0])
        Ftip = np.array([0.0, 0.0, 0.3, 1.0, -0.5, 0.0])
        with use_backend("jax"):
            q = jnp.asarray(configuration, dtype=jnp.float64)

            def idf(v):
                return dyn.inverse_dynamics(
                    v,
                    jnp.asarray(dq),
                    jnp.asarray(ddq),
                    jnp.asarray(g),
                    jnp.asarray(Ftip),
                )

            torques = np.asarray(jax.jit(idf)(q))
            jacobian = np.asarray(jax.jacrev(idf)(q))
            jacobian_jit = np.asarray(jax.jit(jax.jacrev(idf))(q))

        with use_backend("numpy"):
            expected_torques = np.asarray(
                dyn.inverse_dynamics(configuration, dq, ddq, g, Ftip)
            )
            expected_jacobian = _central_jacobian(
                lambda x: np.asarray(dyn.inverse_dynamics(x, dq, ddq, g, Ftip)),
                configuration,
            )

        assert differentiated == []
        assert np.all(np.isfinite(jacobian))
        assert_close(torques, expected_torques, tier="standard", rtol=1e-8, atol=1e-10)
        assert_close(jacobian, expected_jacobian, tier="log_grad", rtol=1e-5, atol=1e-7)
        assert_close(jacobian_jit, jacobian, tier="log_grad", rtol=1e-12, atol=1e-14)

    def test_mass_matrix_cache_is_bypassed_under_jax(self):
        """A traced mass matrix must not be served from the value-keyed cache.

        ``JaxBackend.is_concrete`` is False precisely so this cache is skipped:
        a tracer has no host-readable value to key on, and a cached NumPy
        matrix would silently sever the gradient.
        """
        jax, jnp = _requires_jax()

        configuration = np.array([0.31, -1.17])
        dyn = _planar_2r_dynamics()
        with use_backend("jax"):
            q = jnp.asarray(configuration, dtype=jnp.float64)
            grad = np.asarray(jax.grad(lambda v: dyn.mass_matrix(v).sum())(q))

        assert np.all(np.isfinite(grad))
        assert np.any(grad != 0.0), "mass matrix gradient was severed by the cache"

    def test_matrix_exp3_gradient_is_correct_at_exactly_zero_angle(self):
        """d/dtheta of a z-rotation at theta=0 is 1 for the [1, 0] entry.

        The Taylor branch must carry a gradient here; a naive ``sin(t)/t``
        yields 0/0 and a ``where`` over it leaks NaN into the backward pass.
        """
        jax, jnp = _requires_jax()

        with use_backend("jax"):
            axis = jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float64)

            def entry(t):
                return utils.MatrixExp3(utils.VecToso3(axis * t))[1, 0]

            grad = float(jax.grad(entry)(jnp.asarray(0.0, dtype=jnp.float64)))

        assert_close(grad, 1.0, tier=log_tier(0.0), rtol=1e-10, atol=1e-12)

    @pytest.mark.parametrize("theta_val", [0.0, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2])
    def test_matrix_log3_gradient_is_correct_near_the_identity(self, theta_val):
        """``d/dtheta vee(log(exp(n theta)))`` is exactly ``n``, including at 0.

        The mirror of the Torch zero-angle test, widened into a sweep because
        the defect it guards was not confined to exactly zero. ``_pi_axis``
        normalised by ``maximum(norm(candidate), eps)``; near the identity
        ``candidate`` vanishes, so ``d|c|/dc = c/|c|`` was already 0/0 and the
        clamp turned it into ``0 * NaN``. Values stayed correct throughout,
        which is why only a gradient assertion catches it -- and it produced
        NaN for every theta up to ~1e-2, not just at the endpoint.
        """
        jax, jnp = _requires_jax()

        axis_np = np.array([0.0, 0.0, 1.0])
        with use_backend("jax"):
            def rotvec(t):
                R = utils.MatrixExp3(
                    utils.VecToso3(jnp.asarray(axis_np, dtype=jnp.float64) * t)
                )
                return utils.skew_symmetric_to_vector(utils.MatrixLog3(R))

            actual = np.asarray(jax.jacrev(rotvec)(jnp.asarray(theta_val)))

        assert np.all(np.isfinite(actual)), f"non-finite gradient: {actual}"
        assert_close(actual, axis_np, tier=log_tier(theta_val), rtol=1e-9, atol=1e-9)

    @pytest.mark.parametrize("theta_val", [0.0, 5e-7, 1e-6, 1e-3, 0.5])
    def test_matrix_log6_gradient_recovers_the_screw(self, theta_val):
        """``d/dt vee6(log6(exp6(S t)))`` is the screw ``S`` at every t.

        ``MatrixLog6`` rebuilt its rotational block as ``omega * theta``, but
        ``rotation_logm`` zeroes its axis below theta = 1e-6 because the axis is
        genuinely undefined at the identity. That discarded a small-but-real
        rotation outright: the derivative of the angular part was 0 instead of
        the screw's angular component, and at t = 5e-7 even the primal rotation
        came back as 0. The block is now ``MatrixLog3`` itself, whose
        Taylor-safe coefficient is smooth in both value and gradient there.
        """
        jax, jnp = _requires_jax()

        screw = np.array([0.0, 0.0, 1.0, 1.0, 2.0, 3.0])
        with use_backend("jax"):
            def log6_vec(t):
                return utils.se3ToVec(
                    utils.MatrixLog6(
                        utils.MatrixExp6(
                            utils.VecTose3(jnp.asarray(screw, dtype=jnp.float64) * t)
                        )
                    )
                )

            value = np.asarray(log6_vec(jnp.asarray(theta_val)))
            grad = np.asarray(jax.jacrev(log6_vec)(jnp.asarray(theta_val)))

        tier = log_tier(theta_val)
        assert_close(value, screw * theta_val, tier=tier, rtol=1e-7, atol=1e-12)
        assert np.all(np.isfinite(grad))
        assert_close(grad, screw, tier=tier, rtol=1e-6, atol=1e-7)

    @pytest.mark.parametrize(
        "theta_val", [0.0, 5e-7, 9.99e-7, 1e-6, 1.01e-6, 1e-3, 0.01, 0.0999, 0.1]
    )
    def test_matrix_log6_translational_gradient_with_fixed_translation(self, theta_val):
        """The translational derivative is right when p does not shrink with theta.

        Two defects hid behind a translation that scaled with theta: the
        thresholded axis flattened ``theta * G^-1`` to the identity below
        theta = 1e-6 (derivative [0, 0, 0] instead of -0.5 w_hat p), and the
        Taylor switch sat where the exact branch's own gradient had already lost
        about four percent. The angles bracket both loci.

        Finite differences are compared at h = 1e-4: this quotient is roundoff
        dominated, and its error grows as 1/h (5.9e-9 at 1e-4 up to 5.6e-6 at
        1e-7), so a smaller step measures the reference, not the gradient.
        """
        jax, jnp = _requires_jax()

        with use_backend("jax"):
            def log6_vec(t):
                rot = utils.MatrixExp3(
                    utils.VecToso3(jnp.asarray(_LOG6_AXIS, dtype=jnp.float64) * t)
                )
                transform = jnp.concatenate(
                    [
                        jnp.concatenate(
                            [rot, jnp.asarray(_FIXED_P).reshape(3, 1)], axis=1
                        ),
                        jnp.asarray([[0.0, 0.0, 0.0, 1.0]]),
                    ],
                    axis=0,
                )
                return utils.se3ToVec(utils.MatrixLog6(transform))

            actual = np.asarray(jax.jacrev(log6_vec)(jnp.asarray(theta_val)))

        expected = _central_derivative(_numpy_log6_vec, theta_val, 1e-4)

        assert np.all(np.isfinite(actual))
        assert_close(actual, expected, tier=log_tier(theta_val), rtol=1e-5, atol=1e-7)

    @pytest.mark.parametrize("theta_val", [0.1001, 0.5, 1.5, 3.0])
    def test_matrix_log6_translational_gradient_in_the_exact_branch(self, theta_val):
        """The gradient is right ABOVE the Taylor switch.

        The switch at theta = 0.1 divides two formulas; the Taylor side is
        covered by the sweep above, and this covers the exact side. It stops at
        3.0 because a central difference cannot reach closer to pi than its own
        step: straddling the branch cut makes the principal log wrap, and the
        reference blows up to ~pi/step rather than the gradient being wrong. The
        half-turn region is covered by the finiteness test below instead, which
        is how this file treats the pi endpoint elsewhere.
        """
        jax, jnp = _requires_jax()

        with use_backend("jax"):
            def log6_vec(t):
                rot = utils.MatrixExp3(
                    utils.VecToso3(jnp.asarray(_LOG6_AXIS, dtype=jnp.float64) * t)
                )
                transform = jnp.concatenate(
                    [
                        jnp.concatenate(
                            [rot, jnp.asarray(_FIXED_P).reshape(3, 1)], axis=1
                        ),
                        jnp.asarray([[0.0, 0.0, 0.0, 1.0]]),
                    ],
                    axis=0,
                )
                return utils.se3ToVec(utils.MatrixLog6(transform))

            actual = np.asarray(jax.jacrev(log6_vec)(jnp.asarray(theta_val)))

        expected = _central_derivative(_numpy_log6_vec, theta_val, 1e-5)

        assert np.all(np.isfinite(actual))
        assert_close(actual, expected, tier=log_tier(theta_val), rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize(
        "gap, step", [(1e-2, 1e-4), (1e-4, 1e-6)]
    )
    def test_matrix_log6_gradient_has_the_right_value_near_pi(self, gap, step):
        """Near pi the gradient must be RIGHT, not merely finite.

        A unique derivative exists at every gap > 0, so finiteness alone is too
        weak: an implementation returning the correct primal but a zero gradient
        in this region would satisfy it. The step is chosen well inside the gap
        so the central difference never straddles the branch cut at pi.
        """
        jax, jnp = _requires_jax()

        with use_backend("jax"):
            def log6_vec(t):
                rot = utils.MatrixExp3(
                    utils.VecToso3(jnp.asarray(_LOG6_AXIS, dtype=jnp.float64) * t)
                )
                transform = jnp.concatenate(
                    [
                        jnp.concatenate(
                            [rot, jnp.asarray(_FIXED_P).reshape(3, 1)], axis=1
                        ),
                        jnp.asarray([[0.0, 0.0, 0.0, 1.0]]),
                    ],
                    axis=0,
                )
                return utils.se3ToVec(utils.MatrixLog6(transform))

            theta_val = np.pi - gap
            actual = np.asarray(jax.jacrev(log6_vec)(jnp.asarray(theta_val)))

        expected = _central_derivative(_numpy_log6_vec, theta_val, step)

        assert np.all(np.isfinite(actual))
        # A zero-gradient implementation must not survive this.
        assert np.abs(actual).max() > 1e-3, "gradient collapsed to zero near pi"
        assert_close(actual, expected, tier=log_tier(theta_val), rtol=1e-4, atol=1e-5)

    @pytest.mark.parametrize("gap", [1e-8, 0.0])
    def test_matrix_log6_gradient_is_finite_at_the_half_turn(self, gap):
        """At and adjacent to pi only finiteness is required.

        The principal logarithm is genuinely non-differentiable at pi, so no
        unique correct gradient exists there, and a central difference cannot
        reach inside a 1e-8 gap without straddling the cut. What must hold is
        that the half-turn branch of MatrixLog3 and the exact branch of the
        coefficient do not leak ``0 * inf`` into the backward pass, which is the
        failure mode this whole file exists to catch. Gaps where a unique
        derivative does exist are value-checked above.
        """
        jax, jnp = _requires_jax()

        with use_backend("jax"):
            def log6_vec(t):
                rot = utils.MatrixExp3(
                    utils.VecToso3(jnp.asarray(_LOG6_AXIS, dtype=jnp.float64) * t)
                )
                transform = jnp.concatenate(
                    [
                        jnp.concatenate(
                            [rot, jnp.asarray(_FIXED_P).reshape(3, 1)], axis=1
                        ),
                        jnp.asarray([[0.0, 0.0, 0.0, 1.0]]),
                    ],
                    axis=0,
                )
                return utils.se3ToVec(utils.MatrixLog6(transform))

            actual = np.asarray(jax.jacrev(log6_vec)(jnp.asarray(np.pi - gap)))

        assert np.all(np.isfinite(actual)), f"non-finite gradient at pi - {gap}"

    @pytest.mark.cross_framework
    @pytest.mark.parametrize("theta_val", [0.0, 5e-7, 1e-6, 0.01, 0.1, 0.1001, 1.5])
    def test_matrix_log6_translational_gradient_matches_torch(self, theta_val):
        """Torch reaches the same translational gradient as JAX.

        The gradient coverage for this function was JAX-only, so a Torch-side
        regression in the same code path would have gone unnoticed. Both
        backends run the identical dispatch, so they must agree to round-off.
        """
        jax, jnp = _requires_jax()
        torch = _torch_or_skip()


        with use_backend("jax"):
            def jax_vec(t):
                rot = utils.MatrixExp3(
                    utils.VecToso3(jnp.asarray(_LOG6_AXIS, dtype=jnp.float64) * t)
                )
                transform = jnp.concatenate(
                    [
                        jnp.concatenate(
                            [rot, jnp.asarray(_FIXED_P).reshape(3, 1)], axis=1
                        ),
                        jnp.asarray([[0.0, 0.0, 0.0, 1.0]]),
                    ],
                    axis=0,
                )
                return utils.se3ToVec(utils.MatrixLog6(transform))

            jax_grad = np.asarray(jax.jacrev(jax_vec)(jnp.asarray(theta_val)))

        with use_backend("torch"):
            # Build every literal on the backend's own device: under a
            # CUDA-bound torch backend, MatrixExp3 returns a device tensor and
            # cat() refuses to mix it with CPU literals.
            device = get_backend().asarray(np.zeros(1)).device

            def torch_vec(t):
                rot = utils.MatrixExp3(
                    utils.VecToso3(
                        torch.as_tensor(
                            _LOG6_AXIS, dtype=torch.float64, device=device
                        )
                        * t
                    )
                )
                bottom = torch.tensor(
                    [[0.0, 0.0, 0.0, 1.0]], dtype=torch.float64, device=device
                )
                p_col = torch.as_tensor(
                    _FIXED_P, dtype=torch.float64, device=device
                ).reshape(3, 1)
                transform = torch.cat(
                    (torch.cat((rot, p_col), dim=1), bottom), dim=0
                )
                return utils.se3ToVec(utils.MatrixLog6(transform))

            torch_grad = (
                torch.autograd.functional.jacobian(
                    torch_vec,
                    torch.tensor(theta_val, dtype=torch.float64, device=device),
                )
                .detach()
                .cpu()
                .numpy()
            )

        assert np.all(np.isfinite(torch_grad))
        assert_close(
            torch_grad, jax_grad, tier=log_tier(theta_val), rtol=1e-9, atol=1e-11
        )

    def test_matrix_log6_translational_gradient_at_zero_is_exact(self):
        """At theta = 0 the translational derivative is exactly ``-0.5 w_hat p``.

        Pinned against the closed form rather than finite differences so the
        origin -- where the thresholded axis previously produced [0, 0, 0] -- is
        checked without any reference noise.
        """
        jax, jnp = _requires_jax()

        with use_backend("jax"):
            def log6_vec(t):
                rot = utils.MatrixExp3(
                    utils.VecToso3(jnp.asarray(_LOG6_AXIS, dtype=jnp.float64) * t)
                )
                transform = jnp.concatenate(
                    [
                        jnp.concatenate(
                            [rot, jnp.asarray(_FIXED_P).reshape(3, 1)], axis=1
                        ),
                        jnp.asarray([[0.0, 0.0, 0.0, 1.0]]),
                    ],
                    axis=0,
                )
                return utils.se3ToVec(utils.MatrixLog6(transform))

            actual = np.asarray(jax.jacrev(log6_vec)(jnp.asarray(0.0)))

        # d/dtheta (theta G^-1 p) at 0 = -0.5 * (w_hat p); w_hat is z-skew here.
        w_hat = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        tier = log_tier(0.0)
        assert_close(actual[:3], _LOG6_AXIS, tier=tier, rtol=1e-9, atol=1e-12)
        assert_close(
            actual[3:],
            -0.5 * (w_hat @ _FIXED_P),
            tier=tier,
            rtol=1e-9,
            atol=1e-12,
        )

    def test_extrapolate_from_current_gradient_keeps_the_angular_part(self):
        """The reachable IK helper inherits the recovered rotational gradient.

        ``extrapolate_from_current`` differentiates a pose error through
        ``MatrixLog6``; with the rotational block discarded its angular
        derivative was 0 rather than ``alpha`` times the screw's angular part.
        """
        jax, jnp = _requires_jax()

        from ManipulaPy.kinematics.ik_helpers import extrapolate_from_current

        screw = np.array([0.0, 0.0, 1.0, 1.0, 2.0, 3.0])
        alpha = 0.5
        with use_backend("jax"):
            def guess(t):
                target = utils.MatrixExp6(
                    utils.VecTose3(jnp.asarray(screw, dtype=jnp.float64) * t)
                )
                return extrapolate_from_current(
                    jnp.zeros(6, dtype=jnp.float64),
                    jnp.eye(4, dtype=jnp.float64),
                    target,
                    lambda q: jnp.eye(6, dtype=jnp.float64),
                    [(None, None)] * 6,
                    alpha=alpha,
                )

            grad = np.asarray(jax.jacrev(guess)(jnp.asarray(0.0)))

        assert np.all(np.isfinite(grad))
        assert_close(grad, alpha * screw, tier=log_tier(0.0), rtol=1e-6, atol=1e-7)

    @pytest.mark.parametrize("case", sorted(_D4_EXPECTED))
    def test_flushed_cpu_log_floor_gives_the_tpu_nan_at_the_identity(
        self, monkeypatch, case
    ):
        """The flush simulation reproduces finding D4 with the CPU floor.

        ``_log_angle`` takes ``sqrt(max(|vee|^2, 1e-300))``. Flushed to 0, the
        floor ties the zero ``|vee|^2`` at the identity and the sqrt's partial
        is infinite; theta feeds only the masked half-turn branch, so reverse
        mode multiplies that branch's zero cotangent by inf. CPU and GPU keep
        the 1e-300 floor, where nothing flushes it.
        """
        jax, jnp = _requires_jax()

        constants = _simulate_tpu_flush(monkeypatch, on_tpu=False)
        with use_backend("jax"):
            function = _d4_functions(jnp)[case]
            grad = np.asarray(jax.jacrev(function)(jnp.asarray(0.0)))

        assert 1e-300 in constants
        assert np.isnan(grad).any(), f"the flush did not reach the floor: {grad}"

    @pytest.mark.parametrize("case", sorted(_D4_EXPECTED))
    def test_tpu_route_log_gradients_at_the_identity_survive_the_flush(
        self, monkeypatch, case
    ):
        """On the TPU route no log floor flushes and the gradients are exact.

        The computations of finding D4's five TPU failures, at t = 0 under the
        flush simulation, against the closed forms and tolerances those tests
        use. No constant the code creates may fall below float32's range.
        """
        jax, jnp = _requires_jax()

        constants = _simulate_tpu_flush(monkeypatch, on_tpu=True)
        with use_backend("jax"):
            function = _d4_functions(jnp)[case]
            grad = np.asarray(jax.jacrev(function)(jnp.asarray(0.0)))

        assert np.all(np.isfinite(grad)), f"non-finite gradient: {grad}"
        expected, rtol, atol = _D4_EXPECTED[case]
        assert_close(grad, expected, tier=log_tier(0.0), rtol=rtol, atol=atol)
        tiny = np.finfo(np.float32).tiny
        assert [c for c in constants if 0.0 < abs(c) < tiny] == []

    @pytest.mark.parametrize("jitted", [False, True])
    @pytest.mark.parametrize("on_tpu, floor", [(True, 1e-35), (False, 1e-300)])
    def test_log_angle_floor_follows_the_tpu_check(
        self, monkeypatch, on_tpu, floor, jitted
    ):
        """At the identity theta = atan2(sqrt(floor) / 2, 1) reads the floor.

        The TPU route takes 1e-35, which survives float32's exponent range
        (``so3._tiny_floor``); every other platform keeps 1e-300.
        """
        jax, jnp = _requires_jax()
        from ManipulaPy.backend import jax_backend

        monkeypatch.setattr(jax_backend, "_on_tpu", lambda: on_tpu)
        with use_backend("jax"):

            def angle(R):
                return utils.rotation_logm(R)[1]

            run = jax.jit(angle) if jitted else angle
            theta = float(run(jnp.eye(3, dtype=jnp.float64)))

        if not on_tpu and _real_tpu():
            # On a real TPU the 1e-300 floor flushes to 0 in float32's
            # exponent range (the accc7b9 v5e run: theta == 0), which is why
            # the TPU route takes 1e-35. Check that flush instead of skipping:
            # the TPU suites fail on any skip.
            assert theta == 0.0
            return
        # A direct relative check: log_tier(0.0)'s TPU atol (1e-4) would let
        # 0 pass for either floor (the v5e error for 1e-35 was 3e-8 relative).
        expected = math.sqrt(floor) / 2
        assert theta > 0.0
        assert abs(theta - expected) <= 1e-6 * expected

    @pytest.mark.parametrize("axis", TestProductionGradientContract._PI_AXES)
    def test_tpu_route_log_gradients_at_exactly_pi_match_the_cpu_route(
        self, monkeypatch, axis
    ):
        """The TPU floor does not bind at an exact half turn.

        An exp-built half turn has ``|vee|^2`` of about 6e-32, which a 1e-30
        floor clamps: the rotation vector's and the angle's derivatives came out
        as 1e-31 instead of the axis and 1. The TPU floor, 1e-35, sits below it,
        so both routes agree to float64 rounding.
        """
        jax, jnp = _requires_jax()

        axis_np = np.asarray(axis, dtype=float)

        def gradients(tpu):
            constants = _simulate_tpu_flush(monkeypatch, on_tpu=tpu)
            with use_backend("jax"):

                def rotation(t):
                    return utils.MatrixExp3(
                        utils.VecToso3(jnp.asarray(axis_np, dtype=jnp.float64) * t)
                    )

                def rotvec(t):
                    return utils.skew_symmetric_to_vector(
                        utils.MatrixLog3(rotation(t))
                    )

                def angle(t):
                    return utils.rotation_logm(rotation(t))[1]

                pi = jnp.asarray(np.pi)
                return (
                    np.asarray(jax.jacrev(rotvec)(pi)),
                    np.asarray(jax.grad(angle)(pi)),
                    constants,
                )

        cpu_rotvec, cpu_angle, _ = gradients(False)
        tpu_rotvec, tpu_angle, constants = gradients(True)

        tier = log_tier(np.pi)
        assert_close(tpu_rotvec, cpu_rotvec, tier=tier, rtol=1e-12, atol=1e-12)
        assert_close(tpu_angle, cpu_angle, tier=tier, rtol=1e-12, atol=1e-12)
        tiny = np.finfo(np.float32).tiny
        assert [c for c in constants if 0.0 < abs(c) < tiny] == []

    @pytest.mark.parametrize(
        "function, cpu_carriers",
        [("MatrixLog3", {"acos"}), ("MatrixLog6", {"acos", "cos"})],
    )
    def test_tpu_route_log_takes_no_cos_or_acos(
        self, monkeypatch, function, cpu_carriers
    ):
        """On a TPU the log's forward pass has no ``cos`` and no ``arccos``.

        Those are the two 0-d ops the diagnostic run found only
        float32-accurate on a TPU (finding D5): ``arccos`` in the
        ``theta / sin theta`` coefficient and ``2 (1 - cos theta)`` in the
        ``Phi^2`` coefficient of ``theta G^-1``. The TPU route takes
        ``atan2(s, c) / s`` and ``4 sin^2(theta / 2)`` instead; the CPU route
        keeps both carriers.
        """
        jax, jnp = _requires_jax()
        from ManipulaPy.backend import jax_backend

        size = 3 if function == "MatrixLog3" else 4

        def primitives(tpu):
            monkeypatch.setattr(jax_backend, "_on_tpu", lambda: tpu)
            log = getattr(utils, function)
            with use_backend("jax"):
                # A fresh function per route: make_jaxpr caches traces per
                # function.
                jaxpr = jax.make_jaxpr(lambda T: log(T))(jnp.eye(size))
            return _primitive_names(jaxpr.jaxpr)

        assert cpu_carriers <= primitives(False)
        assert {"acos", "cos"}.isdisjoint(primitives(True))

    @pytest.mark.parametrize("theta_val", [0.1001, 0.5, 1.5, 3.0, 3.1])
    def test_tpu_route_log6_gradient_survives_the_tpu_transcendental_model(
        self, monkeypatch, theta_val
    ):
        """The TPU route meets the exact-branch gradient test under TPU error.

        Under ``_model_tpu_transcendentals`` the CPU formulation misses the
        source test's tolerance at 0.1001 (the translational part, from
        ``2 (1 - cos theta)``: 6.4e-5) and at 3.1 (the ``arccos`` coefficient:
        1.2e-3); the TPU v5e run measured 1.78e-5 at 0.1001. 3.1 extends the
        source test's angles towards pi, where the model shows the ``arccos``
        error growing; its step stays far from the cut at pi.
        """
        jax, jnp = _requires_jax()
        from ManipulaPy.backend import jax_backend

        monkeypatch.setattr(jax_backend, "_on_tpu", lambda: True)
        _model_tpu_transcendentals(monkeypatch, jax, jnp)
        with use_backend("jax"):
            actual = np.asarray(jax.jacrev(_jax_log6_vec)(jnp.asarray(theta_val)))

        expected = _central_derivative(_numpy_log6_vec, theta_val, 1e-5)

        assert np.all(np.isfinite(actual))
        assert_close(actual, expected, tier=log_tier(theta_val), rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize("theta_val", _TPU_ROUTE_ANGLES)
    def test_tpu_route_log_matches_the_cpu_formulation(self, monkeypatch, theta_val):
        """The TPU route's log equals the host NumPy log, and its gradient is finite.

        NumPy runs the CPU formulation on the host, and the rotation is built
        there too, so the comparison measures float64 rounding on CPU and the
        TPU log's own error on a TPU. The largest CPU difference, 2.7e-13 at
        3.1, is the ``arccos`` form's conditioning. The gradient's values are
        checked against the closed form below; at pi - 1e-8 and pi only its
        finiteness is required, as in
        ``test_matrix_log6_gradient_is_finite_at_the_half_turn``.
        """
        jax, jnp = _requires_jax()
        from ManipulaPy.backend import jax_backend

        with use_backend("numpy"):
            transform = np.eye(4)
            transform[:3, :3] = utils.MatrixExp3(
                utils.VecToso3(_TPU_ROUTE_AXIS * theta_val)
            )
            transform[:3, 3] = _FIXED_P
            expected = np.asarray(utils.se3ToVec(utils.MatrixLog6(transform)))
        monkeypatch.setattr(jax_backend, "_on_tpu", lambda: True)
        with use_backend("jax"):
            actual = np.asarray(
                utils.se3ToVec(utils.MatrixLog6(jnp.asarray(transform)))
            )
            grad = np.asarray(
                jax.jacrev(lambda t: _jax_log6_vec(t, _TPU_ROUTE_AXIS))(
                    jnp.asarray(theta_val)
                )
            )

        tier = log_tier(theta_val)
        assert_close(actual, expected, tier=tier, rtol=1e-11, atol=1e-12)
        assert np.all(np.isfinite(grad)), f"non-finite gradient: {grad}"

    @pytest.mark.parametrize(
        "theta_val, tol",
        [(t, 1e-9) for t in _TPU_ROUTE_ANGLES if t <= 1e-2]
        + [(t, 1e-11) for t in _TPU_ROUTE_ANGLES if 1e-2 < t < np.pi - 1e-6],
    )
    def test_tpu_route_log_gradient_matches_the_closed_form(
        self, monkeypatch, theta_val, tol
    ):
        """The TPU route's log6 gradient is the exact derivative to rounding.

        The function is the exact-branch test's, about z with translation
        ``_FIXED_P``. The CPU formulation meets the same closed form to 5.1e-11
        (at pi - 0.01, through its ``arccos`` conditioning); the TPU route meets
        it to 5.8e-14 wherever a reformulated coefficient is active. At 0.01
        rad and below both routes share the log's Taylor coefficients, whose
        derivative is good to 5.6e-10 there, hence 1e-9, the near-identity log3
        test's tolerance.
        """
        jax, jnp = _requires_jax()
        from ManipulaPy.backend import jax_backend

        monkeypatch.setattr(jax_backend, "_on_tpu", lambda: True)
        with use_backend("jax"):
            grad = np.asarray(jax.jacrev(_jax_log6_vec)(jnp.asarray(theta_val)))

        assert np.all(np.isfinite(grad)), f"non-finite gradient: {grad}"
        assert_close(
            grad,
            _log6_derivative_closed_form(_LOG6_AXIS, theta_val),
            tier=log_tier(theta_val),
            rtol=tol,
            atol=tol,
        )

    def test_condition_number_gradient_matches_finite_difference(self):
        """``condition_number`` stays differentiable under a traced backend.

        Singularity is inside the differentiable contract, but the metric ended
        with an unconditional host conversion for the NaN -> inf substitution,
        which raises ``TracerArrayConversionError`` under ``jax.grad``. The
        conversion is now gated on ``is_concrete``.
        """
        jax, jnp = _requires_jax()

        from ManipulaPy.kinematics import SerialManipulator
        from ManipulaPy.singularity import Singularity

        screws = np.array(
            [
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, -0.3, 0.0, 0.2],
                [1.0, 0.0, 0.0, 0.0, 0.4, -0.1],
            ],
            dtype=np.float64,
        ).T
        home = np.eye(4)
        home[:3, 3] = [0.7, 0.2, 0.5]
        robot = SerialManipulator(
            M_list=home,
            omega_list=screws[:3, :],
            S_list=screws,
            B_list=screws.copy(),
            joint_limits=[(-3.0, 3.0)] * 3,
        )
        analysis = Singularity(robot)
        configuration = np.array([0.2, -0.3, 0.4])

        with use_backend("jax"):
            actual = np.asarray(
                jax.grad(lambda q: analysis.condition_number(q))(
                    jnp.asarray(configuration, dtype=jnp.float64)
                )
            )

        with use_backend("numpy"):
            expected = _central_jacobian(
                lambda x: np.atleast_1d(float(analysis.condition_number(x))),
                configuration,
            ).reshape(-1)

        assert np.all(np.isfinite(actual))
        assert_close(actual, expected, tier="log_grad", rtol=1e-5, atol=1e-7)

    @pytest.mark.parametrize("axis", TestProductionGradientContract._PI_AXES)
    def test_matrix_log3_gradient_is_finite_at_exactly_pi(self, axis):
        """theta=pi is a branch point; the gradient must still be finite.

        Coordinate axes are kept in the parametrisation because only they make
        cos_theta land on exactly -1.0, which is what turns an unclamped
        arccos in the inactive branch into 0 * inf = NaN.
        """
        jax, jnp = _requires_jax()

        axis_np = np.asarray(axis, dtype=float)
        with use_backend("jax"):
            def rotvec(t):
                R = utils.MatrixExp3(
                    utils.VecToso3(jnp.asarray(axis_np, dtype=jnp.float64) * t)
                )
                return utils.skew_symmetric_to_vector(utils.MatrixLog3(R))

            actual = np.asarray(jax.jacrev(rotvec)(jnp.asarray(np.pi)))

        assert np.all(np.isfinite(actual)), f"non-finite gradient at pi: {actual}"

    @pytest.mark.parametrize("axis", TestProductionGradientContract._PI_AXES)
    def test_rotation_logm_gradient_is_finite_at_exactly_pi(self, axis):
        """``rotation_logm`` is the form the angle IK differentiates."""
        jax, jnp = _requires_jax()

        axis_np = np.asarray(axis, dtype=float)
        with use_backend("jax"):
            def axis_sum(t):
                R = utils.MatrixExp3(
                    utils.VecToso3(jnp.asarray(axis_np, dtype=jnp.float64) * t)
                )
                return utils.rotation_logm(R)[0].sum()

            def angle_out(t):
                R = utils.MatrixExp3(
                    utils.VecToso3(jnp.asarray(axis_np, dtype=jnp.float64) * t)
                )
                return utils.rotation_logm(R)[1]

            pi = jnp.asarray(np.pi)
            ax_grad = np.asarray(jax.grad(axis_sum)(pi))
            th_grad = np.asarray(jax.grad(angle_out)(pi))

        assert np.all(np.isfinite(ax_grad))
        assert np.all(np.isfinite(th_grad))

    @pytest.mark.parametrize("gap", [1e-7, 1e-5, 1e-3])
    def test_matrix_log3_gradient_near_pi_matches_finite_difference(self, gap):
        """Near pi the recovered angle must be accurate, not merely finite.

        ``arccos(cos theta)`` is ill-conditioned here because cos theta is
        *quadratic* in the gap; the shipped ``atan2`` form is linear in it and
        so keeps full precision. A regression shows up as a gradient error
        proportional to the value error, not as a NaN.
        """
        jax, jnp = _requires_jax()

        axis_np = np.asarray(TestProductionGradientContract._LOG3_PI_AXIS, dtype=float)
        theta_val = np.pi - gap
        with use_backend("jax"):
            def rotvec(t):
                R = utils.MatrixExp3(
                    utils.VecToso3(jnp.asarray(axis_np, dtype=jnp.float64) * t)
                )
                return utils.skew_symmetric_to_vector(utils.MatrixLog3(R))

            actual = np.asarray(jax.jacrev(rotvec)(jnp.asarray(theta_val)))

        # d/dtheta log(exp(n * theta)) = n for theta in (0, pi).
        assert np.all(np.isfinite(actual))
        assert_close(actual, axis_np, tier=log_tier(theta_val), rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize("theta_val", TestProductionGradientContract._EXP_THETAS)
    def test_matrix_exp3_gradient_sweep_matches_finite_difference(self, theta_val):
        jax, jnp = _requires_jax()

        axis = np.array([0.0, 0.0, 1.0])
        with use_backend("jax"):
            def rotation(t):
                return utils.MatrixExp3(
                    utils.VecToso3(jnp.asarray(axis, dtype=jnp.float64) * t)
                ).reshape(-1)

            actual = np.asarray(jax.jacrev(rotation)(jnp.asarray(theta_val)))

        expected = _central_derivative(_numpy_exp3_flat, theta_val, 1e-6)

        assert np.all(np.isfinite(actual))
        assert_close(actual, expected, tier=log_tier(theta_val), rtol=1e-5, atol=1e-7)

    @pytest.mark.parametrize("configuration", FK_CONFIGS)
    def test_forward_kinematics_jacobian_survives_jit(self, configuration):
        """The FK jacobian is unchanged when the whole thing is jit-compiled.

        Eager JAX tolerates host-side control flow that ``jit`` rejects, so
        compiling is the stricter check that no tracer leaks to the host on the
        core-math path.
        """
        jax, jnp = _requires_jax()

        dyn = _planar_2r_dynamics()
        with use_backend("jax"):
            q = jnp.asarray(configuration, dtype=jnp.float64)
            jac = jax.jacrev(lambda v: dyn.forward_kinematics(v).reshape(-1))
            eager = np.asarray(jac(q))
            compiled = np.asarray(jax.jit(jac)(q))

        assert_close(compiled, eager, tier="log_grad", rtol=1e-12, atol=1e-14)
