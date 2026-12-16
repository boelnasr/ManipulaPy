#!/usr/bin/env python3
"""
JAX-backend call-site dispatch tests for the migrated modules.

Phase 1 routed the numeric modules through :class:`ArrayBackend` and Phase 2
made the core math trace-safe for Torch. JAX adds one constraint neither of
those exercised: **its arrays are immutable**, so every ``arr[i] = value``
idiom raises ``TypeError`` rather than quietly doing the wrong thing. The IK
modules built their joint vectors that way:

* ``workspace_heuristic_guess`` / ``random_in_limits`` / ``midpoint_of_limits``
  filled a preallocated vector joint by joint.
* ``_clip_to_limits`` and ``iterative_inverse_kinematics``'s inner
  ``clip_to_limits`` clipped element by element.
* ``iterative_inverse_kinematics`` built a one-hot rotation axis and scaled the
  two halves of the weighted twist in place.
* ``TracIKSolver``'s near-pi branch built a corrected one-hot axis in place.

These tests run the real migrated code paths under ``use_backend("jax")`` and
compare against the NumPy backend wherever a value comparison is meaningful.
They also pin the two host-boundary contracts JAX makes load-bearing: the
NumPy-in/NumPy-out path of ``_clip_to_limits`` must not be routed through the
backend, and the SLSQP/ConvexHull boundaries must not leak a JAX array into
host code.

Copyright (c) 2025 Mohamed Aboelnasr
Licensed under the GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)
"""

import math
import sys
import threading
import types
from unittest import mock

import numpy as np
import pytest
import scipy.optimize

from ManipulaPy.backend import use_backend
from ManipulaPy.control import ManipulatorController
from ManipulaPy.dynamics import ManipulatorDynamics
from ManipulaPy.kinematics import SerialManipulator
from ManipulaPy.kinematics.ik_helpers import (
    _clip_to_limits,
    midpoint_of_limits,
    random_in_limits,
    workspace_heuristic_guess,
)
from ManipulaPy.kinematics.trac_ik import TracIKSolver
from ManipulaPy.planning.trajectory_planning import OptimizedTrajectoryPlanning
from ManipulaPy.singularity import Singularity
from ManipulaPy.utils import MatrixLog3, extract_screw_list, skew_symmetric_to_vector
from tests._tpu_tolerance import assert_close, cond_tier, on_tpu


def _real_jax_available() -> bool:
    """True only when the *real* JAX package is importable.

    Mirrors ``tests/test_backend_dispatch.py``: conftest installs stand-ins for
    absent optional dependencies, so an import plus a module-type check is used
    rather than ``find_spec``.
    """
    try:
        import jax
    except Exception:
        return False
    return isinstance(jax, types.ModuleType)


_HAS_JAX = _real_jax_available()
requires_jax = pytest.mark.skipif(not _HAS_JAX, reason="JAX is not installed")


# --- shared 3-DoF fixture geometry -----------------------------------------
_SLIST = np.array(
    [
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, -0.3, 0.0, 0.2],
        [1.0, 0.0, 0.0, 0.0, 0.4, -0.1],
    ],
    dtype=np.float64,
).T
_MLIST = np.array(
    [
        [1.0, 0.0, 0.0, 0.7],
        [0.0, 1.0, 0.0, 0.2],
        [0.0, 0.0, 1.0, 0.5],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
_JOINT_LIMITS = [(-3.0, 3.0)] * 3
_GLIST = [np.diag([0.1, 0.1, 0.1, 1.0, 1.0, 1.0]) for _ in range(3)]

# JAX dispatches eagerly op by op, which costs roughly forty times more per
# call than NumPy on problems this small. TracIKSolver.solve is time-budgeted
# (200 ms by default), so JAX needs a wider budget to reach the same answer;
# this is a dispatch-overhead characteristic, not a solver difference.
_JAX_SOLVE_TIMEOUT = 10.0
# Iteration cap for the SLSQP boundary test. Small on purpose: the test
# pins the host-boundary contract, which the first iteration already
# exercises, and a low cap keeps the JAX CUDA path from spending minutes
# dispatching a solve that is known not to converge on this fixture.
_SQP_MAXITER = 5


def _robot() -> SerialManipulator:
    return SerialManipulator(
        M_list=_MLIST,
        omega_list=_SLIST[:3, :],
        S_list=_SLIST,
        B_list=_SLIST.copy(),
        joint_limits=_JOINT_LIMITS,
    )


def _dynamics() -> ManipulatorDynamics:
    return ManipulatorDynamics(
        M_list=_MLIST,
        omega_list=_SLIST[:3, :],
        r_list=None,
        b_list=None,
        S_list=_SLIST,
        B_list=_SLIST.copy(),
        Glist=_GLIST,
    )


def _trac_ik(robot: SerialManipulator) -> TracIKSolver:
    return TracIKSolver(
        fk_func=lambda t: robot.forward_kinematics(t, frame="space"),
        jacobian_func=lambda t: robot.jacobian(t, frame="space"),
        joint_limits=_JOINT_LIMITS,
        n_joints=3,
    )


_THETA = np.array([0.2, -0.3, 0.4])


# --- immutability: vectors that were filled in place ------------------------
@requires_jax
def test_workspace_heuristic_guess_builds_a_vector_under_jax():
    """The heuristic guess assembles its joint vector without in-place writes.

    Before the fix ``theta[0] = backend.arctan2(...)`` raised ``TypeError:
    JAX arrays are immutable and do not support in-place item assignment`` on
    the first joint, so every IK entry point that seeds from the heuristic was
    unusable under JAX.
    """
    robot = _robot()
    T_desired = robot.forward_kinematics(_THETA, frame="space")

    expected = np.asarray(workspace_heuristic_guess(T_desired, 3, _JOINT_LIMITS))
    with use_backend("jax"):
        observed = np.asarray(workspace_heuristic_guess(T_desired, 3, _JOINT_LIMITS))

    assert_close(observed, expected, rtol=1e-12, tier="standard")
    assert observed.dtype == np.float64


@requires_jax
def test_workspace_heuristic_guess_keeps_float64_for_a_float32_pose():
    """A float32 pose still yields a float64 guess.

    The pre-fix code wrote into a float64 vector, so the result was float64
    whatever the pose dtype. Assembling by ``stack`` would otherwise narrow to
    float32, which the explicit cast prevents.
    """
    robot = _robot()
    T_desired = robot.forward_kinematics(_THETA, frame="space")
    T32 = np.asarray(T_desired, dtype=np.float32)

    with use_backend("jax"):
        guess = workspace_heuristic_guess(T32, 3, _JOINT_LIMITS)

    assert np.asarray(guess).dtype == np.float64


@requires_jax
def test_random_and_midpoint_guesses_build_vectors_under_jax():
    """The remaining seed generators assemble rather than fill in place."""
    with use_backend("jax"):
        midpoint = midpoint_of_limits(_JOINT_LIMITS)
        rand = random_in_limits(_JOINT_LIMITS)

    midpoint = np.asarray(midpoint)
    rand = np.asarray(rand)

    assert_close(midpoint, np.zeros(3), atol=1e-12, tier="standard")
    assert midpoint.dtype == np.float64 and rand.dtype == np.float64
    assert rand.shape == (3,)
    assert np.all(rand >= -3.0) and np.all(rand <= 3.0)


@requires_jax
def test_midpoint_of_limits_leaves_open_limits_at_zero():
    """A ``(None, None)`` limit contributes 0.0, as the in-place version did."""
    limits = [(-2.0, 4.0), (None, None), (None, 1.0)]
    with use_backend("jax"):
        observed = np.asarray(midpoint_of_limits(limits))

    assert_close(observed, [1.0, 0.0, 0.0], rtol=1e-12, tier="standard")


# --- immutability: clipping -------------------------------------------------
@requires_jax
def test_clip_to_limits_accepts_a_backend_array_under_jax():
    """``_clip_to_limits`` clips a JAX vector without element-wise assignment.

    Before the fix this raised ``TypeError`` on the immutable array.
    """
    import jax.numpy as jnp

    with use_backend("jax"):
        clipped = _clip_to_limits(jnp.asarray([5.0, -5.0, 0.5]), _JOINT_LIMITS)

    assert_close(np.asarray(clipped), [3.0, -3.0, 0.5], tier="standard", rtol=1e-12)


@requires_jax
def test_clip_to_limits_keeps_a_host_numpy_seed_on_the_host():
    """A NumPy input returns NumPy even while the JAX backend is active.

    ``IKInitialGuessCache`` looks up host arrays and must keep them host-side;
    routing that path through the backend would hand a JAX array back to code
    that expects NumPy. The vectorised rewrite keeps the type dispatch.
    """
    with use_backend("jax"):
        clipped = _clip_to_limits(np.array([5.0, -5.0, 0.5]), _JOINT_LIMITS)

    assert isinstance(clipped, np.ndarray)
    assert_close(clipped, [3.0, -3.0, 0.5], rtol=1e-12, tier="standard")


@requires_jax
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
def test_clip_to_limits_preserves_the_input_dtype(dtype):
    """Clipping does not widen the vector it was given.

    The replaced code assigned into a copy of ``theta``, so the result kept
    ``theta``'s dtype and an integer vector truncated the bound. The +/-inf
    bound arrays are float64 and would otherwise widen both, which is reachable
    through float32 TRAC-IK seeds and ``IKInitialGuessCache.get_nearest``.
    """
    import jax.numpy as jnp

    limits = [(-1.25, 1.25), (None, None)]
    expected = np.array([1.25, 3.0]).astype(dtype)

    with use_backend("jax"):
        backend_out = _clip_to_limits(jnp.asarray(np.array([2, 3], dtype=dtype)), limits)
        host_out = _clip_to_limits(np.array([2, 3], dtype=dtype), limits)

    assert np.asarray(backend_out).dtype == dtype
    assert host_out.dtype == dtype
    np.testing.assert_array_equal(np.asarray(backend_out), expected)
    np.testing.assert_array_equal(host_out, expected)


@requires_jax
def test_pinv_float32_cutoff_matches_numpy():
    """A float32 singular value on NumPy's rcond cutoff is kept, not zeroed.

    NumPy evaluates ``s > rcond * max(s)`` in float64 even for float32 input;
    JAX compares in the input precision, so a value landing exactly on the
    cutoff was dropped where NumPy retains it.

    On TPU, pinv drops singular values up to ``_TPU_PINV_RTOL_FLOOR`` (1e-7)
    of the largest by design, so the reference there is NumPy at that cutoff.
    """
    import jax.numpy as jnp

    from ManipulaPy.backend import get_registered

    matrix = np.zeros((6, 2), dtype=np.float32)
    matrix[3, 0] = 1.0
    matrix[4, 1] = np.float32(1e-15)
    probe = np.array([0, 0, 0, 0, 1, 0], dtype=np.float32)

    reference = get_registered("numpy").pinv(matrix)
    if on_tpu():
        from ManipulaPy.backend.jax_backend import _TPU_PINV_RTOL_FLOOR

        reference = np.linalg.pinv(matrix, rtol=_TPU_PINV_RTOL_FLOOR)
    expected = np.asarray(reference) @ probe
    observed = np.asarray(get_registered("jax").pinv(jnp.asarray(matrix))) @ probe

    assert_close(observed, expected, rtol=1e-6, tier="standard")


@requires_jax
def test_clip_to_limits_ignores_limits_beyond_the_vector():
    """Extra ``joint_limits`` entries and absent bounds leave values untouched.

    The replaced loop guarded on ``i < len(theta)`` and skipped ``None``
    bounds; the +/-inf padding must reproduce both.
    """
    import jax.numpy as jnp

    limits = [(None, 1.0), (-1.0, None), (None, None), (0.0, 0.0)]
    with use_backend("jax"):
        clipped = np.asarray(_clip_to_limits(jnp.asarray([5.0, -5.0, 9.0]), limits))

    assert_close(clipped, [1.0, -1.0, 9.0], rtol=1e-12, tier="standard")


# --- immutability: the IK iteration itself ---------------------------------
@requires_jax
def test_iterative_inverse_kinematics_runs_under_jax():
    """The documented IK entry point solves under JAX, matching NumPy.

    Exercises three former in-place idioms at once: the inner
    ``clip_to_limits``, the one-hot rotation axis on the near-pi branch, and
    the two in-place slice scalings of the weighted twist.
    """
    robot = _robot()
    T_desired = robot.forward_kinematics(_THETA, frame="space")
    seed = np.array([0.15, -0.25, 0.35])

    theta_np, success_np, _ = robot.iterative_inverse_kinematics(T_desired, seed)
    with use_backend("jax"):
        theta_jax, success_jax, _ = robot.iterative_inverse_kinematics(T_desired, seed)

    assert success_np and success_jax
    assert_close(
        np.asarray(theta_jax), np.asarray(theta_np), tier="standard", rtol=1e-6
    )


@requires_jax
def test_iterative_inverse_kinematics_weighted_twist_scales_both_halves():
    """Orientation and position weights still scale their own half.

    The replaced code scaled ``V_weighted[:3]`` and ``V_weighted[3:]``
    separately in place. A weight vector built in the wrong order would steer
    the step differently, so an asymmetric weighting is used to make the halves
    distinguishable while staying in the regime where both backends converge.
    """
    robot = _robot()
    T_desired = robot.forward_kinematics(_THETA, frame="space")
    seed = np.array([0.15, -0.25, 0.35])

    kwargs = dict(weight_orientation=1.0, weight_position=2.0)
    theta_np, ok_np, _ = robot.iterative_inverse_kinematics(T_desired, seed, **kwargs)
    with use_backend("jax"):
        theta_jax, ok_jax, _ = robot.iterative_inverse_kinematics(
            T_desired, seed, **kwargs
        )

    assert ok_np and ok_jax
    assert_close(
        np.asarray(theta_jax), np.asarray(theta_np), tier="standard", rtol=1e-6
    )


@requires_jax
@pytest.mark.parametrize("index", [0, 1, 2])
def test_identity_row_reproduces_the_one_hot_axis(index):
    """``eye(3)[idx]`` is the vector the replaced ``axis[idx] = 1.0`` built.

    ``iterative_inverse_kinematics`` only takes its one-hot branch when the
    rotation error is within 1e-6 of pi, which a full solve cannot be steered
    onto reliably, so the substitution itself is pinned here. The equivalent
    branch that *is* reachable through a public entry point is covered by
    :func:`test_trac_ik_half_turn_axis_matches_numpy`.
    """
    from ManipulaPy.backend import get_registered

    expected = np.zeros(3)
    expected[index] = 1.0

    with use_backend("jax"):
        backend = get_registered("jax")
        observed = backend.eye(3, dtype=backend.float64)[index]

    np.testing.assert_array_equal(np.asarray(observed), expected)


# --- TRAC-IK: immutability plus the SLSQP host boundary --------------------
@requires_jax
def test_trac_ik_dls_solver_matches_numpy_under_jax():
    """The DLS solver reaches the same joint vector under both backends.

    Called directly with an explicit budget so the comparison measures the
    solver rather than JAX's per-op dispatch overhead.
    """
    robot = _robot()
    solver = _trac_ik(robot)
    T_desired = robot.forward_kinematics(_THETA, frame="space")
    seed = np.array([0.15, -0.25, 0.35])

    theta_np, ok_np, _ = solver._dls_solver(
        T_desired, seed, 2e-3, 2e-3, _JAX_SOLVE_TIMEOUT, threading.Event()
    )
    with use_backend("jax"):
        theta_jax, ok_jax, _ = solver._dls_solver(
            T_desired, seed, 2e-3, 2e-3, _JAX_SOLVE_TIMEOUT, threading.Event()
        )

    assert ok_np and ok_jax
    assert_close(
        np.asarray(theta_jax), np.asarray(theta_np), tier="standard", rtol=1e-6
    )


@requires_jax
def test_trac_ik_solve_runs_through_the_slsqp_boundary_under_jax():
    """``solve`` converges under JAX without leaking an array into SciPy.

    SLSQP is a host boundary: the seed is converted with ``to_numpy`` on the
    way in and ``result.x`` is normalised back onto the backend. A leak would
    surface as SciPy raising, or as the broad handler silently returning the
    untouched seed.
    """
    robot = _robot()
    solver = _trac_ik(robot)
    T_desired = robot.forward_kinematics(_THETA, frame="space")
    seed = np.array([0.15, -0.25, 0.35])

    captured = {}
    real_minimize = scipy.optimize.minimize

    def spy(fun, x0, *args, **kwargs):
        captured["x0"] = x0
        jac = kwargs.get("jac")
        if jac is not None:
            captured["grad"] = jac(x0)
        # Bound the solve by iterations rather than leaving it to run to
        # ftol. _sqp_solver's objective returns 1e10 once its wall clock
        # expires, which terminates SLSQP at whatever iterate the clock
        # happened to land on. Two backends with different per-call latency
        # therefore stop in different places, and comparing their outputs is
        # nondeterministic: on JAX CUDA this test stalled at the seed on one
        # run and drifted 3.3e-3 away on the next, from identical code. A
        # fixed iteration count makes both backends perform the same work.
        options = dict(kwargs.pop("options", None) or {})
        options["maxiter"] = _SQP_MAXITER
        return real_minimize(fun, x0, *args, options=options, **kwargs)

    # `solve` races DLS against SQP and DLS wins on this fixture, so calling it
    # would never touch SciPy. The SQP path is invoked directly instead.
    # math.inf as the budget takes the wall clock out of the comparison
    # entirely; maxiter above is what bounds the work.
    with use_backend("jax"):
        with mock.patch.object(scipy.optimize, "minimize", spy):
            theta, success, err = solver._sqp_solver(
                T_desired, seed, 1e-4, 1e-4, math.inf, threading.Event()
            )

    assert "x0" in captured, "SLSQP was never reached"
    # SciPy must receive host arrays, never a JAX array.
    assert type(captured["x0"]) is np.ndarray, f"leaked {type(captured['x0'])} as x0"
    assert type(captured["grad"]) is np.ndarray, f"leaked {type(captured['grad'])}"

    # The SQP fallback does not converge on this fixture -- it stalls at the
    # seed under NumPy too -- so what is pinned here is the boundary contract
    # and backend agreement, not convergence. Asserting success would be
    # asserting a pre-existing solver weakness.
    #
    # The reference runs under the same iteration cap and the same infinite
    # wall clock, so both backends execute an identical number of SLSQP steps
    # and the comparison below comes down to arithmetic rather than to which
    # backend dispatched faster.
    with mock.patch.object(scipy.optimize, "minimize", spy):
        theta_np, success_np, err_np = solver._sqp_solver(
            T_desired, seed, 1e-4, 1e-4, math.inf, threading.Event()
        )
    assert success is success_np
    assert_close(np.asarray(theta), np.asarray(theta_np), atol=1e-5, tier="standard")
    # err is a function of theta, and the assertion above already accepts a
    # 1e-5 difference there. Measured on this fixture, perturbing theta by
    # exactly 1e-5 moves err by up to 3.8e-5, so a bound tighter than that
    # contradicts the line above: it fails whenever a backend lands elsewhere
    # inside the band theta is already permitted to occupy. rtol=1e-5 allowed
    # only 1.4e-6 and failed on JAX CUDA at 1.8e-6 -- a point well within that
    # band, not a precision defect.
    assert_close(err, err_np, atol=1e-4, tier="standard")


# Half-turn axes driving each possible ``argmax`` of the rotation-error
# diagonal. The coordinate axes alone are NOT sufficient: for them every
# off-diagonal numerator R_err[k, j] is zero, so a rewrite that simply zeroed
# the non-k components would reproduce them exactly. The oblique axes give
# non-zero numerators, so the quotient itself is under test. Each is a unit
# vector whose largest component sits at a different index.
_OBLIQUE = (0.8, 0.5, 0.331662479)
_HALF_TURN_AXES = [
    ([1.0, 0.0, 0.0], "x"),
    ([0.0, 1.0, 0.0], "y"),
    ([0.0, 0.0, 1.0], "z"),
    ([_OBLIQUE[0], _OBLIQUE[1], _OBLIQUE[2]], "oblique-k0"),
    ([_OBLIQUE[1], _OBLIQUE[0], _OBLIQUE[2]], "oblique-k1"),
    ([_OBLIQUE[1], _OBLIQUE[2], _OBLIQUE[0]], "oblique-k2"),
]


@requires_jax
@pytest.mark.parametrize(
    "axis", [pytest.param(a, id=i) for a, i in _HALF_TURN_AXES]
)
def test_trac_ik_half_turn_axis_matches_numpy(axis):
    """The rewritten near-pi axis reconstruction is numerically unchanged.

    The three former ``k == 0/1/2`` branches collapsed to one rule: component
    ``k`` is 1 and each other component ``j`` is
    ``R_err[k, j] / (1 + R_err[k, k])``. Feeding the error function an *exact*
    half turn lands on that branch deterministically (a full solve cannot be
    steered onto it, since it needs the rotation error within 1e-6 of pi), and
    the axes chosen drive every possible ``k``.

    The recovered rotation vector is checked against ``pi * n`` rather than
    against the other backend alone, so a rewrite that was wrong the same way
    everywhere still fails.
    """
    solver = _trac_ik(_robot())

    n = np.asarray(axis, dtype=float)
    n /= np.linalg.norm(n)
    R = 2.0 * np.outer(n, n) - np.eye(3)  # pi rotation about n
    T_current = np.eye(4)
    T_desired = np.eye(4)
    T_desired[:3, :3] = R

    V_np, rot_np, trans_np = solver._default_error_func(T_current, T_desired)
    with use_backend("jax"):
        V_jax, rot_jax, trans_jax = solver._default_error_func(T_current, T_desired)

    # The half turn puts the rotation error on the branch under test...
    np.testing.assert_allclose(float(rot_np), np.pi, rtol=1e-9)
    # ...and the recovered rotation vector is pi * n, up to the branch's sign
    # convention (the axis is fixed only up to sign at a half turn).
    omega_np = np.asarray(V_np)[:3]
    sign = np.sign(np.dot(omega_np, n)) or 1.0
    np.testing.assert_allclose(omega_np, sign * np.pi * n, atol=1e-7)

    assert_close(np.asarray(V_jax), np.asarray(V_np), atol=1e-9, tier="near_singular")
    assert_close(float(rot_jax), float(rot_np), rtol=1e-12, tier="near_singular")
    assert_close(float(trans_jax), float(trans_np), atol=1e-12, tier="near_singular")


# --- core math parity -------------------------------------------------------
@requires_jax
@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda r, d: r.forward_kinematics(_THETA, frame="space"), id="fk"),
        pytest.param(lambda r, d: r.jacobian(_THETA, frame="space"), id="jacobian"),
        pytest.param(lambda r, d: d.mass_matrix(_THETA), id="mass_matrix"),
        pytest.param(
            lambda r, d: d.gravity_forces(_THETA, np.array([0.0, 0.0, -9.81])),
            id="gravity_forces",
        ),
        pytest.param(
            lambda r, d: d.velocity_quadratic_forces(
                _THETA, np.array([0.1, 0.2, -0.1])
            ),
            id="velocity_quadratic_forces",
        ),
        pytest.param(
            lambda r, d: d.inverse_dynamics(
                _THETA,
                np.array([0.1, 0.2, -0.1]),
                np.array([0.05, -0.05, 0.1]),
                np.array([0.0, 0.0, -9.81]),
                np.zeros(6),
            ),
            id="inverse_dynamics",
        ),
        pytest.param(
            lambda r, d: d.forward_dynamics(
                _THETA,
                np.array([0.1, 0.2, -0.1]),
                np.array([1.0, 0.5, -0.3]),
                np.array([0.0, 0.0, -9.81]),
                np.zeros(6),
            ),
            id="forward_dynamics",
        ),
    ],
)
def test_core_math_matches_numpy_under_jax(call):
    """Core math produces NumPy-equal values under the JAX backend."""
    robot, dyn = _robot(), _dynamics()

    expected = np.asarray(call(robot, dyn))
    with use_backend("jax"):
        observed = np.asarray(call(robot, dyn))

    assert_close(observed, expected, rtol=1e-8, atol=1e-10, tier="standard")


# --- remaining in-scope modules --------------------------------------------
@requires_jax
def test_extract_screw_list_matches_numpy_under_jax():
    """The screw-axis builder dispatches cleanly under JAX."""
    omega = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    r_list = np.array([[0.0, 0.1], [0.0, 0.2], [0.0, 0.3]])

    expected = np.asarray(extract_screw_list(omega, r_list))
    with use_backend("jax"):
        observed = np.asarray(extract_screw_list(omega, r_list))

    assert_close(observed, expected, rtol=1e-12, tier="standard")


@requires_jax
def test_adaptive_control_runs_under_jax():
    """The adaptive controller runs on backend-native JAX input."""
    import jax.numpy as jnp

    controller = ManipulatorController(_dynamics())
    with use_backend("jax"):
        tau = controller.adaptive_control(
            thetalist=jnp.asarray(_THETA),
            dthetalist=jnp.asarray([0.1, 0.2, -0.1]),
            ddthetalist=jnp.zeros(3),
            g=jnp.asarray([0.0, 0.0, -9.81]),
            Ftip=jnp.zeros(6),
            measurement_error=jnp.zeros(3),
            adaptation_gain=0.1,
        )

    tau = np.asarray(tau)
    assert tau.shape == (3,)
    assert np.isfinite(tau).all()


@requires_jax
def test_condition_number_keeps_a_host_seed_on_the_host():
    """A host seed returns a host scalar even while JAX is the active backend.

    ``condition_number`` is documented as returning ``float`` and performs a
    NaN -> inf substitution that mirrors ``np.linalg.cond``. Only a caller
    passing a backend-native seed can be differentiating through it, so only
    that case stays native. Gating on ``is_concrete`` alone would hand a
    backend array back to every Torch and JAX caller passing plain NumPy, and
    would turn ``near_singularity_detection`` into a non-``bool``.
    """
    analysis = Singularity(_robot())

    with use_backend("jax"):
        value = analysis.condition_number(_THETA)
        flag = analysis.near_singularity_detection(_THETA)

    assert isinstance(value, np.floating), f"host seed returned {type(value)}"
    assert isinstance(flag, (bool, np.bool_)), f"host seed returned {type(flag)}"
    reference = float(Singularity(_robot()).condition_number(_THETA))
    assert_close(float(value), reference, tier=cond_tier(reference), rtol=1e-12)


@requires_jax
@pytest.mark.parametrize(
    "method", ["condition_number", "near_singularity_detection"]
)
def test_singularity_metrics_match_numpy_under_jax(method):
    """Singularity metrics agree across backends."""
    analysis = Singularity(_robot())

    expected = getattr(analysis, method)(_THETA)
    with use_backend("jax"):
        observed = getattr(analysis, method)(_THETA)

    assert_close(
        np.asarray(observed, dtype=np.float64),
        np.asarray(expected, dtype=np.float64),
        tier=cond_tier(analysis.condition_number(_THETA)),
        rtol=1e-8,
    )


@requires_jax
@pytest.mark.parametrize(
    "axis", [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
)
def test_iterative_inverse_kinematics_exact_half_turn_branch(axis):
    """The exact-half-turn branch of the IK error runs and agrees across backends.

    ``iterative_inverse_kinematics`` takes its one-hot axis branch only when the
    rotation error is within 1e-6 of pi, which a randomly seeded solve never
    reaches. Posing the target as exactly a half turn from the seed's own pose
    puts the very first iteration on that branch. Convergence is not asserted --
    the point is that the rewritten one-hot construction executes, stays finite,
    and produces the same step on every backend.
    """
    import jax.numpy as jnp  # noqa: F401  (ensures the backend is importable)

    robot = _robot()
    seed = np.array([0.1, -0.2, 0.15])
    pose = np.asarray(robot.forward_kinematics(seed, frame="space"))

    half_turn = np.eye(4)
    half_turn[:3, :3] = 2.0 * np.outer(axis, axis) - np.eye(3)
    T_desired = pose @ half_turn

    theta_np, _, _ = robot.iterative_inverse_kinematics(
        T_desired, seed, max_iterations=3
    )
    with use_backend("jax"):
        theta_jax, _, _ = robot.iterative_inverse_kinematics(
            T_desired, seed, max_iterations=3
        )

    theta_np = np.asarray(theta_np)
    theta_jax = np.asarray(theta_jax)
    assert np.isfinite(theta_np).all() and np.isfinite(theta_jax).all()
    assert_close(theta_jax, theta_np, rtol=1e-9, atol=1e-12, tier="near_singular")


# --- int64 matmul on TPU without an s64 dot ---------------------------------
def _tpu_matmul_setup(monkeypatch):
    import jax

    from ManipulaPy.backend import jax_backend

    monkeypatch.setattr(jax_backend, "_on_tpu", lambda: True)
    return jax, jax_backend.JaxBackend()


@requires_jax
def test_tpu_int64_matmul_avoids_dot_general(monkeypatch):
    jax, backend = _tpu_matmul_setup(monkeypatch)
    a = np.array([[1, 2], [3, 4]], dtype=np.int64)
    b = np.array([[2, 0], [1, 2]], dtype=np.int64)

    out = backend.matmul(a, b)

    np.testing.assert_array_equal(np.asarray(out), [[4, 4], [10, 8]])
    assert np.asarray(out).dtype == np.int64
    assert "dot_general" not in str(jax.make_jaxpr(backend.matmul)(a, b))


@requires_jax
def test_tpu_int64_matmul_is_exact_for_large_values(monkeypatch):
    _, backend = _tpu_matmul_setup(monkeypatch)
    rng = np.random.default_rng(0)
    a = rng.integers(-(2**40), 2**40, size=(3, 4), dtype=np.int64)
    b = rng.integers(-(2**40), 2**40, size=(4, 2), dtype=np.int64)
    np.testing.assert_array_equal(np.asarray(backend.matmul(a, b)), np.matmul(a, b))

    # 2**63 wraps to int64 min in NumPy; the helper must wrap identically.
    big = np.array([[2**62, 2**62]], dtype=np.int64)
    two = np.array([[2], [2]], dtype=np.int64)
    np.testing.assert_array_equal(
        np.asarray(backend.matmul(big, two)), np.matmul(big, two)
    )


@requires_jax
def test_tpu_int64_matmul_handles_vector_and_batched_shapes(monkeypatch):
    _, backend = _tpu_matmul_setup(monkeypatch)
    rng = np.random.default_rng(1)

    def ints(*shape):
        return rng.integers(-1000, 1000, size=shape, dtype=np.int64)

    for sa, sb in [
        ((4,), (4, 3)),
        ((3, 4), (4,)),
        ((4,), (4,)),
        ((2, 3, 4), (4, 5)),
        ((2, 3, 4), (2, 4, 5)),
    ]:
        a, b = ints(*sa), ints(*sb)
        expected = np.matmul(a, b)
        got = np.asarray(backend.matmul(a, b))
        assert got.shape == expected.shape, (sa, sb)
        np.testing.assert_array_equal(got, expected)


@requires_jax
def test_tpu_int64_matmul_under_jit(monkeypatch):
    jax, backend = _tpu_matmul_setup(monkeypatch)
    a = np.arange(12, dtype=np.int64).reshape(3, 4) - 5
    b = np.arange(8, dtype=np.int64).reshape(4, 2) * 3
    jitted = np.asarray(jax.jit(backend.matmul)(a, b))
    np.testing.assert_array_equal(jitted, np.asarray(backend.matmul(a, b)))
    np.testing.assert_array_equal(jitted, np.matmul(a, b))


@requires_jax
@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize(
    "sa, sb",
    [
        ((2, 1), (3, 2)),
        ((3, 2), (1, 2)),
        ((1,), (3,)),
        ((0,), (1,)),
        ((2, 0), (1, 3)),
        ((2, 3), (4, 5)),
        ((3,), (2, 3)),
        ((2, 3, 4), (3, 4, 5)),
    ],
)
def test_tpu_int64_matmul_rejects_mismatched_contraction(monkeypatch, sa, sb, jit):
    # A size-1 contraction axis must not broadcast; the exception type must be
    # whatever jnp.matmul raises on CPU for the same shapes.
    jax, backend = _tpu_matmul_setup(monkeypatch)
    a, b = np.ones(sa, dtype=np.int64), np.ones(sb, dtype=np.int64)
    with pytest.raises((TypeError, ValueError)) as cpu:
        jnp_matmul = jax.numpy.matmul
        jnp_matmul(a.astype(np.float64), b.astype(np.float64))
    fn = jax.jit(backend.matmul) if jit else backend.matmul
    with pytest.raises(cpu.type):
        fn(a, b)


@requires_jax
def test_matmul_routing_is_tpu_and_int64_only(monkeypatch):
    jax, backend = _tpu_matmul_setup(monkeypatch)
    from ManipulaPy.backend import jax_backend

    def jaxpr(dtype):
        m = np.ones((2, 2), dtype=dtype)
        return str(jax.make_jaxpr(backend.matmul)(m, m))

    with monkeypatch.context() as off:
        off.setattr(jax_backend, "_on_tpu", lambda: False)
        assert "dot_general" in jaxpr(np.int64)

    assert "dot_general" not in jaxpr(np.int64)
    assert "dot_general" in jaxpr(np.float64)
    assert "dot_general" in jaxpr(np.int32)


# --- float64 svd, svdvals and pinv on TPU: QR, QDWH and a shifted eigh ------
# The Panda Jacobians at theta = 0 that tests/test_tpu_contract.py builds from
# the URDF (loading it costs minutes on some filesystems). No Panda axis has an
# x component there, so the space Jacobian's first row is exactly zero, which
# made XLA:TPU's float64 SVD return NaN. Both have rank 5.
_PANDA_J_SPACE = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, -1.0, 0.0, -1.0, -9.793177720293495e-12, 0.0],
        [
            1.0,
            4.8965888601467475e-12,
            1.0,
            4.8965888601467475e-12,
            1.0,
            4.8965888601467475e-12,
            -1.0,
            0.0,
        ],
        [
            0.0,
            -0.333,
            -1.5473220798063722e-12,
            0.649,
            3.32968042489979e-13,
            1.033,
            9.7833845425732e-12,
            0.7071067811862305,
        ],
        [0.0, 0.0, 0.0, -4.039685809621067e-13, 0.0, 0.0, 0.088, -0.7071067811868645],
        [
            0.0,
            0.0,
            0.0,
            -0.0825,
            0.0,
            0.0,
            -8.617996393858275e-13,
            6.924822375387649e-12,
        ],
    ]
)
_PANDA_J_BODY = np.array(
    [
        [
            -6.92482237538144e-12,
            0.7071067811862305,
            -6.92482237538144e-12,
            -0.7071067811862305,
            -6.92482237538144e-12,
            -0.7071067811862305,
            0.0,
            0.0,
        ],
        [
            6.924822375387649e-12,
            -0.7071067811868645,
            6.924822375387649e-12,
            0.7071067811868645,
            6.924822375387649e-12,
            0.7071067811868645,
            0.0,
            0.0,
        ],
        [
            -1.0,
            -1.4689766580440242e-11,
            -1.0,
            4.8965888601467475e-12,
            -1.0,
            4.8965888601467475e-12,
            1.0,
            0.0,
        ],
        [
            0.062225396745298193,
            0.37801928522341177,
            0.06222539674420407,
            -0.15457354236746762,
            0.06222539674553364,
            0.11695546160800266,
            4.271376787676974e-18,
            1.0146488504908927e-17,
        ],
        [
            -0.06222539674353416,
            0.37801928522124467,
            -0.062225396744628285,
            -0.15457354236729076,
            -0.062225396743298717,
            0.11695546160850731,
            2.0568944526896567e-18,
            1.0,
        ],
        [
            -8.617996393858274e-13,
            0.088,
            -8.617996393858274e-13,
            -0.005499999999999991,
            -8.617996393858274e-13,
            -0.088,
            -1.0097419586828951e-28,
            0.0,
        ],
    ]
)
_FULL_RANK = np.random.default_rng(3).standard_normal((7, 4))
_TPU_SVD_INPUTS = {
    "panda_space": _PANDA_J_SPACE,
    "panda_body": _PANDA_J_BODY,
    "full_rank": _FULL_RANK,
    "batch": np.stack([_FULL_RANK, 2.0 * _FULL_RANK[::-1]]),
}


def _tpu_svd_route(monkeypatch):
    """Patch ``_on_tpu`` to True and record the dtype of every eigh input.

    Only the TPU SVD route calls ``jax.lax.linalg.eigh``; ``jnp.linalg.svd``
    and ``jnp.linalg.pinv`` reach eigh through JAX's private modules, if at
    all, so a non-empty record shows the route ran.
    """
    jax, backend = _tpu_matmul_setup(monkeypatch)
    seen = []
    real_eigh = jax.lax.linalg.eigh

    def spy(x, *args, **kwargs):
        seen.append(x.dtype)
        return real_eigh(x, *args, **kwargs)

    monkeypatch.setattr(jax.lax.linalg, "eigh", spy)
    return jax, backend, seen


@requires_jax
@pytest.mark.parametrize("name", list(_TPU_SVD_INPUTS))
def test_tpu_svd_route_matches_numpy(monkeypatch, name):
    """float64 svd, svdvals and pinv on TPU take the route and match NumPy.

    The route hands eigh ``H + 1e-8 * max|H| * I`` and subtracts the shift
    again. That is exact up to the subtraction's rounding, at most
    ``eps * 1e-8 * s_max``, and widens the eigensolver's own error bound by a
    relative 1e-8. On CPU (LAPACK eigh) the route is therefore as accurate as
    a plain float64 SVD: measured errors are below 6e-14, and the tolerances
    are the pinv contract test's 1e-11 relative, 1e-12 absolute.
    """
    _, backend, seen = _tpu_svd_route(monkeypatch)
    m = _TPU_SVD_INPUTS[name]
    tol = dict(tier=cond_tier(np.max(np.linalg.cond(m))), rtol=1e-11, atol=1e-12)
    expected = np.linalg.svd(m, compute_uv=False)

    s = backend.svdvals(m)
    assert s.dtype == np.float64
    assert_close(np.asarray(s), expected, **tol)
    for full_matrices in (False, True):
        u, s, vh = backend.svd(m, full_matrices=full_matrices)
        u, s, vh = np.asarray(u), np.asarray(s), np.asarray(vh)
        u_np, _, vh_np = np.linalg.svd(m, full_matrices=full_matrices)
        assert (u.shape, vh.shape) == (u_np.shape, vh_np.shape)
        assert_close(s, expected, **tol)
        # U and V are unique only up to signs, so compare what defines them.
        k = s.shape[-1]
        rebuilt = (u[..., :k] * s[..., None, :]) @ vh[..., :k, :]
        assert_close(rebuilt, m, **tol)
        for gram in (u.swapaxes(-1, -2) @ u, vh @ vh.swapaxes(-1, -2)):
            eye = np.broadcast_to(np.eye(gram.shape[-1]), gram.shape)
            assert_close(gram, eye, **tol)
    p = backend.pinv(m)
    assert p.dtype == np.float64
    assert_close(np.asarray(p), np.linalg.pinv(m), **tol)

    assert seen and set(seen) == {np.dtype("float64")}


@requires_jax
def test_tpu_svd_route_shifts_the_eigh_input(monkeypatch):
    """eigh gets ``H + 1e-8 * max|H| * I``, so XLA:TPU's Jacobi guard stays live.

    XLA's Jacobi eigensolver rotates an off-diagonal ``h_pq`` as zero when
    ``|h_pq| <= 0.1 * float32_eps * min(|h_pp|, |h_qq|)``. The space Jacobian's
    zero row makes a diagonal of the polar factor H exactly 0, which disables
    that guard; a later rotation's ``tau**2`` then leaves float32's exponent
    range, which TPU float64 shares, and the SVD returned NaN. Every diagonal of
    a matrix orthogonally similar to the eigh input lies between its extreme
    eigenvalues, so a smallest eigenvalue of at least 1e-8 of the largest entry
    keeps the guard live through the whole Jacobi and bounds ``|tau|`` by about
    4e15, far from float32's overflow at ``tau**2 > 3.4e38``.
    """
    jax, backend = _tpu_matmul_setup(monkeypatch)
    inputs = []
    real_eigh = jax.lax.linalg.eigh

    def spy(x, *args, **kwargs):
        inputs.append(np.asarray(x))
        return real_eigh(x, *args, **kwargs)

    monkeypatch.setattr(jax.lax.linalg, "eigh", spy)
    # Eager, so the spy sees concrete arrays. jax.debug.callback would need a
    # CPU device, which the jax-cuda job (JAX_PLATFORMS=cuda) and the TPU
    # driver (JAX_PLATFORMS=tpu) do not expose.
    with jax.disable_jit():
        for op in (backend.svdvals, backend.svd, backend.pinv):
            jax.block_until_ready(op(_PANDA_J_SPACE))

    assert len(inputs) == 3
    for x in inputs:
        assert np.linalg.eigvalsh(x).min() >= 0.99e-8 * np.max(np.abs(x))


@requires_jax
def test_tpu_pinv_applies_the_1e_7_cutoff_floor(monkeypatch):
    """On TPU pinv zeroes singular values up to 1e-7 of the largest.

    Off TPU it keeps NumPy's 1e-15 cutoff, so the 1e-8 value is inverted there.
    """
    _, backend = _tpu_matmul_setup(monkeypatch)
    from ManipulaPy.backend import jax_backend

    m = np.diag([1.0, 1e-6, 1e-8])
    tol = dict(tier=cond_tier(np.linalg.cond(m)), rtol=1e-12, atol=1e-12)
    assert_close(np.asarray(backend.pinv(m)), np.diag([1.0, 1e6, 0.0]), **tol)
    with monkeypatch.context() as off:
        off.setattr(jax_backend, "_on_tpu", lambda: False)
        assert_close(np.asarray(backend.pinv(m)), np.diag([1.0, 1e6, 1e8]), **tol)


@requires_jax
@pytest.mark.parametrize("shape", [(4, 6), (6, 4)], ids=["wide", "tall"])
def test_tpu_svd_route_gradients_match_closed_forms(monkeypatch, shape):
    """Reverse mode through the route matches closed forms that need no SVD.

    QDWH's while_loop cannot be transposed, so the route carries JAX's SVD JVP
    rule and pinv's own. With ``x = U S V^T``: ``sum(s**4) = sum((x^T x)**2)``,
    ``U S**3 V^T = x x^T x``, and a full-rank pinv solves the normal equations.
    """
    jax, backend, seen = _tpu_svd_route(monkeypatch)
    jnp = jax.numpy
    rng = np.random.default_rng(5)
    m = rng.standard_normal(shape)
    w = rng.standard_normal(shape)
    w_pinv = rng.standard_normal(shape[::-1])

    def cubed(x):
        u, s, vh = backend.svd(x)
        return (u * s**3) @ vh

    def normal_equations_pinv(x):
        if x.shape[0] >= x.shape[1]:
            return jnp.linalg.solve(x.T @ x, x.T)
        return jnp.linalg.solve(x @ x.T, x).T

    cases = [
        (
            lambda x: jnp.sum(backend.svdvals(x) ** 4),
            lambda x: jnp.sum((x.T @ x) ** 2),
        ),
        (lambda x: jnp.sum(w * cubed(x)), lambda x: jnp.sum(w * (x @ x.T @ x))),
        (
            lambda x: jnp.sum(w_pinv * backend.pinv(x)),
            lambda x: jnp.sum(w_pinv * normal_equations_pinv(x)),
        ),
    ]
    for route, closed_form in cases:
        seen.clear()
        grad = np.asarray(jax.grad(route)(m))
        assert seen, "the TPU SVD route did not run"
        assert_close(
            grad,
            np.asarray(jax.grad(closed_form)(m)),
            tier="log_grad",
            rtol=1e-10,
            atol=1e-11,
        )


@requires_jax
@pytest.mark.parametrize(
    "shape", [(6, 4), (4, 6), (4, 4)], ids=["tall", "wide", "square"]
)
def test_tpu_pinv_derivatives_follow_a_dropped_nonzero_singular_value(
    monkeypatch, shape
):
    """Forward and reverse mode differentiate the truncated pinv the route returns.

    The singular values are (1, 0.5, 1e-6, 3e-8): pinv on TPU drops the
    nonzero 3e-8 under its 1e-7 floor, yet a perturbation still turns the kept
    1e-6 pair towards it. The Golub-Pereyra rule misses that and was measured
    2.5e-2..2.8e-2 of the largest derivative off. The reference is central
    differences of NumPy's ``pinv(rcond=1e-7)``, whose 3e-10 step keeps every
    singular value on its side of the cutoff (asserted); the route measured
    within 3.5e-7 of the largest derivative.
    """
    jax, backend, seen = _tpu_svd_route(monkeypatch)
    rng = np.random.default_rng(11)
    u, _ = np.linalg.qr(rng.standard_normal((shape[0], shape[0])))
    v, _ = np.linalg.qr(rng.standard_normal((shape[1], shape[1])))
    m = (u[:, :4] * [1.0, 0.5, 1e-6, 3e-8]) @ v[:, :4].T
    step = 3e-10
    fd = np.zeros(shape[::-1] + shape)
    for index in np.ndindex(*shape):
        e = np.zeros(shape)
        e[index] = step
        for x in (m + e, m - e):
            s = np.linalg.svd(x, compute_uv=False)
            assert np.sum(s > 1e-7 * s[0]) == 3, "the step crossed the cutoff"
        fd[(...,) + index] = (
            np.linalg.pinv(m + e, rcond=1e-7) - np.linalg.pinv(m - e, rcond=1e-7)
        ) / (2 * step)
    scale = np.max(np.abs(fd))
    tol = dict(tier=cond_tier(np.linalg.cond(m)), rtol=1e-5, atol=1e-5)

    for jac in (jax.jacfwd, jax.jacrev):
        seen.clear()
        got = np.asarray(jac(backend.pinv)(m))
        assert seen, "the TPU SVD route did not run"
        assert_close(got / scale, fd / scale, **tol)


def _with_singular_values(shape, values, seed):
    """A ``shape`` matrix with singular values ``values`` and random vectors."""
    rng = np.random.default_rng(seed)
    u, _ = np.linalg.qr(rng.standard_normal((shape[0], shape[0])))
    v, _ = np.linalg.qr(rng.standard_normal((shape[1], shape[1])))
    return (u[:, : len(values)] * values) @ v[:, : len(values)].T


# name: (matrix, number of singular values the TPU pinv keeps)
_TPU_PINV_HESSIAN_INPUTS = {
    "identity": (np.eye(3), 3),
    "repeated_kept_tall": (_with_singular_values((5, 4), [2, 2, 1, 1], 1), 4),
    "repeated_kept_wide": (_with_singular_values((4, 5), [2, 2, 1, 1], 2), 4),
    "repeated_zero_dropped": (_with_singular_values((5, 4), [1, 1, 0, 0], 3), 2),
    "repeated_dropped_tall": (
        _with_singular_values((6, 5), [1, 1e-3, 1e-3, 5e-8, 5e-8], 4),
        3,
    ),
    "repeated_dropped_wide": (
        _with_singular_values((5, 6), [1, 1e-3, 1e-3, 5e-8, 5e-8], 5),
        3,
    ),
}


@requires_jax
@pytest.mark.parametrize("name", list(_TPU_PINV_HESSIAN_INPUTS))
def test_tpu_pinv_second_derivatives_at_repeated_singular_values(monkeypatch, name):
    """Every nesting of jacfwd and jacrev gives pinv's Hessian, under jit too.

    The previous rule differentiated the route's singular vectors, whose JVP
    divides by ``s_i**2 - s_j**2``, so a repeated singular value made the
    Hessian NaN (``grad(grad(sum(pinv(t * I))))`` was NaN, not 6). Near these
    inputs the route's pinv is the rank-k truncated pinv, with k the number of
    values above the 1e-7 floor (asserted). That branch is smooth on the scale
    ``r`` of the smallest kept value, which is also about its gap to the
    largest dropped one. So the reference is NumPy's rank-k pinv by central
    differences, Richardson-extrapolated from steps ``1e-3 r`` and ``2e-3 r``;
    the route measured within 4.3e-8 of the largest entry. The dropped 5e-8
    values are 5e-5 of the kept 1e-3 pair, which puts the kept-dropped
    coupling terms 50 times above the tolerance. Golub-Pereyra's derivative is
    no reference at a rank-deficient input: it holds the rank fixed, while a
    perturbation lifts a zero singular value that the cutoff then drops.
    """
    jax, backend, seen = _tpu_svd_route(monkeypatch)
    m, k = _TPU_PINV_HESSIAN_INPUTS[name]
    s = np.linalg.svd(m, compute_uv=False)
    assert np.sum(s > 1e-7 * s[0]) == k
    r = s[k - 1]

    def rank_k_pinv(x):
        u, sv, vh = np.linalg.svd(x, full_matrices=False)
        return (vh[:k].T / sv[:k]) @ u[:, :k].T

    def second_differences(step):
        fd = np.zeros(m.shape[::-1] + m.shape + m.shape)
        for i in np.ndindex(*m.shape):
            for j in np.ndindex(*m.shape):
                e_i, e_j = np.zeros(m.shape), np.zeros(m.shape)
                e_i[i], e_j[j] = step, step
                fd[(...,) + i + j] = (
                    rank_k_pinv(m + e_i + e_j)
                    - rank_k_pinv(m + e_i - e_j)
                    - rank_k_pinv(m - e_i + e_j)
                    + rank_k_pinv(m - e_i - e_j)
                ) / (4 * step**2)
        return fd

    # The step**2 error terms of the two cancel.
    fd = (4 * second_differences(1e-3 * r) - second_differences(2e-3 * r)) / 3
    scale = np.max(np.abs(fd))
    # Autodiff output, at the near_singular tier for an ill-conditioned input.
    tier = "log_grad" if cond_tier(np.linalg.cond(m)) == "standard" else "near_singular"

    nestings = [
        outer(inner(backend.pinv))
        for outer in (jax.jacfwd, jax.jacrev)
        for inner in (jax.jacfwd, jax.jacrev)
    ]
    for hessian in nestings + [jax.jit(jax.hessian(backend.pinv))]:
        seen.clear()
        got = np.asarray(hessian(m))
        assert seen, "the TPU SVD route did not run"
        assert_close(got / scale, fd / scale, tier=tier, rtol=1e-6, atol=1e-6)


@requires_jax
def test_tpu_svd_route_under_jit(monkeypatch):
    jax, backend, seen = _tpu_svd_route(monkeypatch)
    m = _PANDA_J_SPACE
    tol = dict(tier=cond_tier(np.linalg.cond(m)), rtol=1e-12, atol=1e-13)

    def pinv_sum(x):
        return backend.pinv(x).sum()

    for op in (backend.svdvals, backend.svd, backend.pinv, jax.grad(pinv_sum)):
        seen.clear()
        jitted = jax.tree_util.tree_leaves(jax.jit(op)(m))
        assert seen, "the TPU SVD route did not run"
        for got, want in zip(jitted, jax.tree_util.tree_leaves(op(m))):
            assert np.isfinite(np.asarray(got)).all()
            assert_close(np.asarray(got), np.asarray(want), **tol)


@requires_jax
def test_tpu_svd_route_returns_nan_for_non_finite_input(monkeypatch):
    """A non-finite matrix gives all-NaN results, as XLA:TPU's own SVD does."""
    _, backend, seen = _tpu_svd_route(monkeypatch)
    m = _PANDA_J_SPACE.copy()
    m[2, 3] = np.inf

    for out in (backend.svdvals(m), *backend.svd(m), backend.pinv(m)):
        assert np.isnan(np.asarray(out)).all()
    assert seen


# --- float32 pinv on TPU routes through float64 -----------------------------
@requires_jax
def test_tpu_float32_pinv_matches_numpy_shapes_and_the_tpu_cutoff(monkeypatch):
    _, backend, seen = _tpu_svd_route(monkeypatch)

    cutoff = np.zeros((6, 2), dtype=np.float32)
    cutoff[3, 0] = 1.0
    cutoff[4, 1] = np.float32(1e-15)
    probe = np.array([0, 0, 0, 0, 1, 0], dtype=np.float32)
    # NumPy keeps this 1e-15 * s_max value. float32 shares the float64 route,
    # whose cutoff zeroes everything up to 1e-7 * s_max.
    assert_close(
        np.asarray(backend.pinv(cutoff)) @ probe,
        np.zeros(2, dtype=np.float32),
        tier="standard",
        rtol=1e-6,
    )

    wide = np.random.default_rng(0).standard_normal((2, 6)).astype(np.float32)
    rank_two = np.array([[1, 2, 3], [2, 4, 6], [1, 0, 1]], dtype=np.float32)
    for m in (wide, rank_two):
        out = backend.pinv(m)
        assert np.asarray(out).dtype == np.float32
        assert_close(
            np.asarray(out), np.linalg.pinv(m), tier="standard", rtol=1e-5, atol=1e-6
        )
    assert seen == [np.dtype("float64")] * 3


@requires_jax
def test_tpu_float32_pinv_under_jit(monkeypatch):
    jax, backend = _tpu_matmul_setup(monkeypatch)
    m = np.random.default_rng(1).standard_normal((4, 3)).astype(np.float32)

    assert_close(
        np.asarray(jax.jit(backend.pinv)(m)),
        np.asarray(backend.pinv(m)),
        tier="standard",
    )


@requires_jax
def test_tpu_float32_pinv_is_differentiable(monkeypatch):
    jax, backend = _tpu_matmul_setup(monkeypatch)
    m = np.array([[2, 0.5, 0], [0.1, 3, 0.2], [0, 0.4, 1.5]], dtype=np.float32)

    grad = jax.grad(lambda x: backend.pinv(x).sum())(m)

    assert grad.dtype == np.float32
    assert np.isfinite(np.asarray(grad)).all()


@requires_jax
def test_float64_pinv_on_tpu_never_drops_to_float32(monkeypatch):
    jax, backend = _tpu_matmul_setup(monkeypatch)
    m64 = np.eye(3, dtype=np.float64)

    assert "f32" not in str(jax.make_jaxpr(backend.pinv)(m64))


# --- float32 svd on TPU routes through float64 ------------------------------
@requires_jax
@pytest.mark.parametrize("full_matrices", [True, False])
def test_tpu_float32_svd_computes_in_float64_and_matches_numpy(
    monkeypatch, full_matrices
):
    _, backend, seen = _tpu_svd_route(monkeypatch)
    m = np.random.default_rng(0).standard_normal((5, 3)).astype(np.float32)

    u, s, vh = (np.asarray(x) for x in backend.svd(m, full_matrices=full_matrices))
    u_np, s_np, vh_np = np.linalg.svd(m, full_matrices=full_matrices)

    assert seen == [np.dtype("float64")]
    for got, want in ((u, u_np), (s, s_np), (vh, vh_np)):
        assert got.dtype == np.float32
        assert got.shape == want.shape
    assert_close(s, s_np, tier="standard", rtol=1e-5, atol=1e-6)
    k = s.shape[0]
    assert_close((u[:, :k] * s) @ vh[:k], m, tier="standard", rtol=1e-5, atol=1e-6)


@requires_jax
def test_tpu_float32_svd_under_jit(monkeypatch):
    jax, backend, seen = _tpu_svd_route(monkeypatch)
    m = np.random.default_rng(1).standard_normal((4, 6)).astype(np.float32)

    u, s, vh = (np.asarray(x) for x in jax.jit(backend.svd)(m))

    assert seen == [np.dtype("float64")]
    assert (u.dtype, s.dtype, vh.dtype) == (np.float32,) * 3
    assert_close((u * s) @ vh, m, tier="standard", rtol=1e-5, atol=1e-6)


# --- mass-matrix derivatives on TPU come from jax.jacfwd --------------------
def _spy_jacfwd(monkeypatch, jax):
    """Record every function ``jax.jacfwd`` is applied to."""
    differentiated = []
    real_jacfwd = jax.jacfwd

    def spy(fun, *args, **kwargs):
        differentiated.append(fun)
        return real_jacfwd(fun, *args, **kwargs)

    monkeypatch.setattr(jax, "jacfwd", spy)
    return differentiated


@requires_jax
def test_tpu_mass_matrix_derivatives_are_jacfwd_in_the_fd_layout(monkeypatch):
    """On TPU dM/dtheta is ``jax.jacfwd`` of the mass matrix; elsewhere FD.

    TPU float64 carries about 1e-8 relative error, which the central difference
    divides by its 1e-6 step (discovery finding D3). The jacfwd result keeps the
    FD layout ``[i, j, k] = dM_ij/dtheta_k``; this fixture's derivative changes
    when i and k swap, so a transposed layout cannot pass.

    The reference is the NumPy FD. Its error is eps**2 / 6 * max|M'''|
    (1e-12 / 6 * 9.1, about 1.5e-12) plus the rounding error of M divided by
    eps: with up to 100 unit roundoffs in each entry of M (max|M| = 1.64) that
    is at most 100 * 1.1e-16 * 1.64 / 1e-6, about 1.8e-8, hence atol 2e-8
    (measured 1.6e-10).
    """
    jax, _ = _tpu_matmul_setup(monkeypatch)
    from ManipulaPy.backend import jax_backend

    differentiated = _spy_jacfwd(monkeypatch, jax)
    dyn = _dynamics()
    expected = np.asarray(dyn._mass_matrix_derivatives(_THETA))
    with use_backend("jax"):
        with monkeypatch.context() as off:
            off.setattr(jax_backend, "_on_tpu", lambda: False)
            dyn._mass_matrix_derivatives(_THETA)
        assert differentiated == []
        # epsilon is unused on this route; a central difference with a 0.5
        # step would be off by more than 0.1 here.
        observed = np.asarray(dyn._mass_matrix_derivatives(_THETA, epsilon=0.5))

    assert differentiated == [dyn.mass_matrix]
    assert observed.shape == expected.shape == (3, 3, 3)
    assert observed.dtype == np.float64
    assert not np.allclose(expected, expected.transpose(2, 1, 0), atol=1e-3)
    assert_close(observed, expected, tier="log_grad", rtol=0.0, atol=2e-8)


@requires_jax
@pytest.mark.parametrize(
    "call",
    [
        pytest.param(
            lambda d: d.velocity_quadratic_forces(_THETA, np.array([0.1, 0.2, -0.1])),
            id="velocity_quadratic_forces",
        ),
        pytest.param(
            lambda d: d.inverse_dynamics(
                _THETA,
                np.array([0.1, 0.2, -0.1]),
                np.array([0.05, -0.05, 0.1]),
                np.array([0.0, 0.0, -9.81]),
                np.zeros(6),
            ),
            id="inverse_dynamics",
        ),
        pytest.param(
            lambda d: d.forward_dynamics(
                _THETA,
                np.array([0.1, 0.2, -0.1]),
                np.array([1.0, 0.5, -0.3]),
                np.array([0.0, 0.0, -9.81]),
                np.zeros(6),
            ),
            id="forward_dynamics",
        ),
    ],
)
def test_tpu_velocity_dynamics_match_numpy_on_the_jacfwd_route(monkeypatch, call):
    """The velocity-dependent dynamics match NumPy with dM/dtheta from jacfwd.

    These are the calls of ``test_core_math_matches_numpy_under_jax`` that D3
    put off on TPU, at that test's tolerance.
    """
    jax, _ = _tpu_matmul_setup(monkeypatch)
    differentiated = _spy_jacfwd(monkeypatch, jax)
    dyn = _dynamics()

    expected = np.asarray(call(dyn))
    with use_backend("jax"):
        observed = np.asarray(call(dyn))

    assert differentiated == [dyn.mass_matrix]
    assert_close(observed, expected, rtol=1e-8, atol=1e-10, tier="standard")


# --- the shared TPU check -----------------------------------------------------
def test_tpu_check_is_shared_from_the_backend_without_importing_jax(monkeypatch):
    """Dynamics, the log code and the IK share one TPU check.

    It lives under ``ManipulaPy.backend`` so ``utils`` and ``kinematics`` need
    not import ``dynamics``; ``dynamics.cache`` keeps the name, which
    ``_mass_matrix_derivatives`` calls. The check looks the JAX backend up in
    ``sys.modules`` and never imports it, so a NumPy-only install stays
    NumPy-only and runs on other backends never set JAX's x64 flag.
    """
    from ManipulaPy.backend import _platform
    from ManipulaPy.backend.numpy_backend import NumpyBackend
    from ManipulaPy.dynamics import cache

    monkeypatch.delitem(sys.modules, "ManipulaPy.backend.jax_backend", raising=False)

    assert cache._is_jax_on_tpu is _platform._is_jax_on_tpu
    assert _platform._is_jax_on_tpu(NumpyBackend()) is False
    assert "ManipulaPy.backend.jax_backend" not in sys.modules


@requires_jax
def test_tpu_check_is_true_only_for_the_jax_backend_on_a_tpu(monkeypatch):
    from ManipulaPy.backend import jax_backend
    from ManipulaPy.backend._platform import _is_jax_on_tpu
    from ManipulaPy.backend.numpy_backend import NumpyBackend

    monkeypatch.setattr(jax_backend, "_on_tpu", lambda: False)
    assert _is_jax_on_tpu(jax_backend.JaxBackend()) is False
    monkeypatch.setattr(jax_backend, "_on_tpu", lambda: True)
    assert _is_jax_on_tpu(jax_backend.JaxBackend()) is True
    assert _is_jax_on_tpu(NumpyBackend()) is False


# --- the IK's rotation-error angle on TPU (findings D6, D7) -------------------
# FK errors the TPU v5e diagnostic run measured. Where the D6 solve stopped,
# trace(R_err) was 9.2e-9 above 3. At the first iteration of the [axis0]
# half-turn solve (D7), R_err had this diagonal and this vee(R_err - R_err^T).
_D6_TRACE_EXCESS = 9.2e-9
_D6_ARCCOS_EXCESS = 1e-6  # >> the TPU's own FK trace error
_D7_R_ERR_DIAG = (1.0000000227056347, -0.9999999865243359, -0.9999999997124598)
_D7_VEE = (5.3822869913668255e-09, 1.78405085821641e-09, -2.696330039125318e-10)
_IK_SEED = np.array([0.15, -0.25, 0.35])
_IK_WEIGHTS = [
    pytest.param({}, id="unweighted"),
    pytest.param(dict(weight_orientation=1.0, weight_position=2.0), id="weighted"),
]


def _offset_rotation_error(monkeypatch, robot, T_desired, offset):
    """Make the IK's ``R_err = R^T R_desired`` come out ``offset`` larger.

    FK's rotation ``R`` gets ``R_desired offset^T`` added, so ``R_err`` gains
    exactly ``offset`` at every joint vector. This puts the TPU's FK error on
    any platform; FK's position and the Jacobian are untouched. Returns the
    list of joint vectors FK is then called at.
    """
    fk = robot.forward_kinematics
    pad = np.zeros((4, 4))
    pad[:3, :3] = np.asarray(T_desired)[:3, :3] @ np.asarray(offset).T
    iterates = []

    def offset_fk(theta, frame="space"):
        iterates.append(np.asarray(theta))
        return fk(theta, frame=frame) + pad

    monkeypatch.setattr(robot, "forward_kinematics", offset_fk)
    return iterates


def _record_values(monkeypatch, owner, name):
    """Record the value of every call of ``owner.name``, which still runs."""
    values = []
    original = getattr(owner, name)

    def recorded(*args):
        value = original(*args)
        values.append(float(value))
        return value

    monkeypatch.setattr(owner, name, recorded)
    return values


def _solve_reading_angles(monkeypatch, robot, T_desired, seed, tpu, **kwargs):
    """Solve the IK under JAX with the TPU check patched to ``tpu``.

    Returns ``(theta, success, iterations)`` and the values of every
    ``arccos`` and ``arctan2`` call, which in the IK come only from the
    rotation-error angle.
    """
    from ManipulaPy.backend import jax_backend

    with monkeypatch.context() as patch:
        patch.setattr(jax_backend, "_on_tpu", lambda: tpu)
        angles = {
            name: _record_values(patch, jax_backend.JaxBackend, name)
            for name in ("arccos", "arctan2")
        }
        with use_backend("jax"):
            theta, success, iterations = robot.iterative_inverse_kinematics(
                T_desired, seed, **kwargs
            )
    return (np.asarray(theta), success, iterations), angles


def _host_rotation_angle(theta, T_desired):
    """|log3| of the rotation from ``theta``'s pose to ``T_desired``, in NumPy."""
    T = _robot().forward_kinematics(np.asarray(theta), frame="space")
    R_err = T[:3, :3].T @ np.asarray(T_desired)[:3, :3]
    return float(np.linalg.norm(skew_symmetric_to_vector(MatrixLog3(R_err))))


@requires_jax
@pytest.mark.parametrize("weights", _IK_WEIGHTS)
def test_tpu_ik_rotation_error_takes_the_atan2_angle(monkeypatch, weights):
    """On a TPU the IK reads its rotation error with atan2 and solves as NumPy.

    There the angle is ``_log_angle``'s ``atan2(|vee(R_err - R_err^T)| / 2,
    cos)``, not ``arccos(cos)`` (findings D6, D7). Forced on CPU, the route
    takes NumPy's iteration count and joint vector, at the tolerance of
    ``test_iterative_inverse_kinematics_runs_under_jax``. JAX off a TPU, and
    the NumPy backend even with the TPU check patched, keep ``arccos``.
    """
    from ManipulaPy.backend import jax_backend
    from ManipulaPy.backend.numpy_backend import NumpyBackend

    robot = _robot()
    T_desired = robot.forward_kinematics(_THETA, frame="space")
    with monkeypatch.context() as patch:
        patch.setattr(jax_backend, "_on_tpu", lambda: True)
        numpy_angles = {
            name: _record_values(patch, NumpyBackend, name)
            for name in ("arccos", "arctan2")
        }
        theta_np, ok_np, iterations_np = robot.iterative_inverse_kinematics(
            T_desired, _IK_SEED, **weights
        )
    (theta, ok, iterations), angles = _solve_reading_angles(
        monkeypatch, robot, T_desired, _IK_SEED, True, **weights
    )
    _, off_tpu_angles = _solve_reading_angles(
        monkeypatch, robot, T_desired, _IK_SEED, False, max_iterations=1, **weights
    )

    assert numpy_angles["arctan2"] == [] and numpy_angles["arccos"]
    assert off_tpu_angles["arctan2"] == [] and off_tpu_angles["arccos"]
    assert angles["arccos"] == [] and len(angles["arctan2"]) == iterations
    assert ok_np and ok and iterations == iterations_np
    assert_close(theta, np.asarray(theta_np), tier="standard", rtol=1e-6)


# The clipped arccos reads a rotation error below sqrt(9.2e-9) = 9.6e-5 rad as
# 0, which ends the solve early only at an iterate whose position error is
# already inside ``ev``. The end-effector Jacobian step (1.5.0) converges in 3
# iterations at the default damping and leaves no such iterate; damping 0.3
# makes the last approach linear, so one iterate lands there and D6 shows.
_D6_IK_KWARGS = [
    pytest.param(dict(damping=0.3), id="unweighted"),
    pytest.param(
        dict(damping=0.3, weight_orientation=1.0, weight_position=2.0),
        id="weighted",
    ),
]


@requires_jax
@pytest.mark.parametrize("weights", _D6_IK_KWARGS)
def test_tpu_ik_stopping_sees_sub_microradian_rotation(monkeypatch, weights):
    """With the TPU's FK trace error the atan2 angle stops the IK where NumPy does.

    Finding D6: on the TPU v5e run FK left trace(R_err) at 3 + 9.2e-9 where
    the pose was 1.36e-6 rad from the target. ``arccos`` read the clipped
    trace as a rotation error of 0, so the solver of the time stopped one
    iteration before NumPy (10 vs 11, weighted 15 vs 16) and reported success
    with a rotation error above ``eomg``. That trace error, injected here,
    does the same on the arccos route (see ``_D6_IK_KWARGS``).

    It leaves vee(R_err - R_err^T) exact, so at every iterate the atan2 angle
    reads the pose's rotation error (|log3| on the host, without the
    injection), and the solve takes NumPy's iterations and joint vector. The
    injection raises cos by half the trace excess, 4.6e-9 (less where the
    clip holds it at 1), and d atan2(s, cos) / d cos = -sin(theta), so the
    angle moves by at most 4.6e-9 * sin(theta), a relative 4.6e-9; hence
    rtol 1e-7.
    """
    robot = _robot()
    T_desired = np.asarray(robot.forward_kinematics(_THETA, frame="space"))
    theta_np, ok_np, iterations_np = robot.iterative_inverse_kinematics(
        T_desired, _IK_SEED, **weights
    )
    # The arccos demonstration injects an excess far above a TPU's own FK
    # error (a few 1e-8, of either sign), so the device's noise cannot change
    # where the arccos route stops. The atan2 solve gets the measured D6 excess.
    with monkeypatch.context() as patch:
        _offset_rotation_error(
            patch, robot, T_desired, _D6_ARCCOS_EXCESS / 3 * np.eye(3)
        )
        (theta_acos, ok_acos, iterations_acos), acos = _solve_reading_angles(
            patch, robot, T_desired, _IK_SEED, False, **weights
        )
    iterates = _offset_rotation_error(
        monkeypatch, robot, T_desired, _D6_TRACE_EXCESS / 3 * np.eye(3)
    )
    (theta, ok, iterations), atan2 = _solve_reading_angles(
        monkeypatch, robot, T_desired, _IK_SEED, True, **weights
    )

    eomg = 1e-6  # the solver's default
    # The arccos route reproduces D6: it reads 0 and stops short of eomg.
    assert ok_acos and iterations_acos < iterations_np
    assert acos["arccos"][-1] == 0.0
    assert _host_rotation_angle(theta_acos, T_desired) > eomg
    # The atan2 route stops where NumPy does, inside eomg.
    assert ok_np and ok and iterations == iterations_np
    assert _host_rotation_angle(theta, T_desired) < eomg
    assert_close(theta, np.asarray(theta_np), tier="standard", rtol=1e-6)
    assert_close(
        atan2["arctan2"],
        [_host_rotation_angle(t, T_desired) for t in iterates],
        tier="near_singular",
        rtol=1e-7,
    )


@requires_jax
def test_tpu_ik_half_turn_branch_survives_trace_noise(monkeypatch):
    """At a half turn with the TPU's FK error the atan2 angle keeps NumPy's branch.

    Finding D7: on the TPU v5e run R_err at the first iteration of
    ``test_iterative_inverse_kinematics_exact_half_turn_branch[axis0]`` had
    trace -1 + 3.6e-8 and |vee| = 5.7e-9. ``arccos`` read pi - 1.9e-4, so
    the solver took the generic branch with vee's noise as its axis, and
    theta after three iterations was 0.30 rad from NumPy's. That R_err,
    injected here, does the same on the arccos route. The atan2 angle reads
    pi - |vee| / 2 = pi - 2.8e-9, inside the branch's 1e-6 of pi, and
    argmax(diag(R_err)) = 0 gives NumPy's axis e_x.

    The injected error, at most 2.3e-8 in any entry of R_err, stays in every
    iteration, so each step may move theta from NumPy's by that order
    (measured 1.3e-9 after three); 1e-6 bounds the three steps with margin.
    """
    robot = _robot()
    seed = np.array([0.1, -0.2, 0.15])
    pose = np.asarray(robot.forward_kinematics(seed, frame="space"))
    T_desired = pose @ np.diag([1.0, -1.0, -1.0, 1.0])
    theta_np, _, _ = robot.iterative_inverse_kinematics(
        T_desired, seed, max_iterations=3
    )
    v = _D7_VEE
    skew = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    offset = np.diag(_D7_R_ERR_DIAG) - np.diag([1.0, -1.0, -1.0]) + skew / 2
    _offset_rotation_error(monkeypatch, robot, T_desired, offset)

    (theta_acos, _, _), acos = _solve_reading_angles(
        monkeypatch, robot, T_desired, seed, False, max_iterations=3
    )
    (theta, _, _), atan2 = _solve_reading_angles(
        monkeypatch, robot, T_desired, seed, True, max_iterations=3
    )

    assert np.pi - acos["arccos"][0] > 1e-4
    assert np.max(np.abs(theta_acos - np.asarray(theta_np))) > 0.1
    assert_close(
        theta, np.asarray(theta_np), tier="near_singular", rtol=1e-6, atol=1e-6
    )
    assert abs(np.pi - atan2["arctan2"][0]) < 1e-6


@requires_jax
def test_inverse_dynamics_trajectory_cpu_is_differentiable_under_jax():
    """``jax.grad`` traces through the planner's CPU path (no host conversion)."""
    import jax
    import jax.numpy as jnp

    planner = OptimizedTrajectoryPlanning(
        None, "nonexistent.urdf", _dynamics(), _JOINT_LIMITS, use_cuda=False
    )
    theta_np = np.array([[0.1, -0.2, 0.3], [0.2, 0.1, -0.1]])
    zeros = jnp.zeros_like(jnp.asarray(theta_np))

    with use_backend("jax"):
        grad = jax.grad(
            lambda theta: planner.inverse_dynamics_trajectory(theta, zeros, zeros).sum()
        )(jnp.asarray(theta_np))

    grad = np.asarray(grad)
    assert grad.shape == theta_np.shape
    assert np.all(np.isfinite(grad)) and np.any(grad != 0.0)
