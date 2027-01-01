#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fail-closed numerical contract for a Google Cloud TPU.

The contract is fail-closed: this module has no skip path.  It runs on a real
TPU v5e through ``scripts/run_tpu_contract_colab.py`` or ``tpu-release.yml`` and
must pass with zero skips.  Running it on a CPU or GPU fails the platform
assertion instead of silently validating a fallback device.

float64 on a TPU is emulated with float32 words and float32's exponent range,
so the comparisons go through ``assert_close`` with the TPU tiers from
``tests/_tpu_tolerance.py`` (see the Backends user guide) instead of
float64-exact tolerances.  Integer matmul stays exact.

Hosted CI still excludes this file with ``--ignore`` in ``test.yml``.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ManipulaPy.ManipulaPy_data import get_robot_urdf
from ManipulaPy.backend import use_backend
from ManipulaPy.backend.jax_backend import JaxBackend
from ManipulaPy.kinematics import SerialManipulator
from ManipulaPy.urdf_processor import URDFToSerialManipulator
from tests._tpu_tolerance import assert_close, cond_tier

pytestmark = pytest.mark.tpu


_SLIST = np.array(
    [
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, -0.3, 0.0, 0.2],
        [1.0, 0.0, 0.0, 0.0, 0.4, -0.1],
    ],
    dtype=np.float64,
).T
_HOME = np.array(
    [
        [1.0, 0.0, 0.0, 0.7],
        [0.0, 1.0, 0.0, 0.2],
        [0.0, 0.0, 1.0, 0.5],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
_THETA = np.array([0.2, -0.3, 0.4], dtype=np.float64)


def _sync(value):
    """Wait for one JAX value and return it for assertions."""
    value.block_until_ready()
    return value


def _robot() -> SerialManipulator:
    return SerialManipulator(
        M_list=_HOME,
        omega_list=_SLIST[:3, :],
        S_list=_SLIST,
        B_list=_SLIST.copy(),
        joint_limits=[(-3.0, 3.0)] * 3,
    )


@pytest.fixture(scope="module")
def panda_contract():
    """One stored Panda dynamics row plus the corresponding live objects."""
    golden_path = Path(__file__).parent / "data" / "dynamics_golden_panda.npz"
    data = dict(np.load(golden_path))
    processor = URDFToSerialManipulator(
        get_robot_urdf("panda"),
        load_meshes=False,
        tip_link="panda_leftfinger",  # the 8-joint chain of the goldens
    )
    return processor.serial_manipulator, processor.dynamics, data


def test_running_on_real_tpu():
    devices = jax.devices()
    assert devices
    assert all(device.platform == "tpu" for device in devices)


def test_float64_jit_executes_on_tpu():
    x = jax.device_put(jnp.array([1.0, 2.0], dtype=jnp.float64))
    result = _sync(jax.jit(lambda value: value @ value)(x))
    assert result.dtype == jnp.float64
    assert result.device.platform == "tpu"
    assert_close(np.asarray(result), 5.0, tier="standard", rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("dtype", "expected_dtype"),
    [
        pytest.param(jnp.float32, jnp.float32, id="float32"),
        pytest.param(jnp.float64, jnp.float64, id="float64"),
        pytest.param(jnp.int64, jnp.int64, id="int64"),
    ],
)
def test_matmul_real_dtype_contract(dtype, expected_dtype):
    backend = JaxBackend()
    left = np.array([[1, 2], [3, 4]], dtype=np.dtype(dtype))
    right = np.array([[2, 0], [1, 2]], dtype=np.dtype(dtype))
    result = _sync(backend.matmul(left, right))
    assert result.dtype == expected_dtype
    assert result.device.platform == "tpu"
    np.testing.assert_array_equal(np.asarray(result), [[4, 4], [10, 8]])


def test_svd_float64_matches_numpy():
    matrix = np.array([[3.0, 1.0], [1.0, 3.0]], dtype=np.float64)
    expected = np.linalg.svd(matrix, full_matrices=False)
    u, singular, vh = JaxBackend().svd(matrix, full_matrices=False)
    u, singular, vh = _sync(u), _sync(singular), _sync(vh)
    reconstructed = _sync((u * singular) @ vh)
    assert reconstructed.dtype == jnp.float64
    assert_close(
        np.asarray(reconstructed), matrix, tier="standard", rtol=1e-12, atol=1e-12
    )
    assert_close(
        np.asarray(singular), expected[1], tier="standard", rtol=1e-12, atol=1e-12
    )


def test_solve_float64_matches_numpy():
    matrix = np.array([[4.0, 1.0], [2.0, 3.0]], dtype=np.float64)
    vector = np.array([1.0, 2.0], dtype=np.float64)
    result = _sync(JaxBackend().solve(matrix, vector))
    assert result.dtype == jnp.float64
    assert_close(
        np.asarray(result),
        np.linalg.solve(matrix, vector),
        tier="standard",
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("operation", ["inv", "pinv"])
def test_inverse_operations_float64_match_numpy(operation):
    matrix = np.array([[4.0, 1.0], [2.0, 3.0]], dtype=np.float64)
    backend = JaxBackend()
    result = _sync(getattr(backend, operation)(matrix))
    expected = getattr(np.linalg, operation)(matrix)
    assert result.dtype == jnp.float64
    assert_close(np.asarray(result), expected, tier="standard", rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("frame", ["space", "body"])
def test_pinv_float64_of_a_singular_jacobian_matches_numpy(panda_contract, frame):
    """pinv must zero a singular Jacobian's null singular value, as NumPy does.

    No Panda joint axis has an x component at the zero configuration, so J has
    rank 5 in either frame. J comes from the host, so only ``pinv`` runs on the
    TPU. NumPy drops singular values below 1e-15 * max. XLA:TPU's own float64
    SVD returned the body Jacobian's null value at 9.8e-15 * max, above that
    cutoff, so pinv inverted it, and NaN for the space Jacobian, whose first
    row is exactly zero.
    """
    robot, _, data = panda_contract
    theta = np.zeros_like(data["thetas"][0])
    jacobian = np.asarray(robot.jacobian(theta, frame=frame))
    assert np.linalg.matrix_rank(jacobian) < min(jacobian.shape)
    result = _sync(JaxBackend().pinv(jacobian))
    assert result.dtype == jnp.float64
    assert_close(
        np.asarray(result),
        np.linalg.pinv(jacobian),
        tier=cond_tier(np.linalg.cond(jacobian)),
        rtol=1e-11,
        atol=1e-12,
    )
    assert result.device.platform == "tpu"


@pytest.mark.parametrize("frame", ["space", "body"])
def test_svd_float64_of_a_singular_jacobian_matches_numpy(panda_contract, frame):
    """svd of the rank-5 Panda Jacobian is finite and a valid SVD, like NumPy's.

    The space Jacobian's exactly zero first row made XLA:TPU's own float64 SVD
    return NaN. U and V are unique only up to signs, so the test compares the
    singular values, the reconstruction and the orthonormality of U and V.
    """
    robot, _, data = panda_contract
    theta = np.zeros_like(data["thetas"][0])
    jacobian = np.asarray(robot.jacobian(theta, frame=frame))
    assert np.linalg.matrix_rank(jacobian) < min(jacobian.shape)
    tol = dict(tier=cond_tier(np.linalg.cond(jacobian)), rtol=1e-11, atol=1e-12)
    expected = np.linalg.svd(jacobian, compute_uv=False)
    results = []
    for full_matrices in (False, True):
        usv = [
            _sync(x) for x in JaxBackend().svd(jacobian, full_matrices=full_matrices)
        ]
        results += usv
        assert all(x.dtype == jnp.float64 for x in usv)
        u, singular, vh = (np.asarray(x) for x in usv)
        assert_close(singular, expected, **tol)
        k = singular.shape[0]
        assert_close((u[:, :k] * singular) @ vh[:k], jacobian, **tol)
        assert_close(u.T @ u, np.eye(u.shape[1]), **tol)
        assert_close(vh @ vh.T, np.eye(vh.shape[0]), **tol)
    assert all(x.device.platform == "tpu" for x in results)


@pytest.mark.parametrize("frame", ["space", "body"])
def test_svdvals_float64_of_a_singular_jacobian_matches_numpy(panda_contract, frame):
    """svdvals of the rank-5 Panda Jacobian is finite and matches NumPy's.

    The space Jacobian's exactly zero first row made XLA:TPU's own float64 SVD
    return four NaN singular values.
    """
    robot, _, data = panda_contract
    theta = np.zeros_like(data["thetas"][0])
    jacobian = np.asarray(robot.jacobian(theta, frame=frame))
    assert np.linalg.matrix_rank(jacobian) < min(jacobian.shape)
    result = _sync(JaxBackend().svdvals(jacobian))
    assert result.dtype == jnp.float64
    assert_close(
        np.asarray(result),
        np.linalg.svd(jacobian, compute_uv=False),
        tier=cond_tier(np.linalg.cond(jacobian)),
        rtol=1e-11,
        atol=1e-12,
    )
    assert result.device.platform == "tpu"


@pytest.mark.parametrize("operation", ["fk", "jacobian"])
def test_robot_kinematics_match_numpy(operation):
    robot = _robot()
    if operation == "fk":
        expected = np.asarray(robot.forward_kinematics(_THETA, frame="space"))
        with use_backend("jax"):
            result = _sync(robot.forward_kinematics(_THETA, frame="space"))
    else:
        expected = np.asarray(robot.jacobian(_THETA, frame="space"))
        with use_backend("jax"):
            result = _sync(robot.jacobian(_THETA, frame="space"))
    assert result.dtype == jnp.float64
    assert result.device.platform == "tpu"
    assert_close(np.asarray(result), expected, tier="standard", rtol=1e-10, atol=1e-11)


def test_panda_mass_matrix_matches_stored_golden(panda_contract):
    _, dynamics, data = panda_contract
    theta = data["thetas"][0]
    with use_backend("jax"):
        result = _sync(dynamics.mass_matrix(theta))
    assert result.dtype == jnp.float64
    assert result.device.platform == "tpu"
    assert_close(
        np.asarray(result),
        data["mass_matrix"][0],
        tier="standard",
        rtol=1e-7,
        atol=1e-9,
    )


def test_panda_inverse_dynamics_matches_stored_golden(panda_contract):
    _, dynamics, data = panda_contract
    with use_backend("jax"):
        result = _sync(
            dynamics.inverse_dynamics(
                data["thetas"][0],
                data["dthetas"][0],
                data["ddthetas"][0],
                data["g"],
                data["ftips"][0],
            )
        )
    assert result.dtype == jnp.float64
    assert result.device.platform == "tpu"
    assert_close(
        np.asarray(result),
        data["inverse_dynamics"][0],
        tier="standard",
        rtol=1e-7,
        atol=1e-8,
    )


def test_jitted_forward_kinematics_matches_numpy_reference():
    robot = _robot()
    expected = np.asarray(robot.forward_kinematics(_THETA, frame="space"))
    with use_backend("jax"):
        theta = jnp.asarray(_THETA)
        compiled = _sync(
            jax.jit(lambda q: robot.forward_kinematics(q, frame="space"))(theta)
        )
    assert_close(
        np.asarray(compiled), expected, tier="standard", rtol=1e-11, atol=1e-12
    )
    assert compiled.device.platform == "tpu"


def test_jacrev_forward_kinematics_runs_on_tpu():
    robot = _robot()
    step = 1e-6
    columns = []
    for index in range(_THETA.size):
        delta = np.zeros_like(_THETA)
        delta[index] = step
        plus = np.asarray(
            robot.forward_kinematics(_THETA + delta, frame="space")
        ).reshape(-1)
        minus = np.asarray(
            robot.forward_kinematics(_THETA - delta, frame="space")
        ).reshape(-1)
        columns.append((plus - minus) / (2 * step))
    expected = np.stack(columns, axis=1)
    with use_backend("jax"):
        theta = jnp.asarray(_THETA)
        jacobian = _sync(
            jax.jacrev(
                lambda q: robot.forward_kinematics(q, frame="space").reshape(-1)
            )(theta)
        )
    assert jacobian.dtype == jnp.float64
    assert jacobian.shape == (16, 3)
    assert_close(np.asarray(jacobian), expected, tier="log_grad", rtol=1e-5, atol=1e-7)
    assert jacobian.device.platform == "tpu"


def test_complex_input_fails_before_tpu_transfer():
    backend = JaxBackend()
    with pytest.raises(TypeError, match="complex.*TPU"):
        backend.to_device(np.array([1.0 + 2.0j], dtype=np.complex128))


@pytest.mark.parametrize("constructor", ["array", "asarray"])
def test_complex_source_cannot_be_masked_by_requested_real_dtype(constructor):
    backend = JaxBackend()
    source = np.array([1.0 + 2.0j], dtype=np.complex128)
    with pytest.raises(TypeError, match="complex.*TPU"):
        getattr(backend, constructor)(source, dtype=jnp.float64)


def test_int64_matmul_is_exact_for_large_values_on_tpu():
    backend = JaxBackend()
    rng = np.random.default_rng(0)
    left = rng.integers(-(2**40), 2**40, size=(3, 4), dtype=np.int64)
    right = rng.integers(-(2**40), 2**40, size=(4, 2), dtype=np.int64)
    result = _sync(backend.matmul(left, right))
    assert result.dtype == jnp.int64
    assert result.device.platform == "tpu"
    np.testing.assert_array_equal(np.asarray(result), np.matmul(left, right))

    # 2**63 wraps to int64 min in NumPy; the TPU path must wrap identically.
    big = np.array([[2**62, 2**62]], dtype=np.int64)
    two = np.array([[2], [2]], dtype=np.int64)
    wrapped = _sync(backend.matmul(big, two))
    np.testing.assert_array_equal(np.asarray(wrapped), np.matmul(big, two))


def test_int64_matmul_vector_and_batched_shapes_on_tpu():
    backend = JaxBackend()
    rng = np.random.default_rng(1)

    def ints(*shape):
        return rng.integers(-1000, 1000, size=shape, dtype=np.int64)

    for shape_a, shape_b in [
        ((4,), (4, 3)),
        ((3, 4), (4,)),
        ((4,), (4,)),
        ((2, 3, 4), (4, 5)),
        ((2, 3, 4), (2, 4, 5)),
    ]:
        left, right = ints(*shape_a), ints(*shape_b)
        expected = np.matmul(left, right)
        result = _sync(backend.matmul(left, right))
        assert result.dtype == jnp.int64, (shape_a, shape_b)
        assert result.device.platform == "tpu", (shape_a, shape_b)
        assert result.shape == expected.shape, (shape_a, shape_b)
        np.testing.assert_array_equal(np.asarray(result), expected)


def test_float32_pinv_runs_and_matches_numpy_on_tpu():
    backend = JaxBackend()
    wide = np.random.default_rng(0).standard_normal((2, 6)).astype(np.float32)
    rank_two = np.array([[1, 2, 3], [2, 4, 6], [1, 0, 1]], dtype=np.float32)
    for matrix in (wide, rank_two):
        result = _sync(backend.pinv(matrix))
        assert result.dtype == jnp.float32
        assert result.device.platform == "tpu"
        assert_close(
            np.asarray(result),
            np.linalg.pinv(matrix),
            tier="standard",
            rtol=1e-5,
            atol=1e-6,
        )


def test_float32_svd_runs_and_matches_numpy_on_tpu():
    backend = JaxBackend()
    matrix = np.random.default_rng(0).standard_normal((5, 3)).astype(np.float32)
    for full_matrices in (True, False):
        u, s, vh = (_sync(x) for x in backend.svd(matrix, full_matrices=full_matrices))
        expected = np.linalg.svd(matrix, full_matrices=full_matrices)
        for got, want in zip((u, s, vh), expected):
            assert got.dtype == jnp.float32
            assert got.device.platform == "tpu"
            assert got.shape == want.shape
        assert_close(np.asarray(s), expected[1], tier="standard", rtol=1e-5, atol=1e-6)
        k = s.shape[0]
        assert_close(
            (np.asarray(u)[:, :k] * np.asarray(s)) @ np.asarray(vh)[:k],
            matrix,
            tier="standard",
            rtol=1e-5,
            atol=1e-6,
        )
