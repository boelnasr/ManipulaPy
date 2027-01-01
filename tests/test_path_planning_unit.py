#!/usr/bin/env python3
"""
CPU-only unit tests for key methods in path_planning. No CUDA or URDF required.
"""

import numpy as np
import pytest

from ManipulaPy import cuda_kernels
from ManipulaPy.backend import use_backend
from ManipulaPy.path_planning import OptimizedTrajectoryPlanning, _traj_cpu_njit


class StubManipulator:
    """Placeholder serial manipulator (not used in tested code paths)."""

    pass


class MockDynamics:
    """Lightweight dynamics stub with trivial affine/linear models."""

    def __init__(self, n: int = 2) -> None:
        """Initialize mock dynamics with ``n`` joints and placeholder matrices."""
        self.n = n
        self.Glist = np.ones((n, n, n), dtype=np.float32)
        self.S_list = np.eye(6, n, dtype=np.float32)
        self.M_list = np.eye(4, dtype=np.float32)

    def inverse_dynamics(self, q, dq, ddq, g, Ftip) -> np.ndarray:
        """Return a simple affine torque model: ``ddq`` plus a gravity bias."""
        # Simple affine model: ddq + gravity bias
        return np.asarray(ddq, dtype=np.float32) + 0.1

    def forward_dynamics(self, q, dq, tau, g, Ftip) -> np.ndarray:
        """Return a simple linear acceleration model: ``tau`` minus small damping."""
        # Simple linear response: tau minus small damping
        return np.asarray(tau, dtype=np.float32) - 0.05


@pytest.fixture
def planner() -> OptimizedTrajectoryPlanning:
    """Provide a CPU-only 2-joint trajectory planner for the tests."""
    joint_limits = [(-1.0, 1.0), (-2.0, 2.0)]
    return OptimizedTrajectoryPlanning(
        StubManipulator(),
        "nonexistent.urdf",
        MockDynamics(n=2),
        joint_limits,
        use_cuda=False,
    )


def test_joint_trajectory_cpu_path(planner: OptimizedTrajectoryPlanning) -> None:
    """Joint trajectory on the CPU path respects endpoints and updates stats."""
    result = planner.joint_trajectory(
        thetastart=[0.0, 0.5],
        thetaend=[1.0, -0.5],
        Tf=1.0,
        N=4,
        method=3,  # cubic
    )
    pos = result["positions"]
    vel = result["velocities"]
    acc = result["accelerations"]

    assert pos.shape == (4, 2)
    # Endpoints on a limit are valid.
    assert np.allclose(pos[0], [0.0, 0.5])
    assert np.allclose(pos[-1], [1.0, -0.5])
    # CPU path used
    assert planner.performance_stats["cpu_calls"] >= 1
    assert planner.performance_stats["gpu_calls"] == 0


def test_batch_joint_trajectory_cpu(planner: OptimizedTrajectoryPlanning) -> None:
    """Batched CPU joint trajectory matches the direct CPU generator."""
    start_batch = np.array([[0.0, 0.0], [0.5, -0.5]], dtype=np.float32)
    end_batch = np.array([[1.0, 1.0], [-0.5, 0.5]], dtype=np.float32)
    res = planner.batch_joint_trajectory(start_batch, end_batch, Tf=1.0, N=3, method=3)
    pos = res["positions"]
    assert pos.shape == (2, 3, 2)
    # Compare first trajectory to direct CPU generator
    expected, _, _ = _traj_cpu_njit(start_batch[0], end_batch[0], 1.0, 3, 3)
    assert np.allclose(pos[0], expected)


@pytest.mark.parametrize("method", [3, 5])
@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize(
    "endpoint, value", [("start", -2.1), ("end", 2.00000001), ("end", np.nan)]
)
def test_invalid_endpoint_rejected_before_dispatch(
    planner, monkeypatch, method, batch, endpoint, value
):
    start = np.zeros((2, 2))
    end = np.ones_like(start)
    (start if endpoint == "start" else end)[1, 1] = value
    planner.cuda_available = True
    monkeypatch.setattr(
        planner, "_should_use_gpu", lambda *_: pytest.fail("dispatched invalid request")
    )
    with pytest.raises(ValueError, match=rf"{endpoint}.*joint 1"):
        if batch:
            planner.batch_joint_trajectory(start, end, 1.0, 4, method)
        else:
            planner.joint_trajectory(start[1], end[1], 1.0, 4, method)


def test_decimal_joint_limit_accepts_boundary_but_rejects_float64_excess():
    planner = OptimizedTrajectoryPlanning(
        None, "nonexistent.urdf", None, [(-0.7, 0.7)], use_cuda=False
    )
    for dtype in (np.float32, np.float64):
        start, end = np.array([[-0.7], [0.7]], dtype=dtype)
        path = planner.joint_trajectory(start, end, 1.0, 5, 5)
        np.testing.assert_array_equal(
            path["positions"][[0, -1], 0], np.float32([-0.7, 0.7])
        )
    with pytest.raises(ValueError, match="thetaend"):
        planner.joint_trajectory([0.0], [np.nextafter(0.7, 1.0)], 1.0, 5, 5)


def test_benchmark_respects_offset_limits_and_skips_unsupported_sizes():
    planner = OptimizedTrajectoryPlanning(
        None, "nonexistent.urdf", None, [(2.0, 2.1)], use_cuda=False
    )
    cases = [
        {"name": "valid", "N": 4, "joints": 1},
        {"name": "too large", "N": 4, "joints": 2},
    ]
    results = planner.benchmark_performance(test_cases=cases)
    assert set(results) == {"valid"}
    assert results["valid"]["trajectory_shape"] == (4, 1)


def test_joint_stops_remove_only_outward_velocity_including_initial_state(planner):
    q = np.array([1.0, -2.0])
    v = np.array([1.0, 1.0])
    res = planner.forward_dynamics_trajectory(
        q, v, np.full((2, 2), 0.05), np.zeros(3), np.zeros((2, 6)), 0.5, 1
    )
    np.testing.assert_array_equal(res["velocities"], [[0.0, 1.0], [0.0, 1.0]])
    np.testing.assert_array_equal(res["positions"], [[1.0, -2.0], [1.0, -1.5]])
    np.testing.assert_array_equal(v, [1.0, 1.0])


def test_joint_stops_project_every_substep_and_allow_reversal(planner):
    seen = []

    def acceleration(q, v, tau, g, f):
        seen.append(v.copy())
        return tau

    planner.dynamics.forward_dynamics = acceleration
    res = planner.forward_dynamics_trajectory(
        np.array([0.75, -1.75]),
        np.array([1.0, -2.0]),
        np.array([[0.0, 0.0], [0.0, 0.0], [-1.0, 1.0]]),
        np.zeros(3),
        np.zeros((3, 6)),
        0.5,
        2,
    )
    np.testing.assert_array_equal(seen[1], [0.0, 0.0])
    np.testing.assert_array_equal(res["velocities"][1:], [[0.0, 0.0], [-0.5, 0.5]])
    np.testing.assert_array_equal(
        res["positions"][1:], [[1.0, -2.0], [0.8125, -1.8125]]
    )


def test_joint_stops_project_when_an_integer_state_refuses_the_update(planner):
    """An integer state refuses the position update, yet the velocity update
    has already happened: the stop projection must still remove its outward
    part."""
    planner.dynamics.forward_dynamics = lambda q, v, tau, g, f: tau
    res = planner.forward_dynamics_trajectory(
        np.array([1, -2]),  # integer dtype, both joints at a stop
        np.zeros(2),
        np.ones((2, 2)),  # outward at the upper stop, inward at the lower
        np.zeros(3),
        np.zeros((2, 6)),
        0.5,
        1,
    )
    np.testing.assert_array_equal(res["positions"], [[1, -2], [1, -2]])
    np.testing.assert_array_equal(res["velocities"], [[0.0, 0.0], [0.0, 0.5]])


def test_forward_dynamics_zero_acceleration_rows(planner):
    """The documented zero rows: the initial state, and a step whose last
    substep's dynamics call fails."""
    calls = []

    def acceleration(q, v, tau, g, f):
        calls.append(q)
        if len(calls) == 4:  # the second substep of step 2
            raise RuntimeError("singular mass matrix")
        return np.array([0.25, -0.25])

    planner.dynamics.forward_dynamics = acceleration
    res = planner.forward_dynamics_trajectory(
        np.zeros(2),
        np.zeros(2),
        np.zeros((3, 2)),
        np.zeros(3),
        np.zeros((3, 6)),
        0.1,
        2,
    )
    np.testing.assert_array_equal(
        res["accelerations"], [[0.0, 0.0], [0.25, -0.25], [0.0, 0.0]]
    )


def test_inverse_dynamics_cpu_clips_to_limits() -> None:
    """Inverse dynamics on the CPU clips computed torques to the torque limits."""
    joint_limits = [(-1.0, 1.0)]
    torque_limits = [(-0.2, 0.2)]
    planner = OptimizedTrajectoryPlanning(
        StubManipulator(),
        "nonexistent.urdf",
        MockDynamics(n=1),
        joint_limits,
        torque_limits,
        use_cuda=False,
    )
    q = np.zeros((2, 1), dtype=np.float32)
    dq = np.zeros_like(q)
    ddq = np.ones_like(q) * 5.0  # large accel to trigger clipping
    torques = planner.inverse_dynamics_trajectory(q, dq, ddq)
    assert np.all(torques <= 0.2 + 1e-6)
    assert np.all(torques >= -0.2 - 1e-6)


def test_forward_dynamics_cpu(planner: OptimizedTrajectoryPlanning) -> None:
    """Forward dynamics trajectory on the CPU returns correctly shaped outputs."""
    thetalist = np.zeros(2, dtype=np.float32)
    dthetalist = np.zeros_like(thetalist)
    taumat = np.zeros((3, 2), dtype=np.float32)
    g = np.array([0, 0, -9.81], dtype=np.float32)
    Ftip = np.zeros((3, 6), dtype=np.float32)

    res = planner.forward_dynamics_trajectory(
        thetalist, dthetalist, taumat, g, Ftip, dt=0.1, intRes=1
    )
    assert res["positions"].shape == (3, 2)
    assert res["velocities"].shape == (3, 2)
    assert res["accelerations"].shape == (3, 2)


def test_cartesian_trajectory_cpu(planner: OptimizedTrajectoryPlanning) -> None:
    """Cartesian trajectory on the CPU respects endpoints and output shapes."""
    Xstart = np.eye(4, dtype=np.float32)
    Xend = np.eye(4, dtype=np.float32)
    Xend[:3, 3] = np.array([1.0, 0.0, 0.0])
    res = planner.cartesian_trajectory(Xstart, Xend, Tf=1.0, N=5, method=3)
    positions = res["positions"]
    velocities = res["velocities"]
    accelerations = res["accelerations"]
    # Endpoints at start/end translation
    assert np.allclose(positions[0], [0.0, 0.0, 0.0])
    assert np.allclose(positions[-1], [1.0, 0.0, 0.0])
    # Shapes check
    assert velocities.shape == (5, 3)
    assert accelerations.shape == (5, 3)


def test_collision_avoidance_cpu_hook_runs() -> None:
    """The CPU collision-avoidance hook is invoked and preserves output shape."""

    class StubCollisionChecker:
        """Collision checker that reports a collision only on the first check."""

        def __init__(self) -> None:
            """Initialize the call counter."""
            self.calls = 0

        def check_collision(self, _) -> bool:
            """Record the call and report a collision only on the first invocation."""
            self.calls += 1
            return self.calls == 1  # collide on first check only

    class StubPotentialField:
        """Potential field stub returning a zero gradient."""

        def compute_gradient(self, step, q_goal, obstacles) -> np.ndarray:
            """Return a zero gradient matching the shape of ``step``."""
            return np.zeros_like(step)

    joint_limits = [(-1.0, 1.0), (-1.0, 1.0)]
    planner = OptimizedTrajectoryPlanning(
        StubManipulator(),
        "nonexistent.urdf",
        MockDynamics(n=2),
        joint_limits,
        use_cuda=False,
    )
    planner.collision_checker = StubCollisionChecker()
    planner.potential_field = StubPotentialField()

    traj = np.array([[0.2, -0.2]], dtype=np.float32)
    rates = np.zeros_like(traj)
    adjusted, _, _ = planner._apply_collision_avoidance_cpu(
        traj.copy(), rates, rates, 1.0
    )

    # The one sample is the start: a colliding start is not moved.
    assert planner.collision_checker.calls == 1
    np.testing.assert_array_equal(adjusted, traj)


def test_joint_trajectory_collision_hook_runs() -> None:
    """Joint trajectory generation invokes the collision hook on the CPU path."""

    class StubCollisionChecker:
        """Collision checker that reports a collision only for the first point."""

        def __init__(self) -> None:
            """Initialize the call counter."""
            self.calls = 0

        def check_collision(self, step) -> bool:
            """Record the call and report a collision only on the first invocation."""
            self.calls += 1
            return self.calls == 1  # only first point collides

    class StubPotentialField:
        """Potential field stub returning a zero gradient."""

        def compute_gradient(self, step, q_goal, obstacles) -> np.ndarray:
            """Return a zero gradient matching the shape of ``step``."""
            return np.zeros_like(step)

    joint_limits = [(-1.0, 1.0), (-1.0, 1.0)]
    planner = OptimizedTrajectoryPlanning(
        StubManipulator(),
        "nonexistent.urdf",
        MockDynamics(n=2),
        joint_limits,
        use_cuda=False,
    )
    planner.collision_checker = StubCollisionChecker()
    planner.potential_field = StubPotentialField()

    res = planner.joint_trajectory(
        thetastart=[0.0, 0.0],
        thetaend=[0.5, -0.5],
        Tf=1.0,
        N=3,
        method=3,
    )
    # Only the start collides, so the requested path is returned.
    assert planner.collision_checker.calls == 3
    np.testing.assert_allclose(res["positions"], [[0, 0], [0.25, -0.25], [0.5, -0.5]])


def _single_sample_results(planner, method):
    """Run the three generators with ``N=1`` from a non-zero start."""
    start = np.array([0.1, 0.2], dtype=np.float32)
    end = np.array([1.0, 0.9], dtype=np.float32)
    Xstart, Xend = np.eye(4), np.eye(4)
    Xstart[:3, 3] = [1.0, 2.0, 3.0]
    Xend[:3, 3] = [2.0, 3.0, 4.0]
    Xend[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    return (
        (planner.joint_trajectory(start, end, 1.0, 1, method), start, (1, 2)),
        (
            planner.batch_joint_trajectory(start[None], end[None], 1.0, 1, method),
            start,
            (1, 1, 2),
        ),
        (
            planner.cartesian_trajectory(Xstart, Xend, 1.0, 1, method),
            Xstart[:3, 3],
            (1, 3),
        ),
    )


def _assert_single_sample_at_rest(results) -> None:
    for result, start, shape in results:
        host = {k: getattr(v, "get", lambda v=v: v)() for k, v in result.items()}
        assert all(v.dtype == np.float32 for v in host.values())
        assert host["positions"].shape == shape
        np.testing.assert_allclose(host["positions"].reshape(-1), start)
        for key in ("velocities", "accelerations"):
            np.testing.assert_array_equal(host[key], np.zeros(shape))
    cartesian = results[-1][0]
    assert set(cartesian) == {
        "positions",
        "velocities",
        "accelerations",
        "orientations",
    }
    orientations = cartesian["orientations"]
    orientations = getattr(orientations, "get", lambda: orientations)()
    np.testing.assert_allclose(orientations, np.eye(3)[None])


@pytest.mark.parametrize("method", [3, 5])
def test_single_sample_is_the_start_at_rest(
    planner: OptimizedTrajectoryPlanning, method
) -> None:
    """``N=1`` collapses to the start for all three generators."""
    planner.joint_limits = np.array([(-2.0, 2.0), (-2.0, 2.0)])
    _assert_single_sample_at_rest(_single_sample_results(planner, method))


@pytest.mark.skipif(not cuda_kernels.CUDA_AVAILABLE, reason="needs a CUDA GPU")
@pytest.mark.parametrize("method", [3, 5])
def test_single_sample_is_the_start_at_rest_when_routed_to_cuda(method) -> None:
    pytest.importorskip("cupy")
    with use_backend("cupy"):
        planner = OptimizedTrajectoryPlanning(
            None, "nonexistent.urdf", None, [(-2.0, 2.0)] * 2, use_cuda=True
        )
        planner._should_use_gpu = lambda *args: True
        _assert_single_sample_at_rest(_single_sample_results(planner, method))
