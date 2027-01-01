# SPDX-License-Identifier: AGPL-3.0-or-later
"""Independent checks for the receding-horizon joint controller."""

import warnings

import numpy as np
import pytest

from ManipulaPy import backend, control
from ManipulaPy.ManipulaPy_data import get_robot_urdf
from ManipulaPy.urdf_processor import URDFToSerialManipulator


class ConstantInertia:
    """Coupled rigid axes with a constant generalized load."""

    def __init__(self, mass=((2.0,),), load=(3.0,)):
        self.mass = np.array(mass)
        self.load = np.array(load)

    def mass_matrix(self, q):
        return backend.get_backend().asarray(self.mass)

    def inverse_dynamics(self, q, dq, ddq, g, Ftip):
        b = backend.get_backend()
        return self.mass_matrix(q) @ ddq + b.asarray(self.load)


def test_one_step_optimum_includes_bias_and_half_dt_squared():
    # J = (0.5 a - 1)^2 + a^2 + a^2, so a = 2/9.
    mpc = control.MPCController(
        ConstantInertia(),
        dt=1,
        horizon=1,
        position_weight=1,
        velocity_weight=1,
        acceleration_weight=1,
    )
    result = mpc.solve([0], [0], [1])
    np.testing.assert_allclose(result.positions, [[1 / 9]])
    np.testing.assert_allclose(result.velocities, [[2 / 9]])
    np.testing.assert_allclose(result.accelerations, [[2 / 9]])
    np.testing.assert_allclose(result.torque, [3 + 4 / 9])
    np.testing.assert_array_equal(result.torques[0], result.torque)


def test_future_target_changes_first_move_and_respects_coupled_torque_limits():
    mass = [[2.0, 1.0], [1.0, 2.0]]
    mpc = control.MPCController(
        ConstantInertia(mass, [1.0, -0.5]),
        dt=0.5,
        horizon=3,
        joint_limits=[(-0.2, 0.2), (-0.25, 0.25)],
        velocity_limits=[(-0.3, 0.3), (-0.4, 0.4)],
        torque_limits=[(-2, 1.5), (-1, 1)],
    )
    zero = np.zeros(2)
    held = mpc.solve(zero, zero, zero)
    np.testing.assert_allclose(held.torque, [1.0, -0.5])
    plan = mpc.solve(zero, zero, [[0, 0], [0.5, 0.3], [0.5, 0.3]])
    assert plan.torque[0] == pytest.approx(1.5, abs=1e-6)
    assert np.all(np.abs(plan.positions) <= np.array([0.2, 0.25]) + 1e-7)
    assert np.all(np.abs(plan.velocities) <= np.array([0.3, 0.4]) + 1e-7)
    assert np.all(plan.torques <= np.array([1.5, 1]) + 1e-7)
    assert np.all(plan.torques >= np.array([-2, -1]) - 1e-7)
    q, v = zero, zero
    for k, tau in enumerate(plan.torques):
        a = np.linalg.solve(mass, tau - [1.0, -0.5])
        q, v = q + 0.5 * v + 0.125 * a, v + 0.5 * a
        np.testing.assert_allclose(plan.positions[k], q, atol=1e-9)
        np.testing.assert_allclose(plan.velocities[k], v, atol=1e-9)


def test_distant_target_still_allows_feasible_limited_motion():
    mpc = control.MPCController(
        ConstantInertia(np.eye(2), [0, 0]),
        dt=0.05,
        horizon=10,
        joint_limits=[(-1, 1)] * 2,
        velocity_limits=[(-0.3, 0.3)] * 2,
        torque_limits=[(-2, 2)] * 2,
    )
    plan = mpc.solve([0, 0], [0, 0], [5, 5])
    # Both axes accelerate at the torque bound until the velocity bound.
    expected = np.minimum(np.arange(1, 11) * 0.1, 0.3)
    np.testing.assert_allclose(
        plan.velocities, np.column_stack([expected] * 2), atol=1e-8
    )


def test_infeasible_braking_raises_instead_of_returning_clipped_commands():
    mpc = control.MPCController(
        ConstantInertia(),
        dt=1,
        horizon=2,
        joint_limits=[(-1, 1)],
        torque_limits=[(2.9, 3.1)],
    )
    with pytest.raises(RuntimeError, match="MPC"):
        mpc.solve([1], [1], [0])


def test_ur5_closed_loop_recomputes_bias_including_tip_load():
    robot = URDFToSerialManipulator(get_robot_urdf("ur5"), load_meshes=False)
    d = robot.dynamics
    dt = 0.04
    mpc = control.MPCController(d, dt=dt, horizon=10, velocity_limits=[(-0.5, 0.5)] * 6)
    q = np.array([0.1, -0.5, 0.7, -0.9, 0.3, -0.1])
    v = np.zeros(6)
    g = np.array([0.0, -9.81, 0.0])
    wrench = np.array([0.1, -0.2, 0.05, 0.0, 0.0, 2.0])
    goal = q + np.array([0.1, -0.1, 0.2, 0.1, 0.1, -0.1])

    def flow(state, torque):
        vel = state[6:]
        return np.r_[vel, d.forward_dynamics(state[:6], vel, torque, g, wrench)]

    # This load produces a large transient on the low-inertia wrist. Check
    # convergence separately from feasibility of the frozen-model prediction.
    for _ in range(90):
        result = mpc.solve(q, v, goal, g=g, Ftip=wrench)
        assert np.max(np.abs(result.velocities)) <= 0.5 + 1e-7
        # Hold torque constant and integrate the nonlinear plant with RK4.
        x, u = np.r_[q, v], result.torque
        k1 = flow(x, u)
        np.testing.assert_allclose(k1[6:], result.accelerations[0], atol=1e-9)
        k2 = flow(x + dt * k1 / 2, u)
        k3 = flow(x + dt * k2 / 2, u)
        k4 = flow(x + dt * k3, u)
        q, v = np.split(x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6, 2)
    assert np.linalg.norm(q - goal) < 1e-4
    assert np.linalg.norm(v) < 1e-3


@pytest.mark.parametrize("name", ["numpy", "torch", "jax"])
def test_velocity_preview_and_backend_native_results(name):
    if name != "numpy":
        import types

        if not isinstance(pytest.importorskip(name), types.ModuleType):
            pytest.skip(f"{name} unavailable")
    with backend.use_backend(name) as b:
        mpc = control.MPCController(ConstantInertia(), dt=0.5, horizon=2)
        plan = mpc.solve(b.asarray([0.0]), [1.0], [[0.5], [1.0]], [1.0])
        assert b.is_backend_array(plan.torque)
        np.testing.assert_allclose(b.to_numpy(plan.torques), [[3.0], [3.0]])
        assert backend.get_backend() is b


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dt": 0},
        {"dt": np.nan},
        {"horizon": 1.5},
        {"horizon": 0},
        {"position_weight": -1},
        {"acceleration_weight": 0},
        {"velocity_limits": [[2, -2]]},
        {"torque_limits": [[0, np.nan]]},
        {"joint_limits": [[0, 1], [0, 1]]},
    ],
)
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValueError):
        mpc = control.MPCController(ConstantInertia(), **{"dt": 0.1, **kwargs})
        mpc.solve([0], [0], [0])


@pytest.mark.parametrize(
    "q, v, ref",
    [
        ([0], [np.nan], [1]),
        ([0], [0, 1], [0]),
        ([0], [0], [[1], [2]]),
        ([], [], []),
        ([0], [0], [np.inf]),
    ],
)
def test_invalid_measurement_or_reference_rejected(q, v, ref):
    mpc = control.MPCController(ConstantInertia(), dt=0.1)
    with pytest.raises(ValueError):
        mpc.solve(q, v, ref)


def test_nonphysical_mass_rejected():
    mpc = control.MPCController(ConstantInertia([[0.0]]), dt=0.1)
    with pytest.raises(ValueError, match="mass"):
        mpc.solve([0], [0], [0])


# Declared j3, side, j2, j1 so that file order differs from chain order. j2 is
# a mimic joint and "side" is on another branch, with no effort rating.
_ORDER_URDF = """<?xml version="1.0"?>
<robot name="order">
  <link name="base"/><link name="l1"/><link name="l2"/><link name="tip"/>
  <link name="z_side"/>
  <joint name="j3" type="prismatic">
    <parent link="l2"/><child link="tip"/><axis xyz="1 0 0"/>
    <limit lower="0" upper="1" effort="30" velocity="1"/>
  </joint>
  <joint name="side" type="revolute">
    <parent link="l2"/><child link="z_side"/><axis xyz="1 0 0"/>
    <limit lower="-1" upper="1" effort="0" velocity="1"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="l1"/><child link="l2"/><axis xyz="0 1 0"/>
    <limit lower="-1" upper="1" effort="20" velocity="1"/>
    <mimic joint="j1"/>
  </joint>
  <joint name="j1" type="revolute">
    <parent link="base"/><child link="l1"/><axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" effort="10" velocity="1"/>
  </joint>
</robot>
"""
_J1_LIMIT = '<limit lower="-1" upper="1" effort="10" velocity="1"/>'


def _processor(path, **kwargs):
    with warnings.catch_warnings():
        # Branches, mimic joints and missing mass data all warn on load.
        warnings.simplefilter("ignore", UserWarning)
        return URDFToSerialManipulator(path, **kwargs)


@pytest.mark.parametrize(
    "name, tip_link, efforts",
    [
        ("ur5", None, [150, 150, 150, 28, 28, 28]),
        ("iiwa14", None, [320, 320, 176, 176, 110, 40, 40]),
        ("panda", "panda_link8", [87, 87, 87, 87, 12, 12, 12]),
        ("panda", "panda_link4", [87, 87, 87, 87]),
    ],
)
def test_urdf_torque_limits_follow_the_serial_chain(name, tip_link, efforts):
    robot = _processor(get_robot_urdf(name), tip_link=tip_link)
    limits = robot.get_torque_limits()
    assert limits.dtype == np.float64
    np.testing.assert_array_equal(
        limits, np.column_stack([np.negative(efforts), efforts])
    )


def test_urdf_torque_limits_use_chain_order_without_mimic_or_branch_joints(tmp_path):
    path = tmp_path / "order.urdf"
    path.write_text(_ORDER_URDF)
    robot = _processor(path)
    assert robot.joint_names == ["j1", "j3"]
    np.testing.assert_array_equal(robot.get_torque_limits(), [[-10, 10], [-30, 30]])


@pytest.mark.parametrize(
    "limit",
    [
        "",
        '<limit lower="-1" upper="1" velocity="1"/>',
        '<limit lower="-1" upper="1" effort="0" velocity="1"/>',
        '<limit lower="-1" upper="1" effort="-5" velocity="1"/>',
        '<limit lower="-1" upper="1" effort="nan" velocity="1"/>',
        '<limit lower="-1" upper="1" effort="inf" velocity="1"/>',
    ],
)
def test_unknown_urdf_effort_raises_and_names_the_joint(tmp_path, limit):
    path = tmp_path / "unknown.urdf"
    path.write_text(_ORDER_URDF.replace(_J1_LIMIT, limit))
    robot = _processor(path)
    with pytest.raises(ValueError, match="'j1'"):
        robot.get_torque_limits()


def test_bundled_robot_without_effort_ratings_names_every_joint():
    robot = _processor(get_robot_urdf("fanuc_lrmate"))
    with pytest.raises(ValueError) as error:
        robot.get_torque_limits()
    assert all(repr(name) in str(error.value) for name in robot.joint_names)


def test_mpc_saturates_at_the_urdf_torque_limits():
    robot = _processor(get_robot_urdf("iiwa14"))
    limits = robot.get_torque_limits()
    zero = np.zeros(robot.num_dofs)
    goal = np.full(robot.num_dofs, 1.5)
    kwargs = {"dt": 0.05, "horizon": 5, "acceleration_weight": 1e-4}
    free = control.MPCController(robot.dynamics, **kwargs).solve(zero, zero, goal)
    assert np.max(np.abs(free.torques) / limits[:, 1]) > 1.5
    plan = control.MPCController(robot.dynamics, torque_limits=limits, **kwargs).solve(
        zero, zero, goal
    )
    assert np.all(np.abs(plan.torques) <= limits[:, 1] + 1e-6)
    assert np.max(np.abs(plan.torques) / limits[:, 1]) == pytest.approx(1, abs=1e-6)
