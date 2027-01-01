"""CollisionChecker must see the collision geometry of a real URDF."""

import importlib
import logging
import shutil
import struct
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from ManipulaPy import cuda_kernels
from ManipulaPy.backend import use_backend
from ManipulaPy.collision import CollisionModel
from ManipulaPy.ManipulaPy_data import get_robot_urdf
from ManipulaPy.potential_field import CollisionChecker
from ManipulaPy.potential_field.collision import _UnusableCollisionMesh

# Colliding configurations (rad, prismatic m) with at least 30 mm penetration in
# PyBullet. The mid-range configuration of the same robots is free there.
COLLIDING = {
    "ur5": [-3.6, 1.8, 1.9, 5.8, -4.4, -0.2],
    "iiwa14": [0.0, -2.0, 0.0, 2.0, -1.3, 1.0, -0.3],
    "xarm6": [-1.2, -0.6, 0.1, -4.1, 1.3, -5.8],
    "panda": [1.4, 0.5, 0.6, -3.0, -0.4, 2.6, -2.0, 0.0],
}


def _mid(robot):
    return np.array(robot.joint_limits, dtype=float).mean(axis=1)


@pytest.mark.parametrize("name", sorted(COLLIDING))
def test_bundled_robot_collisions_are_found(name):
    path = get_robot_urdf(name)
    checker = CollisionChecker(path)
    model = CollisionModel(path, checker.robot.actuated_joint_names)

    for q, expected in ((_mid(checker.robot), False), (COLLIDING[name], True)):
        assert model.is_valid(q) is not expected
        assert checker.check_collision(q) is expected


@pytest.mark.parametrize("name", ["abb_irb2400", "robotiq_2f_140", "xarm6_gripper"])
def test_overlap_in_every_configuration_is_allowed(name, caplog):
    caplog.set_level(logging.INFO)
    path = get_robot_urdf(name)
    checker = CollisionChecker(path)
    mid = _mid(checker.robot)

    names = checker.robot.actuated_joint_names
    skipped = CollisionModel(path, names).colliding_pairs(mid)
    assert skipped
    assert str(sorted(skipped)) in caplog.text
    assert checker.check_collision(mid) is False


BOX = '<collision><geometry><box size="{0} {0} {0}"/></geometry></collision>'


def _slides(path, base=BOX.format(0.1), tool=BOX.format(0.1)):
    """Base, arm and tool on two slides of +-1 m; they overlap at mid-range."""
    joint = (
        '<joint name="{0}" type="prismatic"><parent link="{1}"/><child link="{2}"/>'
        '<axis xyz="1 0 0"/><limit lower="-1" upper="1" effort="1" velocity="1"/>'
        "</joint>"
    )
    path.write_text(
        f'<robot name="slides"><link name="base">{base}</link><link name="arm"/>'
        f'<link name="tool">{tool}</link>'
        + joint.format("a", "base", "arm")
        + joint.format("b", "arm", "tool")
        + "</robot>"
    )
    return str(path)


def test_overlap_at_mid_range_only_is_a_collision(tmp_path):
    checker = CollisionChecker(_slides(tmp_path / "slides.urdf"))

    assert checker.check_collision([0.0, 0.0]) is True
    assert checker.check_collision([0.5, 0.5]) is False


@pytest.mark.parametrize(
    "broken",
    [
        BOX.format(0.1).replace("<geometry>", '<origin xyz="nan 0 0"/><geometry>'),
        BOX.format(-0.1),
    ],
)
def test_broken_shape_stops_the_planner(tmp_path, broken):
    from ManipulaPy.path_planning import OptimizedTrajectoryPlanning

    path = _slides(tmp_path / "broken.urdf", tool=broken)
    with pytest.raises(ValueError, match="tool"):
        OptimizedTrajectoryPlanning(
            MagicMock(), path, MagicMock(), [(-1, 1)] * 2, use_cuda=False
        )


def test_corrupt_mesh_is_not_taken_for_a_missing_one(tmp_path):
    mesh = tmp_path / "relative path file not found.stl"
    mesh.write_bytes(b"solid x\nfacet normal 0 0 1\n")
    shape = f'<collision><geometry><mesh filename="{mesh}"/></geometry></collision>'

    with pytest.raises(_UnusableCollisionMesh, match="truncated"):
        CollisionChecker(_slides(tmp_path / "corrupt.urdf", tool=shape))


def _write_cube(path, side):
    """Binary STL of a cube centred on the origin."""
    h = side / 2
    v = [(x, y, z) for x in (-h, h) for y in (-h, h) for z in (-h, h)]
    quads = [
        (0, 1, 3, 2),
        (4, 6, 7, 5),
        (0, 4, 5, 1),
        (2, 3, 7, 6),
        (0, 2, 6, 4),
        (1, 5, 7, 3),
    ]
    triangles = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    data = bytearray(80) + struct.pack("<I", len(triangles))
    for triangle in triangles:
        corners = [value for index in triangle for value in v[index]]
        data += struct.pack("<12fH", 0, 0, 0, *corners, 0)
    path.write_bytes(bytes(data))


def test_mesh_scale_is_applied(tmp_path):
    _write_cube(tmp_path / "cube.stl", 100.0)  # mm, so 0.1 m after scaling
    shape = (
        "<collision><geometry>"
        '<mesh filename="cube.stl" scale="0.001 0.001 0.001"/>'
        "</geometry></collision>"
    )
    (tmp_path / "robot.urdf").write_text(f"""<robot name="scaled">
          <link name="base">{shape}</link>
          <link name="middle"/>
          <link name="tool">{shape}</link>
          <joint name="turn" type="revolute">
            <parent link="base"/><child link="middle"/><axis xyz="0 0 1"/>
            <limit lower="-1" upper="1" effort="1" velocity="1"/>
          </joint>
          <joint name="slide" type="prismatic">
            <parent link="middle"/><child link="tool"/><axis xyz="1 0 0"/>
            <limit lower="0" upper="1" effort="1" velocity="1"/>
          </joint>
        </robot>""")
    checker = CollisionChecker(str(tmp_path / "robot.urdf"))

    assert checker.check_collision([0.0, 0.05]) is True
    assert checker.check_collision([0.0, 0.12]) is False


def _without_meshes(tmp_path):
    copy = tmp_path / "ur5.urdf"
    shutil.copy(get_robot_urdf("ur5"), copy)
    return str(copy)


def test_missing_meshes_are_not_reported_as_free(tmp_path):
    with pytest.raises(ValueError) as error:
        CollisionChecker(_without_meshes(tmp_path))

    assert not isinstance(error.value, _UnusableCollisionMesh)
    message = str(error.value)
    for part in (".stl", "repository clone", "mesh_dir", "trimesh", "pycollada"):
        assert part in message


def test_robot_without_collision_geometry_is_refused(tmp_path):
    path = tmp_path / "bare.urdf"
    path.write_text('<robot name="bare"><link name="base"/></robot>')

    with pytest.raises(ValueError, match="bare.urdf.*no collision geometry"):
        CollisionChecker(str(path))


def test_planner_without_meshes_says_that_checking_is_off(tmp_path, caplog):
    from ManipulaPy.path_planning import OptimizedTrajectoryPlanning

    with caplog.at_level(logging.WARNING):
        planner = OptimizedTrajectoryPlanning(
            MagicMock(),
            _without_meshes(tmp_path),
            MagicMock(),
            [(-3.0, 3.0)] * 6,
            use_cuda=False,
        )

    assert planner.collision_checker is None
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len([text for text in warnings if "OFF" in text]) == 1, warnings

    # As before for a checker that saw nothing: obstacles give one nudge step.
    planner.potential_field = MagicMock()
    planner.potential_field.compute_gradient.return_value = np.ones(6)
    path = planner.plan_trajectory([0.0] * 6, [1.0] * 6, [[0.5] * 6])
    np.testing.assert_allclose(path[0], [-0.01] * 6)


@pytest.fixture(scope="module")
def panda():
    return CollisionChecker(get_robot_urdf("panda"))


def test_dict_and_array_give_the_same_answer(panda):
    names = panda.robot.actuated_joint_names
    for q, expected in ((COLLIDING["panda"], True), (_mid(panda.robot), False)):
        assert panda.check_collision(np.array(q)) is expected
        assert panda.check_collision(dict(zip(names, q))) is expected


def test_omitted_joints_of_a_dict_keep_their_last_value(panda):
    names = panda.robot.actuated_joint_names
    assert panda.check_collision(COLLIDING["panda"]) is True
    assert panda.check_collision({names[-1]: COLLIDING["panda"][-1]}) is True


def test_wrong_length_and_non_finite_input_are_refused(panda):
    with pytest.raises(ValueError):
        panda.check_collision(np.zeros(3))
    with pytest.raises(ValueError):
        panda.check_collision(np.full(8, np.nan))


def test_load_meshes_false_still_checks():
    path = get_robot_urdf("ur5")
    checker = CollisionChecker(path, load_meshes=False)

    assert checker.check_collision(COLLIDING["ur5"]) is True


def test_pybullet_parser_backend_checks_too():
    if not isinstance(pytest.importorskip("pybullet"), types.ModuleType):
        pytest.skip("needs the real pybullet")  # conftest's stand-in
    checker = CollisionChecker(get_robot_urdf("ur5"), backend="pybullet")

    assert checker.check_collision(COLLIDING["ur5"]) is True
    assert checker.check_collision(_mid(checker.robot)) is False


def test_unbounded_joint_limits_do_not_block_the_check(tmp_path):
    box = '<collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision>'
    path = tmp_path / "unbounded.urdf"
    path.write_text(f"""<robot name="unbounded">
          <link name="base">{box}</link>
          <link name="tool">{box}</link>
          <joint name="slide" type="prismatic">
            <parent link="base"/><child link="tool"/><axis xyz="1 0 0"/>
            <limit lower="-inf" upper="inf" effort="1" velocity="1"/>
          </joint>
        </robot>""")

    assert CollisionChecker(str(path)).check_collision([0.0]) is False


@pytest.fixture(scope="module")
def ur5_planner():
    from ManipulaPy.path_planning import OptimizedTrajectoryPlanning

    limits = [(-2 * np.pi, 2 * np.pi)] * 6
    return OptimizedTrajectoryPlanning(
        MagicMock(), get_robot_urdf("ur5"), MagicMock(), limits, use_cuda=False
    )


# UR5 configurations (rad) that are free, with a straight path that collides.
FREE_START = [1.1, -0.4, 1.8, 0.1, -0.2, -1.2]
FREE_GOAL = [-0.8, -1.6, -0.1, 2.3, 1.5, 0.9]
KEYS = ("positions", "velocities", "accelerations")
# Not an attribute of ManipulaPy.planning: the package drops its submodules.
HOST = importlib.import_module("ManipulaPy.planning.collision_host")


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def _without_check(planner, *args):
    """The requested trajectory, which the planner returns without a checker."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(planner, "collision_checker", None)
        return planner.joint_trajectory(*args)


def _collides(planner, positions):
    return any(planner.collision_checker.check_collision(q) for q in positions)


def _assert_same(result, expected):
    for key in KEYS:
        np.testing.assert_array_equal(result[key], expected[key])


def _assert_detour(planner, result, requested, Tf):
    """A free motion between the same ends, at rest there and consistent."""
    positions, velocities, accelerations = (np.asarray(result[k]) for k in KEYS)
    for key, value in zip(KEYS, (positions, velocities, accelerations)):
        assert value.shape == requested[key].shape and value.dtype == np.float32
    assert not _collides(planner, positions)
    np.testing.assert_array_equal(positions[[0, -1]], requested["positions"][[0, -1]])
    np.testing.assert_array_equal(velocities[[0, -1]], 0.0)

    dt = Tf / (len(positions) - 1)
    speed = np.abs(velocities).max()
    np.testing.assert_allclose(
        np.gradient(positions.astype(float), dt, axis=0),
        velocities,
        atol=0.03 * speed,
    )
    # Accelerations jump, so compare their integral with the velocities.
    gained = np.cumsum((accelerations[1:] + accelerations[:-1]) * dt / 2, axis=0)
    np.testing.assert_allclose(gained, velocities[1:], atol=0.03 * speed)


@pytest.mark.parametrize("method", [3, 5])
def test_joint_trajectory_goes_around_a_self_collision(ur5_planner, caplog, method):
    args = (FREE_START, FREE_GOAL, 4.0, 1000, method)
    requested = _without_check(ur5_planner, *args)
    assert _collides(ur5_planner, requested["positions"])

    with caplog.at_level(logging.WARNING):
        result = ur5_planner.joint_trajectory(*args)

    _assert_detour(ur5_planner, result, requested, 4.0)
    (warning,) = _warnings(caplog)
    fastest = [np.abs(r["velocities"]).max() for r in (result, requested)]
    for part in ("detour", *(f"{speed:.3g} rad/s" for speed in fastest)):
        assert part in warning
    _assert_same(ur5_planner.joint_trajectory(*args), result)


def test_free_path_is_returned_without_a_search(ur5_planner, monkeypatch, caplog):
    args = (FREE_START, np.add(FREE_START, 0.1), 2.0, 50, 5)
    requested = _without_check(ur5_planner, *args)
    monkeypatch.setattr(
        HOST,
        "plan_motion",
        MagicMock(side_effect=AssertionError("searched")),
    )

    with caplog.at_level(logging.WARNING):
        result = ur5_planner.joint_trajectory(*args)

    _assert_same(result, requested)
    assert not _warnings(caplog)


@pytest.mark.parametrize("N", [1, 2])
@pytest.mark.parametrize("start", [FREE_START, COLLIDING["ur5"]])
def test_one_or_two_samples_are_returned_as_requested(ur5_planner, N, start):
    args = (start, FREE_GOAL, 2.0, N, 5)
    requested = _without_check(ur5_planner, *args)

    _assert_same(ur5_planner.joint_trajectory(*args), requested)


def _assert_unchanged(planner, caplog, reason, N=50):
    args = (FREE_START, FREE_GOAL, 4.0, N, 5)
    requested = _without_check(planner, *args)
    with caplog.at_level(logging.WARNING):
        result = planner.joint_trajectory(*args)

    _assert_same(result, requested)
    (warning,) = _warnings(caplog)
    assert "returned unchanged" in warning and reason in warning


def test_too_few_samples_for_a_detour(ur5_planner, caplog):
    _assert_unchanged(ur5_planner, caplog, "3 samples", N=3)


def test_no_path_within_the_time_limit(ur5_planner, monkeypatch, caplog):
    monkeypatch.setattr(HOST, "_REPAIR_TIMEOUT", 1e-9)

    _assert_unchanged(ur5_planner, caplog, "timeout")


def test_joint_limits_that_are_not_finite(ur5_planner, monkeypatch, caplog):
    monkeypatch.setattr(ur5_planner, "joint_limits", np.array([[-np.inf, np.inf]] * 6))

    _assert_unchanged(ur5_planner, caplog, "joint limits are not finite")


def _breaks_after(planner, calls):
    """A checker that works for ``calls`` calls and then raises."""
    real = planner.collision_checker
    checker = MagicMock()
    checker.check_collision.side_effect = [
        real.check_collision(q)
        for q in _without_check(planner, FREE_START, FREE_GOAL, 4.0, calls, 5)[
            "positions"
        ]
    ] + [RuntimeError("broken checker")]
    return checker


def test_checker_exception_in_the_search_is_raised(ur5_planner, monkeypatch):
    monkeypatch.setattr(
        ur5_planner, "collision_checker", _breaks_after(ur5_planner, 50)
    )

    with pytest.raises(RuntimeError, match="broken checker"):
        ur5_planner.joint_trajectory(FREE_START, FREE_GOAL, 4.0, 50, 5)


def _is_installed(name):
    try:
        return isinstance(__import__(name), types.ModuleType)
    except ImportError:
        return False


# Only the installed ones: hosted CI fails a skip for a missing dependency.
@pytest.mark.parametrize(
    "name", ["numpy", *filter(_is_installed, ["torch", "jax", "cupy"])]
)
def test_detour_is_the_same_on_every_backend(ur5_planner, name):
    args = (FREE_START, FREE_GOAL, 4.0, 200, 5)
    expected = ur5_planner.joint_trajectory(*args)

    with use_backend(name) as backend:
        requested = _without_check(ur5_planner, *args)
        result = ur5_planner.joint_trajectory(*args)
        for key in KEYS:
            assert type(result[key]) is type(requested[key])
            assert result[key].dtype == requested[key].dtype
        host = {key: backend.to_numpy(result[key]) for key in KEYS}

    _assert_same(host, expected)


@pytest.mark.skipif(
    not (cuda_kernels.CUDA_AVAILABLE and _is_installed("cupy")),
    reason="needs a CUDA GPU with CuPy",
)
def test_detour_on_the_cuda_path(ur5_planner, monkeypatch):
    args = (FREE_START, FREE_GOAL, 4.0, 1000, 5)
    with use_backend("cupy") as backend:
        monkeypatch.setattr(ur5_planner, "_forced_cpu", False)
        monkeypatch.setattr(ur5_planner, "_should_use_gpu", lambda *_: True)
        cpu = MagicMock(side_effect=AssertionError("CPU fallback"))
        monkeypatch.setattr(ur5_planner, "_joint_trajectory_cpu", cpu)
        requested = _without_check(ur5_planner, *args)
        result = ur5_planner.joint_trajectory(*args)
        host = [
            {key: backend.to_numpy(value[key]) for key in KEYS}
            for value in (result, requested)
        ]
        _assert_detour(ur5_planner, *host, 4.0)

        # A broken checker must not send the call to the CPU for a second search.
        monkeypatch.setattr(
            ur5_planner, "collision_checker", _breaks_after(ur5_planner, 1000)
        )
        with pytest.raises(RuntimeError, match="broken checker"):
            ur5_planner.joint_trajectory(*args)


@pytest.mark.parametrize("reverse", [False, True])
def test_blocked_start_or_goal_returns_the_requested_path(
    ur5_planner, monkeypatch, caplog, reverse
):
    checker = ur5_planner.collision_checker
    ends = [np.zeros(6), np.array(COLLIDING["ur5"])]
    start, goal = ends[::-1] if reverse else ends
    with monkeypatch.context() as patch:
        patch.setattr(ur5_planner, "collision_checker", None)
        requested = ur5_planner.joint_trajectory(start, goal, 2.0, 50, 5)
    hits = [
        i for i, q in enumerate(requested["positions"]) if checker.check_collision(q)
    ]
    assert hits and len(hits) < 50

    with caplog.at_level(logging.WARNING):
        result = ur5_planner.joint_trajectory(start, goal, 2.0, 50, 5)

    for key in ("positions", "velocities", "accelerations"):
        np.testing.assert_array_equal(result[key], requested[key])
    (warning,) = _warnings(caplog)
    for part in (
        f"{len(hits)} of 50",
        f"index {hits[0]}",
        f"start collides: {reverse}",
        f"goal collides: {not reverse}",
        "returned unchanged",
    ):
        assert part in warning


def test_plan_trajectory_does_not_move_a_colliding_start_further(
    ur5_planner, monkeypatch
):
    field = MagicMock()
    field.compute_gradient.return_value = np.ones(6)
    monkeypatch.setattr(ur5_planner, "potential_field", field)
    start = COLLIDING["ur5"]
    assert ur5_planner.collision_checker.check_collision(start)

    path = ur5_planner.plan_trajectory(start, [0.0] * 6, [[0.5] * 6])

    # The one obstacle step every first configuration gets, and no more.
    np.testing.assert_allclose(path[0], np.array(start) - 0.01, atol=1e-6)
    np.testing.assert_array_equal(
        ur5_planner.plan_trajectory(start, [0.0] * 6, [])[0], start
    )


def test_relative_urdf_path_finds_its_meshes(monkeypatch):
    path = Path(get_robot_urdf("ur5"))
    monkeypatch.chdir(path.parent)

    assert CollisionChecker(path.name).check_collision(COLLIDING["ur5"]) is True


def test_corrupt_mesh_still_stops_the_planner(tmp_path):
    from ManipulaPy.path_planning import OptimizedTrajectoryPlanning

    _write_cube(tmp_path / "cube.stl", float("nan"))
    (tmp_path / "corrupt.urdf").write_text("""<robot name="corrupt">
          <link name="bad_link">
            <collision><geometry><mesh filename="cube.stl"/></geometry></collision>
          </link>
        </robot>""")

    with pytest.raises(_UnusableCollisionMesh, match="bad_link"):
        OptimizedTrajectoryPlanning(
            MagicMock(),
            str(tmp_path / "corrupt.urdf"),
            MagicMock(),
            [(-1.0, 1.0)],
            use_cuda=False,
        )


def test_pybullet_backend_gets_the_name_as_given():
    robot = MagicMock()
    robot.links = robot.joints = []
    with patch(
        "ManipulaPy.potential_field.collision.URDF.load", return_value=robot
    ) as load:
        # Not in the working directory: PyBullet searches its own data path.
        CollisionChecker("kuka_iiwa/model.urdf", backend="pybullet")

    assert load.call_args.args == ("kuka_iiwa/model.urdf",)


def test_pybullet_backend_finds_a_robot_of_pybullet_data(tmp_path, monkeypatch):
    if not isinstance(pytest.importorskip("pybullet"), types.ModuleType):
        pytest.skip("needs the real pybullet")  # conftest's stand-in
    monkeypatch.chdir(tmp_path)
    checker = CollisionChecker("kuka_iiwa/model.urdf", backend="pybullet")

    assert checker.check_collision(np.zeros(7)) is False


# ------------------------------------------------- planner for an arm with gripper

# Arm poses (rad) of the 7-joint Panda. The first is free with the fingers
# closed and collides with them open, the second the other way round.
OPEN_FINGERS_HIT = [1.53, 0.31, -0.06, -2.76, -0.2, 1.53, -1.83]
CLOSED_FINGERS_HIT = [-1.65, 0.89, -0.64, -2.48, 0.45, 1.71, 2.47]


def _arm_planner(name, limits=None, **processor_args):
    from ManipulaPy.path_planning import OptimizedTrajectoryPlanning
    from ManipulaPy.urdf_processor import URDFToSerialManipulator

    path = get_robot_urdf(name)
    arm = URDFToSerialManipulator(path, **processor_args)
    planner = OptimizedTrajectoryPlanning(
        arm.serial_manipulator,
        path,
        arm.dynamics,
        arm.robot_data["joint_limits"] if limits is None else limits,
        use_cuda=False,
    )
    return planner, np.array(arm.robot_data["joint_limits"])


@pytest.fixture(scope="module")
def panda_arm_planner():
    return _arm_planner("panda")


@pytest.mark.parametrize(
    "q, opening", [(OPEN_FINGERS_HIT, 0.04), (CLOSED_FINGERS_HIT, 0.0)]
)
def test_arm_is_checked_with_the_gripper_open_and_closed(
    panda_arm_planner, panda, q, opening
):
    planner, _ = panda_arm_planner
    names = panda.robot.actuated_joint_names
    model = CollisionModel(
        get_robot_urdf("panda"),
        names,
        allowed_pairs=[("panda_leftfinger", "panda_rightfinger")],
    )
    # Only one end of the finger range collides.
    assert not model.is_valid(np.r_[q, opening])
    assert model.is_valid(np.r_[q, 0.04 - opening])

    assert planner.collision_checker.check_collision(np.array(q)) is True


def test_touching_closed_fingers_are_not_a_collision(panda_arm_planner):
    planner, limits = panda_arm_planner
    assert planner.collision_checker.check_collision(limits.mean(axis=1)) is False


def test_named_joints_keep_their_meaning(panda_arm_planner, panda):
    checker = panda_arm_planner[0].collision_checker
    names = panda.robot.actuated_joint_names
    closed = dict(zip(names, np.r_[OPEN_FINGERS_HIT, 0.0]))
    assert checker.check_collision({**closed, names[-1]: 0.04}) is True
    with pytest.raises(ValueError):
        checker.check_collision(np.zeros(8))
    with pytest.raises(ValueError):
        checker.check_collision(np.full(7, np.nan))


def test_the_hand_tip_keeps_the_check_too():
    planner, _ = _arm_planner("panda", tip_link="panda_hand")
    assert planner.collision_checker.check_collision(OPEN_FINGERS_HIT) is True


def test_xarm_with_gripper_keeps_the_check():
    planner, limits = _arm_planner("xarm6_gripper")
    assert len(limits) == 7
    assert planner.collision_checker.check_collision(limits.mean(axis=1)) is False


@pytest.mark.parametrize(
    "name, tip",
    [
        ("panda", "panda_link6"),  # an arm joint is left out
        ("xarm6_gripper", "link6"),  # a gripper with turning fingers
        ("jaco_6dof", None),  # left-out fingers that are no mimic gripper
    ],
)
def test_other_partial_chains_are_not_checked(name, tip, caplog):
    planner, _ = _arm_planner(name, tip_link=tip)
    assert planner.collision_checker is None
    assert "Collision checking is OFF" in caplog.text


def test_narrowed_joint_limits_keep_the_check():
    _, limits = _arm_planner("panda")
    planner, _ = _arm_planner("panda", limits=limits * 0.9)
    assert planner.collision_checker.check_collision(OPEN_FINGERS_HIT) is True


def test_another_arm_with_as_many_joints_is_not_checked(caplog):
    from ManipulaPy.path_planning import OptimizedTrajectoryPlanning
    from ManipulaPy.urdf_processor import URDFToSerialManipulator

    other = URDFToSerialManipulator(get_robot_urdf("iiwa14"))
    _, limits = _arm_planner("panda")
    planner = OptimizedTrajectoryPlanning(
        other.serial_manipulator,
        get_robot_urdf("panda"),
        other.dynamics,
        limits,
        use_cuda=False,
    )
    assert planner.collision_checker is None
    assert "Collision checking is OFF" in caplog.text


def test_two_grippers_on_one_wrist_are_checked_against_each_other(tmp_path):
    # Two grippers 0.3 m apart. Each opens by 0.1 m; the facing jaws, 0.05 m
    # wide, meet only if both are open.
    names = ["base", "wrist", "a", "a1", "a2", "b", "b1", "b2"]
    box = '<collision><geometry><box size="0.05 0.05 0.05"/></geometry></collision>'

    def joint(name, kind, parent, child, xyz, axis="0 1 0", extra=""):
        return (
            f'<joint name="{name}" type="{kind}"><parent link="{parent}"/>'
            f'<child link="{child}"/><origin xyz="{xyz}"/><axis xyz="{axis}"/>'
            f'<limit lower="0" upper="0.1" effort="1" velocity="1"/>{extra}</joint>'
        )

    path = tmp_path / "two_grippers.urdf"
    path.write_text(
        '<robot name="two">'
        + "".join(
            f'<link name="{n}">{box if n[-1] in "12" else ""}</link>' for n in names
        )
        + joint("j1", "revolute", "base", "wrist", "0 0 0.5", "0 0 1")
        + joint("fa", "fixed", "wrist", "a", "0 0 0")
        + joint("fb", "fixed", "wrist", "b", "0 0.3 0")
        + joint("ga", "prismatic", "a", "a1", "0 0.03 0")
        + joint(
            "ma", "prismatic", "a", "a2", "0 -0.03 0", "0 -1 0", '<mimic joint="ga"/>'
        )
        + joint("gb", "prismatic", "b", "b1", "0 -0.03 0", "0 -1 0")
        + joint(
            "mb", "prismatic", "b", "b2", "0 0.03 0", "0 1 0", '<mimic joint="gb"/>'
        )
        + "</robot>"
    )
    checker = CollisionChecker(path)
    assert checker.check_collision(np.array([0.0, 0.1, 0.1])) is True
    assert checker.check_collision(np.array([0.0, 0.1, 0.0])) is False

    axes = checker.robot.extract_screw_axes("wrist")["S_list"]
    assert checker._hold_grippers(axes) is True
    assert checker.check_collision(np.zeros(1)) is True


def _gripper_past_a_post(path, post, mimic_limits):
    """Jaw sliding along y by [0, 1] m past a post at y = ``post`` on the base."""
    box = '<geometry><box size="0.05 0.05 0.05"/></geometry></collision></link>'
    lower, upper = mimic_limits
    path.write_text(f"""<robot name="r">
        <link name="base"><collision><origin xyz="0 {post} 0"/>{box}
        <link name="wrist"/>
        <link name="jaw"><collision>{box}
        <link name="jaw2"><collision>{box}
        <joint name="j1" type="revolute"><parent link="base"/><child link="wrist"/>
          <axis xyz="0 0 1"/><limit lower="-3" upper="3" effort="1" velocity="1"/></joint>
        <joint name="g" type="prismatic"><parent link="wrist"/><child link="jaw"/>
          <axis xyz="0 1 0"/><limit lower="0" upper="1" effort="1" velocity="1"/></joint>
        <joint name="m" type="prismatic"><parent link="wrist"/><child link="jaw2"/>
          <axis xyz="0 1 0"/><mimic joint="g" multiplier="-1"/>
          <limit lower="{lower}" upper="{upper}" effort="1" velocity="1"/></joint>
        </robot>""")
    return path


@pytest.mark.parametrize("post, hit", [(0.25, True), (0.75, True), (1.0, False)])
def test_limits_of_mimic_joints_bound_the_gripper(tmp_path, post, hit):
    path = _gripper_past_a_post(tmp_path / "r.urdf", post, (-0.75, -0.25))
    checker = CollisionChecker(path)
    assert checker.check_collision(np.array([0.0, post])) is True
    assert checker._hold_grippers(checker.robot.extract_screw_axes()["S_list"])
    assert checker.check_collision(np.zeros(1)) is hit


def test_continuous_mimic_joint_does_not_bound_the_gripper(tmp_path):
    path = _gripper_past_a_post(tmp_path / "r.urdf", 1.0, (0, 0))
    text = path.read_text().replace('"m" type="prismatic"', '"m" type="continuous"')
    path.write_text(text.replace('multiplier="-1"', 'multiplier="10"'))
    checker = CollisionChecker(path)
    assert checker._hold_grippers(checker.robot.extract_screw_axes()["S_list"])
    assert checker.check_collision(np.zeros(1)) is True


def test_gripper_without_a_possible_position_is_not_checked(tmp_path):
    path = _gripper_past_a_post(tmp_path / "r.urdf", 0.5, (0.25, 0.75))
    checker = CollisionChecker(path)
    axes = checker.robot.extract_screw_axes()["S_list"]
    assert checker._hold_grippers(axes) is False


def test_panda_joint_trajectory_goes_around_a_self_collision(panda_arm_planner):
    planner, _ = panda_arm_planner
    start = [0.6, -1.6, 2.4, -3.0, 1.9, 1.8, -0.4]
    goal = [-0.4, 1.4, 2.4, -3.0, 1.9, 1.8, -0.4]
    check = planner.collision_checker.check_collision
    straight = np.linspace(start, goal, 100)
    assert any(check(q) for q in straight)

    result = planner.joint_trajectory(start, goal, 4.0, 100, 5)
    positions = result["positions"]

    assert positions.shape == (100, 7)
    assert not any(check(q) for q in positions)
    np.testing.assert_allclose(positions[[0, -1]], [start, goal], atol=1e-6)
