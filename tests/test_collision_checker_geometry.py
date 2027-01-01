"""CollisionChecker must see the collision geometry of a real URDF."""

import logging
import shutil
import struct
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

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


@pytest.mark.parametrize(
    "name", ["abb_irb2400", "robotiq_2f_85", "robotiq_2f_140", "xarm6_gripper"]
)
def test_overlap_in_every_configuration_is_allowed(name, caplog):
    caplog.set_level(logging.INFO)
    if name == "robotiq_2f_85":
        pytest.importorskip("collada")  # DAE meshes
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


@pytest.mark.parametrize("reverse", [False, True])
def test_joint_trajectory_reports_collisions_and_moves_nothing(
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
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1, warnings
    for part in (
        f"{len(hits)} of 50",
        f"index {hits[0]}",
        f"start collides: {reverse}",
        f"goal collides: {not reverse}",
        "ManipulaPy.motion_planner.plan_motion",
    ):
        assert part in warnings[0]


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
