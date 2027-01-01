# SPDX-License-Identifier: AGPL-3.0-or-later
"""Strict collision coverage while retaining the legacy permissive default."""

import sys
import warnings

import pytest

from ManipulaPy.collision import CollisionModel
from ManipulaPy.urdf import URDF, validate_physics

BALL = '<collision><geometry><sphere radius="0.1"/></geometry></collision>'
VISUAL = '<visual><geometry><sphere radius="0.1"/></geometry></visual>'
INERTIAL = (
    '<inertial><mass value="1"/><inertia ixx="0.02" iyy="0.02" izz="0.02"/></inertial>'
)


def _arm(arm="", tool=""):
    return URDF.from_xml_string(f"""<robot name="arm">
      <link name="base">{BALL}</link>
      <link name="arm">{INERTIAL}{arm}</link>
      <link name="tool">{tool}</link>
      <joint name="j1" type="continuous">
        <parent link="base"/><child link="arm"/>
        <limit effort="1" velocity="1"/>
      </joint>
      <joint name="mount" type="fixed">
        <parent link="arm"/><child link="tool"/>
      </joint>
    </robot>""")


@pytest.mark.parametrize("arm", ["", VISUAL])
def test_uncovered_moving_body_is_advisory_until_strict(arm):
    robot = _arm(arm)
    report = validate_physics(robot)
    assert report.valid and report.dynamics_valid
    assert report.checks["simulation"] == "WARNING"
    assert report.simulation_errors == report.collision_issues
    assert [i.code for i in report.collision_issues] == ["missing_collision"]
    assert (
        validate_physics(robot, check_meshes=False).collision_issues
        == report.collision_issues
    )
    assert CollisionModel(robot, ["j1"]).is_valid([0])
    with pytest.raises(ValueError, match="arm.*no collision"):
        CollisionModel(robot, ["j1"], strict=True)


def test_fixed_descendants_cover_body_and_empty_frames_need_no_shape():
    for robot in (_arm(VISUAL, BALL), _arm(BALL)):
        assert validate_physics(robot).issues == []
        assert CollisionModel(robot, ["j1"], strict=True).is_valid([0])


@pytest.mark.parametrize(
    "shape",
    [
        "<sphere/>",
        '<sphere radius="nan"/>',
        '<box size="1 2"/>',
        '<box size="1 0 1"/>',
        '<cylinder radius="1"/>',
        '<mesh filename="absent.stl" scale="1 0 1"/>',
        "<mesh/>",
        "<capsule/>",
        "<box/><sphere/>",
        "",
    ],
)
def test_malformed_collision_fails_validation_and_strict_model(shape):
    robot = _arm(f"<collision><geometry>{shape}</geometry></collision>")
    report = validate_physics(robot, check_meshes=False)
    assert not report.valid and report.dynamics_valid
    assert [i.code for i in report.collision_issues] == ["invalid_collision"]
    with pytest.raises(ValueError, match="arm"):
        CollisionModel(robot, ["j1"], strict=True)


@pytest.mark.parametrize("xyz", ["0 1", "1 0 nan", "bad 0 1"])
def test_malformed_collision_origin_is_diagnosed(xyz):
    robot = _arm(BALL.replace("<geometry>", f'<origin xyz="{xyz}"/><geometry>'))
    assert validate_physics(robot).simulation_errors[0].code == "invalid_collision"
    with pytest.raises(ValueError, match="origin"):
        CollisionModel(robot, ["j1"], strict=True)


def test_collision_mesh_loading_is_opt_in_for_report(tmp_path):
    path = tmp_path / "geometry.obj"
    robot = _arm(
        f'<collision><geometry><mesh filename="{path.as_posix()}"/></geometry></collision>'
    )
    assert validate_physics(robot).simulation_errors[0].code == "missing_collision_mesh"
    assert not validate_physics(robot, check_meshes=False).issues
    with pytest.raises(ValueError, match="check_meshes"):
        validate_physics(robot, check_meshes=False, load_collision_meshes=True)
    path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\n", encoding="ascii")
    assert not validate_physics(robot).issues
    report = validate_physics(robot, load_collision_meshes=True)
    assert report.simulation_errors[0].code == "unusable_collision_mesh"
    assert "geometry.obj" in report.simulation_errors[0].message
    with pytest.raises(ValueError, match="geometry.obj"):
        CollisionModel(robot, ["j1"], strict=True)
    path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n", encoding="ascii")
    assert not validate_physics(robot, load_collision_meshes=True).issues
    assert CollisionModel(robot, ["j1"], strict=True).is_valid([0])


def test_missing_dae_dependencies_name_both_packages(tmp_path, monkeypatch):
    path = tmp_path / "geometry.dae"
    path.touch()
    monkeypatch.setitem(sys.modules, "trimesh", None)
    robot = _arm(
        f'<collision><geometry><mesh filename="{path.as_posix()}"/></geometry></collision>'
    )
    issue = validate_physics(robot, load_collision_meshes=True).collision_issues[0]
    assert "trimesh and pycollada" in issue.message


def test_mimic_tip_advisory_does_not_change_default_tip_warning_state():
    robot = URDF.from_xml_string(f"""<robot name="gripper">
        <link name="base"/>
        <link name="arm">{INERTIAL}{BALL}</link>
        <link name="tip">{INERTIAL}{BALL}</link>
        <joint type="continuous" name="drive"><parent link="base"/><child link="arm"/>
          <limit effort="1" velocity="1"/></joint>
        <joint type="continuous" name="follow"><parent link="arm"/><child link="tip"/>
          <limit effort="1" velocity="1"/><mimic joint="drive"/></joint>
    </robot>""")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = validate_physics(robot)
    assert [i.code for i in report.warnings] == ["mimic_tip"]
    assert report.checks == {
        "kinematics": "WARNING",
        "dynamics": "WARNING",
        "simulation": "PASS",
    }
    assert report.simulation_errors == []
    with pytest.warns(UserWarning, match="mimic"):
        robot.extract_screw_axes()
