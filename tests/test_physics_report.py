# SPDX-License-Identifier: AGPL-3.0-or-later
"""Physics validation reports separate dynamics from kinematics and simulation."""

import json

import numpy as np
import pytest

from ManipulaPy.urdf import URDF, Inertial, validate_physics, validate_urdf


def _model(
    inertia='<inertia ixx="1" iyy="1" izz="2"/>',
    mass=2,
    *,
    extra="",
    axis="0 1 0",
    limit='<limit lower="-1" upper="1" effort="4" velocity="2"/>',
    joint_type="revolute",
    mimic="",
):
    return URDF.from_xml_string(f"""
    <robot name="arm">
      <link name="base"/>
      <link name="arm"><inertial><mass value="{mass}"/>{inertia}</inertial>{extra}
        <collision><geometry><sphere radius="0.5"/></geometry></collision></link>
      <joint name="j1" type="{joint_type}">
        <parent link="base"/><child link="arm"/><axis xyz="{axis}"/>{limit}{mimic}
      </joint>
    </robot>""")


def _codes(report):
    return [i.code for i in report.issues]


@pytest.mark.parametrize(
    "inertia,code",
    [
        ("", "missing_inertia"),
        ("<inertia/>", "missing_inertia"),
        ('<inertia ixx="0" iyy="1" izz="1"/>', "nonpositive_inertia"),
        ('<inertia ixx="1" iyy="1" izz="2.1"/>', "inertia_triangle"),
        # A diagonal-only check would miss this one.
        ('<inertia ixx="1" iyy="1" izz="1" ixy="0.6"/>', "inertia_triangle"),
    ],
)
def test_bad_tensor_does_not_invalidate_kinematics(inertia, code):
    robot = _model(inertia)
    report = validate_physics(robot)
    assert not report.valid and not report.dynamics_valid
    assert _codes(report) == [code]
    assert report.checks == {
        "kinematics": "PASS",
        "dynamics": "FAIL",
        "simulation": "FAIL",
    }
    assert report.dynamics_errors[0].element_name == "arm"
    assert report.dynamics_errors[0].remediation in str(report)
    assert json.loads(json.dumps(report.to_dict(), allow_nan=False)) == report.to_dict()
    assert validate_urdf(robot).valid
    assert len(validate_urdf(robot).warnings) == 1


def test_rounding_and_optional_reference_mass():
    robot = _model('<inertia ixx="1" iyy="1" izz="2.001"/>', mass=9)
    assert not validate_physics(robot, expected_mass=10).issues
    report = validate_physics(robot, expected_mass=10, mass_tolerance=0.09)
    assert report.valid and report.total_mass == 9
    assert _codes(report) == ["mass_mismatch"]
    assert report.checks["dynamics"] == "WARNING"


@pytest.mark.parametrize(
    "args",
    [
        {"expected_mass": np.nan},
        {"expected_mass": 0},
        {"mass_tolerance": -1},
        {"mass_tolerance": np.inf},
    ],
)
def test_invalid_reference_mass_arguments(args):
    with pytest.raises(ValueError):
        validate_physics(_model(), **args)


def test_nonfinite_data_after_loading_is_json_safe():
    robot = _model()
    robot._links["arm"].inertial.mass = np.nan
    report = validate_physics(robot)
    assert _codes(report) == ["invalid_inertial"]
    assert report.total_mass is None
    json.dumps(report.to_dict(), allow_nan=False)


def test_placeholder_is_only_advisory():
    report = validate_physics(_model('<inertia ixx="1" iyy="1" izz="1"/>', mass=1))
    assert _codes(report) == ["placeholder_inertial"]
    assert report.dynamics_valid


@pytest.mark.parametrize("axis", ["0 0 0", "nan 0 1", "1 0"])
def test_bad_axes_affect_all_applications(axis):
    report = validate_physics(_model(axis=axis))
    assert _codes(report) == ["invalid_axis"]
    assert set(report.checks.values()) == {"FAIL"}


def test_position_limits_are_not_required_for_continuous_joints():
    limit = '<limit effort="1" velocity="2"/>'
    assert not validate_physics(_model(limit=limit, joint_type="continuous")).issues
    assert _codes(validate_physics(_model(limit=limit))) == ["invalid_limits"]
    assert _codes(validate_physics(_model(limit=""))) == ["missing_limits"]


def test_effort_and_velocity_limits():
    limit = '<limit lower="-1" upper="1" velocity="0"/>'
    report = validate_physics(_model(limit=limit))
    assert len(report.warnings) == 2 and report.valid
    assert _codes(report) == ["invalid_effort", "invalid_velocity"]
    assert report.checks["simulation"] == "WARNING"
    limit = '<limit lower="-1" upper="1" effort="-1" velocity="nan"/>'
    report = validate_physics(_model(limit=limit))
    assert len(report.errors) == 2 and report.dynamics_valid


def test_mesh_checks_use_resolved_paths_only(tmp_path, monkeypatch):
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "present.stl").touch()
    (tmp_path / "elsewhere.stl").touch()
    monkeypatch.chdir(tmp_path)
    path = folder / "test.urdf"
    path.write_text(
        """<robot name="mesh"><link name="base">
        <visual><geometry><mesh filename="present.stl"/></geometry></visual>
        <visual><geometry><mesh filename="elsewhere.stl"/></geometry></visual>
        <collision><geometry><mesh filename="package://unknown/no.stl"/></geometry></collision>
        </link></robot>""",
        encoding="utf-8",
    )
    robot = URDF.load(path)
    assert not validate_physics(robot, check_meshes=False).issues
    report = validate_physics(robot)
    assert _codes(report) == ["missing_visual_mesh", "missing_collision_mesh"]
    assert all(
        not shape.geometry._load_attempted for shape in robot._links["base"].visuals
    )


def test_moving_body_includes_fixed_descendants_and_fixed_mount_transform():
    robot = URDF.from_xml_string("""<robot name="mounted">
        <link name="world"/><link name="base"/><link name="arm"/>
        <link name="tool"><inertial><mass value="4"/>
          <inertia ixx="1" iyy="1" izz="1"/></inertial>
          <collision><geometry><sphere radius="0.5"/></geometry></collision></link>
        <joint type="fixed" name="mount"><parent link="world"/><child link="base"/></joint>
        <joint type="continuous" name="spin"><parent link="base"/><child link="arm"/>
          <limit effort="1" velocity="1"/></joint>
        <joint type="fixed" name="end"><parent link="arm"/><child link="tool"/></joint>
    </robot>""")
    assert not validate_physics(robot).issues
    robot._joints["mount"].origin.xyz[0] = np.nan
    assert _codes(validate_physics(robot, joint_names=["spin"])) == ["invalid_origin"]
    robot._links["tool"].inertial = None
    assert "massless_body" in _codes(validate_physics(robot))


def test_multiple_roots_and_mimic_reference():
    robot = URDF.from_xml_string(
        '<robot name="r"><link name="a"/><link name="b"/></robot>'
    )
    assert _codes(validate_physics(robot)) == ["multiple_roots"]
    robot = _model(mimic='<mimic joint="missing"/>')
    assert _codes(validate_physics(robot)) == ["invalid_mimic"]


@pytest.mark.parametrize("tensor", [np.eye(2), np.triu(np.ones((3, 3)))])
def test_bad_programmatic_tensors_are_reported(tensor):
    robot = _model()
    robot._links["arm"].inertial.inertia = tensor
    assert _codes(validate_physics(robot)) == ["invalid_inertial"]


def test_mimic_links_still_need_mass_properties():
    robot = URDF.from_xml_string("""<robot name="gripper">
        <link name="base"/>
        <link name="left"><inertial><mass value="4"/>
          <inertia ixx="1" iyy="1" izz="1"/></inertial>
          <collision><geometry><sphere radius="0.5"/></geometry></collision></link>
        <link name="right"><collision><geometry><sphere radius="0.5"/></geometry></collision></link>
        <joint type="continuous" name="drive"><parent link="base"/><child link="left"/>
          <limit effort="1" velocity="1"/></joint>
        <joint type="continuous" name="follow"><parent link="base"/><child link="right"/>
          <limit effort="1" velocity="1"/><mimic joint="drive"/></joint>
    </robot>""")
    report = validate_physics(robot)
    assert _codes(report) == ["massless_body"]
    assert report.errors[0].element_name == "right"
    robot._joints["follow"].mimic.multiplier = np.nan
    assert "invalid_mimic" in _codes(validate_physics(robot))


def test_zero_mass_with_nonzero_inertia_is_suspicious_on_a_fixed_frame():
    robot = _model()
    robot._links["base"].inertial = Inertial(mass=0, inertia=np.eye(3))
    assert _codes(validate_physics(robot)) == ["massless_inertia"]
    robot._links["base"].inertial.inertia.fill(0)
    assert not validate_physics(robot).issues
