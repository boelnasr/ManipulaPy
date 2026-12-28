#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Both dynamics entry points should check the same moving bodies."""

import warnings

import numpy as np
import pytest

from ManipulaPy.urdf import URDF
from ManipulaPy.urdf_processor import URDFToSerialManipulator


def _mass(tensor):
    return f'<inertial><mass value="2"/>{tensor}</inertial>'


GOOD = _mass('<inertia ixx="0.01" iyy="0.02" izz="0.02"/>')


def _model(arm=GOOD, tool="", axis="0 0 1", extra=""):
    return f"""<robot name="test">
      <link name="base"/>
      <link name="arm">{arm}</link>
      <link name="tool">{tool}</link>
      <joint name="shoulder" type="continuous">
        <parent link="base"/><child link="arm"/><axis xyz="{axis}"/>
        <limit effort="10" velocity="2"/>
      </joint>
      <joint name="mount" type="fixed">
        <parent link="arm"/><child link="tool"/>
      </joint>
      {extra}
    </robot>"""


@pytest.mark.parametrize(
    "arm",
    [
        "",
        _mass(""),
        _mass('<inertia ixx="0" iyy="0" izz="0"/>'),
        _mass('<inertia ixx="0" iyy="1" izz="1"/>'),
        _mass('<inertia ixx="1" iyy="1" izz="2.1"/>'),
    ],
    ids=["no mass", "missing tensor", "zero tensor", "zero moment", "triangle"],
)
def test_strict_rejects_doubtful_dynamics_but_preserves_kinematics(tmp_path, arm):
    path = tmp_path / "arm.urdf"
    path.write_text(_model(arm), encoding="utf-8")
    robot = URDF.load(path)
    assert not robot.validate_physics().dynamics_valid
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        robot.to_serial_manipulator()
        assert np.isfinite(robot.link_fk(use_names=True)["tool"]).all()
    for build in (
        robot.to_manipulator_dynamics,
        lambda **kw: URDFToSerialManipulator(path, **kw),
    ):
        with pytest.warns(UserWarning, match="Dynamics.*arm") as caught:
            build()
        assert len(caught) == 1
        if not arm:
            assert "1 kg at the joint" in str(caught[0].message)
        with pytest.raises(ValueError, match="Dynamics.*arm"):
            build(strict=True)


def test_fixed_payload_supplies_required_mass(tmp_path):
    path = tmp_path / "payload.urdf"
    path.write_text(_model(arm="", tool=GOOD), encoding="utf-8")
    robot = URDF.load(path)
    assert robot.validate_physics(expected_mass=2).dynamics_valid
    robot.to_manipulator_dynamics(strict=True)
    URDFToSerialManipulator(path, strict=True)


def test_bad_fixed_payload_blocks_strict_conversion():
    robot = URDF.from_xml_string(_model(tool=_mass("")))
    with pytest.raises(ValueError, match="tool"):
        robot.to_manipulator_dynamics(strict=True)


@pytest.mark.parametrize("strict", [False, True])
def test_invalid_axis_is_rejected_before_forward_kinematics(strict):
    robot = URDF.from_xml_string(_model(axis="0 0 0"))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError, match="shoulder"):
            robot.to_manipulator_dynamics(strict=strict)


def test_strict_checks_selected_chain_while_report_checks_whole_robot():
    robot = URDF.from_xml_string(_model(extra="""<link name="unused"/>
            <joint name="other" type="continuous">
              <parent link="base"/><child link="unused"/>
              <axis xyz="1 0 0"/>
            </joint>"""))
    assert not robot.validate_physics().dynamics_valid
    with pytest.warns(UserWarning, match="several end-effector candidates"):
        robot.to_manipulator_dynamics(strict=True)
