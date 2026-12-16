#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""URDF to ManipulatorDynamics: centre-of-mass frames reach the dynamics.

``URDF.to_manipulator_dynamics()`` and ``URDFToSerialManipulator`` must build
the same model. The expected values are closed-form: a rod about a joint axis
through the origin has ``I_axis = I_com + m r^2``.
"""

import numpy as np
import pytest

from ManipulaPy.urdf import URDF
from ManipulaPy.urdf_processor import URDFToSerialManipulator

G = np.array([0.0, 0.0, -9.81])  # m/s^2

# One revolute z joint at the origin; mass 2 kg with its CoM at (1, 0, 0) m
# and Izz = 0.3 kg m^2 about the CoM.
ONE_LINK = """<?xml version="1.0"?>
<robot name="one_link">
  <link name="base"/>
  <link name="arm">
    <inertial>
      <origin xyz="1 0 0" rpy="0 0 0"/>
      <mass value="2"/>
      <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.2" iyz="0" izz="0.3"/>
    </inertial>
  </link>
  <joint name="j1" type="revolute">
    <parent link="base"/>
    <child link="arm"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3" upper="3" effort="10" velocity="1"/>
  </joint>
</robot>
"""

# Two joints with offset, rotated inertial frames and off-diagonal inertia.
TWO_LINK = """<?xml version="1.0"?>
<robot name="two_link">
  <link name="base"/>
  <link name="l1">
    <inertial>
      <origin xyz="0.2 0.01 0.0" rpy="0.1 0.2 0.3"/>
      <mass value="1.5"/>
      <inertia ixx="0.01" ixy="0.001" ixz="0" iyy="0.02" iyz="0" izz="0.03"/>
    </inertial>
  </link>
  <link name="l2">
    <inertial>
      <origin xyz="0.15 0 0.02" rpy="0 0.3 0"/>
      <mass value="0.8"/>
      <inertia ixx="0.004" ixy="0" ixz="0.0005" iyy="0.006" iyz="0" izz="0.005"/>
    </inertial>
  </link>
  <joint name="j1" type="revolute">
    <parent link="base"/>
    <child link="l1"/>
    <origin xyz="0 0 0.1" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3" upper="3" effort="10" velocity="1"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="l1"/>
    <child link="l2"/>
    <origin xyz="0.4 0 0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3" upper="3" effort="10" velocity="1"/>
  </joint>
</robot>
"""


def test_to_manipulator_dynamics_uses_the_com_frame() -> None:
    dynamics = URDF.from_xml_string(ONE_LINK).to_manipulator_dynamics()
    # I_com + m r^2 = 0.3 + 2 * 1^2; without the CoM frame it was 0.3.
    np.testing.assert_allclose(dynamics.mass_matrix([0.0]), [[2.3]], atol=1e-12)


@pytest.mark.parametrize("q", [[0.0, 0.0], [0.4, -0.7], [-1.3, 2.1]])
def test_both_urdf_conversions_build_the_same_dynamics(tmp_path, q) -> None:
    path = tmp_path / "two_link.urdf"
    path.write_text(TWO_LINK, encoding="utf-8")
    native = URDF.from_xml_string(TWO_LINK).to_manipulator_dynamics()
    processor = URDFToSerialManipulator(str(path)).dynamics

    np.testing.assert_allclose(
        native.mass_matrix(q), processor.mass_matrix(q), rtol=1e-12, atol=1e-14
    )
    np.testing.assert_allclose(
        native.gravity_forces(q, g=G),
        processor.gravity_forces(q, g=G),
        rtol=1e-12,
        atol=1e-12,
    )


def _rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF rpy: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


TOOL_JOINT_RPY = (0.3, 0.0, 0.5)
TOOL_COM_XYZ = (0.1, 0.05, 0.0)
TOOL_COM_RPY = (0.2, 0.1, 0.0)
TOOL_INERTIA = np.array(
    [[0.004, 0.0002, 0.0], [0.0002, 0.005, 0.0003], [0.0, 0.0003, 0.006]]
)  # kg m^2, about the tool CoM, in the tool's inertial frame


def _arm_with_tool(axis: str) -> str:
    """ONE_LINK with the joint axis ``axis`` and a 0.5 kg tool fixed at x = 2 m."""
    xml = ONE_LINK.replace('<axis xyz="0 0 1"/>', f'<axis xyz="{axis}"/>')
    i = TOOL_INERTIA
    tool = f"""
  <link name="tool">
    <inertial>
      <origin xyz="{' '.join(map(str, TOOL_COM_XYZ))}"
              rpy="{' '.join(map(str, TOOL_COM_RPY))}"/>
      <mass value="0.5"/>
      <inertia ixx="{i[0, 0]}" ixy="{i[0, 1]}" ixz="{i[0, 2]}"
               iyy="{i[1, 1]}" iyz="{i[1, 2]}" izz="{i[2, 2]}"/>
    </inertial>
  </link>
  <joint name="tool_joint" type="fixed">
    <parent link="arm"/>
    <child link="tool"/>
    <origin xyz="2 0 0" rpy="{' '.join(map(str, TOOL_JOINT_RPY))}"/>
  </joint>
</robot>"""
    return xml.replace("</robot>", tool)


def _tool_com_and_inertia():
    """World CoM position (m) and inertia (kg m^2) of the tool at q = 0."""
    R_joint = _rpy(*TOOL_JOINT_RPY)
    position = np.array([2.0, 0.0, 0.0]) + R_joint @ np.array(TOOL_COM_XYZ)
    R = R_joint @ _rpy(*TOOL_COM_RPY)
    return position, R @ TOOL_INERTIA @ R.T


def test_a_fixed_tool_adds_its_inertia_to_the_moving_link() -> None:
    dynamics = URDF.from_xml_string(_arm_with_tool("0 0 1")).to_manipulator_dynamics()
    p, inertia = _tool_com_and_inertia()
    # About z through the origin: I_zz + m (x^2 + y^2) for the arm and the tool.
    expected = 0.3 + 2.0 * 1.0**2 + inertia[2, 2] + 0.5 * (p[0] ** 2 + p[1] ** 2)
    np.testing.assert_allclose(dynamics.mass_matrix([0.0]), [[expected]], atol=1e-12)


def test_a_fixed_tool_adds_its_weight_to_the_gravity_torque() -> None:
    dynamics = URDF.from_xml_string(_arm_with_tool("0 1 0")).to_manipulator_dynamics()
    p, _ = _tool_com_and_inertia()
    # g(q) = dV/dq; turning about +y by q moves a point at x to z = -x sin q,
    # so dV/dq at 0 is -9.81 * sum(m x).
    expected = -9.81 * (2.0 * 1.0 + 0.5 * p[0])
    np.testing.assert_allclose(
        dynamics.gravity_forces([0.0], g=G), [expected], atol=1e-10
    )


def test_a_fixed_tool_reaches_both_conversion_paths(tmp_path) -> None:
    xml = _arm_with_tool("0 1 0")
    path = tmp_path / "arm_with_tool.urdf"
    path.write_text(xml, encoding="utf-8")
    native = URDF.from_xml_string(xml).to_manipulator_dynamics()
    processor = URDFToSerialManipulator(str(path)).dynamics
    for q in ([0.0], [0.7], [-2.2]):
        np.testing.assert_allclose(
            native.mass_matrix(q), processor.mass_matrix(q), rtol=1e-12, atol=1e-14
        )
        np.testing.assert_allclose(
            native.gravity_forces(q, g=G),
            processor.gravity_forces(q, g=G),
            rtol=1e-12,
            atol=1e-12,
        )
