#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""URDF to ManipulatorDynamics: centre-of-mass frames reach the dynamics.

``URDF.to_manipulator_dynamics()`` and ``URDFToSerialManipulator`` must build
the same model. The expected values are closed-form: a rod about a joint axis
through the origin has ``I_axis = I_com + m r^2``.
"""

import threading

import numpy as np
import pytest

from ManipulaPy.urdf import URDF
from ManipulaPy.urdf.types import Joint, JointType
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


# --- fixed links merged below a moving link, against a hand-merged oracle ----
# The oracle is the same arm whose last link carries the merged inertial
# directly: the parallel-axis sum is computed here in NumPy, so nothing in it
# goes through the converter's own merge.
L2_OWN = dict(xyz=(0.15, 0.0, 0.02), rpy=(0.0, 0.3, 0.0), mass=0.8)
L2_OWN_INERTIA = np.array(
    [[0.004, 0.0, 0.0005], [0.0, 0.006, 0.0], [0.0005, 0.0, 0.005]]
)  # kg m^2, about the CoM in the inertial frame
TOOL_A = dict(
    joint_xyz=(0.3, -0.05, 0.1),
    joint_rpy=(0.4, -0.3, 0.6),
    com_xyz=(0.05, 0.02, -0.03),
    com_rpy=(0.2, 0.5, -0.1),
    mass=0.5,
    inertia=np.array(
        [[0.004, 0.0007, 0.0002], [0.0007, 0.005, 0.0004], [0.0002, 0.0004, 0.006]]
    ),
)
TOOL_B = dict(
    joint_xyz=(0.1, 0.05, 0.0),
    joint_rpy=(-0.2, 0.1, 0.7),
    com_xyz=(0.0, 0.04, 0.02),
    com_rpy=(0.1, -0.4, 0.3),
    mass=0.3,
    inertia=np.array(
        [[0.002, 0.0003, 0.0], [0.0003, 0.003, 0.0001], [0.0, 0.0001, 0.0025]]
    ),
)


def _pose(xyz, rpy) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = _rpy(*rpy)
    T[:3, 3] = xyz
    return T


def _fmt(values) -> str:
    return " ".join(f"{v:.17g}" for v in values)


def _inertial_xml(xyz, rpy, mass, inertia) -> str:
    i = inertia
    return (
        f'<inertial><origin xyz="{_fmt(xyz)}" rpy="{_fmt(rpy)}"/>'
        f'<mass value="{mass:.17g}"/>'
        f'<inertia ixx="{i[0, 0]:.17g}" ixy="{i[0, 1]:.17g}" ixz="{i[0, 2]:.17g}" '
        f'iyy="{i[1, 1]:.17g}" iyz="{i[1, 2]:.17g}" izz="{i[2, 2]:.17g}"/>'
        "</inertial>"
    )


def _two_dof_arm(l2_body: str, below_l2: str = "") -> str:
    """base -j1(z)- l1 -j2(y)- l2, ``l2_body`` is l2's <inertial> or nothing."""
    l1_inertial = _inertial_xml(
        (0.2, 0.01, 0.0), (0.1, 0.2, 0.3), 1.5, np.diag([0.01, 0.02, 0.03])
    )
    limit = '<limit lower="-3" upper="3" effort="10" velocity="1"/>'
    return f"""<?xml version="1.0"?>
<robot name="arm">
  <link name="base"/>
  <link name="l1">{l1_inertial}</link>
  <link name="l2">{l2_body}</link>
  <joint name="j1" type="revolute"><parent link="base"/><child link="l1"/>
    <origin xyz="0 0 0.1" rpy="0 0 0"/><axis xyz="0 0 1"/>{limit}</joint>
  <joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/>
    <origin xyz="0.4 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/>{limit}</joint>
  {below_l2}
</robot>"""


def _fixed_tool_xml(name: str, parent: str, tool: dict) -> str:
    inertial = _inertial_xml(
        tool["com_xyz"], tool["com_rpy"], tool["mass"], tool["inertia"]
    )
    return (
        f'<link name="{name}">{inertial}</link>'
        f'<joint name="{name}_joint" type="fixed"><parent link="{parent}"/>'
        f'<child link="{name}"/><origin xyz="{_fmt(tool["joint_xyz"])}" '
        f'rpy="{_fmt(tool["joint_rpy"])}"/></joint>'
    )


def _merged_l2_inertial(l2_has_inertial: bool, tools: list) -> str:
    """Parallel-axis sum of l2's body and ``tools``, in l2's link frame.

    ``tools`` is a list of dicts in chain order, each hanging off the previous
    one (the first off l2).
    """
    parts = []  # (R, p, mass, inertia) of each CoM frame in l2's frame
    if l2_has_inertial:
        frame = _pose(L2_OWN["xyz"], L2_OWN["rpy"])
        parts.append((frame[:3, :3], frame[:3, 3], L2_OWN["mass"], L2_OWN_INERTIA))
    chain = np.eye(4)
    for tool in tools:
        chain = chain @ _pose(tool["joint_xyz"], tool["joint_rpy"])
        frame = chain @ _pose(tool["com_xyz"], tool["com_rpy"])
        parts.append((frame[:3, :3], frame[:3, 3], tool["mass"], tool["inertia"]))
    total = sum(m for _, _, m, _ in parts)
    com = sum(m * p for _, p, m, _ in parts) / total
    inertia = np.zeros((3, 3))
    for R, p, m, I in parts:
        d = p - com
        inertia += R @ I @ R.T + m * (d @ d * np.eye(3) - np.outer(d, d))
    return _inertial_xml(com, (0.0, 0.0, 0.0), total, inertia)


def _l2_own_xml() -> str:
    return _inertial_xml(L2_OWN["xyz"], L2_OWN["rpy"], L2_OWN["mass"], L2_OWN_INERTIA)


MERGE_CASES = {
    # A tool with a rotated, off-diagonal inertia on the last of two joints.
    "tool_on_two_dof_chain": (
        True,
        [TOOL_A],
        lambda: _fixed_tool_xml("tool", "l2", TOOL_A),
    ),
    # l2 has no <inertial>: the merge takes its orientation from the link frame.
    "child_without_inertial": (
        False,
        [TOOL_A],
        lambda: _fixed_tool_xml("tool", "l2", TOOL_A),
    ),
    # A fixed child of a fixed child.
    "fixed_child_of_fixed_child": (
        True,
        [TOOL_A, TOOL_B],
        lambda: _fixed_tool_xml("tool", "l2", TOOL_A)
        + _fixed_tool_xml("tool2", "tool", TOOL_B),
    ),
}


@pytest.mark.parametrize("case", list(MERGE_CASES))
@pytest.mark.parametrize("q", [[0.0, 0.0], [0.4, -0.7], [-1.3, 2.1]])
def test_merged_fixed_links_match_a_hand_merged_inertial(case, q) -> None:
    l2_has_inertial, tools, below_l2 = MERGE_CASES[case]
    merged = URDF.from_xml_string(
        _two_dof_arm(_l2_own_xml() if l2_has_inertial else "", below_l2())
    ).to_manipulator_dynamics()
    oracle = URDF.from_xml_string(
        _two_dof_arm(_merged_l2_inertial(l2_has_inertial, tools))
    ).to_manipulator_dynamics()

    np.testing.assert_allclose(
        merged.mass_matrix(q), oracle.mass_matrix(q), rtol=1e-9, atol=1e-12
    )
    np.testing.assert_allclose(
        merged.gravity_forces(q, g=G),
        oracle.gravity_forces(q, g=G),
        rtol=1e-9,
        atol=1e-10,
    )


FIXED_CYCLE = """<?xml version="1.0"?>
<robot name="fixed_cycle">
  <link name="base"/>
  <link name="l1"/>
  <link name="a"/>
  <link name="b"/>
  <joint name="j1" type="revolute">
    <parent link="base"/><child link="l1"/><axis xyz="0 0 1"/>
    <limit lower="-3" upper="3" effort="10" velocity="1"/>
  </joint>
  <joint name="f1" type="fixed"><parent link="l1"/><child link="a"/></joint>
  <joint name="f2" type="fixed"><parent link="a"/><child link="b"/></joint>
</robot>
"""


def test_a_fixed_joint_cycle_raises_instead_of_hanging() -> None:
    robot = URDF.from_xml_string(FIXED_CYCLE)
    # Loading now rejects a cycle, so close it afterwards to keep covering the
    # guard in _fixed_descendants, which protects robots mutated after load.
    robot._joints["f3"] = Joint(
        name="f3", joint_type=JointType.FIXED, parent="b", child="a"
    )
    outcome: list = []

    def run() -> None:
        try:
            robot.extract_screw_axes(tip_link="l1")
            outcome.append(None)
        except Exception as exc:  # reported below, not swallowed
            outcome.append(exc)

    # A regression loops forever, so run it where a timeout can fail the test.
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(timeout=10)
    assert not worker.is_alive(), "_fixed_descendants did not terminate"
    assert isinstance(outcome[0], ValueError)
    assert "a" in str(outcome[0]) and "b" in str(outcome[0])
