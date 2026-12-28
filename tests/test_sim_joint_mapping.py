#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""URDF declaration order, PyBullet indices and command order may all differ."""

import types
from math import inf

import pytest

from ManipulaPy.sim.joint_mapping import JointMapping
from ManipulaPy.urdf import URDF

BRANCHED = """<robot name="fork">
  <link name="base"/><link name="mount"/><link name="arm"/>
  <link name="tip"/><link name="wheel"/>
  <joint name="slide" type="prismatic">
    <parent link="arm"/><child link="tip"/><axis xyz="1 0 0"/>
    <limit lower="0" upper="0.5" effort="4" velocity="0.1"/>
  </joint>
  <joint name="mounting" type="fixed">
    <parent link="base"/><child link="mount"/>
  </joint>
  <joint name="spin" type="continuous">
    <parent link="base"/><child link="wheel"/><axis xyz="0 1 0"/>
    <limit effort="7" velocity="5"/>
  </joint>
  <joint name="pivot" type="revolute">
    <parent link="mount"/><child link="arm"/><axis xyz="0 0 1"/>
    <limit lower="-2" upper="1" effort="12" velocity="3"/>
  </joint>
</robot>"""


class Bullet:
    JOINT_REVOLUTE = 0
    JOINT_PRISMATIC = 1
    JOINT_FIXED = 4

    def __init__(self):
        self.joints = [(b"pivot", 0), (b"mounting", 4), (b"spin", 0), (b"slide", 1)]

    def getNumJoints(self, body, physicsClientId):
        assert (body, physicsClientId) == (42, 3)
        return len(self.joints)

    def getJointInfo(self, body, index, physicsClientId):
        assert (body, physicsClientId) == (42, 3)
        return (index, *self.joints[index])


@pytest.fixture
def robot():
    return URDF.from_xml_string(BRANCHED)


def test_joint_mapping_orders_limits_and_motor_indices_together(robot):
    preflight = JointMapping.from_urdf(robot, strict=True)
    assert preflight.indices == ()
    assert preflight.joint_names == ("slide", "spin", "pivot")
    strict = JointMapping.bind(robot, Bullet(), 42, strict=True, physics_client=3)
    assert strict.joint_names == preflight.joint_names
    assert strict.indices == (3, 2, 0)
    legacy = JointMapping.bind(robot, Bullet(), 42, physics_client=3)
    assert legacy.joint_names == ("pivot", "spin", "slide")
    assert legacy.indices == (0, 2, 3)
    assert legacy.effort_limits == (12, 7, 4)
    custom = JointMapping.bind(
        robot, Bullet(), 42, joint_names=["spin", "slide", "pivot"], physics_client=3
    )
    assert custom.indices == (2, 3, 0)
    assert custom.position_limits == ((-inf, inf), (0, 0.5), (-2, 1))
    assert custom.effort_limits == (7, 4, 12)
    assert custom.velocity_limits == (5, 0.1, 3)


@pytest.mark.parametrize(
    "names",
    [
        ["slide", "spin"],
        ["slide", "spin", "spin"],
        ["slide", "spin", "mounting"],
        ["slide", "spin", "unknown"],
        ["slide", "spin", None],
        "pivot",
        {"slide", "spin", "pivot"},
    ],
)
def test_joint_mapping_refuses_ambiguous_commands_before_connecting(robot, names):
    with pytest.raises(ValueError, match="joint_names"):
        JointMapping.from_urdf(robot, joint_names=names)


@pytest.mark.parametrize(
    "replacement, message",
    [
        ((b"pivot", 0), "duplicate"),
        ((b"typo", 1), "Unexpected"),
        ((b"slide", 4), "Missing"),
        ((b"slide", 0), "type mismatch"),
        ((b"", 1), "Empty"),
    ],
)
def test_joint_mapping_refuses_incompatible_backend(robot, replacement, message):
    backend = Bullet()
    backend.joints[-1] = replacement
    with pytest.raises(ValueError, match=message):
        JointMapping.bind(robot, backend, 42, physics_client=3)


def test_strict_mapping_rejects_mimic_before_connecting():
    xml = BRANCHED.replace(
        '<limit effort="7"', '<mimic joint="pivot"/><limit effort="7"'
    )
    robot = URDF.from_xml_string(xml)
    with pytest.raises(ValueError, match="mimic joint 'spin'"):
        JointMapping.from_urdf(robot, strict=True)
    assert JointMapping.bind(robot, Bullet(), 42, physics_client=3).indices == (0, 2, 3)


@pytest.mark.parametrize("kind", ["planar", "floating"])
def test_joint_mapping_rejects_multiple_axes_per_command(kind):
    robot = URDF.from_xml_string(
        BRANCHED.replace('type="continuous"', f'type="{kind}"')
    )
    with pytest.raises(ValueError, match=f"Unsupported {kind} joint 'spin'"):
        JointMapping.from_urdf(robot)


def test_joint_mapping_direct_branched_urdf(tmp_path):
    p = pytest.importorskip("pybullet")
    if not isinstance(p, types.ModuleType):
        pytest.skip("needs the real pybullet")
    path = tmp_path / "fork.urdf"
    path.write_text(BRANCHED, encoding="utf-8")
    robot = URDF.load(path)
    client = p.connect(p.DIRECT)
    try:
        body = p.loadURDF(str(path), useFixedBase=True, physicsClientId=client)
        mapping = JointMapping.bind(robot, p, body, strict=True, physics_client=client)
        assert mapping.joint_names == ("slide", "spin", "pivot")
        # A parent precedes its child in PyBullet even when declared last.
        assert mapping.indices[2] < mapping.indices[0]
        commands = {"slide": 0.2, "spin": 1.7, "pivot": -0.5}
        for index, name in zip(mapping.indices, mapping.joint_names, strict=True):
            p.resetJointState(body, index, commands[name], physicsClientId=client)
        states = {}
        for i in range(p.getNumJoints(body, physicsClientId=client)):
            info = p.getJointInfo(body, i, physicsClientId=client)
            if info[2] != p.JOINT_FIXED:
                states[info[1].decode()] = p.getJointState(
                    body, i, physicsClientId=client
                )[0]
        assert states == pytest.approx(commands)
    finally:
        p.disconnect(physicsClientId=client)
