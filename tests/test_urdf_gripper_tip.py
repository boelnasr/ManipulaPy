#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The default tip stops where the gripper begins (lengths in m, angles in rad)."""

import warnings
from pathlib import Path

import numpy as np
import pytest

from ManipulaPy import ManipulaPy_data
from ManipulaPy.ManipulaPy_data import ROBOT_DATABASE, get_robot_urdf
from ManipulaPy.urdf import URDF
from ManipulaPy.urdf_processor import URDFToSerialManipulator

DATA = Path(ManipulaPy_data.__file__).parent
ARM = [f"panda_joint{i}" for i in range(1, 8)]
GRAVITY = [0.0, 0.0, -9.81]  # m/s^2, root frame
POSES = np.array(
    [
        [0.0, -0.3, 0.0, -2.0, 0.0, 1.7, 0.785],
        [0.5, 0.8, -0.4, -1.2, 1.1, 2.4, -0.6],
    ]
)

# Default tip and its joint count for every bundled URDF.
DEFAULT_CHAINS = {
    "abb/irb2400.urdf": ("tool0", 6),
    "fanuc/lrmate200ib.urdf": ("flange", 6),
    "fanuc/m16ib.urdf": ("tool0", 6),
    "fanuc_crx/crx10ia.urdf": ("flange", 6),
    "fanuc_crx/crx10ia_l.urdf": ("flange", 6),
    "fanuc_crx/crx20ia_l.urdf": ("flange", 6),
    "fanuc_crx/crx30ia.urdf": ("flange", 6),
    "fanuc_crx/crx5ia.urdf": ("flange", 6),
    "franka_panda/panda.urdf": ("panda_hand", 7),
    "kinova/gen3/gen3.urdf": ("EndEffector_Link", 7),
    "kinova/gen3/gen3_v12.urdf": ("camera_color_frame", 7),
    "kinova/jaco/jaco_6dof.urdf": ("j2s6s300_end_effector", 6),
    "kinova/jaco/jaco_7dof.urdf": ("j2s7s300_end_effector", 7),
    "kuka_iiwa/iiwa14/iiwa14.urdf": ("iiwa_link_ee", 7),
    "kuka_iiwa/iiwa14/lbr_iiwa_14_r820.urdf": ("tool0", 7),
    "kuka_iiwa/iiwa7/iiwa7.urdf": ("iiwa_link_ee", 7),
    "robotiq/robotiq_2f_140.urdf": ("left_inner_finger_pad", 1),
    "robotiq/robotiq_2f_85.urdf": ("left_inner_finger_pad", 1),
    "universal_robots/ur10/ur10.urdf": ("tool0", 6),
    "universal_robots/ur10e/ur10e.urdf": ("tool0", 6),
    "universal_robots/ur16e/ur16e.urdf": ("tool0", 6),
    "universal_robots/ur3/ur3.urdf": ("tool0", 6),
    "universal_robots/ur3e/ur3e.urdf": ("tool0", 6),
    "universal_robots/ur5/ur5.urdf": ("tool0", 6),
    "universal_robots/ur5e/ur5e.urdf": ("tool0", 6),
    "xarm/xarm6_robot.urdf": ("link6", 6),
    "xarm/xarm6_robot_white.urdf": ("link6", 6),
    "xarm/xarm6_with_gripper.urdf": ("xarm_gripper_base_link", 6),
}


def _quiet(build, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build(*args, **kwargs)


def _load(name):
    return _quiet(URDF.load, DATA / name, load_meshes=False)


def test_every_bundled_urdf_is_listed():
    found = {
        p.relative_to(DATA).as_posix()
        for p in DATA.rglob("*.urdf")
        if "_source" not in p.parts
    }
    assert found == set(DEFAULT_CHAINS)


@pytest.mark.parametrize("name", sorted(DEFAULT_CHAINS))
def test_default_chain_of_bundled_robot(name):
    robot = _load(name)
    tip, joints = DEFAULT_CHAINS[name]
    assert robot.end_effector_link.name == tip
    assert len(_quiet(robot.extract_screw_axes)["joint_names"]) == joints


@pytest.mark.parametrize("name", ["panda", "franka_panda", "xarm6_gripper"])
def test_catalogue_dof_is_the_default_chain(name):
    processor = _quiet(URDFToSerialManipulator, get_robot_urdf(name))
    assert processor.num_dofs == ROBOT_DATABASE[name]["dof"]


# ------------------------------------------------------------------ the Panda


def test_panda_kinematics_are_the_old_chain_up_to_the_hand():
    robot = _load("franka_panda/panda.urdf")
    new = _quiet(URDFToSerialManipulator, get_robot_urdf("panda"))
    old = _quiet(
        URDFToSerialManipulator,
        get_robot_urdf("panda"),
        tip_link="panda_leftfinger",
    )
    assert new.joint_names == ARM
    assert old.joint_names == ARM + ["panda_finger_joint1"]
    assert new.end_effector_name == "panda_hand"
    np.testing.assert_array_equal(
        new.serial_manipulator.S_list, old.serial_manipulator.S_list[:, :7]
    )
    home = robot.link_fk(np.zeros(8), use_names=True)
    hand_to_finger = np.linalg.inv(home["panda_hand"]) @ home["panda_leftfinger"]
    for q in POSES:
        T_new = new.serial_manipulator.forward_kinematics(q)
        T_old = old.serial_manipulator.forward_kinematics(np.r_[q, 0.0])
        np.testing.assert_allclose(T_new @ hand_to_finger, T_old, atol=1e-12)


def test_panda_explicit_finger_tip_keeps_the_old_eight_joints():
    robot = _load("franka_panda/panda.urdf")
    params = _quiet(robot.extract_screw_axes, tip_link="panda_leftfinger")
    assert params["joint_names"] == ARM + ["panda_finger_joint1"]


@pytest.mark.parametrize("q", POSES)
def test_panda_default_model_carries_hand_and_both_fingers(q):
    """Gravity torques equal those of the whole URDF with the gripper closed."""
    robot = _load("franka_panda/panda.urdf")
    dynamics = _quiet(robot.to_manipulator_dynamics)
    inertials = [link.inertial for link in robot.links if link.inertial is not None]
    assert len(inertials) == 11  # link0..7, hand, two fingers

    def potential(angles):  # J
        frames = robot.link_fk(np.r_[angles, 0.0], use_names=True)
        return sum(
            9.81
            * link.inertial.mass
            * (frames[link.name] @ link.inertial.origin.matrix)[2, 3]
            for link in robot.links
            if link.inertial is not None
        )

    step = 1e-6
    expected = [
        (potential(q + step * e) - potential(q - step * e)) / (2 * step)
        for e in np.eye(7)
    ]
    np.testing.assert_allclose(dynamics.gravity_forces(q, GRAVITY), expected, atol=1e-6)
    assert dynamics.Glist[-1][3, 3] == pytest.approx(
        0.35973 + 0.6544 + 2 * 0.0291
    )  # kg: link7, hand, fingers


def test_explicit_hand_tip_leaves_the_fingers_out_as_before():
    robot = _load("franka_panda/panda.urdf")
    dynamics = _quiet(robot.to_manipulator_dynamics, tip_link="panda_hand")
    assert dynamics.Glist[-1][3, 3] == pytest.approx(0.35973 + 0.6544)


def test_xarm_default_model_carries_the_whole_gripper():
    robot = _load("xarm/xarm6_with_gripper.urdf")
    params = robot.extract_screw_axes(strict=True)  # no mimic joint on the chain
    carried = sum(
        link.inertial.mass
        for link in robot.links
        if link.name == "link6"
        or "gripper" in link.name
        or "finger" in link.name
        or "knuckle" in link.name
    )
    assert params["G_list"][-1][3, 3] == pytest.approx(carried)


def test_xarm_knuckle_tip_gives_the_old_seven_joints():
    robot = _load("xarm/xarm6_with_gripper.urdf")
    params = robot.extract_screw_axes(tip_link="left_outer_knuckle")
    assert params["joint_names"] == [f"joint{i}" for i in range(1, 7)] + ["drive_joint"]
    with pytest.raises(ValueError, match="mimic"):
        robot.extract_screw_axes(tip_link="left_finger")


# ------------------------------------------------------------------ the rule


def _link(name, mass=1.0):
    return (
        f'<link name="{name}"><inertial><mass value="{mass}"/>'
        '<inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>'
        "</inertial></link>"
    )


def _joint(name, parent, child, kind="revolute", mimic=None):
    extra = f'<mimic joint="{mimic}"/>' if mimic else ""
    return (
        f'<joint name="{name}" type="{kind}"><parent link="{parent}"/>'
        f'<child link="{child}"/><origin xyz="0 0 0.1"/><axis xyz="0 1 0"/>'
        f'<limit lower="0" upper="1" effort="1" velocity="1"/>{extra}</joint>'
    )


def _robot(*joints):
    children = [j.split('<child link="')[1].split('"')[0] for j in joints]
    links = "".join(_link(name) for name in ["base", *children])
    return URDF.from_xml_string(f'<robot name="r">{links}{"".join(joints)}</robot>')


def _tip_and_joints(robot):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # neither ambiguous nor behind a mimic
        tip = robot.end_effector_link.name
        return tip, robot.extract_screw_axes()["joint_names"]


# A two-jaw gripper behind "hand", on one arm joint.
def _jaws(kind="prismatic", parent="hand"):
    return (
        _joint("grip", parent, "a_jaw", kind),
        _joint("grip2", parent, "b_jaw", kind, mimic="grip"),
    )


@pytest.mark.parametrize("kind", ["prismatic", "revolute"])
def test_gripper_begins_at_the_parent_of_the_driver(kind):
    robot = _robot(_joint("j1", "base", "hand"), *_jaws(kind))
    assert _tip_and_joints(robot) == ("hand", ["j1"])


def test_parallel_linkage_in_the_arm_is_not_cut():
    # j2 drives the bar beside it, but the wrist j3 moves behind it too.
    robot = _robot(
        _joint("j1", "base", "a"),
        _joint("j2", "a", "b"),
        _joint("bar", "a", "c", mimic="j2"),
        _joint("j3", "b", "wrist"),
    )
    assert _tip_and_joints(robot) == ("wrist", ["j1", "j2", "j3"])


def test_levelling_mimic_after_its_driver_is_not_a_gripper():
    # Nothing but j2 and its mimic behind "a", but no second jaw beside j2.
    robot = _robot(
        _joint("j1", "base", "a"),
        _joint("j2", "a", "b"),
        _joint("level", "b", "plate", mimic="j2"),
    )
    assert robot.end_effector_link.name == "plate"


def test_linkage_and_gripper_cuts_only_the_gripper():
    robot = _robot(
        _joint("j1", "base", "a"),
        _joint("j2", "a", "b"),
        _joint("bar", "a", "c", mimic="j2"),
        _joint("j3", "b", "hand"),
        *_jaws(),
    )
    assert robot.end_effector_link.name == "hand"
    assert robot.extract_screw_axes()["joint_names"] == ["j1", "j2", "j3"]


def test_gripper_without_an_arm_keeps_its_joint():
    robot = _robot(*_jaws(parent="base"))
    assert robot.end_effector_link.name == "a_jaw"
    assert robot.extract_screw_axes()["joint_names"] == ["grip"]


def test_a_tool_frame_beside_the_fingers_is_still_ambiguous():
    robot = _robot(
        _joint("j1", "base", "hand"), *_jaws(), _joint("f", "hand", "tcp", "fixed")
    )
    with pytest.warns(UserWarning, match=r"\['hand', 'tcp'\]"):
        assert robot.end_effector_link.name == "hand"


def test_two_grippers_warn_once_with_their_bases():
    robot = _robot(
        _joint("j1", "base", "left"),
        _joint("j2", "base", "right"),
        _joint("g1", "left", "a1"),
        _joint("m1", "left", "b1", mimic="g1"),
        _joint("g2", "right", "a2"),
        _joint("m2", "right", "b2", mimic="g2"),
    )
    with pytest.warns(UserWarning, match=r"\['left', 'right'\]"):
        assert robot.end_effector_link.name == "left"


def test_independent_fingers_are_not_cut():
    robot = _robot(
        _joint("j1", "base", "hand"),
        *_jaws(),
        _joint("thumb", "hand", "c_jaw"),
    )
    with pytest.warns(UserWarning, match="several end-effector candidates"):
        assert robot.end_effector_link.name == "a_jaw"


def test_strict_model_checks_the_carried_fingers():
    robot = _robot(_joint("j1", "base", "hand"), *_jaws())
    robot.to_manipulator_dynamics(strict=True)
    # 1 + 1 > 0.01: no rigid body has such an inertia.
    robot.link_map["b_jaw"].inertial.inertia = np.diag([1.0, 0.01, 0.01])
    with pytest.raises(ValueError, match="b_jaw"):
        robot.to_manipulator_dynamics(strict=True)


def test_massless_finger_is_carried_without_complaint():
    robot = _robot(_joint("j1", "base", "hand"), *_jaws())
    robot.link_map["b_jaw"].inertial = None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        robot.to_manipulator_dynamics(strict=True)


def test_mimic_of_a_mimic_joint_is_part_of_the_gripper():
    robot = _robot(
        _joint("j1", "base", "hand"),
        *_jaws(),
        _joint("grip3", "a_jaw", "tip_pad", mimic="grip2"),
    )
    dynamics = robot.to_manipulator_dynamics()
    assert robot.end_effector_link.name == "hand"
    assert dynamics.Glist[-1][3, 3] == pytest.approx(4.0)  # kg: hand and 3 parts


def _chained_jaws():
    """grip2 = grip + 0.2 and pad = 2 * grip2 + 0.1, all sliding along y (m)."""
    joints = [
        _joint("j1", "base", "hand"),
        *_jaws(),
        _joint("pad", "hand", "c_jaw", "prismatic", mimic="grip2"),
    ]
    joints[2] = joints[2].replace('"grip"/>', '"grip" offset="0.2"/>')
    joints[3] = joints[3].replace('"grip2"/>', '"grip2" multiplier="2" offset="0.1"/>')
    return _robot(*joints)


def test_chained_mimic_joints_follow_their_driver():
    robot = _chained_jaws()
    q = np.array([[0.0, 0.0], [0.0, 0.3]])  # j1 (rad), grip (m)
    expected = [0.5, 1.1]  # y of c_jaw, m
    batch = robot.link_fk_batch(q)["c_jaw"]
    for i, y in enumerate(expected):
        assert robot.link_fk(q[i], use_names=True)["c_jaw"][1, 3] == pytest.approx(y)
        assert batch[i, 1, 3] == pytest.approx(y)
    assert robot.validate_physics(check_meshes=False).dynamics_valid


def test_chained_mimic_joints_place_the_carried_mass():
    dynamics = _chained_jaws().to_manipulator_dynamics(strict=True)
    # hand, a_jaw, b_jaw and c_jaw, 1 kg each, at y = 0, 0, 0.2 and 0.5 m
    assert dynamics.Mlist_per_link[-1][1, 3] == pytest.approx(0.7 / 4)


def test_mimic_joints_that_follow_each_other_are_reported():
    robot = _chained_jaws()
    robot.joint_map["grip2"].mimic.joint = "pad"
    report = robot.validate_physics(check_meshes=False)
    assert {i.element_name for i in report.errors if i.code == "invalid_mimic"} == {
        "grip2",
        "pad",
    }
    robot.link_fk(np.zeros(2))  # must end


def test_joint_of_a_carried_finger_has_to_be_valid():
    robot = _robot(_joint("j1", "base", "hand"), *_jaws())
    robot.joint_map["grip2"].origin.xyz = np.array([np.nan, 0.0, 0.0])
    with pytest.raises(ValueError, match="grip2"):
        robot.to_manipulator_dynamics()


def test_every_mimic_joint_on_the_way_to_the_driver_has_to_be_valid():
    # grip2 follows a lever elsewhere on the robot, which follows grip.
    relay = _joint("relay", "base", "lever", "prismatic", mimic="grip")
    grip, grip2 = _jaws()
    robot = _robot(
        _joint("j1", "base", "hand"),
        relay,
        grip,
        grip2.replace('"grip"/>', '"relay"/>'),
    )
    assert robot.end_effector_link.name == "hand"
    robot.to_manipulator_dynamics(strict=True)
    robot.joint_map["relay"].mimic.offset = np.nan
    with pytest.raises(ValueError, match="grip2"):
        robot.to_manipulator_dynamics(strict=True)
