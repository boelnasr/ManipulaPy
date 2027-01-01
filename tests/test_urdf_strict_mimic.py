#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Verify the serial conversion boundary against native gripper kinematics."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from ManipulaPy import ManipulaPy_data
from ManipulaPy.urdf import URDF
from ManipulaPy.urdf_processor import URDFToSerialManipulator


@pytest.mark.parametrize(
    "filename,default_tip,mimic,driver,safe_tip,dofs",
    [
        (
            "robotiq/robotiq_2f_85.urdf",
            "left_inner_finger_pad",
            "left_inner_finger_joint",
            "finger_joint",
            "left_outer_finger",
            1,
        ),
        (
            "xarm/xarm6_with_gripper.urdf",
            "left_finger",
            "left_finger_joint",
            "drive_joint",
            "xarm_gripper_base_link",
            6,
        ),
    ],
)
def test_strict_gripper_conversions(
    tmp_path, filename, default_tip, mimic, driver, safe_tip, dofs
):
    path = shutil.copy(Path(ManipulaPy_data.__file__).parent / filename, tmp_path)
    robot = URDF.load(path)
    assert robot.end_effector_link.name == default_tip

    # At home even a frozen mimic looks correct. Moving the driver exposes
    # an orientation error on both grippers, including the xArm whose
    # fingertip frame origin stays correct.
    with pytest.warns(UserWarning, match=mimic):
        serial = robot.to_serial_manipulator()
    q = np.zeros(robot.num_actuated_joints)
    q[robot.actuated_joint_names.index(driver)] = 0.3
    native = robot.link_fk(q, use_names=True)[default_tip]
    approximate = serial.forward_kinematics(q)
    rotation = native[:3, :3].T @ approximate[:3, :3]
    assert np.trace(rotation) == pytest.approx(1 + 2 * np.cos(0.3))
    if driver == "finger_joint":
        assert np.linalg.norm(native[:3, 3] - approximate[:3, 3]) > 0.01

    for convert in (
        robot.extract_screw_axes,
        robot.to_serial_manipulator,
        robot.to_manipulator_dynamics,
        lambda **kw: URDFToSerialManipulator(path, **kw),
    ):
        with pytest.raises(ValueError) as caught:
            convert(strict=True)
        for name in (default_tip, mimic, driver):
            assert f"'{name}'" in str(caught.value)
    with pytest.warns(UserWarning, match=mimic):
        robot.to_manipulator_dynamics()
    with pytest.warns(UserWarning, match=mimic):
        URDFToSerialManipulator(path)

    # The explicit upstream tip must be honored by dynamics, single FK and
    # batch FK. The arm-only xArm chain excludes the gripper drive joint.
    robot.to_manipulator_dynamics(tip_link=safe_tip, strict=True)
    processor = URDFToSerialManipulator(path, strict=True, tip_link=safe_tip)
    assert processor.end_effector_name == safe_tip
    assert processor.num_dofs == dofs
    q = np.full(dofs, 0.2)
    expected = robot.link_fk(dict(zip(processor.joint_names, q)), use_names=True)[
        safe_tip
    ]
    np.testing.assert_allclose(processor.forward_kinematics(q), expected, atol=1e-10)
    np.testing.assert_allclose(
        processor.get_end_effector_transforms(q[None])[0], expected, atol=1e-10
    )
