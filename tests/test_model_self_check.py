#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""``validate_physics(check_model=True)`` compares the serial model with the URDF."""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from ManipulaPy.backend import get_backend, use_backend
from ManipulaPy.dynamics import ManipulatorDynamics
from ManipulaPy.kinematics import SerialManipulator
from ManipulaPy.ManipulaPy_data import get_robot_urdf
from ManipulaPy.urdf import URDF, validate_physics
from ManipulaPy.urdf.__main__ import main

DATA = Path(__file__).resolve().parents[1] / "ManipulaPy" / "ManipulaPy_data"
ROBOTS = sorted(
    p.relative_to(DATA).as_posix()
    for p in DATA.rglob("*.urdf")
    if "_source" not in p.parts
)
NO_MASS_DATA = {"abb/irb2400.urdf", "fanuc/lrmate200ib.urdf", "fanuc/m16ib.urdf"}
# A gripper with turning fingers: the default tip is behind a mimic joint.
MIMIC_TIP = {
    "robotiq/robotiq_2f_140.urdf",
    "robotiq/robotiq_2f_85.urdf",
    "xarm/xarm6_with_gripper.urdf",
}
MISMATCHES = {
    "model_pose_mismatch",
    "model_jacobian_mismatch",
    "model_mass_matrix_mismatch",
    "model_mass_matrix_not_positive_definite",
    "model_gravity_mismatch",
    "model_velocity_force_mismatch",
    "model_dynamics_roundtrip",
}


def _codes(report):
    return {issue.code for issue in report.issues if issue.code.startswith("model_")}


def _check(robot):
    return robot.validate_physics(check_meshes=False, check_model=True)


def _link(name, mass=1.0, com="0.1 0.02 0.03", inertia="0.02"):
    if mass is None:
        return f'<link name="{name}"/>'
    return (
        f'<link name="{name}"><inertial><origin xyz="{com}" rpy="0.3 0.2 0.1"/>'
        f'<mass value="{mass}"/><inertia ixx="{inertia}" iyy="{inertia}" '
        f'izz="{inertia}"/></inertial></link>'
    )


def _joint(
    name,
    parent,
    child,
    kind="revolute",
    axis="0 0 1",
    xyz="0.2 0 0.1",
    limit='<limit lower="-2" upper="2" effort="9" velocity="2"/>',
    extra="",
):
    return (
        f'<joint name="{name}" type="{kind}"><parent link="{parent}"/>'
        f'<child link="{child}"/><origin xyz="{xyz}" rpy="0.1 -0.2 0.3"/>'
        f'<axis xyz="{axis}"/>{limit}{extra}</joint>'
    )


def _arm(*extra, kinds=("revolute",) * 3, **links):
    """Three joints with skew axes behind a fixed offset, and a fixed tool."""
    axes = ("0 0 1", "0 1 0", "0.6 0 0.8")
    parts = [_link("world", None), _link("base", 3.0), _link("a"), _link("b", 2.0)]
    parts += [_link("c", links.get("tip_mass", 0.5)), _link("tool", 0.3)]
    parts += [_joint("mount", "world", "base", "fixed", xyz="0.5 -0.4 1.2")]
    for i, (parent, child) in enumerate((("base", "a"), ("a", "b"), ("b", "c"))):
        parts.append(_joint(f"j{i}", parent, child, kinds[i], axes[i]))
    parts += [_joint("flange", "c", "tool", "fixed"), *extra]
    return URDF.from_xml_string(f'<robot name="arm">{"".join(parts)}</robot>')


def _perturbed(monkeypatch, change):
    """Let ``change`` edit the screw-axis model but not the URDF."""
    original = URDF._extract_screw_axes

    def extract(self, *args, **kwargs):
        params = original(self, *args, **kwargs)
        change(params)
        return params

    monkeypatch.setattr(URDF, "_extract_screw_axes", extract)


# ---------------------------------------------------------------- bundled robots


@pytest.mark.parametrize("path", ROBOTS)
def test_bundled_robot_passes(path):
    robot = URDF.load(DATA / path)
    plain = robot.validate_physics(check_meshes=False)
    report = _check(robot)
    added = report.issues[len(plain.issues) :]
    assert report.issues[: len(plain.issues)] == plain.issues
    assert {i.code for i in added} <= {"model_mass_left_out", "model_check_skipped"}
    assert report.valid == plain.valid
    assert ("model_check_skipped" in _codes(report)) == (
        path in NO_MASS_DATA | MIMIC_TIP
    )


def test_without_the_option_no_model_is_built(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("model built")

    monkeypatch.setattr(URDF, "_extract_screw_axes", fail)
    assert not _codes(_arm().validate_physics(check_meshes=False))


def test_synthetic_arm_has_no_findings():
    assert not _codes(_check(_arm()))


# --------------------------------------------------------------- injected errors


def _turn_axis(params, angle=1e-3):
    """Tilt the last screw axis by ``angle`` rad about a line through the joint."""
    i = params["S_list"].shape[1] - 1
    w = params["S_list"][:3, i]
    normal = np.cross(w, [1.0, 0.0, 0.0])
    normal /= np.linalg.norm(normal)
    tilted = np.cos(angle) * w + np.sin(angle) * normal
    params["S_list"][:, i] = [*tilted, *-np.cross(tilted, params["r_list"][:, i])]


def _heavier(params):
    params["G_list"][1] = params["G_list"][1].copy()
    params["G_list"][1][3:, 3:] *= 1.01


def _shift_com(params):
    params["Mlist_per_link"][1] = params["Mlist_per_link"][1].copy()
    params["Mlist_per_link"][1][0, 3] += 2e-3


@pytest.mark.parametrize("robot", ["synthetic", "ur5"])
@pytest.mark.parametrize(
    "change,expected",
    [
        (_turn_axis, {"model_pose_mismatch", "model_jacobian_mismatch"}),
        (_heavier, {"model_mass_matrix_mismatch", "model_gravity_mismatch"}),
        (_shift_com, {"model_mass_matrix_mismatch", "model_gravity_mismatch"}),
    ],
    ids=["axis_1mrad", "mass_1percent", "com_2mm"],
)
def test_injected_model_error_is_found(monkeypatch, robot, change, expected):
    _perturbed(monkeypatch, change)
    model = _arm() if robot == "synthetic" else URDF.load(get_robot_urdf(robot))
    report = _check(model)
    assert expected <= _codes(report)
    assert not report.valid


def test_wrong_gravity_sign_is_found(monkeypatch):
    original = ManipulatorDynamics.gravity_forces
    monkeypatch.setattr(
        ManipulatorDynamics,
        "gravity_forces",
        lambda self, q, g=None: -original(self, q, g),
    )
    assert _codes(_check(_arm())) == {"model_gravity_mismatch"}


@pytest.mark.parametrize("frame,other", [("space", "body"), ("body", "space")])
def test_wrong_jacobian_frame_is_found(monkeypatch, frame, other):
    original = SerialManipulator.jacobian

    def wrong(self, q, frame_=None, **kwargs):
        asked = kwargs.get("frame", frame_ or "space")
        return original(self, q, frame=other if asked == frame else asked)

    monkeypatch.setattr(SerialManipulator, "jacobian", wrong)
    assert "model_jacobian_mismatch" in _codes(_check(_arm()))


@pytest.mark.parametrize("factor", [-1.0, 0.0, 1.0001])
@pytest.mark.parametrize("robot", ["synthetic", "ur5"])
def test_wrong_velocity_forces_are_found(monkeypatch, robot, factor):
    """Inverse and forward dynamics use the same ones, so the round trip passes."""
    original = ManipulatorDynamics._rnea

    def wrong(self, q, velocity, acceleration, gravity, *args, **kwargs):
        rest = original(self, q, 0 * velocity, acceleration, gravity, *args, **kwargs)
        full = original(self, q, velocity, acceleration, gravity, *args, **kwargs)
        return rest + factor * (full - rest)

    monkeypatch.setattr(ManipulatorDynamics, "_rnea", wrong)
    model = _arm() if robot == "synthetic" else URDF.load(get_robot_urdf(robot))
    assert _codes(_check(model)) == {"model_velocity_force_mismatch"}


def test_forward_dynamics_that_does_not_invert_is_found(monkeypatch):
    original = ManipulatorDynamics.forward_dynamics
    monkeypatch.setattr(
        ManipulatorDynamics,
        "forward_dynamics",
        lambda self, *args: 1.001 * original(self, *args),
    )
    assert _codes(_check(_arm())) == {"model_dynamics_roundtrip"}


def test_indefinite_mass_matrix_is_found(monkeypatch):
    original = ManipulatorDynamics.mass_matrix
    monkeypatch.setattr(
        ManipulatorDynamics,
        "mass_matrix",
        lambda self, q: original(self, q) - 100 * np.eye(len(q)),
    )
    assert "model_mass_matrix_not_positive_definite" in _codes(_check(_arm()))


# ------------------------------------------------------------- robot structures


def test_left_out_mass_is_reported_for_xarm_gripper():
    report = _check(URDF.load(DATA / "xarm/xarm6_with_gripper.urdf"))
    (issue,) = [i for i in report.issues if i.code == "model_mass_left_out"]
    assert issue.severity.value == "warning"
    assert "0.176 kg" in issue.message and "right_finger" in issue.message


def test_panda_gripper_is_carried_so_nothing_is_left_out():
    report = _check(URDF.load(get_robot_urdf("panda")))
    assert "model_mass_left_out" not in _codes(report)


def test_side_branch_behind_a_moving_joint_is_left_out():
    robot = _arm(_link("wheel", 0.25), _joint("spin", "a", "wheel"))
    report = _check(robot)
    # Both leaves qualify; the tool sorts first, so the wheel is the side branch.
    (issue,) = [i for i in report.issues if i.code == "model_mass_left_out"]
    assert "wheel" in issue.message and "0.25 kg" in issue.message
    assert not MISMATCHES & _codes(report)


@pytest.mark.parametrize(
    "kinds",
    [
        ("prismatic", "revolute", "prismatic"),
        ("continuous", "revolute", "continuous"),
    ],
)
def test_other_joint_types(kinds):
    assert not _codes(_check(_arm(kinds=kinds)))


@pytest.mark.parametrize(
    "limit",
    [
        "",
        '<limit lower="1" upper="-1" effort="9" velocity="2"/>',
        '<limit lower="-inf" upper="inf" effort="9" velocity="2"/>',
        '<limit lower="-1e18" upper="1e18" effort="9" velocity="2"/>',
    ],
    ids=["none", "reversed", "infinite", "huge"],
)
@pytest.mark.parametrize("kind", ["revolute", "prismatic"])
def test_unlimited_or_invalid_limits(limit, kind):
    robot = _arm(_link("d"), _joint("j3", "tool", "d", kind, limit=limit))
    assert not _codes(_check(robot))


def test_missing_mass_data_still_checks_kinematics(monkeypatch):
    robot = _arm(_link("d", None), _joint("j3", "tool", "d"))
    report = _check(robot)
    assert _codes(report) == {"model_check_skipped"}
    _perturbed(monkeypatch, _turn_axis)
    assert {"model_pose_mismatch", "model_jacobian_mismatch"} <= _codes(_check(robot))


@pytest.mark.parametrize(
    "broken,reason",
    [
        (_joint("j3", "tool", "d", "planar"), "planar"),
        (_joint("j3", "tool", "d", axis="0 0 0"), "axis"),
        (
            _joint("j3", "tool", "d", extra='<mimic joint="j2"/>'),
            "mimic",
        ),
    ],
    ids=["planar", "bad_axis", "mimic_tip"],
)
def test_impossible_model_is_skipped_not_raised(broken, reason):
    extra = [_link("d"), broken]
    if reason == "mimic":  # a moving joint behind it keeps the chain past it
        extra += [_link("e"), _joint("j4", "d", "e")]
    report = _check(_arm(*extra))
    assert _codes(report) == {"model_check_skipped"}
    (issue,) = [i for i in report.issues if i.code == "model_check_skipped"]
    assert reason in issue.message and issue.severity.value == "info"


def test_mimic_tip_still_checks_the_arm(monkeypatch):
    # The shape of a gripper with turning fingers: a driver, then a mimic joint.
    robot = _arm(
        _link("d"),
        _link("e", 0.1),
        _joint("j3", "tool", "d"),
        _joint("j4", "d", "e", extra='<mimic joint="j3"/>'),
    )
    report = _check(robot)
    assert _codes(report) == {"model_check_skipped", "model_mass_left_out"}
    _perturbed(monkeypatch, _heavier)
    assert "model_mass_matrix_mismatch" in _codes(_check(robot))
    monkeypatch.undo()
    _perturbed(monkeypatch, _turn_axis)
    assert "model_jacobian_mismatch" in _codes(_check(robot))


def test_invalid_mass_data_is_skipped_not_raised():
    robot = _arm()
    robot.link_map["c"].inertial.mass = float("nan")
    report = _check(robot)
    assert "invalid_inertial" in {i.code for i in report.errors}
    assert _codes(report) == {"model_check_skipped"}


def test_robot_without_moving_joints_is_skipped():
    robot = URDF.from_xml_string('<robot name="r"><link name="base"/></robot>')
    assert _codes(_check(robot)) == {"model_check_skipped"}


def test_ill_conditioned_mass_matrix_is_a_warning():
    # A 1 g tip with a point-like inertia behind a 10 t link.
    robot = URDF.from_xml_string(
        '<robot name="stiff">'
        + _link("base")
        + _link("a", 1e4, inertia="1e3")
        + _link("b", 1e-3, com="0.001 0 0", inertia="1e-10")
        + _joint("j0", "base", "a")
        + _joint("j1", "a", "b", axis="0 1 0")
        + "</robot>"
    )
    report = _check(robot)
    (issue,) = [i for i in report.issues if i.code == "model_ill_conditioned"]
    assert issue.severity.value == "warning"
    assert not MISMATCHES & _codes(report)


@pytest.mark.parametrize("distance", [50, 1000])
def test_mounting_far_from_the_origin_is_no_error(distance):
    # Round-off of the references grows with the distance from the origin.
    robot = _arm(
        _link("d", 0.05, com="0.005 0 0", inertia="1e-6"), _joint("j3", "tool", "d")
    )
    robot.joint_map["mount"].origin.xyz = np.array([distance, -distance, 2.0])
    assert not MISMATCHES & _codes(_check(robot))


def test_small_arm_far_from_the_origin_is_no_error():
    # Links of a few centimetres, mounted in the coordinates of a site (m).
    links = [_link(f"l{i}", 0.05, "0.01 0.002 0.003", "2e-6") for i in range(3)]
    joints, parent = [], "base"
    for i, axis in enumerate(("0 0 1", "0 1 0", "0 1 0")):
        xyz = "0.03 0 0.01" if i else "1000 -1000 2"
        joints.append(
            f'<joint name="j{i}" type="revolute"><parent link="{parent}"/>'
            f'<child link="l{i}"/><origin xyz="{xyz}"/><axis xyz="{axis}"/>'
            '<limit lower="-2" upper="2" effort="1" velocity="1"/></joint>'
        )
        parent = f"l{i}"
    robot = URDF.from_xml_string(
        '<robot name="small"><link name="base"/>' + "".join(links + joints) + "</robot>"
    )
    assert not MISMATCHES & _codes(_check(robot))


def test_tip_that_the_root_does_not_reach_is_skipped():
    # Two separate parts: the first root has no moving joint.
    robot = URDF.from_xml_string(
        '<robot name="two">'
        + "".join(_link(n) for n in ("a_root", "z_leaf", "b_root", "b_tip"))
        + '<joint name="f" type="fixed"><parent link="a_root"/>'
        '<child link="z_leaf"/></joint>'
        '<joint name="j" type="continuous"><parent link="b_root"/>'
        '<child link="b_tip"/><axis xyz="0 0 1"/></joint></robot>'
    )
    report = _check(robot)
    assert _codes(report) == {"model_check_skipped"}
    assert report.valid


def test_balanced_turntable_has_no_gravity_torque_to_compare_with():
    # The centre of mass stays on a tilted axis, so both torques are round-off.
    robot = URDF.from_xml_string(
        '<robot name="table">'
        + _link("base")
        + '<link name="top"><inertial><origin xyz="0.18 0 0.24"/><mass value="40"/>'
        '<inertia ixx="1" iyy="1" izz="1"/></inertial></link>'
        '<joint name="spin" type="continuous"><parent link="base"/>'
        '<child link="top"/><origin xyz="3.1 -2.3 0.7" rpy="0.4 0.3 0.2"/>'
        '<axis xyz="0.6 0 0.8"/></joint></robot>'
    )
    assert not _codes(_check(robot))


def test_check_model_needs_the_whole_robot():
    with pytest.raises(ValueError, match="joint_names"):
        validate_physics(_arm(), joint_names=["j0"], check_model=True)


# ------------------------------------------------------------------- side effects


def test_configuration_is_left_as_it_was():
    robot = URDF.load(get_robot_urdf("panda"))
    robot.cfg = np.linspace(0.01, 0.09, robot.num_actuated_joints)
    before = dict(robot._cfg)
    _check(robot)
    assert robot._cfg == before


def test_active_backend_is_left_as_it_was():
    torch = pytest.importorskip("torch")
    if not isinstance(torch, types.ModuleType):
        pytest.skip("PyTorch is not installed")
    with use_backend("torch"):
        before = get_backend()
        assert not _codes(_check(_arm()))
        assert get_backend() is before


# ------------------------------------------------------------------- command line


@pytest.fixture
def arm_file(tmp_path):
    parts = [_link("base"), _link("a"), _joint("j0", "base", "a")]
    path = tmp_path / "arm.urdf"
    path.write_text(f'<robot name="arm">{"".join(parts)}</robot>', encoding="utf-8")
    return str(path)


def test_command_check_model(arm_file, capsys, monkeypatch):
    assert main([arm_file, "--check-model", "--json"]) == 0
    issues = json.loads(capsys.readouterr().out)["issues"]
    assert not [i for i in issues if i["code"].startswith("model_")]
    _perturbed(monkeypatch, _turn_axis)
    assert main([arm_file, "--check-model", "--json"]) == 1
    codes = {i["code"] for i in json.loads(capsys.readouterr().out)["issues"]}
    assert "model_pose_mismatch" in codes
    assert main([arm_file, "--check-model"]) == 1
    assert "[ERROR]" in capsys.readouterr().out
    assert main([arm_file]) == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
