#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Plausibility findings are warnings, and stay quiet on sound models."""

from pathlib import Path

import pytest

from ManipulaPy import ManipulaPy_data
from ManipulaPy.urdf import URDF, validate_physics

DATA = Path(ManipulaPy_data.__file__).parent
ROBOTS = sorted(
    p.relative_to(DATA).as_posix()
    for p in DATA.rglob("*.urdf")
    if "_source" not in p.parts
)
NEW_CODES = {
    "suspicious_units",
    "com_outside_geometry",
    "inertia_too_large",
    "inertia_too_small",
    "suspicious_mesh_scale",
    "home_pose_collision",
}


def _box(size, xyz="0 0 0"):
    return (
        f'<collision><origin xyz="{xyz}"/>'
        f'<geometry><box size="{size}"/></geometry></collision>'
    )


def _inertial(mass=1.0, moment=0.002, xyz="0 0 0"):
    return (
        f'<inertial><origin xyz="{xyz}"/><mass value="{mass}"/>'
        f'<inertia ixx="{moment}" iyy="{moment}" izz="{moment}"/></inertial>'
    )


def _link(name, body):
    return f'<link name="{name}">{body}</link>'


def _joint(name, parent, child, xyz="0 0 0", lower=-1.5, upper=1.5):
    return (
        f'<joint name="{name}" type="revolute"><parent link="{parent}"/>'
        f'<child link="{child}"/><origin xyz="{xyz}"/><axis xyz="0 0 1"/>'
        f'<limit lower="{lower}" upper="{upper}" effort="1" velocity="1"/></joint>'
    )


def _arm(body, xyz="0 0 0.3"):
    """One revolute joint; ``body`` is the content of the moving link."""
    return URDF.from_xml_string(
        '<robot name="r">'
        + _link("base", "")
        + _link("arm", body)
        + _joint("j1", "base", "arm", xyz)
        + "</robot>"
    )


def _found(report, code):
    return [i.element_name for i in report.issues if i.code == code]


def _new(report):
    return [i for i in report.issues if i.code in NEW_CODES]


def _only_warning(robot, code, name, **kwargs):
    report = validate_physics(robot, **kwargs)
    assert _found(report, code) == [name]
    assert [i.code for i in _new(report)] == [code]
    assert report.valid
    assert _new(report)[0].severity.value == "warning"
    assert _new(report)[0].remediation


SOUND = _inertial() + _box("0.1 0.1 0.1")


def test_sound_model_has_no_plausibility_findings():
    assert not validate_physics(_arm(SOUND), load_collision_meshes=True).issues


def test_joint_offset_in_millimetres():
    _only_warning(_arm(SOUND, xyz="0 0 300"), "suspicious_units", "j1")
    assert not _new(validate_physics(_arm(SOUND, xyz="0 0 3")))


def _tetrahedron(tmp_path, edge, scale="1 1 1"):
    """A URDF whose moving link has one OBJ collision mesh of this edge."""
    e = edge
    (tmp_path / "part.obj").write_text(
        f"v 0 0 0\nv {e} 0 0\nv 0 {e} 0\nv 0 0 {e}\n"
        "f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n",
        encoding="utf-8",
    )
    path = tmp_path / "arm.urdf"
    mesh = (
        '<collision><geometry><mesh filename="part.obj" '
        f'scale="{scale}"/></geometry></collision>'
    )
    path.write_text(
        '<robot name="r">'
        + _link("base", "")
        + _link("arm", _inertial() + mesh)
        + _joint("j1", "base", "arm")
        + "</robot>",
        encoding="utf-8",
    )
    return URDF.load(path)


def test_mesh_in_millimetres(tmp_path):
    robot = _tetrahedron(tmp_path, 100)
    # Only a check that reads the mesh can know its size.
    assert not _new(validate_physics(robot))
    _only_warning(robot, "suspicious_units", "arm", load_collision_meshes=True)
    robot = _tetrahedron(tmp_path, 100, scale="0.001 0.001 0.001")
    assert not _new(validate_physics(robot, load_collision_meshes=True))


def test_centre_of_mass_far_outside_geometry():
    body = _inertial(xyz="0.3 0 0") + _box("0.1 0.1 0.1")
    _only_warning(_arm(body), "com_outside_geometry", "arm")
    body = _inertial(xyz="0.08 0 0") + _box("0.1 0.1 0.1")
    assert not _new(validate_physics(_arm(body)))


def test_geometry_of_all_shapes_counts():
    body = _inertial(xyz="0.3 0 0") + _box("0.1 0.1 0.1")
    body += _box("0.1 0.1 0.1", xyz="0.6 0 0")
    assert not _found(validate_physics(_arm(body)), "com_outside_geometry")


def test_unreadable_geometry_is_not_judged():
    body = _inertial(xyz="5 0 0", moment=100) + _box("0.1 0.1 0.1")
    body += '<collision><geometry><mesh filename="no.stl"/></geometry></collision>'
    assert not _new(validate_physics(_arm(body)))


@pytest.mark.parametrize(
    "shape",
    [
        _box("0.1 0.1 0.1"),
        '<collision><geometry><sphere radius="0.08"/></geometry></collision>',
        '<collision><geometry><cylinder radius="0.05" length="0.1"/>'
        "</geometry></collision>",
    ],
)
def test_inertia_too_large_for_the_geometry(shape):
    # 1 kg within 0.09 m of the centre has at most 0.0081 kg m^2.
    _only_warning(_arm(_inertial(moment=0.1) + shape), "inertia_too_large", "arm")
    assert not _new(validate_physics(_arm(_inertial(moment=0.005) + shape)))


def test_inertia_too_small_for_the_geometry():
    body = _box("0.4 0.1 0.1")
    _only_warning(_arm(_inertial(moment=1e-5) + body), "inertia_too_small", "arm")
    assert not _new(validate_physics(_arm(_inertial(moment=0.01) + body)))


@pytest.mark.parametrize("kind", ["visual", "collision"])
@pytest.mark.parametrize("scale", ["-1 1 1", "1 1 2", "-0.001 -0.001 -0.001"])
def test_mirrored_or_nonuniform_mesh_scale(kind, scale):
    body = (
        SOUND + f'<{kind}><geometry><mesh filename="a.stl" scale="{scale}"/>'
        f"</geometry></{kind}>"
    )
    report = validate_physics(_arm(body), check_meshes=False)
    assert _found(report, "suspicious_mesh_scale") == ["arm"]
    assert report.valid


def test_zero_visual_scale_is_a_warning():
    body = SOUND + '<visual><geometry><mesh filename="a.stl" scale="0 0 0"/>'
    report = validate_physics(_arm(body + "</geometry></visual>"), check_meshes=False)
    assert _found(report, "suspicious_mesh_scale") == ["arm"]


@pytest.mark.parametrize("scale", ["0.001 0.001 0.001", "-1 -1 1", "2"])
def test_uniform_unmirrored_scale_is_accepted(scale):
    # Two negative components are a half turn, not a mirror image.
    body = (
        SOUND + f'<visual><geometry><mesh filename="a.stl" scale="{scale}"/>'
        "</geometry></visual>"
    )
    assert not _new(validate_physics(_arm(body), check_meshes=False))


def test_collision_in_home_pose():
    robot = _swinging(0.0)
    # Collision is checked only when the collision geometry is loaded.
    assert not _new(validate_physics(robot))
    _only_warning(robot, "home_pose_collision", "end", load_collision_meshes=True)


def _swinging(lower, reach=0.3):
    """The third link reaches ``reach`` m back from a joint 0.3 m from the base.

    Its pair with the base is two moving joints apart, so it is collision checked.
    """
    shape = _inertial() + _box("0.1 0.1 0.1")
    end = _inertial(xyz=f"{-reach} 0 0") + _box("0.1 0.1 0.1", f"{-reach} 0 0")
    return URDF.from_xml_string(
        '<robot name="r">'
        + _link("base", shape)
        + _link("mid", _inertial())
        + _link("end", end)
        + _joint("j1", "base", "mid", "0.3 0 0", lower=lower, upper=lower + 1.5)
        + _joint("j2", "mid", "end")
        + "</robot>"
    )


def test_home_pose_uses_the_nearest_allowed_joint_value():
    # j1 may not be 0: at its lower limit the third link is clear of the base.
    report = validate_physics(_swinging(1.0), load_collision_meshes=True)
    assert not _found(report, "home_pose_collision")


def test_pair_that_always_overlaps_is_by_design():
    # The third link sits on the joint axes inside the base at every value.
    shape = _inertial() + _box("0.1 0.1 0.1")
    robot = URDF.from_xml_string(
        '<robot name="r">'
        + _link("base", shape)
        + _link("mid", _inertial())
        + _link("end", shape)
        + _joint("j1", "base", "mid")
        + _joint("j2", "mid", "end", "0.02 0 0")
        + "</robot>"
    )
    assert not _new(validate_physics(robot, load_collision_meshes=True))


def test_shallow_overlap_in_home_pose_is_not_reported():
    # Hulls cover hollows, so grazing overlaps are common on sound robots. Here
    # the boxes overlap by 10 mm of their 100 mm at home.
    robot = _swinging(0.0, reach=0.21)
    assert not _new(validate_physics(robot, load_collision_meshes=True))


@pytest.mark.parametrize("name", ROBOTS)
def test_bundled_robot_has_no_plausibility_warning_without_meshes(name):
    assert not _new(validate_physics(URDF.load(DATA / name)))


# The published iiwa 14 tensors: link 2 has 4.5 kg with 4.2e-4 kg m^2 on a
# 0.39 m link, link 7 has 1.1e-2 kg m^2 at 0.35 kg on a 0.16 m link.
WRONG = {
    "kuka_iiwa/iiwa14/iiwa14.urdf": [
        ("inertia_too_small", "iiwa_link_2"),
        ("inertia_too_large", "iiwa_link_7"),
    ],
    "kuka_iiwa/iiwa14/lbr_iiwa_14_r820.urdf": [
        ("inertia_too_small", "link_2"),
        ("inertia_too_large", "link_7"),
    ],
}


@pytest.mark.parametrize("name", ROBOTS)
def test_bundled_robot_findings_with_collision_meshes(name):
    report = validate_physics(URDF.load(DATA / name), load_collision_meshes=True)
    assert [(i.code, i.element_name) for i in _new(report)] == WRONG.get(name, [])


def _three_links(path, boxes, joints):
    links = "".join(
        f'<link name="l{i}"><collision><geometry><box size="{size}"/></geometry>'
        "</collision></link>"
        for i, size in enumerate(boxes)
    )
    path.write_text(f'<robot name="three">{links}{joints}</robot>')
    return URDF.load(str(path)).validate_physics(load_collision_meshes=True)


def test_home_check_survives_numerically_flat_shapes(tmp_path):
    joints = "".join(
        f'<joint name="j{i}" type="continuous"><parent link="l{i - 1}"/>'
        f'<child link="l{i}"/><axis xyz="0 0 1"/></joint>'
        for i in (1, 2)
    )
    report = _three_links(tmp_path / "flat.urdf", ["1 1 1e-16"] * 3, joints)

    assert not _found(report, "home_pose_collision")


@pytest.mark.parametrize("lower, expected", [(1, []), (-2, ["home_pose_collision"])])
def test_home_pose_respects_the_limits_of_mimic_joints(tmp_path, lower, expected):
    """j2 follows j1, so its tighter limits also bound j1."""
    joints = (
        '<joint name="j1" type="prismatic"><parent link="l0"/><child link="l1"/>'
        '<axis xyz="1 0 0"/><limit lower="-2" upper="2" effort="1" velocity="1"/>'
        '</joint><joint name="j2" type="prismatic"><parent link="l1"/>'
        '<child link="l2"/><axis xyz="1 0 0"/>'
        f'<limit lower="{lower}" upper="2" effort="1" velocity="1"/>'
        '<mimic joint="j1"/></joint>'
    )
    report = _three_links(tmp_path / "mimic.urdf", ["0.5 0.5 0.5"] * 3, joints)

    codes = [i.code for i in report.issues if i.code == "home_pose_collision"]
    assert codes == expected
