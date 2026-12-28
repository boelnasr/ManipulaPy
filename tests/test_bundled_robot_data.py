#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare bundled URDF data with the values the robot vendors publish."""

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from ManipulaPy.urdf import URDF
from ManipulaPy.urdf.types import Mesh

DATA = Path(__file__).resolve().parents[1] / "ManipulaPy" / "ManipulaPy_data"
FANUC = DATA / "_source" / "fanuc_crx_description" / "urdf"
CRX_MODELS = ["crx5ia", "crx10ia", "crx10ia_l", "crx20ia_l", "crx30ia"]

# (lower, upper, speed) per joint in degrees and degrees per second; None where
# the joint is continuous. Sources:
#   iiwa14:   kuka-ros/kuka_robot_descriptions
#   iiwa7:    lbr-stack/lbr_fri_ros2_stack (KUKA publishes no iiwa 7 model)
#   Jaco:     Kinovarobotics/kinova-ros
IIWA_RANGES = [170, 120, 170, 120, 170, 120, 175]
VENDOR_LIMITS_DEG = {
    "kuka_iiwa/iiwa7/iiwa7.urdf": [
        (-r, r, v) for r, v in zip(IIWA_RANGES, [98, 98, 100, 130, 140, 180, 180])
    ],
    "kuka_iiwa/iiwa14/iiwa14.urdf": [
        (-r, r, v) for r, v in zip(IIWA_RANGES, [85, 85, 100, 75, 130, 135, 135])
    ],
    "kinova/jaco/jaco_6dof.urdf": [
        (None, None, 36),
        (47, 313, 36),
        (19, 341, 36),
        (None, None, 48),
        (30, 330, 48),
        (None, None, 48),
    ],
    "kinova/jaco/jaco_7dof.urdf": [
        (None, None, 36),
        (47, 313, 36),
        (None, None, 36),
        (30, 330, 36),
        (None, None, 48),
        (65, 295, 48),
        (None, None, 48),
    ],
}
JACO_EFFORT_NM = {
    "kinova/jaco/jaco_6dof.urdf": [40, 80, 40, 20, 20, 20],
    "kinova/jaco/jaco_7dof.urdf": [40, 80, 40, 40, 20, 20, 20],
}

ROBOTS = sorted(
    p.relative_to(DATA).as_posix()
    for p in DATA.rglob("*.urdf")
    if "_source" not in p.parts
)

# Weight in kg from the vendor's datasheet, without controller. Sources:
#   CRX:       fanuc.co.jp, "FANUC Robot CRX series"
#   Panda:     Franka datasheet, May 2018: arm 18 (approximate) + hand 0.7
#   Gen3:      Kinova Gen3 user guide R07, no gripper
#   Jaco:      Kinova 2018 datasheet with 3 fingers (6 DoF); University of
#              Waterloo RoboHub (7 DoF, no vendor datasheet found)
#   iiwa:      KUKA LBR iiwa brochure
#   Robotiq:   2F-85 / 2F-140 manual, 2021, with coupling
#   UR:        datasheets; the e-Series weights include the cable
#   xArm:      UFACTORY technical specifications: arm 12.5 + gripper 0.802
WEIGHT_KG = {
    "fanuc_crx/crx5ia.urdf": 25,
    "fanuc_crx/crx10ia.urdf": 40,
    "fanuc_crx/crx10ia_l.urdf": 40,
    "fanuc_crx/crx20ia_l.urdf": 41,
    "fanuc_crx/crx30ia.urdf": 135,
    "franka_panda/panda.urdf": 18.7,
    "kinova/gen3/gen3.urdf": 8.2,
    "kinova/gen3/gen3_v12.urdf": 8.2,
    "kinova/jaco/jaco_6dof.urdf": 5.2,
    "kinova/jaco/jaco_7dof.urdf": 5.5,
    "kuka_iiwa/iiwa14/iiwa14.urdf": 29.9,
    "kuka_iiwa/iiwa14/lbr_iiwa_14_r820.urdf": 29.9,
    "kuka_iiwa/iiwa7/iiwa7.urdf": 23.9,
    "robotiq/robotiq_2f_140.urdf": 1.025,
    "robotiq/robotiq_2f_85.urdf": 0.925,
    "universal_robots/ur10/ur10.urdf": 28.9,
    "universal_robots/ur10e/ur10e.urdf": 33.5,
    "universal_robots/ur16e/ur16e.urdf": 33.1,
    "universal_robots/ur3/ur3.urdf": 11,
    "universal_robots/ur3e/ur3e.urdf": 11.2,
    "universal_robots/ur5/ur5.urdf": 18.4,
    "universal_robots/ur5e/ur5e.urdf": 20.6,
    "xarm/xarm6_robot.urdf": 12.5,
    "xarm/xarm6_robot_white.urdf": 12.5,
    "xarm/xarm6_with_gripper.urdf": 13.302,
}
# UR's own models of these two are 12 to 14 % heavier than UR's datasheets, and
# UR marks their 4 kg base mass as possibly incorrect.
WEIGHT_TOLERANCE = {
    "universal_robots/ur10/ur10.urdf": 0.15,
    "universal_robots/ur5/ur5.urdf": 0.15,
}
# No usable per-link data was found for these arms, so their files have none.
NO_MASS_DATA = ["abb/irb2400.urdf", "fanuc/lrmate200ib.urdf", "fanuc/m16ib.urdf"]

# Wrong today, see issue #149. Each fix must remove its entry here.
WRONG_WEIGHT = [
    "franka_panda/panda.urdf",
    "kuka_iiwa/iiwa14/iiwa14.urdf",
    "kuka_iiwa/iiwa14/lbr_iiwa_14_r820.urdf",
    "kuka_iiwa/iiwa7/iiwa7.urdf",
    "robotiq/robotiq_2f_140.urdf",
    "robotiq/robotiq_2f_85.urdf",
    "xarm/xarm6_robot.urdf",
    "xarm/xarm6_robot_white.urdf",
    "xarm/xarm6_with_gripper.urdf",
]
WRONG_INERTIA = [
    "kinova/gen3/gen3.urdf",
    "xarm/xarm6_robot.urdf",
    "xarm/xarm6_robot_white.urdf",
    "xarm/xarm6_with_gripper.urdf",
]


# Bundled robots whose meshes a plain URDF.load must find.
MESH_ROBOTS = [f"fanuc_crx/{name}.urdf" for name in CRX_MODELS] + [
    "franka_panda/panda.urdf",
    "kinova/gen3/gen3.urdf",
    "kuka_iiwa/iiwa7/iiwa7.urdf",
    "kuka_iiwa/iiwa14/iiwa14.urdf",
    *(
        f"universal_robots/{name}/{name}.urdf"
        for name in ["ur3", "ur3e", "ur5", "ur5e", "ur10", "ur10e", "ur16e"]
    ),
    "xarm/xarm6_robot.urdf",
    "xarm/xarm6_robot_white.urdf",
    "xarm/xarm6_with_gripper.urdf",
]


def test_bundled_mesh_lookup_stays_inside_data_directory(monkeypatch):
    from ManipulaPy.urdf.resolver import PackageResolver

    robot = DATA / "universal_robots/ur5/ur5.urdf"
    mesh = DATA / "universal_robots/meshes/ur5/collision/base.stl"
    if not mesh.is_file():
        pytest.skip("meshes are not installed")
    # A checkout can have unreadable directories unrelated to the robots.
    original = PackageResolver._index_packages

    def index(self, boundary, budget):
        if not boundary.is_relative_to(DATA):
            return None
        return original(self, boundary, budget)

    monkeypatch.setattr(PackageResolver, "_index_packages", index)
    resolver = PackageResolver(base_path=robot.parent, use_ros=False)
    uri = "package://ur_description/meshes/ur5/collision/base.stl"
    assert Path(resolver.resolve(uri)) == mesh


def _evaluate(text, properties):
    """Replace each ``${...}`` in FANUC's xacro: sums of properties and radians()."""

    def value(match):
        expression = match.group(1).strip()
        angle = re.fullmatch(r"radians\(\s*(.+?)\s*\)", expression)
        if angle:
            return repr(math.radians(float(angle.group(1))))
        if expression == "-pi/2":
            return repr(-math.pi / 2)
        terms = re.findall(r"([+-]?)\s*(\w+)", expression)
        return repr(sum((-1 if s == "-" else 1) * properties[n] for s, n in terms))

    return re.sub(r"\$\{([^}]*)\}", value, text)


def _fanuc_model(name):
    """Return FANUC's own xacro for a CRX arm with every number filled in."""
    text = (FANUC / f"{name}_urdf_macro.xacro").read_text(encoding="utf-8")
    text = text.replace("${prefix}", "")
    properties = {}
    for key, raw in re.findall(
        r'<xacro:property\s+name="(\w+)"\s+value="([^"]*)"', text
    ):
        properties[key] = float(_evaluate(raw, properties))
    text = re.sub(r"\$\{(parent|child)\}", r"\1", text)
    root = ET.fromstring(_evaluate(text, properties))
    return next(e for e in root if e.tag.endswith("macro"))


def _numbers(element, *names, default="0 0 0"):
    return [
        float(x)
        for name in names
        for x in (default if element is None else element.get(name, default)).split()
    ]


def _origin(element):
    return _numbers(element.find("origin"), "xyz", "rpy")


def _link_data(link):
    inertia = link.find("inertial/inertia")
    data = {
        "mass": [float(link.find("inertial/mass").get("value"))],
        "centre of mass": _origin(link.find("inertial")),
        "inertia": _numbers(inertia, "ixx", "ixy", "ixz", "iyy", "iyz", "izz"),
    }
    for kind in ("visual", "collision"):
        mesh = link.find(f"{kind}/geometry/mesh")
        data[f"{kind} origin"] = _origin(link.find(kind))
        data[f"{kind} scale"] = _numbers(mesh, "scale", default="1 1 1")
    return data


def _joint_data(joint):
    data = {"origin": _origin(joint)}
    if joint.get("type") != "fixed":
        limit = joint.find("limit")
        data["axis"] = _numbers(joint.find("axis"), "xyz")
        data["limit"] = _numbers(limit, "lower", "upper", "effort", "velocity")
    return data


def _moving_joints(path):
    joints = ET.parse(DATA / path).getroot().findall("joint")
    moving = [j for j in joints if j.get("type") in ("revolute", "continuous")]
    return [j for j in moving if "finger" not in j.get("name")]


@pytest.mark.skipif(not FANUC.is_dir(), reason="vendor sources are not in the sdist")
@pytest.mark.parametrize("name", CRX_MODELS)
def test_crx_matches_fanuc(name):
    ours = ET.parse(DATA / "fanuc_crx" / f"{name}.urdf").getroot()
    vendor = _fanuc_model(name)

    def named(root, tag, key):
        return next(e for e in root.findall(tag) if e.get("name") == key)

    pairs = [("base_link", "base_link")]
    pairs += [(f"link_{i}", f"J{i}_link") for i in range(1, 7)]
    checks = [
        (a, _link_data(named(ours, "link", a)), _link_data(named(vendor, "link", b)))
        for a, b in pairs
    ]
    pairs = [(f"joint_{i}", f"J{i}") for i in range(1, 7)]
    pairs += [("joint_6_flange", "J6-flange")]
    checks += [
        (
            a,
            _joint_data(named(ours, "joint", a)),
            _joint_data(named(vendor, "joint", b)),
        )
        for a, b in pairs
    ]
    for part, name_in_vendor in pairs:
        got, want = named(ours, "joint", part), named(vendor, "joint", name_in_vendor)
        assert got.get("type") == want.get("type"), part
        for end in ("parent", "child"):
            link = want.find(end).get("link")
            link = re.sub(r"J(\d)_link", r"link_\1", link)
            assert got.find(end).get("link") == link, f"{part} {end}"
    for part in ["base_link"] + [f"link_{i}" for i in range(1, 7)]:
        for kind, suffix in (("visual", "dae"), ("collision", "stl")):
            meshes = [
                m.get("filename")
                for m in named(ours, "link", part).findall(f"{kind}/geometry/mesh")
            ]
            file = part.replace("base_link", "base").replace("link_", "j")
            assert meshes == [f"meshes/{name}/{kind}/{file}.{suffix}"], part
    wrong = [
        f"{part} {field}: {got[field]} but FANUC has {want[field]}"
        for part, got, want in checks
        for field in want
        if not np.allclose(got[field], want[field], rtol=0, atol=1e-6)
    ]
    assert not wrong, "\n".join(wrong)


@pytest.mark.parametrize("path", sorted(VENDOR_LIMITS_DEG))
def test_joint_limits_match_vendor(path):
    joints = _moving_joints(path)
    assert len(joints) == len(VENDOR_LIMITS_DEG[path])
    for joint, (lower, upper, speed) in zip(joints, VENDOR_LIMITS_DEG[path]):
        limit = joint.find("limit")
        name = joint.get("name")
        got = math.degrees(float(limit.get("velocity")))
        assert got == pytest.approx(speed, abs=1e-3), name
        if lower is None:
            assert joint.get("type") == "continuous", name
        else:
            got = [math.degrees(float(limit.get(k))) for k in ("lower", "upper")]
            assert got == pytest.approx([lower, upper], abs=1e-3), name


@pytest.mark.parametrize("path", sorted(JACO_EFFORT_NM))
def test_jaco_effort_limits_match_kinova(path):
    got = [float(j.find("limit").get("effort")) for j in _moving_joints(path)]
    assert got == JACO_EFFORT_NM[path]


def test_gen3_v12_ranges_match_kinova():
    # Radians, exactly as in Kinovarobotics/ros2_kortex.
    limits = [j.find("limit") for j in _moving_joints("kinova/gen3/gen3_v12.urdf")]
    got = [(float(x.get("lower")), float(x.get("upper"))) for x in limits[1:6:2]]
    assert got == [(-2.24, 2.24), (-2.57, 2.57), (-2.09, 2.09)]


@pytest.mark.skipif(
    not any(DATA.glob("*/meshes/**/*.stl")), reason="meshes are not installed"
)
@pytest.mark.parametrize("path", MESH_ROBOTS)
def test_bundled_meshes_are_found(path):
    pytest.importorskip("trimesh")
    links = URDF.load(DATA / path).links
    collisions = [c.geometry for link in links for c in link.collisions]
    visuals = [v.geometry for link in links for v in link.visuals]
    collisions = [g for g in collisions if isinstance(g, Mesh)]
    assert collisions
    # Visual meshes are only located: reading their .dae files needs pycollada.
    for mesh in collisions + [g for g in visuals if isinstance(g, Mesh)]:
        assert Path(mesh.filename).is_file(), mesh.filename
    for mesh in collisions:
        assert mesh.vertices is not None and len(mesh.vertices), mesh.filename


def _expect_failure(paths, wrong):
    mark = pytest.mark.xfail(strict=True, raises=AssertionError, reason="issue #149")
    return [pytest.param(p, marks=mark) if p in wrong else p for p in paths]


def _inertials(path):
    links = ET.parse(DATA / path).getroot().findall("link")
    return {k.get("name"): k for k in links if k.find("inertial") is not None}


def _total_mass(path):
    links = _inertials(path).values()
    return sum(float(k.find("inertial/mass").get("value")) for k in links)


def test_every_robot_has_a_weight_or_no_mass_data():
    assert sorted([*WEIGHT_KG, *NO_MASS_DATA]) == ROBOTS
    assert [p for p in NO_MASS_DATA if _inertials(p)] == []


@pytest.mark.parametrize("path", _expect_failure(sorted(WEIGHT_KG), WRONG_WEIGHT))
def test_total_mass_matches_datasheet(path):
    tolerance = WEIGHT_TOLERANCE.get(path, 0.10)
    assert _total_mass(path) == pytest.approx(WEIGHT_KG[path], rel=tolerance)


@pytest.mark.parametrize("path", _expect_failure(ROBOTS, WRONG_INERTIA))
def test_inertias_are_physically_possible(path):
    wrong = []
    for name, link in _inertials(path).items():
        mass = float(link.find("inertial/mass").get("value"))
        inertia = link.find("inertial/inertia")
        xx, xy, xz, yy, yz, zz = _numbers(
            inertia, "ixx", "ixy", "ixz", "iyy", "iyz", "izz", default="0"
        )
        # Principal moments in kg m^2, ascending.
        a, b, c = np.linalg.eigvalsh([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        # No body has one moment above the sum of the others; 0.1 % for rounding.
        if mass <= 0 or a <= 0 or c > 1.001 * (a + b):
            wrong.append(f"{name}: mass {mass} kg, principal moments {a}, {b}, {c}")
    assert not wrong, "\n".join(wrong)
