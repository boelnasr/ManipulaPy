#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare bundled URDF data with the values the robot vendors publish."""

import math
import re
import sys
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from ManipulaPy import ManipulaPy_data
from ManipulaPy.collision import CollisionModel
from ManipulaPy.urdf import URDF
from ManipulaPy.urdf.geometry.mesh_loader import load_mesh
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

# Maximum joint torques in Nm, KUKA LBR iiwa brochure (see MANIFEST.md).
IIWA7_EFFORT_NM = [176, 176, 110, 110, 110, 40, 40]
IIWA14_EFFORT_NM = [320, 320, 176, 176, 110, 40, 40]
IIWA_EFFORT_NM = {
    "kuka_iiwa/iiwa7/iiwa7.urdf": IIWA7_EFFORT_NM,
    "kuka_iiwa/iiwa14/iiwa14.urdf": IIWA14_EFFORT_NM,
    "kuka_iiwa/iiwa14/lbr_iiwa_14_r820.urdf": IIWA14_EFFORT_NM,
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
#   Robotiq:   2019 e-Series manual section 6.2.3, with coupling (see MANIFEST.md)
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

# Robotiq's CAD data leaves out the coupling, which the datasheet weight
# includes. No mass of the coupling alone was found, so the links total 13 % less.
WITHOUT_COUPLING = ["robotiq/robotiq_2f_140.urdf"]
# Published tensors above what a body can have: Franka's by 9.5 %, the measured
# ones of the iiwa 14 by up to 0.6 %.
IMPOSSIBLE_AT_VENDOR = {
    "franka_panda/panda.urdf": {"panda_link4": 1.10},
    "kuka_iiwa/iiwa14/iiwa14.urdf": {"iiwa_link_4": 1.01, "iiwa_link_7": 1.01},
    "kuka_iiwa/iiwa14/lbr_iiwa_14_r820.urdf": {"link_4": 1.01, "link_7": 1.01},
}

# Copies of the vendors' model files, not in the sdist. Commits:
#   ur_description:       UniversalRobots/Universal_Robots_ROS2_Description d2d53bb
#   franka_description:   frankarobotics/franka_description 7aeeddc
#   xarm_description:     xArm-Developer/xarm_ros2 6fb707b
#   kortex_description:   Kinovarobotics/ros2_kortex b2aa46b
#   robotiq_description:  robotiq/robotiq-ros cb741dd
#   robotiq_isaacsim_assets:  robotiq/isaacsim_assets e06a104 (CC BY 4.0),
#                         2F-140 without its coupling
#   lbr_iiwa7_r800_description:  lbr-stack/lbr_iiwa7_r800_description 88bd934,
#                         a CAD estimate; no measured data was found
SOURCE = DATA / "_source"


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


@pytest.mark.parametrize("path", sorted(IIWA_EFFORT_NM))
def test_iiwa_effort_limits_match_kuka(path):
    got = [float(j.find("limit").get("effort")) for j in _moving_joints(path)]
    assert got == IIWA_EFFORT_NM[path]


@pytest.mark.parametrize("path", sorted(JACO_EFFORT_NM))
def test_jaco_collision_meshes_cover_only_physical_links(path):
    robot = URDF.load(DATA / path, load_meshes=False)
    tip = f"{robot.name}_end_effector"
    frames = {"world", "root", tip}
    assert {link.name for link in robot.links if not link.collisions} == frames
    assert {j.child for j in robot.joints if not j.is_actuated} >= {"root", tip}
    # One base, the arm (including hand) and three two-link fingers.
    shapes = [shape for link in robot.links for shape in link.collisions]
    assert len(shapes) == 1 + len(JACO_EFFORT_NM[path]) + 6
    assert all(isinstance(shape.geometry, Mesh) for shape in shapes)
    assert not robot.validate_physics(check_meshes=False).collision_issues


def test_gen3_v12_ranges_match_kinova():
    # Radians, exactly as in Kinovarobotics/ros2_kortex.
    limits = [j.find("limit") for j in _moving_joints("kinova/gen3/gen3_v12.urdf")]
    got = [(float(x.get("lower")), float(x.get("upper"))) for x in limits[1:6:2]]
    assert got == [(-2.24, 2.24), (-2.57, 2.57), (-2.09, 2.09)]


@pytest.mark.skipif(
    not any(DATA.glob("*/meshes/**/*.stl")), reason="meshes are not installed"
)
@pytest.mark.parametrize("path", ROBOTS)
def test_bundled_meshes_are_found(path):
    pytest.importorskip("trimesh")
    links = URDF.load(DATA / path).links
    collisions = [c.geometry for link in links for c in link.collisions]
    visuals = [v.geometry for link in links for v in link.visuals]
    collisions = [g for g in collisions if isinstance(g, Mesh)]
    assert collisions
    for mesh in collisions + [g for g in visuals if isinstance(g, Mesh)]:
        assert Path(mesh.filename).is_file(), mesh.filename
        assert Path(mesh.filename).resolve().is_relative_to(DATA.resolve())
    for mesh in collisions:
        # Reading a .dae file needs pycollada, which is not a dependency.
        if Path(mesh.filename).suffix.lower() == ".stl":
            assert mesh.vertices is not None and len(mesh.vertices), mesh.filename


@pytest.mark.skipif(
    not any(DATA.glob("*/meshes/**/*.stl")), reason="meshes are not installed"
)
@pytest.mark.parametrize("path", ROBOTS)
def test_collision_model_loads_without_mesh_libraries(path, monkeypatch):
    for module in ("trimesh", "collada"):
        monkeypatch.setitem(sys.modules, module, None)
    robot = URDF.load(DATA / path)
    CollisionModel(robot, robot.actuated_joint_names)


# Collision meshes written from the vendor's COLLADA files, see MANIFEST.md.
DERIVED_STL = sorted(DATA.glob("kinova/jaco/meshes/collision/*.stl")) + sorted(
    DATA.glob("robotiq/meshes/collision/*_85_*.stl")
)


@pytest.mark.skipif(not DERIVED_STL, reason="meshes are not installed")
@pytest.mark.parametrize("stl", DERIVED_STL, ids=lambda p: p.stem)
def test_derived_collision_mesh_keeps_the_vendor_vertices(stl):
    # Jaco's sit one folder below the vendor files, the 2F-85's beside them.
    folder = stl.parents[1] if stl.is_relative_to(DATA / "kinova") else stl.parent
    root = ET.parse(folder / f"{stl.stem}.dae").getroot()
    ns = root.tag.split("}")[0] + "}"
    source = next(
        s for s in root.iter(f"{ns}source") if "position" in s.get("id").lower()
    )
    text = source.find(f"{ns}float_array").text
    want = np.array(text.split(), np.float32).reshape(-1, 3)
    got = load_mesh(str(stl)).vertices.astype(np.float32)
    # Exact, in the file's own units and axes; the .dae may hold unused points.
    assert {tuple(v) for v in got} <= {tuple(v) for v in want}
    assert np.array_equal(got.min(0), want.min(0))
    assert np.array_equal(got.max(0), want.max(0))


def _expect_failure(paths, wrong):
    reason = "the vendor's link data leaves out the coupling"
    mark = pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)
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


def test_catalogue_says_which_mass_data_is_missing(capsys):
    noted = {
        info["urdf"]: info["mass_data"]
        for info in ManipulaPy_data.ROBOT_DATABASE.values()
        if "mass_data" in info
    }
    estimated = ["kuka_iiwa/iiwa7/iiwa7.urdf"]
    assert sorted(noted) == sorted(NO_MASS_DATA + WITHOUT_COUPLING + estimated)
    assert all(noted[path].startswith("none") for path in NO_MASS_DATA)
    assert "CAD estimate" in noted[estimated[0]]
    assert ManipulaPy_data.get_robot_info("iiwa7")["mass_data_status"] == "estimated"
    ManipulaPy_data.print_robot_catalog()
    printed = capsys.readouterr().out
    assert all(f"Mass data: {note}" in printed for note in noted.values())


def test_robotiq_140_catalogue_says_the_coupling_is_missing():
    info = ManipulaPy_data.get_robot_info("robotiq_2f_140")
    path = info["urdf"]
    assert info["expected_mass_kg"] == WEIGHT_KG[path]
    # Every link has the vendor's data, so nothing marks the file as incomplete.
    assert "mass_data_status" not in info
    assert "coupling" in info["mass_data"]
    assert f"{_total_mass(path):.3f} kg" in info["mass_data"]
    assert f"{WEIGHT_KG[path]:.3f} kg with it" in info["mass_data"]


@pytest.mark.parametrize("path", _expect_failure(sorted(WEIGHT_KG), WITHOUT_COUPLING))
def test_total_mass_matches_datasheet(path):
    tolerance = WEIGHT_TOLERANCE.get(path, 0.10)
    assert _total_mass(path) == pytest.approx(WEIGHT_KG[path], rel=tolerance)


@pytest.mark.parametrize("path", ROBOTS)
def test_runtime_report_surfaces_known_data_gaps(path):
    """A vendor exception in the catalogue tests must stay visible on import."""
    report = URDF.load(DATA / path).validate_physics(
        expected_mass=WEIGHT_KG.get(path),
        mass_tolerance=WEIGHT_TOLERANCE.get(path, 0.10),
        check_meshes=False,
    )
    expected = set()
    if path in NO_MASS_DATA:
        expected.add("massless_body")
    if path in IMPOSSIBLE_AT_VENDOR:
        expected.add("inertia_triangle")
    assert {issue.code for issue in report.dynamics_errors} == expected
    assert {
        issue.element_name
        for issue in report.issues
        if issue.code == "inertia_triangle"
    } == set(IMPOSSIBLE_AT_VENDOR.get(path, {}))
    assert any(i.code == "mass_mismatch" for i in report.warnings) == (
        path in WITHOUT_COUPLING
    )


@pytest.mark.parametrize("path", ROBOTS)
def test_inertias_are_physically_possible(path):
    joints = ET.parse(DATA / path).getroot().iter("joint")
    fixed = {j.find("child").get("link") for j in joints if j.get("type") == "fixed"}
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
        if name in fixed and mass == a == b == c == 0:
            continue  # an empty frame
        ratio = IMPOSSIBLE_AT_VENDOR.get(path, {}).get(name, 1.001)
        if mass <= 0 or a <= 0 or c > ratio * (a + b):
            wrong.append(f"{name}: mass {mass} kg, principal moments {a}, {b}, {c}")
    assert not wrong, "\n".join(wrong)


def _tensor(xx, xy, xz, yy, yz, zz):
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], dtype=float)


def _inertial(mass, xyz, rpy, tensor, turn=0):
    """Mass, centre of mass and inertia in link axes; ``turn``: degrees about z."""
    (cr, cp, cy), (sr, sp, sy) = np.cos(rpy), np.sin(rpy)
    x = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    y = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    z = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    turned = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    axes = turned @ z @ y @ x
    return float(mass), turned @ np.array(xyz, float), axes @ tensor @ axes.T


def _urdf_inertial(link, turn=0):
    inertia = link.find("inertial/inertia")
    tensor = _tensor(*_numbers(inertia, "ixx", "ixy", "ixz", "iyy", "iyz", "izz"))
    pose = _origin(link.find("inertial"))
    mass = link.find("inertial/mass").get("value")
    return _inertial(mass, pose[:3], pose[3:], tensor, turn)


def _yaml(path):
    import yaml

    return yaml.safe_load((SOURCE / path).read_text(encoding="utf-8"))


def _xacro_links(path):
    """Links with inertial data; of two variants of one link, the first."""
    links = {}
    for link in ET.parse(SOURCE / path).getroot().iter("link"):
        if link.find("inertial/mass") is not None:
            links.setdefault(link.get("name").replace("${prefix}", ""), link)
    return links


def _ur_inertials(model):
    data = _yaml(f"ur_description/config/{model}/physical_parameters.yaml")
    data = data["inertia_parameters"]
    # UR's macro models the base as a solid cylinder.
    base, mass = data["links"]["base"], data["base_mass"]
    r, h = base["radius"], base["length"]
    side = mass * (3 * r**2 + h**2) / 12
    tensor = _tensor(side, 0, 0, side, 0, mass * r**2 / 2)
    result = {"base_link_inertia": _inertial(mass, [0] * 3, [0] * 3, tensor)}
    for name, inertia in data["tensor"].items():
        center = data["center_of_mass"][f"{name}_cog"]
        turn = data["rotation"][name]
        result[f"{name}_link"] = _inertial(
            data[f"{name}_mass"],
            [center[k] for k in "xyz"],
            [turn[k] for k in ("roll", "pitch", "yaw")],
            _tensor(*(inertia[f"i{k}"] for k in ("xx", "xy", "xz", "yy", "yz", "zz"))),
        )
    return result


def _panda_inertials():
    links = _yaml("franka_description/robots/fer/inertials.yaml")
    links.update(_yaml("franka_description/end_effectors/franka_hand/inertials.yaml"))
    result = {}
    for name, link in links.items():
        pose = [[float(x) for x in link["origin"][k].split()] for k in ("xyz", "rpy")]
        tensor = _tensor(*(link["inertia"][k] for k in "xx xy xz yy yz zz".split()))
        # Franka turns the right finger's frame by 180 degrees, ours is not turned.
        turn = 180 if name == "rightfinger" else 0
        result[f"panda_{name}"] = _inertial(link["mass"], *pose, tensor, turn)
    return result


def _xarm6_inertials():
    base = _xacro_links("xarm_description/urdf/xarm6/xarm6.urdf.xacro")
    result = {"link_base": _urdf_inertial(base["link_base"])}
    links = _yaml("xarm_description/config/link_inertial/xarm6_type6_HT_BR2.yaml")
    for name, link in links.items():
        tensor = _tensor(
            *(link["inertia"][f"i{k}"] for k in "xx xy xz yy yz zz".split())
        )
        center = [link["origin"][k] for k in "xyz"]
        result[name] = _inertial(link["mass"], center, [0] * 3, tensor)
    return result


def _gen3_inertials():
    # The bracelet's first variant has the vision module, like the bundled mesh.
    names = {
        "base_link": "base_link",
        "shoulder_link": "Shoulder_Link",
        "half_arm_1_link": "HalfArm1_Link",
        "half_arm_2_link": "HalfArm2_Link",
        "forearm_link": "ForeArm_Link",
        "spherical_wrist_1_link": "Wrist1_Link",
        "spherical_wrist_2_link": "Wrist2_Link",
        "bracelet_link": "Bracelet_Link",
    }
    links = _xacro_links("kortex_description/arms/gen3/7dof/urdf/gen3_macro.xacro")
    assert set(links) == set(names)
    result = {names[k]: _urdf_inertial(link) for k, link in links.items()}
    # Kinova's end-effector frame has no data; ours says zero, for PyBullet.
    result["EndEffector_Link"] = _inertial(0, [0] * 3, [0] * 3, np.zeros((3, 3)))
    return result


def _robotiq_85_inertials():
    # Robotiq's fingers open along x, ours along y: +x is -y in our base frame.
    # Our left links are turned by a further 180 degrees.
    names = {
        "knuckle": "outer_knuckle",
        "finger": "outer_finger",
        "inner_knuckle": "inner_knuckle",
        "finger_tip": "inner_finger",
    }
    links = _xacro_links("robotiq_description/urdf/robotiq_2f_85_macro.urdf.xacro")
    base = links.pop("robotiq_85_base_link")
    result = {"robotiq_arg2f_base_link": _urdf_inertial(base, -90)}
    for name, link in links.items():
        side, part = re.fullmatch(r"robotiq_85_(left|right)_(\w+)_link", name).groups()
        turn = 90 if side == "left" else -90
        result[f"{side}_{names[part]}"] = _urdf_inertial(link, turn)
    return result


ISAACSIM = "robotiq_isaacsim_assets/payloads/Robotiq_2F_140"
# Robotiq's names for links that ours call otherwise.
ISAACSIM_LINKS = {
    "base_link": "robotiq_arg2f_base_link",
    "left_fingertip": "left_inner_finger_pad",
    "right_fingertip": "right_inner_finger_pad",
}


def _rotation(text):
    """Rotation matrix of a USD quaternion "w, x, y, z"."""
    q = np.array(text.split(","), float)
    w, *v = q / np.linalg.norm(q)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + 2 * w * K + 2 * K @ K


def _robotiq_140_frames():
    """Our link frames in our base frame with all joints at 0, the open pose."""
    path = DATA / "robotiq" / "robotiq_2f_140.urdf"
    return URDF.load(path, load_meshes=False).link_fk(use_names=True)


def _robotiq_140_source():
    """Per link: mass, centre of mass and inertia in Robotiq's frame.

    All of Robotiq's link frames are its base frame, at the open pose.
    """
    body = (SOURCE / f"{ISAACSIM}_body_mass_physics.usda").read_text("utf-8")
    tips = (SOURCE / f"{ISAACSIM}_fingertip_physics.usda").read_text("utf-8")
    # The first of the four fingertip variants is Robotiq's default, the flat pad.
    tips = tips[tips.index('"Flat_Overmolded" {') : tips.index('"Silicone" {')]
    result = {}
    for name, center, moments, mass, axes in re.findall(
        r'over "(\w+)" \([^)]*\)\s*\{\s*'
        r"point3f physics:centerOfMass = \(([^)]*)\)\s*"
        r"float3 physics:diagonalInertia = \(([^)]*)\)\s*"
        r"float physics:mass = (\S+)\s*"
        r"quatf physics:principalAxes = \(([^)]*)\)",
        body + tips,
    ):
        R = _rotation(axes)
        result[ISAACSIM_LINKS.get(name, name)] = (
            float(mass),
            np.array(center.split(","), float),
            R @ np.diag(np.array(moments.split(","), float)) @ R.T,
        )
    return result


def _robotiq_140_inertials():
    frames, result = _robotiq_140_frames(), {}
    for name, (mass, center, tensor) in _robotiq_140_source().items():
        R, p = frames[name][:3, :3], frames[name][:3, 3]
        result[name] = (mass, R.T @ (center - p), R.T @ tensor @ R)
    return result


# KUKA LBR iiwa 14 R820, identified by measurement: Stuerz, Affolter and Smith,
# IFAC 2017, doi 10.1016/j.ifacol.2017.08.1208, table 3; reprinted (CC BY 4.0) in
# Xu et al., IEEE Access 2020, doi 10.1109/ACCESS.2020.3000997. Per link: mass in
# kg, centre of mass in m, then ixx ixy ixz iyy iyz izz about it in kg m^2.
IIWA14 = [
    (3.94781, [-0.00351, 0.0016, -0.03139], [0.00455, 0, 0, 0.00454, 1e-5, 0.00029]),
    (4.50275, [-0.00767, 0.16669, -0.00355], [0.00032, 0, 0, 0.0001, 0, 0.00042]),
    (
        2.4552,
        [-0.00225, -0.03492, -0.02652],
        [0.00223, -5e-5, 7e-5, 0.00219, 7e-5, 0.00073],
    ),
    (
        2.61155,
        [0.0002, -0.05268, 0.03818],
        [0.03844, 0.00088, -0.00112, 0.01144, -0.00111, 0.04988],
    ),
    (3.41, [5e-5, -0.00237, -0.21134], [0.00277, -1e-5, 1e-5, 0.00284, 0, 0.00012]),
    (
        3.38795,
        [0.00049, 0.02019, -0.0275],
        [0.0005, -5e-5, -3e-5, 0.00281, -4e-5, 0.00232],
    ),
    (
        0.35432,
        [-0.03466, -0.02324, 0.07138],
        [0.00795, 0.00022, -0.00029, 0.01089, -0.00029, 0.00294],
    ),
]
# The paper has no data for the base. Its mass is what is missing to KUKA's 29.9 kg;
# shape from the CAD model lbr-stack/lbr_iiwa14_r820_description 19467df, scaled
# from 7.050378 kg. A fixed base does not affect the dynamics.
IIWA14_BASE = (
    29.9 - sum(link[0] for link in IIWA14),
    [-0.012822, 0, 0.071507],
    [0.031226, 0, 0.000871, 0.039697, 0, 0.043102],
)


def _iiwa14_frames(q):
    """Link frames 1 to 7 of the paper (its table 1, modified DH) in our base."""
    alpha = np.radians([0, 90, -90, -90, 90, 90, -90])
    d = [0, 0, 0.42, 0, 0.4, 0, 0]
    # Its origin is where axes 1 and 2 meet, 0.36 m up. Its base is turned by 180
    # degrees about z: only so do joints 2, 4 and 6 turn as KUKA defines them.
    T = np.diag([-1.0, -1.0, 1.0, 1.0])
    T[2, 3] = 0.36
    frames = []
    for a, di, qi in zip(alpha, d, q):
        ca, sa, c, s = np.cos(a), np.sin(a), np.cos(qi), np.sin(qi)
        T = T @ [
            [c, -s, 0, 0],
            [s * ca, c * ca, -sa, -di * sa],
            [s * sa, c * sa, ca, di * ca],
            [0, 0, 0, 1],
        ]
        frames.append(T)
    return frames


IIWA7_MACRO = "lbr_iiwa7_r800_description/urdf/lbr_iiwa7_r800_macro.xacro"


def _iiwa7_frames(q):
    """Link frames 1 to 7 of the CAD model."""
    root = ET.parse(SOURCE / IIWA7_MACRO).getroot()
    joints = [j for j in root.iter("joint") if j.get("type") == "revolute"]
    T, frames = np.eye(4), []
    for joint, qi in zip(joints, q):
        step = np.eye(4)
        step[:3, 3] = _origin(joint)[:3]
        assert not np.any(_origin(joint)[3:])
        x, y, z = _numbers(joint.find("axis"), "xyz")
        K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        step[:3, :3] = np.eye(3) + np.sin(qi) * K + (1 - np.cos(qi)) * K @ K
        T = T @ step
        frames.append(T)
    return frames


def _iiwa7_source():
    links = {k[-6:]: v for k, v in _xacro_links(IIWA7_MACRO).items()}
    return [_urdf_inertial(links[f"link_{i}"]) for i in range(8)]


def _iiwa14_source():
    links = [IIWA14_BASE, *IIWA14]
    base, *links = [(m, np.array(c), _tensor(*t)) for m, c, t in links]
    return [(base[0], base[1], base[2] * base[0] / 7.050378), *links]


# Path -> (names of our links 0 to 7, inertials of the source, its link frames,
# how far our joints are from the source's in m).
IIWA = {
    "kuka_iiwa/iiwa7/iiwa7.urdf": ("iiwa_link_", _iiwa7_source, _iiwa7_frames, 1e-9),
    "kuka_iiwa/iiwa14/iiwa14.urdf": (
        "iiwa_link_",
        _iiwa14_source,
        _iiwa14_frames,
        1e-9,
    ),
    "kuka_iiwa/iiwa14/lbr_iiwa_14_r820.urdf": (
        "link_",
        _iiwa14_source,
        _iiwa14_frames,
        1e-3,
    ),
}


def _our_iiwa_frames(path, q):
    robot = URDF.load(DATA / path)
    names = [j.name for j in robot.actuated_joints]
    fk = robot.link_fk(dict(zip(names, q)), use_names=True)
    return [fk[f"{IIWA[path][0]}{i}"] for i in range(1, 8)]


def _iiwa_inertials(path):
    """The source's data, moved from its link frames to ours."""
    prefix, source, frames, _ = IIWA[path]
    base, *links = source()
    zero = np.zeros(7)
    name = "base_link" if prefix == "link_" else "iiwa_link_0"
    result = {name: base}
    ours, theirs = _our_iiwa_frames(path, zero), frames(zero)
    for i, (mass, center, tensor) in enumerate(links):
        T = np.linalg.inv(ours[i]) @ theirs[i]
        R = T[:3, :3]
        result[f"{prefix}{i + 1}"] = (mass, R @ center + T[:3, 3], R @ tensor @ R.T)
    return result


VENDOR_INERTIALS = {
    **{path: lambda path=path: _iiwa_inertials(path) for path in IIWA},
    "franka_panda/panda.urdf": _panda_inertials,
    "kinova/gen3/gen3.urdf": _gen3_inertials,
    "robotiq/robotiq_2f_140.urdf": _robotiq_140_inertials,
    "robotiq/robotiq_2f_85.urdf": _robotiq_85_inertials,
    "xarm/xarm6_robot.urdf": _xarm6_inertials,
    "xarm/xarm6_robot_white.urdf": _xarm6_inertials,
    "xarm/xarm6_with_gripper.urdf": _xarm6_inertials,
    **{
        f"universal_robots/{m}/{m}.urdf": lambda m=m: _ur_inertials(m)
        for m in ["ur3", "ur3e", "ur5", "ur5e", "ur10", "ur10e", "ur16e"]
    },
}


@pytest.mark.skipif(not SOURCE.is_dir(), reason="vendor sources are not in the sdist")
@pytest.mark.parametrize("path", sorted(VENDOR_INERTIALS))
def test_inertials_match_vendor(path):
    want = VENDOR_INERTIALS[path]()
    # UFACTORY's gripper data is not in our copy of the vendor files.
    ours = {
        k: v for k, v in _inertials(path).items() if k in want or "xarm" not in path
    }
    assert set(ours) == set(want)
    for name, link in ours.items():
        for got, expected in zip(_urdf_inertial(link), want[name]):
            np.testing.assert_allclose(
                got, expected, rtol=1e-6, atol=1e-9, err_msg=name
            )


def test_robotiq_140_data_ships_with_its_licence():
    """CC BY 4.0: credit, a link to the licence and what was changed."""
    folder = DATA / "robotiq"
    urdf = (folder / "robotiq_2f_140.urdf").read_text(encoding="utf-8")
    assert "https://github.com/robotiq/isaacsim_assets" in urdf
    assert "https://creativecommons.org/licenses/by/4.0/" in urdf
    assert "Changed by ManipulaPy" in urdf
    licence = folder / "robotiq_2f_140.CC-BY-4.0.md"
    assert "Attribution 4.0 International" in licence.read_text(encoding="utf-8")
    project = DATA.parents[1] / "pyproject.toml"
    shipped = tomllib.loads(project.read_text(encoding="utf-8"))["tool"]["setuptools"]
    patterns = shipped["package-data"]["ManipulaPy.ManipulaPy_data.robotiq"]
    assert any(licence.match(pattern) for pattern in patterns)
    if SOURCE.is_dir():
        vendor = SOURCE / "robotiq_isaacsim_assets" / "LICENSE"
        assert licence.read_bytes() == vendor.read_bytes()


@pytest.mark.skipif(not SOURCE.is_dir(), reason="vendor sources are not in the sdist")
def test_robotiq_140_joints_match_the_source():
    """The data can only be moved into our frames if both grippers are the same."""
    text = (SOURCE / f"{ISAACSIM}_kinematics_physics.usda").read_text("utf-8")
    theirs = {
        name: (np.array(point.split(","), float), _rotation(turn)[:, 2])
        for name, point, turn in re.findall(
            r'def PhysicsRevoluteJoint "(\w+)".*?physics:localPos0 = \(([^)]*)\)'
            r".*?physics:localRot0 = \(([^)]*)\)",
            text,
            re.DOTALL,
        )
    }
    frames = _robotiq_140_frames()
    path = DATA / "robotiq" / "robotiq_2f_140.urdf"
    ours = ET.parse(path).getroot().findall("joint")
    compared = [j for j in ours if j.get("name") in theirs]
    # All of ours but the two that hold the fingertips.
    assert len(compared) == len(ours) - 2
    for joint in compared:
        name = joint.get("name")
        point, axis = theirs[name]
        child = frames[joint.find("child").get("link")]
        np.testing.assert_allclose(child[:3, 3], point, atol=1e-3, err_msg=name)
        turned = child[:3, :3] @ _numbers(joint.find("axis"), "xyz")
        assert abs(turned @ axis) == pytest.approx(1), name
        # Both drive the knuckles the same way, so the fingers close along y.
        if name in ("finger_joint", "right_outer_knuckle_joint"):
            mimic = joint.find("mimic")
            factor = 1 if mimic is None else float(mimic.get("multiplier"))
            assert factor * turned @ axis == pytest.approx(1), name


@pytest.mark.skipif(not SOURCE.is_dir(), reason="vendor sources are not in the sdist")
@pytest.mark.parametrize("path", sorted(IIWA))
def test_iiwa_frames_move_with_the_source(path):
    """The data can only be moved at zero if both frames sit on the same link."""
    frames, tolerance = IIWA[path][2:]
    offsets = []
    for q in [np.zeros(7), *np.random.default_rng(0).uniform(-2, 2, (5, 7))]:
        pairs = zip(_our_iiwa_frames(path, q), frames(q))
        offsets.append([np.linalg.inv(a) @ b for a, b in pairs])
    for offset in offsets[1:]:
        np.testing.assert_allclose(offset, offsets[0], atol=tolerance)


@pytest.mark.skipif(not SOURCE.is_dir(), reason="vendor sources are not in the sdist")
@pytest.mark.parametrize("path", sorted(IIWA))
def test_iiwa_gravity_matches_the_source(path):
    """Gravity torque in Nm, computed in the source's own frames without our code."""
    from ManipulaPy.urdf_processor import URDFToSerialManipulator

    _, source, frames, tolerance = IIWA[path]
    dynamics = URDFToSerialManipulator(DATA / path).dynamics
    gravity = np.array([0, 0, -9.81])
    links = source()[1:]
    for q in np.random.default_rng(1).uniform(-2, 2, (10, 7)):
        h = 1e-6
        want = []
        for k in range(7):
            energy = []
            for sign in (1, -1):
                moved = frames(q + sign * h * np.eye(7)[k])
                heights = [
                    (F[:3, :3] @ c + F[:3, 3])[2] for F, (_, c, _) in zip(moved, links)
                ]
                energy.append(9.81 * sum(m * z for (m, _, _), z in zip(links, heights)))
            want.append((energy[0] - energy[1]) / (2 * h))
        got = dynamics.gravity_forces(q, gravity)
        np.testing.assert_allclose(got, want, atol=max(1e-5, 100 * tolerance))
