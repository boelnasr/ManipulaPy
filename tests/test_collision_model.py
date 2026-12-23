#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for ManipulaPy.collision.CollisionModel.

Ground truth comes from closed-form geometry, a SciPy linear program and
PyBullet, never from the module under test. Lengths are in m, angles in rad.
"""

import itertools
import struct
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from ManipulaPy.collision import Box, CollisionModel, ConvexMesh, Cylinder, Sphere
from ManipulaPy.motion_planner import PlanningError, plan_motion
from ManipulaPy.urdf import URDF
from ManipulaPy.urdf.geometry.mesh_loader import load_mesh

DATA = Path(__file__).resolve().parents[1] / "ManipulaPy" / "ManipulaPy_data"
PANDA = DATA / "franka_panda" / "panda.urdf"
needs_panda = pytest.mark.skipif(
    not (PANDA.parent / "meshes" / "collision" / "link0.stl").is_file(),
    reason="Panda meshes are not installed",
)
ARM = [f"panda_joint{i}" for i in range(1, 8)]
FINGERS = {"panda_finger_joint1": 0.02}  # m, the mimic finger follows


def pose(xyz=(0.0, 0.0, 0.0), rz=0.0, ry=0.0):
    """4x4 pose from a translation (m) and rotations about z, then y (rad)."""
    cz, sz, cy, sy = np.cos(rz), np.sin(rz), np.cos(ry), np.sin(ry)
    T = np.eye(4)
    T[:3, :3] = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array(
        [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]
    )
    T[:3, 3] = xyz
    return T


def box(size):
    return f'<box size="{size[0]} {size[1]} {size[2]}"/>'


def mesh(path, scale=None):
    scale = "" if scale is None else f' scale="{scale}"'
    return f'<mesh filename="{path}"{scale}/>'


def link(name, *geometries):
    """A link with one <collision> per geometry, or (geometry, xyz, rpy)."""
    out = f'<link name="{name}">'
    for item in geometries:
        geometry, xyz, rpy = item if isinstance(item, tuple) else (item, "0 0 0", None)
        origin = f'<origin xyz="{xyz}" rpy="{rpy or "0 0 0"}"/>'
        out += f"<collision>{origin}<geometry>{geometry}</geometry></collision>"
    return out + "</link>"


def joint(name, parent, child, kind="revolute", xyz="0 0 0", axis="0 0 1", mimic=None):
    extra = "" if mimic is None else f'<mimic joint="{mimic[0]}" {mimic[1]}/>'
    return (
        f'<joint name="{name}" type="{kind}"><parent link="{parent}"/>'
        f'<child link="{child}"/><origin xyz="{xyz}"/><axis xyz="{axis}"/>'
        f'<limit lower="-4" upper="4" effort="1" velocity="1"/>{extra}</joint>'
    )


def write_urdf(tmp_path, *parts, name="robot.urdf"):
    path = tmp_path / name
    path.write_text(f'<robot name="r">{"".join(parts)}</robot>')
    return path


def slider(tmp_path, *geometries):
    """A robot whose only shape moves along x with q[0]."""
    return write_urdf(
        tmp_path,
        link("world"),
        link("body", *geometries),
        joint("x", "world", "body", kind="prismatic", axis="1 0 0"),
    )


# ---------------------------------------------------------------- distances

CUBE = box((0.2, 0.2, 0.2))
ROD = '<cylinder radius="0.1" length="0.4"/>'
BALL = '<sphere radius="0.1"/>'
TILT = 0.4  # rad
WALL = Box((0.2, 2.0, 2.0), pose((1.0, 0, 0)), "o")  # near face at x = 0.9

# name: body geometry, obstacle, x of the body at which the distance is d
CASES = {
    "box-box face": (
        CUBE,
        Box((0.2, 0.4, 0.6), pose((1, 0, 0)), "o"),
        lambda d: 0.8 - d,
    ),
    "box-box edge": (
        CUBE,
        Box((0.2, 0.2, 2.0), pose((1, 0.205, 0)), "o"),
        lambda d: 0.8 - np.sqrt(d**2 - 0.005**2),
    ),
    "box-rotated box": (
        CUBE,
        Box((0.2, 0.2, 0.2), pose((1, 0, 0), rz=np.pi / 4), "o"),
        lambda d: 0.9 - 0.1 * np.sqrt(2) - d,
    ),
    "sphere-box corner": (
        BALL,
        Box((0.2, 0.2, 0.2), pose((1, 0.15, 0.15)), "o"),
        lambda d: 0.9 - np.sqrt((d + 0.1) ** 2 - 2 * 0.05**2),
    ),
    "box-sphere": (
        CUBE,
        Sphere(0.1, (1, 0.15, 0), "o"),
        lambda d: 0.9 - np.sqrt((d + 0.1) ** 2 - 0.05**2),
    ),
    "sphere-sphere": (
        BALL,
        Sphere(0.2, (1, 0.1, 0.05), "o"),
        lambda d: 1 - np.sqrt((d + 0.3) ** 2 - 0.0125),
    ),
    "parallel cylinders": (
        ROD,
        Cylinder(0.15, 0.4, pose((1, 0.1, 0.1)), "o"),
        lambda d: 1 - np.sqrt((d + 0.25) ** 2 - 0.1**2),
    ),
    "cylinder side-face": (ROD, WALL, lambda d: 0.8 - d),
    "box-cylinder cap": (
        CUBE,
        Cylinder(0.1, 0.4, pose((1, 0, 0), ry=np.pi / 2), "o"),
        lambda d: 0.7 - d,
    ),
    "cylinder cap-face": (
        (ROD, "0 0 0", f"0 {np.pi / 2} 0"),
        WALL,
        lambda d: 0.7 - d,
    ),
    "cylinder rim-face": (
        (ROD, "0 0 0", f"0 {TILT} 0"),
        WALL,
        lambda d: 0.9 - 0.2 * np.sin(TILT) - 0.1 * np.cos(TILT) - d,
    ),
}


@pytest.mark.parametrize("margin", [0.0, 0.01])
@pytest.mark.parametrize("case", CASES)
def test_decision_flips_within_a_micrometre_of_the_margin(tmp_path, case, margin):
    geometry, obstacle, at = CASES[case]
    if case == "box-box edge":
        margin += 0.02  # the fixed y gap is 5 mm
    model = CollisionModel(
        slider(tmp_path, geometry), ["x"], obstacles=[obstacle], margin=margin
    )
    assert model.is_valid([at(margin + 1e-6)]) is True
    assert model.is_valid([at(margin - 1e-6)]) is False
    assert model.is_valid([at(margin + 0.05)]) is True


def test_cylinder_cap_near_a_ball_is_not_reported_too_near(tmp_path):
    # The direction to the ball lies along the axis of the tilted cylinder.
    rng = np.random.default_rng(2)
    rod = '<cylinder radius="0.136" length="0.8534"/>'
    for _ in range(30):
        rpy = rng.uniform(-3, 3, 3)
        urdf = URDF.load(
            write_urdf(
                tmp_path,
                link("part", (rod, "0 0 0", f"{rpy[0]} {rpy[1]} {rpy[2]}")),
            )
        )
        R = urdf.links[0].collisions[0].origin.matrix[:3, :3]
        ball = Sphere(0.04, R @ (0.013, 0.0, 0.864), "o")
        gap = 0.864 - 0.4267 - 0.04  # m, from the cap face to the ball
        for margin, free in ((gap - 1e-6, True), (gap + 1e-6, False)):
            model = CollisionModel(urdf, [], obstacles=[ball], margin=margin)
            assert model.is_valid([]) is free, rpy


def test_touching_at_margin_zero_is_a_collision(tmp_path):
    for geometry, obstacle, at in (CASES["box-box face"], CASES["sphere-sphere"]):
        model = CollisionModel(slider(tmp_path, geometry), ["x"], obstacles=[obstacle])
        assert model.is_valid([at(0.0)]) is False


def _hulls_overlap(a, b):
    """Whether two convex hulls share a point, as an LP feasibility problem."""
    A_eq = np.zeros((5, len(a) + len(b)))
    A_eq[:3, : len(a)], A_eq[:3, len(a) :] = a.T, -b.T
    A_eq[3, : len(a)] = A_eq[4, len(a) :] = 1
    res = linprog(np.zeros(A_eq.shape[1]), A_eq=A_eq, b_eq=[0, 0, 0, 1, 1])
    assert res.status in (0, 2)
    return res.status == 0


def test_random_hulls_agree_with_a_linear_program(tmp_path):
    rng = np.random.default_rng(1)
    outcomes = []
    for trial in range(60):
        a = rng.normal(size=(30, 3)) * rng.uniform(0.02, 0.2, 3)
        b = rng.normal(size=(30, 3)) * rng.uniform(0.02, 0.2, 3)
        T = pose(rng.uniform(-0.3, 0.3, 3), rz=rng.uniform(-3, 3), ry=1.0)
        obj = tmp_path / f"{trial}.obj"
        obj.write_text("".join(f"v {x:.17g} {y:.17g} {z:.17g}\n" for x, y, z in a))
        model = CollisionModel(
            slider(tmp_path, mesh(obj)), ["x"], obstacles=[ConvexMesh(b, T, "o")]
        )
        overlap = _hulls_overlap(a, b @ T[:3, :3].T + T[:3, 3])
        assert model.is_valid([0.0]) is not overlap, trial
        outcomes.append(overlap)
    assert 10 < sum(outcomes) < 50


# ------------------------------------------------------------- the URDF tree

L2 = 0.47  # m, length of the second link
# Angle at which the far corner of link2 reaches the post's face at x = 0.05:
# 0.5 + L2 cos(q2) - 0.02 sin(q2) = 0.05
FOLD = np.arccos(-0.45 / np.hypot(L2, 0.02)) - np.arctan2(0.02, L2)


def planar_arm(tmp_path):
    """Post at the base, then a 0.5 m and a 0.47 m link turning about z."""
    return write_urdf(
        tmp_path,
        link("base", box((0.1, 0.4, 0.1))),
        link("upper", (box((0.5, 0.04, 0.04)), "0.25 0 0", None)),
        link("lower", (box((L2, 0.04, 0.04)), f"{L2 / 2} 0 0", None)),
        joint("q1", "base", "upper"),
        joint("q2", "upper", "lower", xyz="0.5 0 0"),
    )


def test_planar_arm_hits_an_obstacle_at_the_computed_angle(tmp_path):
    R, phi, r = 0.3, 1.5, 0.03
    ball = Sphere(r, (R * np.cos(phi), R * np.sin(phi), 0.0), "ball")
    model = CollisionModel(planar_arm(tmp_path), ["q1", "q2"], obstacles=[ball])
    edge = phi - np.arcsin((0.02 + r) / R)
    assert model.is_valid([edge - 1e-5, 0.0])
    assert not model.is_valid([edge + 1e-5, 0.0])
    assert model.colliding_pairs([edge + 1e-5, 0.0]) == [("upper", "ball")]
    assert model.colliding_pairs([0.0, 0.0]) == []


def test_planar_arm_hits_itself_at_the_computed_angle(tmp_path):
    model = CollisionModel(planar_arm(tmp_path), ["q1", "q2"])
    assert model.is_valid([0.0, FOLD - 1e-5])
    assert not model.is_valid([0.0, FOLD + 1e-5])
    assert model.colliding_pairs([0.0, FOLD + 1e-5]) == [("base", "lower")]


def test_joint_names_give_the_order_of_q(tmp_path):
    model = CollisionModel(planar_arm(tmp_path), ["q2", "q1"])
    assert model.is_valid([0.0, 3.0])
    assert not model.is_valid([3.0, 0.0])


def test_allowed_pairs_are_not_checked(tmp_path):
    wall = Box((0.1, 0.1, 0.1), pose((0, 0.2, 0)), "wall")  # touches the post
    model = CollisionModel(planar_arm(tmp_path), ["q1", "q2"], obstacles=[wall])
    assert model.colliding_pairs([0.0, FOLD + 0.1]) == [
        ("base", "lower"),
        ("base", "wall"),
    ]
    model = CollisionModel(
        planar_arm(tmp_path),
        ["q1", "q2"],
        obstacles=[wall],
        allowed_pairs=[("wall", "base"), ("lower", "base")],
    )
    assert model.is_valid([0.0, FOLD + 0.1])
    assert model.colliding_pairs([0.0, FOLD + 0.1]) == []


def test_fixed_positions_set_the_other_joints(tmp_path):
    robot = planar_arm(tmp_path)
    folded = CollisionModel(robot, ["q1"], fixed_positions={"q2": 3.0})
    assert not folded.is_valid([0.0])
    assert CollisionModel(robot, ["q1"], fixed_positions={"q2": 0.0}).is_valid([0.0])


def test_origins_mesh_scale_several_elements_and_fixed_joints(tmp_path):
    cube = tmp_path / "cube.stl"
    corners = np.array(
        [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float
    )
    write_stl(cube, corners[ConvexHull(corners).simplices])
    robot = write_urdf(
        tmp_path,
        link("world"),
        link("body"),
        link(
            "tool",
            (mesh(cube, "0.1 0.2 0.3"), "0 1 0", f"0 0 {np.pi / 2}"),
            (box((0.2, 0.2, 0.2)), "0 -1 0", None),
        ),
        joint("x", "world", "body", kind="prismatic", axis="1 0 0"),
        joint("mount", "body", "tool", kind="fixed", xyz="0 0 0.5"),
    )
    # Scaled to 0.2 x 0.4 x 0.6 and turned a quarter: 0.4 long in x.
    for y, reach in ((1.0, 0.2), (-1.0, 0.1)):
        wall = Box((0.2, 0.1, 0.1), pose((1.0, y, 0.5)), "wall")
        model = CollisionModel(robot, ["x"], obstacles=[wall])
        assert model.is_valid([0.9 - reach - 1e-6])
        assert not model.is_valid([0.9 - reach + 1e-6])


def test_mimic_joints_follow_their_driver(tmp_path):
    robot = write_urdf(
        tmp_path,
        link("world"),
        link("a", CUBE),
        link("b", CUBE),
        joint("x", "world", "a", kind="prismatic", axis="1 0 0"),
        joint(
            "y",
            "world",
            "b",
            kind="prismatic",
            axis="1 0 0",
            mimic=("x", 'multiplier="-1" offset="1"'),
        ),
    )
    # a is at x, b at 1 - x, both 0.2 wide; they are two moving joints apart.
    model = CollisionModel(robot, ["x"])
    assert model.is_valid([0.4 - 1e-6])
    assert not model.is_valid([0.4 + 1e-6])
    # The same when the driver is not in q.
    for x, free in ((0.4 - 1e-6, True), (0.4 + 1e-6, False)):
        fixed = CollisionModel(robot, [], fixed_positions={"x": x})
        assert fixed.is_valid([]) is free


def test_a_pair_of_links_with_several_shapes_is_named_once(tmp_path):
    robot = _one_link(tmp_path, CUBE)
    robot.write_text(
        f'<robot name="r">{link("part", CUBE, (CUBE, "0.05 0 0", None))}</robot>'
    )
    model = CollisionModel(robot, [], obstacles=[Sphere(0.1, (0.1, 0, 0), "s")])
    assert model.colliding_pairs([]) == [("part", "s")]


def test_obstacles_are_not_checked_against_each_other(tmp_path):
    obstacles = [Sphere(0.1, (1, 0, 0), "a"), Sphere(0.1, (1, 0, 0), "b")]
    model = CollisionModel(_one_link(tmp_path, CUBE), [], obstacles=obstacles)
    assert model.is_valid([])


def test_urdf_object_is_left_alone(tmp_path):
    urdf = URDF.load(planar_arm(tmp_path))
    urdf.update_cfg({"q1": 0.3, "q2": 0.4})
    model = CollisionModel(urdf, ["q1", "q2"])
    q = np.array([0.1, 3.0])
    first = model.is_valid(q)
    model.is_valid([0.0, 0.0])
    assert first is model.is_valid(q) is False
    np.testing.assert_array_equal(q, [0.1, 3.0])
    np.testing.assert_array_equal(urdf.cfg, [0.3, 0.4])
    urdf.joint_map["q2"].origin = type(urdf.joint_map["q2"].origin)([3.0, 0, 0])
    assert model.is_valid(q) is False  # the model has its own copy


def test_obstacle_arrays_are_copied(tmp_path):
    center = np.array([0.3, 0.0, 0.0])
    model = CollisionModel(
        planar_arm(tmp_path), ["q1", "q2"], obstacles=[Sphere(0.01, center, "s")]
    )
    center[1] = 5.0
    assert not model.is_valid([0.0, 0.0])


def test_gjk_that_does_not_converge_counts_as_collision(tmp_path, monkeypatch):
    import ManipulaPy.collision as module

    geometry, obstacle, at = CASES["parallel cylinders"]
    model = CollisionModel(slider(tmp_path, geometry), ["x"], obstacles=[obstacle])
    x = at(1e-6)
    assert model.is_valid([x])
    with monkeypatch.context() as patch:
        patch.setattr(module, "_MAX_ITERATIONS", 1)
        assert not model.is_valid([x])
    # A step that comes no closer: GJK is stuck and has proven nothing.
    monkeypatch.setitem(module._ON_SIMPLEX, 2, lambda a, b: (a, [a, b]))
    assert not model.is_valid([x])


def test_float32_rotation_does_not_cull_an_overlapping_box(tmp_path):
    # Rounding a 5 degree rotation to float32 moves a corner just beyond
    # the local bounding sphere. Put that corner 10 nm inside the ball.
    transform = pose(rz=np.deg2rad(5))
    transform[:3, :3] = transform[:3, :3].astype(np.float32)
    corner = transform[:3, :3] @ np.ones(3)
    transform[:3, 3] = corner * (1 + (0.1 - 1e-8) / np.linalg.norm(corner))
    obstacle = Box((2, 2, 2), transform, "wall")
    model = CollisionModel(slider(tmp_path, BALL), ["x"], obstacles=[obstacle])
    assert model.colliding_pairs([0.0]) == [("body", "wall")]
    assert model.is_valid([-0.001])


def test_far_shapes_are_left_out_without_gjk(tmp_path, monkeypatch):
    import ManipulaPy.collision as module

    calls = []
    real = module._separated
    monkeypatch.setattr(
        module, "_separated", lambda *args: calls.append(1) or real(*args)
    )
    model = CollisionModel(
        slider(tmp_path, CUBE), ["x"], obstacles=[Sphere(0.1, (1, 0, 0), "o")]
    )
    assert model.is_valid([0.0])
    assert calls == []
    assert not model.is_valid([0.8])
    assert calls == [1]


# ------------------------------------------------------------- failure modes


def write_stl(path, triangles):
    """Binary STL of (n, 3, 3) triangle corners."""
    data = bytearray(80) + struct.pack("<I", len(triangles))
    for triangle in triangles:
        data += struct.pack("<12fH", 0, 0, 0, *np.ravel(triangle), 0)
    path.write_bytes(bytes(data))


def _one_link(tmp_path, geometry):
    return write_urdf(tmp_path, link("part", geometry))


# Facets of a closed tetrahedron in ASCII STL, without "solid" and "endsolid".
TETRAHEDRON = "".join(
    "facet normal 0 0 0\nouter loop\n"
    + "".join(f"vertex {x} {y} {z}\n" for x, y, z in face)
    + "endloop\nendfacet\n"
    for face in itertools.combinations([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], 3)
).encode()


@pytest.mark.parametrize(
    "filename, content",
    [
        ("missing.stl", None),
        ("short.stl", bytes(80)),  # as the bundled Gen3 end effector
        ("cut.stl", bytes(80) + struct.pack("<I", 9) + bytes(120)),
        ("none.stl", bytes(80) + struct.pack("<I", 0)),
        ("cut_ascii.stl", b"solid a\n" + TETRAHEDRON),
        # Cut in the second solid: the first one ends as it should.
        ("cut_second.stl", b"solid a\n" + TETRAHEDRON + b"endsolid a\nsolid b\n"),
        ("empty.obj", b""),
        ("flat.obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\n"),
        ("nan.obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 nan\n"),
    ],
)
def test_bad_mesh_files_raise_naming_link_and_file(tmp_path, filename, content):
    if content is not None:
        (tmp_path / filename).write_bytes(content)
    with pytest.raises(ValueError) as error:
        CollisionModel(_one_link(tmp_path, mesh(tmp_path / filename)), [])
    assert "part" in str(error.value) and filename in str(error.value)


@pytest.mark.parametrize("newline", [b"\n", b"\r\n", b"\r"])
def test_complete_ascii_stl_with_two_solids_loads(tmp_path, newline):
    solid = b"solid a\n" + TETRAHEDRON + b"endsolid a\n"
    (tmp_path / "two.stl").write_bytes((solid * 2 + b"\n").replace(b"\n", newline))
    CollisionModel(_one_link(tmp_path, mesh(tmp_path / "two.stl")), [])


@pytest.mark.parametrize("filename", ["../meshes/a.obj", "meshes/a.obj"])
def test_relative_mesh_path_is_not_read_from_the_current_directory(
    tmp_path, monkeypatch, filename
):
    # The parser leaves these unresolved; a file of that name lies under the CWD.
    for folder in ("meshes", "run/meshes", "run/urdf"):
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
    (tmp_path / "run/meshes/a.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n")
    (tmp_path / "urdf").mkdir()
    robot = _one_link(tmp_path / "urdf", mesh(filename))
    monkeypatch.chdir(tmp_path / ("run/urdf" if ".." in filename else "run"))
    for urdf in (robot, URDF.load(robot)):
        with pytest.raises(ValueError, match="part.*meshes/a.obj.*relative"):
            CollisionModel(urdf, [])


def test_relative_urdf_and_mesh_dir_paths_load(tmp_path, monkeypatch):
    (tmp_path / "meshes").mkdir()
    (tmp_path / "meshes/a.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n")
    _one_link(tmp_path, mesh("meshes/a.obj"))
    monkeypatch.chdir(tmp_path)
    CollisionModel("robot.urdf", [])
    CollisionModel("robot.urdf", [], mesh_dir=".")


def test_unresolved_package_path_raises(tmp_path):
    robot = _one_link(tmp_path, mesh("package://nowhere/meshes/a.stl"))
    with pytest.raises(ValueError, match="part.*package://nowhere"):
        CollisionModel(robot, [])


def test_dae_without_trimesh_raises(tmp_path, monkeypatch):
    (tmp_path / "a.dae").write_text("<COLLADA/>")
    monkeypatch.setitem(sys.modules, "trimesh", None)
    with pytest.raises(ValueError, match="part.*a.dae.*trimesh"):
        CollisionModel(_one_link(tmp_path, mesh(tmp_path / "a.dae")), [])


def test_mesh_dir_finds_meshes(tmp_path):
    (tmp_path / "meshes").mkdir()
    (tmp_path / "meshes" / "a.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n")
    (tmp_path / "urdf").mkdir()
    robot = _one_link(tmp_path / "urdf", mesh("package://p/a.obj"))
    CollisionModel(robot, [], mesh_dir=tmp_path / "meshes")
    with pytest.raises(ValueError, match="mesh_dir"):
        CollisionModel(URDF.load(robot), [], mesh_dir=tmp_path)


@pytest.mark.parametrize(
    "geometry",
    [
        "",
        "<capsule/>",
        '<box size="0.1 0 0.1"/>',
        '<sphere radius="-1"/>',
        '<cylinder radius="0.1" length="nan"/>',
        '<box size="1 1"/>',
    ],
)
def test_bad_collision_elements_raise(tmp_path, geometry):
    with pytest.raises(ValueError, match="part"):
        CollisionModel(_one_link(tmp_path, geometry), [])


@pytest.mark.parametrize("first", ["base", "z_base"])
def test_a_tree_that_is_not_mounted_raises(tmp_path, first):
    # The joint from "arm" to "gripper" is missing; either root may sort first.
    robot = write_urdf(
        tmp_path,
        link(first, CUBE),
        link("arm", CUBE),
        link("gripper", CUBE),
        link("finger", CUBE),
        joint("q", first, "arm"),
        joint("g", "gripper", "finger", kind="fixed"),
    )
    with pytest.warns(UserWarning, match="multiple roots"):
        with pytest.raises(ValueError, match="not connected"):
            CollisionModel(robot, ["q"])


@pytest.mark.parametrize("kind", ["planar", "floating"])
def test_planar_and_floating_joints_raise(tmp_path, kind):
    robot = write_urdf(
        tmp_path,
        link("world"),
        link("a", CUBE),
        joint("j", "world", "a", kind=kind),
    )
    with pytest.raises(ValueError, match="'j'.*not supported"):
        CollisionModel(robot, ["j"])


def test_mimic_joints_that_follow_each_other_raise(tmp_path):
    robot = write_urdf(
        tmp_path,
        link("world"),
        link("a", CUBE),
        link("b", CUBE),
        joint("x", "world", "a", mimic=("y", "")),
        joint("y", "a", "b", mimic=("x", "")),
    )
    with pytest.raises(ValueError, match="no usable driver"):
        CollisionModel(robot, [])


def test_robot_without_collision_geometry_raises(tmp_path):
    with pytest.raises(ValueError, match="no collision geometry"):
        CollisionModel(write_urdf(tmp_path, link("part")), [])


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"joint_names": ["q1", "nope"]}, "nope"),
        ({"joint_names": ["q1", "q1", "q2"]}, "q1"),
        ({"joint_names": ["q1"]}, "q2"),
        ({"fixed_positions": {"nope": 0.0}}, "nope"),
        ({"fixed_positions": {"q2": 0.0}}, "q2"),
        ({"joint_names": ["q1"], "fixed_positions": {"q2": np.nan}}, "q2"),
        ({"allowed_pairs": [("base", "nope")]}, "nope"),
        ({"allowed_pairs": [("base",)]}, "two names"),
        ({"margin": -0.01}, "margin"),
        ({"margin": np.nan}, "margin"),
        ({"margin": np.inf}, "margin"),
        ({"obstacles": [Sphere(0.1, (0, 0, 0), "base")]}, "base"),
        ({"obstacles": [Sphere(0.1, (0, 0, 0), "s")] * 2}, "'s'"),
        ({"obstacles": [Sphere(0.0, (0, 0, 0), "s")]}, "'s'"),
        ({"obstacles": [Sphere(0.1, (0, np.inf, 0), "s")]}, "'s'"),
        ({"obstacles": [Box((1, -1, 1), np.eye(4), "b")]}, "'b'"),
        ({"obstacles": [Cylinder(0.1, 0.0, np.eye(4), "c")]}, "'c'"),
        ({"obstacles": [Box((1, 1, 1), 2 * np.eye(4), "b")]}, "'b'"),
        ({"obstacles": [Box((1, 1, 1), np.diag([1, 1, -1, 1]), "b")]}, "'b'"),
        ({"obstacles": [Box((1, 1, 1), np.eye(3), "b")]}, "'b'"),
        # Stretched along x, and a wrong last row.
        ({"obstacles": [Box((1, 1, 1), np.diag([2, 1, 1, 1]), "b")]}, "'b'"),
        ({"obstacles": [Box((1, 1, 1), np.diag([1, 1, 1, 2]), "b")]}, "'b'"),
        ({"obstacles": [Box((1, 1, 1), np.diag([1.001, 1, 1, 1]), "b")]}, "'b'"),
        ({"obstacles": [ConvexMesh(np.eye(3), np.eye(4), "m")]}, "'m'"),
        ({"obstacles": ["a box"]}, "obstacle"),
    ],
)
def test_bad_arguments_raise(tmp_path, kwargs, match):
    arguments = {"joint_names": ["q1", "q2"], **kwargs}
    with pytest.raises(ValueError, match=match):
        CollisionModel(planar_arm(tmp_path), **arguments)


def test_mimic_and_fixed_joints_cannot_be_given(tmp_path):
    robot = write_urdf(
        tmp_path,
        link("world"),
        link("a", CUBE),
        link("b", CUBE),
        joint("x", "world", "a"),
        joint("y", "world", "b", mimic=("x", "")),
    )
    for names in (["x", "y"], ["y"]):
        with pytest.raises(ValueError, match="'y'"):
            CollisionModel(robot, names)


@pytest.mark.parametrize("q", [[0.0], [0.0, 0.0, 0.0], [[0.0, 0.0]], [0.0, np.nan]])
def test_bad_q_raises(tmp_path, q):
    model = CollisionModel(planar_arm(tmp_path), ["q1", "q2"])
    with pytest.raises(ValueError, match="q "):
        model.is_valid(q)
    with pytest.raises(ValueError, match="q "):
        model.colliding_pairs(q)


# ------------------------------------------------------------ bundled robots

# Robots whose collision meshes load with a plain URDF.load. The others need
# the separate mesh-path fix, so nothing is asserted about them here.
LOADABLE = {
    "franka_panda/panda.urdf": "meshes",
    "fanuc_crx/crx5ia.urdf": "meshes",
    "fanuc_crx/crx10ia.urdf": "meshes",
    "fanuc_crx/crx10ia_l.urdf": "meshes",
    "fanuc_crx/crx20ia_l.urdf": "meshes",
    "fanuc_crx/crx30ia.urdf": "meshes",
    "xarm/xarm6_robot.urdf": "xarm_description/meshes",
    "xarm/xarm6_robot_white.urdf": "xarm_description/meshes",
    "xarm/xarm6_with_gripper.urdf": "xarm_gripper/meshes",
}


@pytest.mark.parametrize("name", LOADABLE)
def test_bundled_robot_collision_meshes_load(name):
    path = DATA / name
    if not (path.parent / LOADABLE[name]).is_dir():
        pytest.skip("meshes are not installed")
    urdf = URDF.load(path)
    q = np.zeros(urdf.num_actuated_joints)
    CollisionModel(urdf, urdf.actuated_joint_names).colliding_pairs(q)


# ------------------------------------------------------------------ PyBullet


def _real_pybullet():
    # conftest.py puts a stand-in into sys.modules when the package is missing.
    try:
        import pybullet
    except ImportError:
        return None
    return pybullet if isinstance(pybullet, types.ModuleType) else None


@needs_panda
def test_panda_agrees_with_pybullet_closest_points(tmp_path):
    p = _real_pybullet()
    if p is None:
        pytest.skip("PyBullet is not installed")
    text = PANDA.read_text().replace(
        "package://franka_description/", f"{PANDA.parent}/"
    )
    (tmp_path / "panda.urdf").write_text(text)
    # Where Bullet and the exact hulls may differ, as a distance from contact.
    tolerance = 0.002
    margin = 0.01
    boxes = {
        "front": ((0.3, 0.5, 0.2), (0.5, 0.0, 0.3)),
        "side": ((0.3, 0.2, 0.8), (0.0, 0.45, 0.4)),
        "top": ((0.6, 0.6, 0.1), (0.0, 0.0, 1.0)),
    }
    obstacles = [Box(size, pose(xyz), name) for name, (size, xyz) in boxes.items()]
    model = CollisionModel(
        PANDA, ARM, fixed_positions=FINGERS, obstacles=obstacles, margin=margin
    )
    urdf = URDF.load(PANDA)
    limits = np.array(urdf.joint_limits[:7])

    client = p.connect(p.DIRECT)
    try:
        robot = p.loadURDF(
            str(tmp_path / "panda.urdf"), useFixedBase=True, physicsClientId=client
        )
        links = {p.getBodyInfo(robot, physicsClientId=client)[0].decode(): (robot, -1)}
        joints = {}
        for i in range(p.getNumJoints(robot, physicsClientId=client)):
            info = p.getJointInfo(robot, i, physicsClientId=client)
            joints[info[1].decode()] = i
            links[info[12].decode()] = (robot, i)
        for name, (size, xyz) in boxes.items():
            shape = p.createCollisionShape(
                p.GEOM_BOX,
                halfExtents=[s / 2 for s in size],
                physicsClientId=client,
            )
            body = p.createMultiBody(0, shape, basePosition=xyz, physicsClientId=client)
            links[name] = (body, -1)

        rng = np.random.default_rng(0)
        counts = {True: 0, False: 0}
        for q in rng.uniform(limits[:, 0], limits[:, 1], (80, 7)):
            values = dict(zip(ARM, q))
            values.update(panda_finger_joint1=0.02, panda_finger_joint2=0.02)
            for name, value in values.items():
                p.resetJointState(robot, joints[name], value, physicsClientId=client)
            found = set(model.colliding_pairs(q))
            for first, second in model._pair_names:
                (a, ia), (b, ib) = links[first], links[second]
                points = p.getClosestPoints(a, b, 0.1, ia, ib, physicsClientId=client)
                distance = min((point[8] for point in points), default=0.1)
                hit = (first, second) in found
                counts[hit] += 1
                if abs(distance - margin) > tolerance:
                    assert hit == (distance < margin), (first, second, distance, q)
        assert min(counts.values()) > 100
    finally:
        p.disconnect(client)


# -------------------------------------------------------------------- planning


@needs_panda
def test_plan_motion_around_a_box_with_the_panda():
    size, center = np.array([0.1, 0.1, 0.5]), np.array([0.45, 0.0, 0.25])
    model = CollisionModel(
        PANDA,
        ARM,
        fixed_positions=FINGERS,
        obstacles=[Box(size, pose(center), "post")],
        margin=0.01,
    )
    urdf = URDF.load(PANDA)
    start = np.array([-0.9, 0.3, 0.0, -1.9, 0.0, 2.2, 0.8])
    goal = np.array([0.9, 0.3, 0.0, -1.9, 0.0, 2.2, 0.8])
    assert model.is_valid(start) and model.is_valid(goal)
    line = start + np.linspace(0, 1, 50)[:, None] * (goal - start)
    assert not all(model.is_valid(q) for q in line)

    try:
        plan = plan_motion(
            start,
            goal,
            model.is_valid,
            joint_limits=urdf.joint_limits[:7],
            velocity_limits=np.full(7, 2.0),
            acceleration_limits=np.full(7, 4.0),
            sample_period=0.05,
            timeout=20.0,
            seed=0,
        )
    except PlanningError as error:  # pragma: no cover - says why it failed
        pytest.fail(f"{error.reason}: {model.colliding_pairs(start)}")

    # Independent check: no hull of the robot shares a point with the post.
    corners = center + size * np.array(
        [[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]
    )
    hulls = {}
    for part in urdf.links:
        for collision in part.collisions:
            T = collision.origin.matrix
            shape = collision.geometry
            vertices = np.unique(
                load_mesh(shape.filename, shape.scale).vertices, axis=0
            )
            hulls[part.name] = vertices @ T[:3, :3].T + T[:3, 3]
    for q in plan.positions:
        frames = urdf.link_fk(np.append(q, 0.02), use_names=True)
        for name, vertices in hulls.items():
            world = vertices @ frames[name][:3, :3].T + frames[name][:3, 3]
            near = np.all(world.max(0) >= corners.min(0)) and np.all(
                world.min(0) <= corners.max(0)
            )
            assert not (near and _hulls_overlap(world, corners)), (name, q)
