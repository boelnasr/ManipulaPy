#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""CollisionModel uses several convex hulls for a mesh with hollows.

Lengths are in m, angles in rad.
"""

import tracemalloc

import numpy as np
import pytest
from scipy.spatial import ConvexHull, cKDTree

from ManipulaPy import collision
from ManipulaPy.collision import Box, CollisionModel
from ManipulaPy.ManipulaPy_data import get_robot_urdf
from ManipulaPy.urdf import URDF
from ManipulaPy.urdf.geometry.mesh_loader import load_mesh
from ManipulaPy.urdf.types import Mesh

from tests.test_collision_model import _one_link, mesh, write_stl


def surface(triangles, count=4000):
    """Random points of the surface of (n, 3, 3) triangles, plus their corners."""
    rng = np.random.default_rng(0)
    area = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    )
    chosen = triangles[rng.choice(len(triangles), count, p=area / area.sum())]
    r, s = np.sqrt(rng.random(count)), rng.random(count)
    weights = np.stack([1 - r, r * (1 - s), r * s], axis=1)
    inside = np.einsum("ni,nij->nj", weights, chosen)
    return np.vstack([inside, triangles.reshape(-1, 3)])


def outside(model, points, owner):
    """How far the farthest point is outside every hull of ``owner``, m."""
    distance = np.full(len(points), np.inf)
    for shape in model._shapes:
        if shape.owner != owner:
            continue
        planes = ConvexHull(shape.points).equations
        local = (points - shape.pose[:3, 3]) @ shape.pose[:3, :3]
        signed = local @ planes[:, :3].T + planes[:, 3]
        distance = np.minimum(distance, signed.max(axis=1))
    return distance.max()


def parts(model, owner="part"):
    return [shape.points for shape in model._shapes if shape.owner == owner]


def box_triangles(low, high):
    corners = np.array(np.meshgrid(*zip(low, high), indexing="ij")).reshape(3, -1).T
    return corners[ConvexHull(corners).simplices]


# A U seen along y: a base and two arms. The hollow is |x| < 0.2, z > 0.2.
U = np.vstack(
    [
        box_triangles((-0.3, -0.1, 0.0), (0.3, 0.1, 0.2)),
        box_triangles((-0.3, -0.1, 0.2), (-0.2, 0.1, 0.8)),
        box_triangles((0.2, -0.1, 0.2), (0.3, 0.1, 0.8)),
    ]
)
IN_THE_U = [(0.0, 0.0, 0.5), (-0.25, 0.0, 0.5), (0.25, 0.0, 0.5), (0.0, 0.0, 0.1)]


def model_of(tmp_path, triangles, *obstacles):
    write_stl(tmp_path / "a.stl", triangles)
    return CollisionModel(
        _one_link(tmp_path, mesh(tmp_path / "a.stl")), [], obstacles=obstacles
    )


def cube(centre, size=0.05, name="o"):
    T = np.eye(4)
    T[:3, 3] = centre
    return Box((size,) * 3, T, name)


def test_body_in_a_hollow_is_free(tmp_path):
    assert model_of(tmp_path, U, cube((0.0, 0.0, 0.6))).is_valid([])


@pytest.mark.parametrize(
    "centre",
    [
        (0.25, 0.0, 0.5),  # inside an arm
        (0.18, 0.0, 0.5),  # reaching into an arm from the hollow
        (0.0, 0.0, 0.22),  # on the floor of the hollow
        (0.0, 0.0, 0.1),  # inside the base
        (0.325, 0.0, 0.5),  # touching an arm from outside
    ],
)
def test_body_that_touches_the_mesh_is_found(tmp_path, centre):
    assert not model_of(tmp_path, U, cube(centre)).is_valid([])


def test_parts_cover_surface_and_inside(tmp_path):
    model = model_of(tmp_path, U)
    assert len(parts(model)) > 1
    assert outside(model, surface(U), "part") <= 1e-6
    rng = np.random.default_rng(0)
    for centre, half in zip(IN_THE_U[1:], ((0.05, 0.1, 0.3),) * 2 + ((0.3, 0.1, 0.1),)):
        points = centre + rng.uniform(-1, 1, (500, 3)) * half
        assert outside(model, points, "part") <= 1e-6


def test_degenerate_triangles_and_a_flat_fin_are_covered(tmp_path):
    a, b = np.array([0.0, 0.0, 0.5]), np.array([0.1, 0.0, 0.9])
    extra = np.array(
        [
            [a, a, b],  # a segment
            [b, b, b],  # a point
            [a, (a + b) / 2, b],  # collinear
            [(-0.2, 0.0, 0.8), (0.2, 0.0, 0.8), (0.0, 0.0, 1.0)],  # a flat fin
        ]
    )
    triangles = np.vstack([U, extra])
    model = model_of(tmp_path, triangles)
    points = np.vstack([surface(U), surface(extra[-1:]), extra.reshape(-1, 3)])
    assert outside(model, points, "part") <= 1e-6


@pytest.mark.parametrize(
    "faces",
    [
        "f 1 2 3\n",  # most vertices are in no face
        "f -4 -3 -2\nf -4 -3 -1\nf -4 -2 -1\nf -3 -2 -1\n",  # relative indices
        "",  # no faces at all
        "f 1 2 99\n",  # out of range
    ],
)
def test_unusable_faces_give_one_hull(tmp_path, faces):
    corners = np.unique(U.reshape(-1, 3), axis=0)
    text = "".join(f"v {x} {y} {z}\n" for x, y, z in corners) + faces
    (tmp_path / "a.obj").write_text(text)
    model = CollisionModel(_one_link(tmp_path, mesh(tmp_path / "a.obj")), [])
    assert len(parts(model)) == 1
    assert outside(model, corners, "part") <= 1e-6


def test_same_mesh_gives_the_same_parts(tmp_path):
    first, second = (parts(model_of(tmp_path, U)) for _ in range(2))
    assert len(first) == len(second)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))


@pytest.mark.parametrize("name", ["ur5", "ur3", "iiwa14", "xarm6"])
def test_bundled_meshes_are_covered(name):
    robot = URDF.load(get_robot_urdf(name))
    model = CollisionModel(robot, robot.actuated_joint_names)
    for link in robot.links:
        points = []
        for element in link.collisions:
            if isinstance(element.geometry, Mesh):
                loaded = load_mesh(element.geometry.filename, element.geometry.scale)
                M = element.origin.matrix
                points.append(
                    surface(loaded.vertices[loaded.faces]) @ M[:3, :3].T + M[:3, 3]
                )
        if points:
            assert outside(model, np.vstack(points), link.name) <= 1e-6, link.name


def gap(robot, model, q, pair):
    """Nearest distance (m) between sampled mesh surfaces of two links at ``q``."""
    frames = model._link_frames(np.array(q))
    clouds = []
    for name in pair:
        element = next(link for link in robot.links if link.name == name).collisions[0]
        loaded = load_mesh(element.geometry.filename, element.geometry.scale)
        T = frames[name] @ element.origin.matrix
        clouds.append(
            surface(loaded.vertices[loaded.faces], 20000) @ T[:3, :3].T + T[:3, 3]
        )
    return cKDTree(clouds[0]).query(clouds[1])[0].min()


# One convex hull per mesh calls each of these a collision.
HOLLOW = [
    (
        "ur5",
        [-1.4, 0.7, 1.5, 2.3, -1.7, -0.1],
        ("base_link_inertia", "upper_arm_link"),
    ),
    ("ur5", [2.3, -0.5, -1.0, 1.7, -1.9, 1.2], ("forearm_link", "wrist_2_link")),
    (
        "iiwa14",
        [-1.6, -0.5, -2.5, -1.2, -0.4, -2.0, 0.7],
        ("iiwa_link_5", "iiwa_link_7"),
    ),
]


@pytest.mark.parametrize("name, q, pair", HOLLOW)
def test_links_apart_in_a_hollow_are_free(name, q, pair):
    robot = URDF.load(get_robot_urdf(name))
    model = CollisionModel(robot, robot.actuated_joint_names)
    assert gap(robot, model, q, pair) > 0.01
    assert model.colliding_pairs(q) == []


def test_choosing_a_cut_keeps_only_the_best_candidate(monkeypatch):
    """Twelve clipped copies of a large mesh would not fit into memory."""
    corners = np.random.default_rng(0).random((20000, 3, 3))
    monkeypatch.setattr(collision, "_volume", lambda triangles, cell: 1.0)
    tracemalloc.start()
    try:
        collision._best_cut(corners, frozenset(), 0.1)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # About 11 times the mesh, and 30 times if every candidate is kept.
    assert peak < 15 * corners.nbytes
