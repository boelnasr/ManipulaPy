#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Collision checking for a URDF robot - ManipulaPy

:class:`CollisionModel` answers whether a joint configuration is free of
collisions with obstacles and with the robot itself, so its ``is_valid`` can be
given to :func:`~ManipulaPy.motion_planner.plan_motion`.

All lengths are in m and all angles in rad. Poses and obstacles are in the
frame of the URDF root link.

Every ``<collision>`` mesh is replaced by its convex hull, or by up to four hulls
of its parts where one hull would fill a hollow; boxes, spheres and cylinders
keep their exact shape. Visual geometry is never used, and a link without
collision geometry is not checked. Two shapes collide when their
distance is at most ``margin``. They count as free only if a plane separating
them by more than that was found, so a computation that does not converge ends
as a collision.

Only NumPy and SciPy are used, on the host in float64, whatever backend is
active.

Copyright (c) 2025 Mohamed Aboelnasr
Licensed under the GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)
"""

import copy
import itertools
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import (
    Callable,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial import ConvexHull, QhullError

from .urdf import URDF
from .urdf import types as urdf_types
from .urdf.geometry.mesh_loader import load_mesh
from .urdf.resolver import MESH_HINT

__all__ = ["Box", "CollisionModel", "ConvexMesh", "Cylinder", "Sphere"]

_TOLERANCE = 1e-9  # m: closer to the margin than this counts as collision
_MAX_ITERATIONS = 100  # of GJK; reaching it counts as collision
_BLOCK = 256  # configurations placed at once, which bounds the memory
_RIGID_TOLERANCE = 1e-6  # largest error of a rotation matrix
_CORNERS = np.array(list(itertools.product((-0.5, 0.5), repeat=3)))
# Directions and angles that turn a sphere or a cylinder into corner points.
_DIRECTIONS = np.array([d for d in itertools.product((-1, 0, 1), repeat=3) if any(d)])
_DIRECTIONS = _DIRECTIONS / np.linalg.norm(_DIRECTIONS, axis=1, keepdims=True)
_RING = np.linspace(0, 2 * np.pi, 32, endpoint=False)
# For URDF validation: a home pose overlap is reported if a ball of this
# fraction of the thinner shape's inner radius fits into both shapes.
_DEEP_OVERLAP = 0.8
_HOME_SAMPLES = 100  # a pair that overlaps in all of them is built that way
_PARTS = 4  # hulls per mesh, at most
_MIN_GAIN = 0.03  # of the one hull's volume: a smaller gain is not worth a part
_CUTS = (0.2, 0.4, 0.6, 0.8)  # cut positions, as fractions of the extent


@dataclass(frozen=True)
class Box:
    """A box obstacle.

    Attributes:
        size: (3,) full side lengths, m.
        pose: (4, 4) pose of its centre in the root link frame.
        name: Unique among obstacles and links.
    """

    size: ArrayLike
    pose: np.ndarray
    name: str


@dataclass(frozen=True)
class Sphere:
    """A sphere obstacle: radius (m), centre (3,) in the root link frame (m)."""

    radius: float
    center: ArrayLike
    name: str


@dataclass(frozen=True)
class Cylinder:
    """A cylinder obstacle around the z axis of its pose, centred on it.

    Attributes:
        radius: m.
        length: m.
        pose: (4, 4) pose of its centre in the root link frame.
        name: Unique among obstacles and links.
    """

    radius: float
    length: float
    pose: np.ndarray
    name: str


@dataclass(frozen=True)
class ConvexMesh:
    """The convex hull of points, as an obstacle.

    Attributes:
        vertices: (k, 3) points in the frame of ``pose``, m.
        pose: (4, 4) pose of that frame in the root link frame.
        name: Unique among obstacles and links.
    """

    vertices: ArrayLike
    pose: np.ndarray
    name: str


Obstacle = Union[Box, Sphere, Cylinder, ConvexMesh]


@dataclass(frozen=True)
class _Shape:
    """One convex shape, fixed in a link or, for obstacles, in the root frame."""

    owner: str  # link or obstacle name
    pose: np.ndarray  # (4, 4) in the owner's frame
    points: Optional[np.ndarray]  # (k, 3) whose hull is the shape, else cylinder
    radius: float = 0.0  # m added around the hull, for spheres
    cylinder: Tuple[float, float] = (0.0, 0.0)  # radius, half length, m
    # Hulls that together replace ``points`` in the check, see _split.
    parts: Tuple[np.ndarray, ...] = ()

    def bounding_sphere(self) -> Tuple[np.ndarray, float]:
        """Local centre and radius in metres after applying the shape pose."""
        # A rotation rounded to float32 may stretch a vertex beyond its local
        # sphere. Bound that stretch once, using the largest singular value.
        stretch = max(1.0, np.linalg.norm(self.pose[:3, :3], ord=2))
        if self.points is None:
            return np.zeros(3), math.hypot(*self.cylinder) * stretch
        center = (self.points.min(0) + self.points.max(0)) / 2
        reach = np.linalg.norm(self.points - center, axis=1).max()
        return center, float(reach * stretch) + self.radius

    def support(self, T: np.ndarray) -> Callable[[tuple], list]:
        """For the frame at ``T``: the farthest point in a given direction."""
        R, p = T[:3, :3], T[:3, 3]
        if self.points is not None:
            world = self.points @ R.T + p
            return lambda d: world[(world @ d).argmax()].tolist()
        radius, half = self.cylinder

        def cylinder(d: tuple) -> list:
            # In the cylinder's frame: a direction along the axis leaves only
            # rounding noise across it, which must not tilt the point.
            x, y, z = (d @ R).tolist()
            length = math.hypot(x, y)
            scale = radius / length if length > 0 else 0.0
            return (p + R @ (scale * x, scale * y, math.copysign(half, z))).tolist()

        return cylinder


# GJK works on tuples of floats: NumPy is slow for single 3-vectors.


def _dot(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sub(a, b) -> tuple:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b) -> tuple:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _nearest(candidates) -> tuple:
    """The (point, simplex) pair whose point is closest to the origin."""
    return min(candidates, key=lambda item: _dot(item[0], item[0]))


def _on_segment(a, b) -> tuple:
    """Closest point to the origin on a segment, and the vertices it lies on."""
    ab = _sub(b, a)
    length = _dot(ab, ab)
    t = -_dot(a, ab) / length if length > 0 else 0.0
    if t <= 0:
        return a, [a]
    if t >= 1:
        return b, [b]
    return (a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]), [a, b]


def _on_triangle(a, b, c) -> tuple:
    ab, ac = _sub(b, a), _sub(c, a)
    n = _cross(ab, ac)
    nn = _dot(n, n)
    edges = ((a, b), (b, c), (c, a))
    if nn > 1e-20 * _dot(ab, ab) * _dot(ac, ac):
        # An edge is a candidate if the origin lies on its outer side.
        edges = [(p, q) for p, q in edges if _dot(_cross(_sub(q, p), n), p) < 0]
        if not edges:
            s = _dot(a, n) / nn
            return (s * n[0], s * n[1], s * n[2]), [a, b, c]
    return _nearest(_on_segment(p, q) for p, q in edges)


def _on_tetrahedron(a, b, c, d) -> tuple:
    outside = []
    for p, q, r, other in ((a, b, c, d), (a, c, d, b), (a, d, b, c), (b, d, c, a)):
        n = _cross(_sub(q, p), _sub(r, p))
        inner = _sub(other, p)
        height = _dot(n, inner)
        flat = height * height <= 1e-20 * _dot(n, n) * _dot(inner, inner)
        if flat or -_dot(n, p) * height < 0:
            outside.append((p, q, r))
    if not outside:
        return (0.0, 0.0, 0.0), [a, b, c, d]
    return _nearest(_on_triangle(*face) for face in outside)


_ON_SIMPLEX = {2: _on_segment, 3: _on_triangle, 4: _on_tetrahedron}


def _separated(first: Callable, second: Callable, start: tuple, gap: float) -> bool:
    """Whether two convex shapes are proven to be more than ``gap`` m apart.

    GJK: ``v`` is the point closest to the origin of a simplex inside the
    difference of the shapes. ``first`` and ``second`` give their support
    points, ``start`` points from the first towards the second.
    """
    back = (-start[0], -start[1], -start[2])
    v = _sub(first(start), second(back))
    simplex = [v]
    for _ in range(_MAX_ITERATIONS):
        squared = _dot(v, v)
        distance = math.sqrt(squared)
        if distance <= gap + _TOLERANCE:
            return False
        w = _sub(first((-v[0], -v[1], -v[2])), second(v))
        # No point of the difference is nearer than the plane through w.
        if _dot(v, w) / distance > gap + _TOLERANCE:
            return True
        closer, simplex = _ON_SIMPLEX[len(simplex) + 1](*simplex, w)
        if not _dot(closer, closer) < squared:
            return False  # stuck: not proven free
        v = closer
    return False


class _CannotModel(ValueError):
    """No model is possible, although no shape of the robot is known to be broken."""


class CollisionModel:
    """Collision check of a robot against obstacles and against itself.

    Links joined by fixed joints are one body. Shapes of one body, and of two
    bodies joined by one moving joint, are not checked against each other.
    Every other pair of links, and every link with every obstacle, is checked.
    Obstacles are not checked against each other and cannot be changed later.

    Args:
        urdf: Path to a URDF file, or a loaded ``URDF``, which is not modified.
        joint_names: Joints that ``q`` sets, in its order.
        fixed_positions: Values (rad or m) of all other moving joints, except
            mimic joints, which follow their driver.
        obstacles: ``Box``, ``Sphere``, ``Cylinder`` and ``ConvexMesh`` objects.
        allowed_pairs: Pairs of link or obstacle names that may touch.
        margin: Required clearance, m. A distance of at most this collides.
        mesh_dir: Where to look for mesh files, when ``urdf`` is a path.
        strict: Require collision geometry on each moving body, counting
            shapes on its fixed attachments. Reject malformed or defaulted
            collision descriptions. Mass data is not needed for collision checks.

    Raises:
        ValueError: Bad arguments, or collision geometry that cannot be loaded.
    """

    def __init__(
        self,
        urdf: Union[URDF, str, Path],
        joint_names: Sequence[str],
        *,
        fixed_positions: Optional[Mapping[str, float]] = None,
        obstacles: Sequence[Obstacle] = (),
        allowed_pairs: Iterable[Tuple[str, str]] = (),
        margin: float = 0.0,
        mesh_dir: Optional[Union[str, Path]] = None,
        strict: bool = False,
    ) -> None:
        if not isinstance(urdf, URDF):
            # Absolute, so that the mesh paths the parser resolves are too.
            if mesh_dir is not None:
                mesh_dir = Path(mesh_dir).absolute()
            urdf = URDF.load(Path(urdf).absolute(), mesh_dir=mesh_dir)
        elif mesh_dir is not None:
            raise ValueError("mesh_dir only applies when urdf is a path")
        margin = float(margin)
        if not 0 <= margin < math.inf:
            raise ValueError(f"margin must be finite and not negative, got {margin}")
        self._margin = margin
        # A copy, so that later changes of the URDF object change no answer.
        self._chain = copy.deepcopy(urdf.kinematic_chain)
        self._roots = [link.name for link in urdf.root_links]
        self._set_joints(list(joint_names), dict(fixed_positions or {}))

        if strict:
            # _link_shapes below already reads every mesh and builds its hull.
            report = urdf.validate_physics(check_meshes=False)
            problems = report.collision_issues
            problems.extend(
                issue
                for issue in report.issues
                if issue.code in {"invalid_axis", "invalid_origin", "multiple_roots"}
            )
            if problems:
                details = " ".join(f"{i} {i.remediation}" for i in problems)
                raise ValueError(f"Incomplete or invalid collision model. {details}")

        shapes = self._link_shapes(urdf)
        if not shapes:
            raise _CannotModel("the robot has no collision geometry")
        links = [link.name for link in urdf.links]
        obstacle_shapes = []
        for obstacle in obstacles:
            shape = _obstacle_shape(obstacle)
            if shape.owner in links + [other.owner for other in obstacle_shapes]:
                raise ValueError(f"name {shape.owner!r} is used twice")
            obstacle_shapes.append(shape)
        self._set_pairs(links, shapes, obstacle_shapes, allowed_pairs)

    def _set_joints(self, names: List[str], fixed: dict) -> None:
        """Make ``values = A @ q + b`` give the value of every moving joint."""
        joints = {joint.name: joint for joint in self._chain}
        moving = [joint for joint in self._chain if joint.is_actuated]
        given = names + list(fixed)
        for name in given:
            if name not in joints:
                raise ValueError(f"unknown joint {name!r}")
            if not joints[name].is_actuated or joints[name].is_mimic:
                raise ValueError(f"joint {name!r} is fixed or mimic: it cannot be set")
            if given.count(name) > 1:
                raise ValueError(f"joint {name!r} is given twice")
        self._n = len(names)
        self._moving = [joint.name for joint in moving]
        self._A = np.zeros((len(moving), self._n))
        self._b = np.zeros(len(moving))
        for row, joint in enumerate(moving):
            if joint.joint_type.name in ("PLANAR", "FLOATING"):
                raise _CannotModel(f"joint {joint.name!r}: type is not supported")
            driver, factor, offset, seen = joint, 1.0, 0.0, set()
            while driver.is_mimic:
                mimic = driver.mimic
                offset += factor * mimic.offset
                factor *= mimic.multiplier
                seen.add(driver.name)
                driver = joints.get(mimic.joint)
                if driver is None or not driver.is_actuated or driver.name in seen:
                    raise _CannotModel(
                        f"mimic joint {joint.name!r} has no usable driver"
                    )
            if driver.name in names:
                self._A[row, names.index(driver.name)] = factor
                self._b[row] = offset
            elif driver.name in fixed:
                value = float(fixed[driver.name])
                if not math.isfinite(value):
                    raise ValueError(f"position of joint {driver.name!r} is not finite")
                self._b[row] = factor * value + offset
            else:
                raise ValueError(
                    f"joint {driver.name!r} is in neither joint_names "
                    "nor fixed_positions"
                )

    def _link_shapes(self, urdf: URDF) -> List[_Shape]:
        # One tree only: where another one stands is not known.
        reached = {urdf.root_link.name}
        for joint in self._chain:  # parents come before children
            if joint.parent in reached:
                reached.add(joint.child)
        shapes = []
        for link in urdf.links:
            if link.collisions and link.name not in reached:
                raise _CannotModel(f"link {link.name!r} is not connected to the robot")
            shapes += [_link_shape(link.name, element) for element in link.collisions]
        return shapes

    def _set_pairs(
        self,
        links: List[str],
        shapes: List[_Shape],
        obstacles: List[_Shape],
        allowed_pairs: Iterable[Tuple[str, str]],
    ) -> None:
        owners = [shape.owner for shape in obstacles]
        allowed = set()
        for pair in allowed_pairs:
            if len(pair) != 2:
                raise ValueError(f"an allowed pair needs two names, got {pair!r}")
            for name in pair:
                if name not in links and name not in owners:
                    raise ValueError(f"unknown link or obstacle {name!r} in pair")
            allowed.add(frozenset(pair))

        body = {root: root for root in self._roots}
        for joint in self._chain:  # parents come before children
            fixed = not joint.is_actuated
            body[joint.child] = body[joint.parent] if fixed else joint.child
        jointed = {
            frozenset((body[joint.parent], body[joint.child]))
            for joint in self._chain
            if joint.is_actuated
        }

        self._shapes = [
            replace(shape, points=part, parts=())
            for shape in shapes
            for part in shape.parts or (shape.points,)
        ] + obstacles
        by_owner: dict = {}
        for index, shape in enumerate(self._shapes):
            by_owner.setdefault(shape.owner, []).append(index)
        robot = [name for name in links if name in by_owner]
        self._pair_names: List[Tuple[str, str]] = []
        element_pairs = []  # (shape, shape, index into _pair_names)
        for first, second in itertools.combinations(robot + owners, 2):
            if first in owners or frozenset((first, second)) in allowed:
                continue
            if second not in owners and (
                body[first] == body[second]
                or frozenset((body[first], body[second])) in jointed
            ):
                continue
            element_pairs += [
                (i, j, len(self._pair_names))
                for i, j in itertools.product(by_owner[first], by_owner[second])
            ]
            self._pair_names.append((first, second))

        self._pairs = np.array(element_pairs, dtype=int).reshape(-1, 3)
        # Frame 0 is the root frame, for obstacles.
        frames = [None] + robot
        self._frames = frames
        self._frame_of = np.array(
            [0 if s.owner in owners else frames.index(s.owner) for s in self._shapes]
        )
        self._local = np.stack([shape.pose for shape in self._shapes])
        spheres = [shape.bounding_sphere() for shape in self._shapes]
        self._centers = np.array([center for center, _ in spheres])
        self._radii = np.array([radius for _, radius in spheres])

    def is_valid(self, q: np.ndarray) -> bool:
        """Whether the robot at ``q`` keeps more than ``margin`` of clearance.

        Args:
            q: (n,) joint values in the order of ``joint_names``, rad or m.

        Raises:
            ValueError: Wrong shape, or a value that is not finite.
        """
        return next(self._collisions(q), None) is None

    def colliding_pairs(self, q: np.ndarray) -> List[Tuple[str, str]]:
        """All pairs of link or obstacle names that collide at ``q``.

        See :meth:`is_valid` for ``q``. Use it to see why a pose is blocked.
        """
        return [self._pair_names[index] for index in self._collisions(q)]

    def _link_frames(self, q: np.ndarray) -> dict:
        """Pose of every link in the root link frame at ``q``, (n,) or (N, n).

        A pose is (4, 4), or (N, 4, 4) for a link that the N configurations move.
        """
        values = dict(zip(self._moving, (q @ self._A.T + self._b).T))
        links = {root: np.eye(4) for root in self._roots}
        for joint in self._chain:  # our own FK: URDF.link_fk stores q
            if q.ndim == 2 and joint.is_actuated:
                pose = joint.get_child_poses_batch(values[joint.name])
            else:
                pose = joint.get_child_pose(values.get(joint.name))
            links[joint.child] = links[joint.parent] @ pose
        return links

    def _place(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The shapes at ``q``, and which pairs their bounding spheres leave.

        For q (..., n): poses (..., shapes, 4, 4), sphere centres
        (..., shapes, 3) and a (..., pairs) mask of the pairs for GJK.
        """
        links = self._link_frames(q)
        frames = [np.eye(4)] + [links[name] for name in self._frames[1:]]
        if q.ndim == 2:  # not for one q: it would slow down every single check
            frames = [np.broadcast_to(T, (len(q), 4, 4)) for T in frames]
        frames = np.stack(frames, axis=-3)
        world = frames[..., self._frame_of, :, :] @ self._local
        centers = np.einsum("...nij,nj->...ni", world[..., :3, :3], self._centers)
        centers += world[..., :3, 3]
        first, second = self._pairs[:, 0], self._pairs[:, 1]
        apart = np.linalg.norm(
            centers[..., first, :] - centers[..., second, :], axis=-1
        )
        reach = self._radii[first] + self._radii[second] + self._margin + _TOLERANCE
        # "not apart > reach" keeps a NaN distance for GJK to block.
        return world, centers, ~(apart > reach)

    def _narrow(
        self, world: np.ndarray, centers: np.ndarray, near: np.ndarray
    ) -> Iterator[int]:
        """The exact check of one configuration's remaining pairs, see _place."""
        supports: dict = {}
        found = set()
        for i, j, pair in self._pairs[near].tolist():
            if pair in found:
                continue
            for index in (i, j):
                if index not in supports:
                    supports[index] = self._shapes[index].support(world[index])
            gap = self._margin + self._shapes[i].radius + self._shapes[j].radius
            start = tuple((centers[j] - centers[i]).tolist())
            if not _separated(supports[i], supports[j], start, gap):
                found.add(pair)
                yield pair

    def _checked(self, q: np.ndarray) -> np.ndarray:
        """``q`` as float64, if it is one configuration of finite values."""
        q = np.asarray(q, dtype=np.float64)
        if q.shape != (self._n,) or not np.isfinite(q).all():
            raise ValueError(f"q must be {self._n} finite values, got {q}")
        return q

    def _collisions(self, q: np.ndarray) -> Iterator[int]:
        """Indices of the colliding pairs, each once, found one at a time."""
        yield from self._narrow(*self._place(self._checked(q)))

    def _blocked(self, configurations: np.ndarray) -> np.ndarray:
        """``not is_valid(q)`` for each row of the (N, n) ``configurations``.

        Raises:
            ValueError: As ``is_valid``, for the first row that it would reject.
        """
        q = np.asarray(configurations)
        if q.ndim != 2 or q.shape[1] != self._n:
            raise ValueError(f"q must be (N, {self._n}) values, got shape {q.shape}")
        finite = np.isfinite(q).all(axis=1)
        if not finite.all():
            self._checked(q[np.argmin(finite)])
        blocked = np.zeros(len(q), dtype=bool)
        for start in range(0, len(q), _BLOCK):
            block = q[start : start + _BLOCK].astype(np.float64, copy=False)
            world, centers, near = self._place(block)
            for row in np.flatnonzero(near.any(axis=1)):
                pairs = self._narrow(world[row], centers[row], near[row])
                blocked[start + row] = next(pairs, None) is not None
        return blocked


class _LoadedModel(CollisionModel):
    """A ``CollisionModel`` of link shapes that are loaded already."""

    def __init__(
        self, urdf: URDF, joint_names: List[str], shapes: List[_Shape]
    ) -> None:
        self._loaded = shapes
        super().__init__(urdf, joint_names)

    def _link_shapes(self, urdf: URDF) -> List[_Shape]:
        return self._loaded


def _solid(shape: _Shape) -> np.ndarray:
    """(k, 3) corner points of a shape in its owner's frame, m."""
    if shape.points is None:
        radius, half = shape.cylinder
        ring = np.stack([radius * np.cos(_RING), radius * np.sin(_RING)], axis=1)
        points = np.vstack([np.c_[ring, np.full(len(ring), z)] for z in (-half, half)])
    elif shape.radius:
        points = shape.points + shape.radius * _DIRECTIONS
    else:
        points = shape.points
    return points @ shape.pose[:3, :3].T + shape.pose[:3, 3]


def _inner_radius(*hulls: ConvexHull) -> float:
    """Radius of the largest ball that lies inside every one of the hulls, m."""
    from scipy.optimize import linprog  # slow to import, and only used here

    planes = np.vstack([hull.equations for hull in hulls])
    result = linprog(
        [0, 0, 0, -1],  # maximise the radius
        A_ub=np.c_[planes[:, :3], np.ones(len(planes))],
        b_ub=-planes[:, 3],
        bounds=[(None, None)] * 4,
    )
    return float(result.x[3]) if result.success else 0.0


def _blocked_home_pairs(
    urdf: URDF, shapes: List[_Shape]
) -> List[Tuple[str, str, float]]:
    """Link pairs that overlap deeply at home but not in every configuration.

    Home sets each joint to 0, or to the limit nearest to it. Hulls cover the
    hollows of a part, so shallow overlaps are common on sound robots and are
    left out.

    Returns:
        (link, link, radius in m of the largest ball inside both) per pair.

    Raises:
        ValueError: The robot has a joint that CollisionModel does not support,
            or no configuration satisfies all joint limits.
        QhullError: A shape is too flat or too small for a hull.
    """
    joints = [j for j in urdf.kinematic_chain if j.is_actuated and not j.is_mimic]
    model = _LoadedModel(urdf, [j.name for j in joints], shapes)
    low, high = np.full(len(joints), -np.pi), np.full(len(joints), np.pi)
    limits = {
        j.name: (j.limit.lower, j.limit.upper)
        for j in urdf.kinematic_chain
        if j.joint_type.name != "CONTINUOUS" and j.limit is not None
    }
    for k, joint in enumerate(joints):
        lower, upper = limits.get(joint.name, (0, 0))
        if 0 < upper - lower < math.inf:
            low[k], high[k] = lower, upper
    # A mimic joint's limits also bound the joint that it follows.
    for name, factors, offset in zip(model._moving, model._A, model._b):
        lower, upper = limits.get(name, (0, 0))
        if 0 < upper - lower < math.inf and factors.any():
            k = int(np.flatnonzero(factors)[0])
            ends = sorted(
                ((lower - offset) / factors[k], (upper - offset) / factors[k])
            )
            low[k], high[k] = max(low[k], ends[0]), min(high[k], ends[1])
    if np.any(low > high):
        raise ValueError("no configuration satisfies all joint limits")
    home = np.clip(0.0, low, high)
    frames = model._link_frames(home)

    def hull(shape: _Shape) -> ConvexHull:
        T = frames[shape.owner]
        return ConvexHull(_solid(shape) @ T[:3, :3].T + T[:3, 3])

    deep = {}  # index into _pair_names -> radius, m
    for index in model._collisions(home):
        first, second = model._pair_names[index]
        for a, b in itertools.product(
            [hull(s) for s in shapes if s.owner == first],
            [hull(s) for s in shapes if s.owner == second],
        ):
            radius = _inner_radius(a, b)
            if radius >= _DEEP_OVERLAP * min(_inner_radius(a), _inner_radius(b)):
                deep[index] = max(radius, deep.get(index, 0.0))

    # Sample only those pairs, until each has been seen apart.
    always = set(deep)
    model._pairs = model._pairs[np.isin(model._pairs[:, 2], list(always))]
    rng = np.random.default_rng(0)
    for q in rng.uniform(low, high, (_HOME_SAMPLES, len(joints))):
        if not always:
            break
        always &= set(model._collisions(q))
    return [(*model._pair_names[i], deep[i]) for i in sorted(deep) if i not in always]


def _positive(value: ArrayLike, shape: tuple, what: str) -> np.ndarray:
    array = np.array(value, dtype=np.float64)
    if array.shape != shape or not np.all((array > 0) & (array < np.inf)):
        raise ValueError(f"{what} must be positive and finite, got {value}")
    return array


def _rigid(pose: ArrayLike, what: str) -> np.ndarray:
    T = np.array(pose, dtype=np.float64)
    if not (
        T.shape == (4, 4)
        and np.isfinite(T).all()
        and np.array_equal(T[3], [0, 0, 0, 1])
        and np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=_RIGID_TOLERANCE)
        and np.linalg.det(T[:3, :3]) > 0
    ):
        raise ValueError(f"{what}: pose is not a 4x4 rigid transform")
    return T


def _hull(points: ArrayLike, what: str) -> np.ndarray:
    """The corners of the convex hull of (k, 3) points."""
    points = np.array(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4:
        raise ValueError(f"{what}: needs at least 4 points of 3 values")
    if not np.isfinite(points).all():
        raise ValueError(f"{what}: has values that are not finite")
    try:
        return points[ConvexHull(points).vertices]
    except QhullError as error:
        raise ValueError(f"{what}: is flat, it has no 3-D hull") from error


def _clip(triangles: np.ndarray, height: np.ndarray) -> np.ndarray:
    """The pieces of (n, 3, 3) triangles where ``height`` (n, 3) is not negative."""
    keep = (height >= 0).all(axis=1)
    cut = ~keep & (height > 0).any(axis=1)
    inside = height[cut] >= 0
    one = inside.sum(axis=1) == 1
    # Start each cut triangle at the corner that is alone on its side.
    first = (inside == one[:, None]).argmax(axis=1)
    order = (first[:, None] + np.arange(3)) % 3
    corners = np.take_along_axis(triangles[cut], order[:, :, None], axis=1)
    a, b, c = corners.transpose(1, 0, 2)
    ha, hb, hc = np.take_along_axis(height[cut], order, axis=1).T
    p = a + (b - a) * (ha / (ha - hb))[:, None]
    q = a + (c - a) * (ha / (ha - hc))[:, None]
    return np.concatenate(
        [
            triangles[keep],
            np.stack([a, p, q], axis=1)[one],
            np.stack([p, b, c], axis=1)[~one],
            np.stack([p, c, q], axis=1)[~one],
        ]
    )


def _volume(triangles: np.ndarray, cell: float) -> float:
    """Hull volume of the corners, one per grid cell: enough to compare cuts."""
    points = triangles.reshape(-1, 3)
    keys = ((points - points.min(axis=0)) / cell).astype(np.int64) @ (1, 1000, 1000000)
    try:
        return ConvexHull(points[np.unique(keys, return_index=True)[1]]).volume
    except QhullError:
        return math.inf  # flat: such a cut is never taken


def _best_cut(triangles: np.ndarray, axes: frozenset, cell: float) -> tuple:
    """(summed volume, axis, sides, volumes) of the best cut by an axis plane."""
    low, high = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
    best: tuple = (math.inf,)
    # Never all three axes in one line of descent: a corner where three cuts
    # meet can lie inside the solid, outside every hull of the surface pieces.
    for axis in axes if len(axes) == 2 else range(3):
        for fraction in _CUTS:
            at = low[axis] + fraction * (high[axis] - low[axis])
            height = triangles[:, :, axis] - at
            sides = [_clip(triangles, height), _clip(triangles, -height)]
            volumes = [_volume(side, cell) for side in sides]
            # Keep one candidate only: each holds a copy of the mesh.
            if len(best) == 1 or sum(volumes) < best[0]:
                best = (sum(volumes), axis, sides, volumes)
    return best


def _split(
    vertices: np.ndarray, faces: np.ndarray, whole: np.ndarray
) -> Tuple[np.ndarray, ...]:
    """Corners of hulls that together cover the mesh more tightly than ``whole``.

    Each point of each triangle, and the inside of a closed mesh, lies in one of
    them. Empty if one hull is as good, or the faces cannot be trusted to be the
    surface: the loader may misread indices, which then miss some vertices.
    """
    if faces.ndim != 2 or faces.shape[1] != 3:
        return ()
    if not np.array_equal(np.unique(faces), np.arange(len(vertices))):
        return ()
    triangles = vertices[faces]
    volume = ConvexHull(whole).volume
    # The parts hold the solid, so a mesh that nearly fills its hull gains nothing.
    solid = abs(np.linalg.det(triangles - vertices[0]).sum()) / 6
    if solid >= (1 - _MIN_GAIN) * volume:
        return ()
    cell = np.ptp(whole, axis=0).max() / 32
    parts = [[triangles, _volume(triangles, cell), frozenset(), None]]
    while len(parts) < _PARTS:
        for part in parts:
            part[3] = part[3] or _best_cut(part[0], part[2], cell)
        gains = [part[1] - part[3][0] for part in parts]
        best = int(np.argmax(gains))
        if not gains[best] >= _MIN_GAIN * volume:
            break
        _, _, axes, (_, axis, sides, volumes) = parts.pop(best)
        parts += [[side, v, axes | {axis}, None] for side, v in zip(sides, volumes)]
    if len(parts) == 1:
        return ()
    try:
        points = [part[0].reshape(-1, 3) for part in parts]
        return tuple(p[ConvexHull(p).vertices] for p in points)
    except QhullError:
        return ()


def _mesh_points(
    mesh: urdf_types.Mesh, what: str
) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
    """Corners of the mesh's hull, and of the tighter parts if there are any."""
    path = Path(mesh.filename)
    what = f"{what}, mesh {mesh.filename!r}"
    if mesh.filename.startswith("package://"):
        raise _CannotModel(
            f"{what}: unresolved package path; give URDF.load, or CollisionModel "
            f"with a URDF path, the mesh_dir that holds the package. {MESH_HINT}"
        )
    # The parser leaves a name it cannot find as it is; never read it from the CWD.
    if mesh.filename and not path.is_absolute():
        raise _CannotModel(
            f"{what}: relative path: not found from the URDF folder, leaves it "
            f"with '..', or the URDF was loaded with a relative mesh_dir. {MESH_HINT}"
        )
    if not mesh.filename or not path.is_file():
        raise _CannotModel(f"{what}: file not found. {MESH_HINT}")
    if path.suffix.lower() == ".stl":
        # load_mesh returns part of a cut-off ASCII file without complaint.
        data = path.read_bytes()
        if data.lstrip().lower().startswith(b"solid") and b"facet normal" in data:
            # The last line: an earlier solid of the file may have ended.
            last = data.rstrip().splitlines()[-1].lstrip().lower()
            if not last.startswith(b"endsolid"):
                raise ValueError(f"{what}: file is truncated")
    loaded = load_mesh(mesh.filename, mesh.scale)
    if loaded is None:
        hint = ""
        if path.suffix.lower() not in (".stl", ".obj"):
            try:
                import trimesh  # noqa: F401

                if path.suffix.lower() in (".dae", ".collada"):
                    import collada  # noqa: F401
            except ImportError:
                hint = "; this format needs trimesh"
                if path.suffix.lower() in (".dae", ".collada"):
                    hint += " and pycollada"
        error = _CannotModel if hint else ValueError  # a loader is missing, or data
        raise error(f"{what}: unreadable, truncated or empty{hint}")
    whole = _hull(loaded.vertices, what)
    return whole, _split(loaded.vertices, loaded.faces, whole)


def _link_shape(link: str, element: urdf_types.Collision) -> _Shape:
    what = f"link {link!r}"
    pose = _rigid(element.origin.matrix, what)
    geometry = element.geometry
    if isinstance(geometry, urdf_types.Mesh):
        points, parts = _mesh_points(geometry, what)
        return _Shape(link, pose, points, parts=parts)
    if isinstance(geometry, urdf_types.Box):
        return _Shape(
            link, pose, _CORNERS * _positive(geometry.size, (3,), f"{what}: size")
        )
    if isinstance(geometry, urdf_types.Sphere):
        radius = float(_positive(geometry.radius, (), f"{what}: radius"))
        return _Shape(link, pose, np.zeros((1, 3)), radius=radius)
    if isinstance(geometry, urdf_types.Cylinder):
        radius = float(_positive(geometry.radius, (), f"{what}: radius"))
        half = float(_positive(geometry.length, (), f"{what}: length")) / 2
        return _Shape(link, pose, None, cylinder=(radius, half))
    raise ValueError(f"{what}: <collision> without a supported <geometry>")


def _obstacle_shape(obstacle: Obstacle) -> _Shape:
    if not isinstance(obstacle, (Box, Sphere, Cylinder, ConvexMesh)):
        raise ValueError(f"not an obstacle: {obstacle!r}")
    name = obstacle.name
    what = f"obstacle {name!r}"
    if isinstance(obstacle, Sphere):
        center = np.array(obstacle.center, dtype=np.float64)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError(f"{what}: center must be 3 finite values")
        radius = float(_positive(obstacle.radius, (), f"{what}: radius"))
        return _Shape(name, np.eye(4), center[None], radius=radius)
    pose = _rigid(obstacle.pose, what)
    if isinstance(obstacle, Box):
        return _Shape(
            name, pose, _CORNERS * _positive(obstacle.size, (3,), f"{what}: size")
        )
    if isinstance(obstacle, Cylinder):
        radius = float(_positive(obstacle.radius, (), f"{what}: radius"))
        half = float(_positive(obstacle.length, (), f"{what}: length")) / 2
        return _Shape(name, pose, None, cylinder=(radius, half))
    return _Shape(name, pose, _hull(obstacle.vertices, what))
