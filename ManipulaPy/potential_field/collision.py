#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Host-side collision checking for potential-field planning."""

import copy
import itertools
import logging
from pathlib import Path
from typing import Any, Dict

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import ConvexHull

from ..backend import get_backend
from ..collision import _BLOCK, CollisionModel, _CannotModel
from ..urdf import URDF
from ..urdf.core import URDF as _NativeURDF
from .adjacency import build_link_adjacency

_logger = logging.getLogger("ManipulaPy.potential_field.fields")


def _to_host_numpy(backend: Any, value: Any) -> NDArray[Any]:
    """Materialize backend-native values without round-tripping host arrays."""
    if backend.is_backend_array(value):
        value = backend.to_numpy(value)
    return np.asarray(value)


class _UnusableCollisionMesh(ValueError):
    """Broken collision data that would make the check silently wrong."""


class _MissingCollisionGeometry(ValueError):
    """Collision geometry that is absent or cannot be loaded."""


_SAMPLES = 200  # configurations in which an allowed pair has to overlap


def _build_model(robot: Any, urdf: Any, urdf_path: str) -> CollisionModel:
    """CollisionModel of ``urdf``, with ``q`` in ``robot``'s actuated joint order.

    Link pairs that overlap in every sampled configuration overlap by design and
    are allowed. One pose is not enough: a pair may also collide there by chance.
    """
    names = robot.actuated_joint_names
    limits = np.array(robot.joint_limits, dtype=float).reshape(-1, 2)
    # One turn (or +-pi m) for a joint without finite limits.
    limits[~np.isfinite(limits).all(axis=1)] = (-np.pi, np.pi)
    try:
        model = CollisionModel(urdf, names)
        always = set(model.colliding_pairs(limits.mean(axis=1)))
        rng = np.random.default_rng(0)  # the same answer for every checker
        for _ in range(_SAMPLES):
            if not always:
                return model
            always &= set(model.colliding_pairs(rng.uniform(*limits.T)))
        if not always:
            return model
        _logger.info(
            "%s: link pairs not checked, they overlap in every sampled "
            "configuration: %s",
            urdf_path,
            sorted(always),
        )
        return CollisionModel(urdf, names, allowed_pairs=always)
    except _CannotModel as error:
        raise _MissingCollisionGeometry(
            f"{urdf_path}: cannot check for collisions: {error}. If mesh files are "
            "missing, use a repository clone, or "
            "ManipulaPy.collision.CollisionModel with mesh_dir; DAE meshes also "
            "need trimesh and pycollada."
        ) from error
    except ValueError as error:
        # The data is there and broken: the planner must not carry on.
        raise _UnusableCollisionMesh(f"{urdf_path}: {error}") from error


def _pybullet_file(urdf_path: str) -> str:
    """The file that the PyBullet parser loads for ``urdf_path``."""
    import pybullet_data

    from ..urdf._pybullet import find_file

    return str(find_file(urdf_path, pybullet_data.getDataPath()) or urdf_path)


class CollisionChecker:
    """
    Self-collision checker for a URDF robot.

    A URDF file is checked with :class:`ManipulaPy.collision.CollisionModel`:
    convex hulls of the ``<collision>`` meshes, exact primitives, visual
    geometry never. Link pairs that overlap in every one of 200 configurations
    within the joint limits, such as gripper finger linkages, overlap by design
    and are not checked. Use ``CollisionModel(allowed_pairs=...)`` to choose the
    pairs yourself.

    Supports multiple URDF parser backends:
        - "builtin": Native ManipulaPy parser (NumPy 2.0 compatible, default)
        - "pybullet": PyBullet-based parser (requires pybullet)
    """

    def __init__(
        self, urdf_path: str, backend: str = "builtin", load_meshes: bool = True
    ) -> None:
        """
        Initializes a CollisionChecker object.

        Args:
            urdf_path (str): The path to the URDF file.
            backend (str): Parser backend - "builtin" (default) or "pybullet"
            load_meshes (bool): Whether ``self.robot`` loads mesh data (default:
                True). The collision check reads the collision meshes either way.

        Raises:
            ValueError: If there is no collision geometry, or it cannot be loaded.
        """
        if backend == "builtin":
            # Absolute, so that the mesh paths the parser resolves are too.
            urdf_path = str(Path(urdf_path).absolute())
        self.robot = URDF.load(urdf_path, backend=backend, load_meshes=load_meshes)
        # ACM derived from URDF topology to avoid adjacent-link false positives
        self._acm = build_link_adjacency(self.robot, exclude_grandparents=True)
        self._visual_fallback_warned = set()
        # Only a URDF object that is not the native class (a stand-in) has no file
        # to build a model from; it is checked through its convex hulls.
        if isinstance(self.robot, _NativeURDF):
            # The PyBullet parser keeps no collision geometry: read the file.
            source = self.robot if backend == "builtin" else _pybullet_file(urdf_path)
            self._model = _build_model(self.robot, source, urdf_path)
            self.convex_hulls = {}
        else:
            self._model = None
            self.convex_hulls = self._create_convex_hulls()

    def _hold_grippers(self, screw_axes: Any) -> bool:
        """Check the arm alone from now on, with its grippers closed and open.

        This needs ``screw_axes`` (6, n), in the base frame, to be those of the
        URDF's default chain, and every other actuated joint to work a
        gripper (see ``URDF.end_effector_link``). Then ``check_collision``
        takes the n arm values, and a pose collides if it does with the
        grippers at either end of their range. Positions between the ends are
        not checked, nor are links that only one gripper moves against each other.

        Returns:
            Whether that is so. If not, nothing changes.
        """
        robot = self.robot
        if self._model is None or screw_axes is None:
            return False
        try:
            tip = robot._default_end_effector(warn=False).name
            arm = robot._actuated_chain(tip)
            own = robot.extract_screw_axes(tip)["S_list"]
        except ValueError:
            return False
        # The axes tell which arm it is. Its limits do not: users narrow them.
        screw_axes = _to_host_numpy(get_backend(), screw_axes)
        if own.shape != screw_axes.shape or not np.allclose(
            own, screw_axes, rtol=0, atol=1e-5
        ):
            return False
        names = robot.actuated_joint_names
        columns = [names.index(joint.name) for joint in arm]
        left_out = [i for i in range(len(names)) if i not in columns]
        grippers = robot._grippers()
        works = set().union(*grippers.values())
        if not left_out or any(names[i] not in works for i in left_out):
            return False

        joints = robot.actuated_joints
        ends = []
        for i in left_out:
            low, high = robot._joint_limit(joints[i])
            # A mimic joint's limits also bound the joint that it follows.
            for joint in robot.kinematic_chain:
                driver, factor, offset = robot._driver(joint)
                limit = joint.limit
                if (
                    joint.is_mimic
                    and driver == names[i]
                    and factor != 0
                    and joint.joint_type.name != "CONTINUOUS"
                    and limit is not None
                    and limit.lower < limit.upper  # else: no limits given
                ):
                    span = np.array([limit.lower, limit.upper])
                    first, last = sorted((span - offset) / factor)
                    low, high = max(low, first), min(high, last)
            if not low <= high:
                return False
            ends.append((low, high))
        states = np.zeros((2 ** len(left_out), len(names)))
        states[:, left_out] = list(itertools.product(*ends))

        # Links that stay put relative to each other while only a gripper moves
        # are no matter of the arm's pose. Closed fingers touch, for one.
        parents = {j.child: j for j in robot.joints}
        groups = []
        for base, own in grippers.items():
            others = grippers.keys() - {base}
            while base in parents and not parents[base].is_actuated:
                base = parents[base].parent
            group = {base}
            for joint in robot.kinematic_chain:  # parents come before children
                if joint.parent in group and (
                    joint.name in own
                    if joint.is_actuated
                    else joint.child not in others
                ):
                    group.add(joint.child)
            groups.append(group)
        model = copy.copy(self._model)
        checked = [
            not any(set(pair) <= group for group in groups)
            for pair in model._pair_names
        ]
        model._pairs = model._pairs[np.array(checked, dtype=bool)[model._pairs[:, 2]]]
        self._held = (model, states, columns)
        return True

    def _warn_visual_fallback_once(self, link_name: str) -> None:
        """Log one visual-geometry fallback warning per link."""
        if link_name not in self._visual_fallback_warned:
            self._visual_fallback_warned.add(link_name)
            _logger.warning(
                "Link %r has no collision geometry; falling back to visual geometry "
                "for collision checking — results may be inaccurate.",
                link_name,
            )

    def _create_convex_hulls(self) -> Dict[str, ConvexHull]:
        """
        Creates a dictionary of convex hulls for each link, preferring collision
        geometry and falling back to visual geometry with a one-shot warning.

        Returns:
            dict: A dictionary where the keys are the names of the robot links
                  and the values are the corresponding convex hulls.

        Raises:
            ValueError: If a link's mesh vertices are not a finite (N, 3) array.
        """
        backend = get_backend()
        convex_hulls = {}
        for link in self.robot.links:
            # Prefer collision geometry; fall back to visuals with a warning
            sources = link.collisions if link.collisions else None
            if sources is None and link.visuals:
                self._warn_visual_fallback_once(link.name)
                sources = link.visuals
            if not sources:
                continue

            # Aggregate vertices from EVERY geometry element on the link, so a
            # link with multiple collision meshes is enclosed by a single hull
            # spanning all of them. (Previously the loop overwrote the entry on
            # each iteration, keeping only the last mesh and silently dropping
            # the rest — which could miss self-collisions.)
            link_vertices = []
            for geom_element in sources:
                if geom_element.geometry is None:
                    continue
                geom = geom_element.geometry

                vertices = None
                if hasattr(geom, "mesh_data") and geom.mesh_data is not None:
                    vertices = geom.mesh_data.vertices
                elif hasattr(geom, "mesh") and geom.mesh is not None:
                    mesh = geom.mesh
                    if hasattr(mesh, "vertices"):
                        vertices = mesh.vertices

                if vertices is None:
                    continue
                # Mesh data feeds host-only NumPy/SciPy geometry operations.
                vertices = np.asarray(_to_host_numpy(backend, vertices), dtype=float)
                # A hull from the wrong columns, or no hull at all, would make
                # check_collision() silently wrong.
                if vertices.ndim != 2 or vertices.shape[1] != 3:
                    raise _UnusableCollisionMesh(
                        f"link {link.name!r}: collision vertices must have shape "
                        f"(N, 3), got {vertices.shape}"
                    )
                if len(vertices) < 1:
                    continue

                # Transform vertices into the link frame via the element's
                # <origin> so meshes with different offsets are combined in the
                # correct relative positions (not all stacked at the link frame).
                origin = getattr(geom_element, "origin", None)
                T = getattr(origin, "matrix", None) if origin is not None else None
                if T is not None:
                    T = _to_host_numpy(backend, T)
                if isinstance(T, np.ndarray) and T.shape == (4, 4):
                    vertices = vertices @ T[:3, :3].T + T[:3, 3]

                # Checked after the transform, so a bad <origin> is caught too.
                if not np.isfinite(vertices).all():
                    raise _UnusableCollisionMesh(
                        f"link {link.name!r}: collision vertices are not finite"
                    )

                link_vertices.append(vertices)

            if not link_vertices:
                continue

            all_vertices = np.vstack(link_vertices)
            if len(all_vertices) < 4:
                continue  # need >= 4 points for a 3-D convex hull
            try:
                convex_hulls[link.name] = ConvexHull(all_vertices)
            except Exception as exc:
                _logger.warning(
                    "Skipping convex hull for link %r (%d vertices): %s",
                    link.name,
                    len(all_vertices),
                    exc,
                )

        if not convex_hulls:
            _logger.warning(
                "No collision shapes could be loaded; "
                "check_collision() will always return False. "
                "Use ManipulaPy.collision.CollisionModel instead."
            )

        return convex_hulls

    def _transform_convex_hull(
        self, convex_hull: ConvexHull, transform: NDArray[np.float64]
    ) -> ConvexHull:
        """Apply a 4x4 transform to a ConvexHull and return a NEW ConvexHull.

        Retained for backwards compatibility with existing tests
        (test_potential_field_coverage.py, test_potential_field_extended.py)
        that call this method directly. Internal callers in check_collision
        transform cached vertices directly via matrix multiply and skip the
        ConvexHull rebuild — prefer that path for new code.
        """
        backend = get_backend()
        # SciPy ConvexHull is host-only: materialize the transform explicitly.
        transform = _to_host_numpy(backend, transform)
        transformed_points = transform[:3, :3] @ convex_hull.points.T + transform[
            :3, 3
        ].reshape(-1, 1)
        return ConvexHull(transformed_points.T)

    def check_collision(self, thetalist: Any) -> bool:
        """
        Check for self-collision at a given joint configuration.

        Args:
            thetalist: Joint configuration (array or dict). The checker of a
                planner for an arm with a gripper takes an array of the arm
                joints only and checks the gripper closed and open.

        Returns:
            bool: True if collision detected, False otherwise
        """
        backend = get_backend()
        # URDF FK is host-only for array configurations; named dicts are part
        # of its public API and must pass through unchanged.
        configuration = (
            thetalist
            if isinstance(thetalist, dict)
            else _to_host_numpy(backend, thetalist)
        )
        if getattr(self, "_held", None) is not None:  # set by _hold_grippers
            model, states, columns = self._held
            if isinstance(configuration, dict):
                self.robot.update_cfg(configuration)
                return not model.is_valid(self.robot.cfg)
            if configuration.shape != (len(columns),):
                raise ValueError(
                    f"expected {len(columns)} arm values, got {configuration.shape}"
                )
            states = states.copy()
            states[:, columns] = configuration
            return not all(model.is_valid(state) for state in states)
        if getattr(self, "_model", None) is not None:
            # As link_fk does: joints a dict omits keep their last value.
            self.robot.update_cfg(configuration)
            return not self._model.is_valid(self.robot.cfg)
        fk_results = self.robot.link_fk(cfg=configuration, use_names=True)

        hull_names = [n for n in self.convex_hulls if n in fk_results]
        for name_a, name_b in itertools.combinations(hull_names, 2):
            # Skip adjacent-link pairs — they always overlap at joints
            if frozenset({name_a, name_b}) in self._acm:
                continue

            # NumPy/SciPy collision geometry is an explicit host boundary.
            T_a = _to_host_numpy(backend, fk_results[name_a])
            T_b = _to_host_numpy(backend, fk_results[name_b])
            pts_a = (T_a[:3, :3] @ self.convex_hulls[name_a].points.T + T_a[:3, 3:4]).T
            pts_b = (T_b[:3, :3] @ self.convex_hulls[name_b].points.T + T_b[:3, 3:4]).T
            if self._points_intersect(pts_a, pts_b):
                return True
        return False

    def _colliding(self, configurations: Any) -> NDArray[np.bool_]:
        """``check_collision`` of each row of ``configurations`` (N, n), at once.

        ``self.robot`` is left as that loop over the rows would leave it.
        """
        configurations = _to_host_numpy(get_backend(), configurations)
        held = getattr(self, "_held", None)
        model = held[0] if held else getattr(self, "_model", None)
        size = 0
        if model is not None:
            size = len(held[2]) if held else self.robot.num_actuated_joints
        # The loop also raises what the check raises, at the sample that does.
        if (
            model is None
            or configurations.ndim != 2
            or configurations.shape[1] != size
            or not np.isfinite(configurations).all()
        ):
            return np.array(
                [self.check_collision(q) for q in configurations], dtype=bool
            )
        if held is None:
            blocked = model._blocked(configurations)
            if len(configurations):
                self.robot.update_cfg(configurations[-1])
            return blocked
        _, states, columns = held
        blocked = np.zeros(len(configurations), dtype=bool)
        for start in range(0, len(configurations), _BLOCK):
            rows = np.arange(start, min(start + _BLOCK, len(configurations)))
            # As all() does there: a blocked pose needs no further state.
            for state in states:
                full = np.tile(state, (len(rows), 1))
                full[:, columns] = configurations[rows]
                hits = model._blocked(full)
                blocked[rows[hits]] = True
                rows = rows[~hits]
        return blocked

    def _points_intersect(
        self, pts_a: NDArray[np.float64], pts_b: NDArray[np.float64]
    ) -> bool:
        """
        Check if two point clouds' bounding boxes intersect.

        This is a simplified check — for production use, consider a proper
        collision detection library like fcl or trimesh.

        Args:
            pts_a: (N, 3) array of points
            pts_b: (M, 3) array of points

        Returns:
            bool: True if bounding boxes overlap
        """
        backend = get_backend()
        # Bounding-box checks are NumPy host operations for direct callers too.
        pts_a = _to_host_numpy(backend, pts_a)
        pts_b = _to_host_numpy(backend, pts_b)
        min_a = np.min(pts_a, axis=0)
        max_a = np.max(pts_a, axis=0)
        min_b = np.min(pts_b, axis=0)
        max_b = np.max(pts_b, axis=0)
        return bool(np.all(max_a >= min_b) and np.all(max_b >= min_a))

    def _hulls_intersect(self, hull1: ConvexHull, hull2: ConvexHull) -> bool:
        """
        Check if two convex hulls intersect.

        Thin wrapper around _points_intersect for backwards compatibility
        with external callers that pass ConvexHull objects.

        Args:
            hull1: First ConvexHull
            hull2: Second ConvexHull

        Returns:
            bool: True if hulls potentially intersect
        """
        return self._points_intersect(hull1.points, hull2.points)


_CHECK_COLLISION = CollisionChecker.check_collision


def _checks_together(checker: Any) -> bool:
    """Whether ``checker._colliding`` gives the answers of its check_collision.

    Not for a subclass, a stand-in or a replaced method: those are asked one
    sample at a time. So is a checker without a model, which gains nothing.
    """
    return (
        type(checker) is CollisionChecker
        and checker.check_collision == _CHECK_COLLISION.__get__(checker)
        and getattr(checker, "_model", None) is not None
    )
