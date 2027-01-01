#!/usr/bin/env python3

"""
Extended tests for potential_field module — fills coverage gaps.

Covers: CollisionChecker with mock URDF, _transform_convex_hull,
check_collision, _hulls_intersect, and _create_convex_hulls branches.

Copyright (c) 2025 Mohamed Aboelnasr
Licensed under the GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, PropertyMock, patch

import numpy as np
from scipy.spatial import ConvexHull

from ManipulaPy.potential_field import PotentialField

_CHECKER_LOGGER = "ManipulaPy.potential_field.fields"


class TestPotentialFieldExtended(unittest.TestCase):
    """Additional coverage for PotentialField gradient and edge cases."""

    def test_repulsive_outside_influence(self) -> None:
        """Obstacle outside influence distance → 0 repulsive potential."""
        pf = PotentialField(influence_distance=0.5)
        q = np.array([0.0, 0.0])
        obstacle = np.array([10.0, 10.0])
        pot = pf.compute_repulsive_potential(q, [obstacle])
        self.assertAlmostEqual(pot, 0.0)

    def test_gradient_far_obstacle(self) -> None:
        """Far obstacle contributes no repulsive gradient."""
        pf = PotentialField(influence_distance=0.5)
        q = np.array([0.0, 0.0])
        q_goal = np.array([1.0, 1.0])
        obstacle = np.array([10.0, 10.0])
        grad = pf.compute_gradient(q, q_goal, [obstacle])
        # Should be purely attractive
        expected = pf.attractive_gain * (q - q_goal)
        np.testing.assert_array_almost_equal(grad, expected)

    def test_gradient_near_obstacle(self) -> None:
        """Close obstacle adds repulsive gradient component."""
        pf = PotentialField(influence_distance=2.0, repulsive_gain=100.0)
        q = np.array([0.1, 0.0])
        q_goal = np.array([1.0, 0.0])
        obstacle = np.array([0.0, 0.0])
        grad_with = pf.compute_gradient(q, q_goal, [obstacle])
        grad_without = pf.compute_gradient(q, q_goal, [])
        # The repulsive gradient should differ from the purely attractive one
        self.assertGreater(np.linalg.norm(grad_with - grad_without), 0.1)

    def test_multiple_obstacles(self) -> None:
        """Multiple obstacles within influence."""
        pf = PotentialField(influence_distance=5.0)
        q = np.array([0.0, 0.0])
        obstacles = [np.array([0.1, 0.0]), np.array([0.0, 0.1])]
        pot = pf.compute_repulsive_potential(q, obstacles)
        self.assertGreater(pot, 0.0)


class TestCollisionCheckerMocked(unittest.TestCase):
    """Test CollisionChecker with mocked URDF objects."""

    def _make_convex_hull(self, offset=None) -> ConvexHull:
        """Create a small tetrahedron convex hull."""
        pts = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        if offset is not None:
            pts += offset
        return ConvexHull(pts)

    def test_hulls_intersect_overlapping(self) -> None:
        """Two overlapping hulls should intersect."""
        from ManipulaPy.potential_field import CollisionChecker

        hull1 = self._make_convex_hull()
        hull2 = self._make_convex_hull(offset=np.array([0.5, 0.5, 0.5]))

        # Create a minimal CollisionChecker with mocked URDF
        mock_robot = MagicMock()
        mock_robot.links = []

        with patch.object(CollisionChecker, "__init__", lambda self, *a, **kw: None):
            checker = CollisionChecker.__new__(CollisionChecker)
            checker.robot = mock_robot
            checker.convex_hulls = {}

        self.assertTrue(checker._hulls_intersect(hull1, hull2))

    def test_hulls_intersect_separated(self) -> None:
        """Two well-separated hulls should not intersect."""
        from ManipulaPy.potential_field import CollisionChecker

        hull1 = self._make_convex_hull()
        hull2 = self._make_convex_hull(offset=np.array([10.0, 10.0, 10.0]))

        with patch.object(CollisionChecker, "__init__", lambda self, *a, **kw: None):
            checker = CollisionChecker.__new__(CollisionChecker)
            checker.robot = MagicMock()
            checker.convex_hulls = {}

        self.assertFalse(checker._hulls_intersect(hull1, hull2))

    def test_transform_convex_hull(self) -> None:
        """Transformation should shift hull vertices."""
        from ManipulaPy.potential_field import CollisionChecker

        hull = self._make_convex_hull()
        T = np.eye(4)
        T[:3, 3] = [5.0, 0.0, 0.0]  # Translate by 5 in x

        with patch.object(CollisionChecker, "__init__", lambda self, *a, **kw: None):
            checker = CollisionChecker.__new__(CollisionChecker)

        transformed = checker._transform_convex_hull(hull, T)
        # All x coordinates should be >= 5.0
        self.assertGreater(np.min(transformed.points[:, 0]), 4.9)

    def test_check_collision_with_mock_fk(self) -> None:
        """check_collision with mocked link_fk and convex hulls."""
        from ManipulaPy.potential_field import CollisionChecker

        hull = self._make_convex_hull()

        mock_robot = MagicMock()
        mock_robot.links = []
        # Overlapping transforms → collision
        mock_robot.link_fk.return_value = {
            "link_a": np.eye(4),
            "link_b": np.eye(4),
        }

        with patch.object(CollisionChecker, "__init__", lambda self, *a, **kw: None):
            checker = CollisionChecker.__new__(CollisionChecker)
            checker.robot = mock_robot
            checker.convex_hulls = {"link_a": hull, "link_b": hull}
            checker._acm = set()  # no exclusions — both links should collide

        self.assertTrue(checker.check_collision(np.zeros(6)))

    def test_check_collision_no_collision(self) -> None:
        """Separated links → no collision."""
        from ManipulaPy.potential_field import CollisionChecker

        hull1 = self._make_convex_hull()
        hull2 = self._make_convex_hull()

        T_far = np.eye(4)
        T_far[:3, 3] = [100.0, 100.0, 100.0]

        mock_robot = MagicMock()
        mock_robot.links = []
        mock_robot.link_fk.return_value = {
            "link_a": np.eye(4),
            "link_b": T_far,
        }

        with patch.object(CollisionChecker, "__init__", lambda self, *a, **kw: None):
            checker = CollisionChecker.__new__(CollisionChecker)
            checker.robot = mock_robot
            checker.convex_hulls = {"link_a": hull1, "link_b": hull2}
            checker._acm = set()  # no exclusions

        self.assertFalse(checker.check_collision(np.zeros(6)))

    def test_check_collision_missing_hull(self) -> None:
        """Links without convex hulls should be skipped."""
        from ManipulaPy.potential_field import CollisionChecker

        mock_robot = MagicMock()
        mock_robot.links = []
        mock_robot.link_fk.return_value = {
            "link_a": np.eye(4),
            "link_b": np.eye(4),
        }

        with patch.object(CollisionChecker, "__init__", lambda self, *a, **kw: None):
            checker = CollisionChecker.__new__(CollisionChecker)
            checker.robot = mock_robot
            checker.convex_hulls = {}  # No hulls
            checker._acm = set()

        self.assertFalse(checker.check_collision(np.zeros(6)))

    def test_create_convex_hulls_mesh_data(self) -> None:
        """_create_convex_hulls with mesh_data attribute (via visual fallback)."""
        from ManipulaPy.potential_field import CollisionChecker

        # Create mock URDF with mesh_data
        vertices = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]]
        ).astype(float)

        mock_geom = MagicMock()
        mock_geom.mesh_data = MagicMock()
        mock_geom.mesh_data.vertices = vertices

        mock_visual = MagicMock()
        mock_visual.geometry = mock_geom

        mock_link = MagicMock()
        mock_link.name = "test_link"
        mock_link.collisions = []  # no collision meshes → falls back to visuals
        mock_link.visuals = [mock_visual]

        mock_robot = MagicMock()
        mock_robot.links = [mock_link]

        with patch.object(CollisionChecker, "__init__", lambda self, *a, **kw: None):
            checker = CollisionChecker.__new__(CollisionChecker)
            checker.robot = mock_robot
            checker._visual_fallback_warned = set()

        hulls = checker._create_convex_hulls()
        self.assertIn("test_link", hulls)

    def test_create_convex_hulls_aggregates_multiple_meshes(self) -> None:
        """A link with multiple collision meshes must be enclosed by a single
        hull spanning ALL of them. Regression: the builder used to overwrite the
        per-link entry on each iteration, keeping only the last mesh and silently
        dropping the rest, which could miss self-collisions."""
        from ManipulaPy.potential_field import CollisionChecker

        def _tetra(offset):
            base = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
            return base + np.asarray(offset, dtype=float)

        # First mesh is far away; the last is near the origin. The old
        # "keep last" behaviour would drop the far mesh entirely.
        far_geom = MagicMock()
        far_geom.mesh_data = MagicMock()
        far_geom.mesh_data.vertices = _tetra([10.0, 10.0, 10.0])
        far_col = MagicMock()
        far_col.geometry = far_geom

        near_geom = MagicMock()
        near_geom.mesh_data = MagicMock()
        near_geom.mesh_data.vertices = _tetra([0.0, 0.0, 0.0])
        near_col = MagicMock()
        near_col.geometry = near_geom

        mock_link = MagicMock()
        mock_link.name = "multi_link"
        mock_link.collisions = [far_col, near_col]
        mock_link.visuals = []

        mock_robot = MagicMock()
        mock_robot.links = [mock_link]

        with patch.object(CollisionChecker, "__init__", lambda self, *a, **kw: None):
            checker = CollisionChecker.__new__(CollisionChecker)
            checker.robot = mock_robot
            checker._visual_fallback_warned = set()

        hulls = checker._create_convex_hulls()
        self.assertIn("multi_link", hulls)
        pts = hulls["multi_link"].points
        # The far mesh (~[10,10,10]) must be represented in the hull, not dropped...
        self.assertGreaterEqual(pts.max(), 10.0)
        # ...and the near mesh (~origin) too.
        self.assertLessEqual(pts.min(), 0.5)

    def test_create_convex_hulls_applies_geometry_origin(self) -> None:
        """Each geometry's <origin> offset must be applied to its vertices before
        the per-link hull is built, so meshes positioned by their origin land in
        the right place instead of all stacked at the link frame."""
        from ManipulaPy.potential_field import CollisionChecker
        from ManipulaPy.urdf.types import Origin

        base = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)

        near_geom = MagicMock()
        near_geom.mesh_data = MagicMock()
        near_geom.mesh_data.vertices = base
        near_col = MagicMock()
        near_col.geometry = near_geom
        near_col.origin = Origin()  # identity

        far_geom = MagicMock()
        far_geom.mesh_data = MagicMock()
        far_geom.mesh_data.vertices = base
        far_col = MagicMock()
        far_col.geometry = far_geom
        far_col.origin = Origin(xyz=[5.0, 0.0, 0.0])  # shifted +5 in x by its origin

        mock_link = MagicMock()
        mock_link.name = "origin_link"
        mock_link.collisions = [near_col, far_col]
        mock_link.visuals = []

        mock_robot = MagicMock()
        mock_robot.links = [mock_link]

        with patch.object(CollisionChecker, "__init__", lambda self, *a, **kw: None):
            checker = CollisionChecker.__new__(CollisionChecker)
            checker.robot = mock_robot
            checker._visual_fallback_warned = set()

        hulls = checker._create_convex_hulls()
        self.assertIn("origin_link", hulls)
        pts = hulls["origin_link"].points
        # The far mesh is shifted to x≈5..6 by its origin; if origins were
        # ignored, both meshes would sit at x<=1.
        self.assertGreaterEqual(pts[:, 0].max(), 5.0)
        self.assertLessEqual(pts[:, 0].min(), 0.5)

    def test_create_convex_hulls_legacy_mesh(self) -> None:
        """_create_convex_hulls with legacy mesh attribute (via visual fallback)."""
        from ManipulaPy.potential_field import CollisionChecker

        vertices = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]]
        ).astype(float)

        mock_mesh = MagicMock()
        mock_mesh.vertices = vertices

        mock_geom = MagicMock(spec=[])  # No mesh_data attr
        mock_geom.mesh = mock_mesh

        mock_visual = MagicMock()
        mock_visual.geometry = mock_geom

        mock_link = MagicMock()
        mock_link.name = "legacy_link"
        mock_link.collisions = []  # no collision meshes → falls back to visuals
        mock_link.visuals = [mock_visual]

        mock_robot = MagicMock()
        mock_robot.links = [mock_link]

        with patch.object(CollisionChecker, "__init__", lambda self, *a, **kw: None):
            checker = CollisionChecker.__new__(CollisionChecker)
            checker.robot = mock_robot
            checker._visual_fallback_warned = set()

        hulls = checker._create_convex_hulls()
        self.assertIn("legacy_link", hulls)

    def test_create_convex_hulls_rejects_unusable_vertices(self) -> None:
        """Vertices that are not finite (N, 3) raise and name the link: a hull
        that is wrong or missing would make the collision check unsafe."""
        from ManipulaPy.potential_field import CollisionChecker

        tetra = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
        nan, inf = tetra.copy(), tetra.copy()
        nan[0, 0], inf[0, 0] = np.nan, np.inf
        for vertices, message in (
            (np.ones((5, 2)), r"bad_link.*\(5, 2\)"),
            (np.ones((5, 4)), r"bad_link.*\(5, 4\)"),
            (np.ones(6), r"bad_link.*\(6,\)"),
            (np.ones((2, 4, 3)), r"bad_link.*\(2, 4, 3\)"),
            (nan, "bad_link.*not finite"),
            (inf, "bad_link.*not finite"),
        ):
            # A good mesh beside the bad one must not hide the error.
            elements = []
            for points in (tetra, vertices):
                element = MagicMock()
                element.geometry.mesh_data.vertices = points
                elements.append(element)
            link = MagicMock()
            link.name = "bad_link"
            link.collisions = elements
            robot = MagicMock()
            robot.links = [link]
            robot.joints = []

            with self.subTest(shape=vertices.shape, message=message):
                with patch(
                    "ManipulaPy.potential_field.collision.URDF.load",
                    return_value=robot,
                ):
                    with self.assertRaisesRegex(ValueError, message):
                        CollisionChecker("mock_robot.urdf")

    def test_planner_refuses_unusable_collision_vertices(self) -> None:
        """The planner must not carry on without any collision check."""
        from ManipulaPy.path_planning import OptimizedTrajectoryPlanning

        element = MagicMock()
        element.geometry.mesh_data.vertices = np.ones((5, 2))
        link = MagicMock()
        link.name = "bad_link"
        link.collisions = [element]
        robot = MagicMock()
        robot.links = [link]
        robot.joints = []

        with patch(
            "ManipulaPy.potential_field.collision.URDF.load", return_value=robot
        ):
            with self.assertRaisesRegex(ValueError, "bad_link"):
                OptimizedTrajectoryPlanning(
                    MagicMock(), "mock.urdf", MagicMock(), [(-1, 1)], use_cuda=False
                )

    def test_planner_still_warns_when_the_urdf_cannot_be_loaded(self) -> None:
        from ManipulaPy.path_planning import OptimizedTrajectoryPlanning

        with patch(
            "ManipulaPy.potential_field.collision.URDF.load",
            side_effect=ValueError("broken file"),
        ):
            planner = OptimizedTrajectoryPlanning(
                MagicMock(), "mock.urdf", MagicMock(), [(-1, 1)], use_cuda=False
            )
        self.assertIsNone(planner.collision_checker)

    def test_create_convex_hulls_no_geometry(self) -> None:
        """Visual with geometry=None should be skipped."""
        from ManipulaPy.potential_field import CollisionChecker

        mock_visual = MagicMock()
        mock_visual.geometry = None

        mock_link = MagicMock()
        mock_link.name = "empty_link"
        mock_link.collisions = []  # no collision meshes → falls back to visuals
        mock_link.visuals = [mock_visual]

        mock_robot = MagicMock()
        mock_robot.links = [mock_link]

        with patch.object(CollisionChecker, "__init__", lambda self, *a, **kw: None):
            checker = CollisionChecker.__new__(CollisionChecker)
            checker.robot = mock_robot
            checker._visual_fallback_warned = set()

        hulls = checker._create_convex_hulls()
        self.assertEqual(len(hulls), 0)

    def test_create_convex_hulls_no_visuals(self) -> None:
        """Link with no visuals and no collisions should be skipped."""
        from ManipulaPy.potential_field import CollisionChecker

        mock_link = MagicMock()
        mock_link.name = "no_vis_link"
        mock_link.collisions = []
        mock_link.visuals = []

        mock_robot = MagicMock()
        mock_robot.links = [mock_link]

        with patch.object(CollisionChecker, "__init__", lambda self, *a, **kw: None):
            checker = CollisionChecker.__new__(CollisionChecker)
            checker.robot = mock_robot
            checker._visual_fallback_warned = set()

        hulls = checker._create_convex_hulls()
        self.assertEqual(len(hulls), 0)

    def test_checker_of_primitive_shapes_does_not_warn(self) -> None:
        """Boxes and cylinders of a URDF file are checked, without a warning."""
        from ManipulaPy.potential_field import CollisionChecker

        urdf = """<robot name="primitives">
          <link name="base">
            <collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision>
          </link>
          <link name="arm">
            <collision>
              <geometry><cylinder radius="0.05" length="0.3"/></geometry>
            </collision>
          </link>
          <joint name="j1" type="revolute">
            <parent link="base"/><child link="arm"/><axis xyz="0 0 1"/>
            <limit lower="-1" upper="1" effort="1" velocity="1"/>
          </joint>
        </robot>"""

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "primitives.urdf"
            path.write_text(urdf)
            with self.assertNoLogs(_CHECKER_LOGGER, level="WARNING"):
                checker = CollisionChecker(str(path))
                # The two links are joined by one joint, so they may touch.
                self.assertFalse(checker.check_collision(np.zeros(1)))
                self.assertFalse(checker.check_collision(np.ones(1)))

    def test_checker_without_shapes_warns_once(self) -> None:
        """A stand-in URDF that yields no shapes says so."""
        from ManipulaPy.potential_field import CollisionChecker

        link = MagicMock()
        link.name = "bare_link"
        link.collisions = []
        link.visuals = []
        robot = MagicMock()
        robot.links = [link]
        robot.joints = []

        with patch(
            "ManipulaPy.potential_field.collision.URDF.load", return_value=robot
        ):
            with self.assertLogs(_CHECKER_LOGGER, level="WARNING") as logs:
                checker = CollisionChecker("mock_robot.urdf")

        self.assertEqual(checker.convex_hulls, {})
        self.assertEqual(
            [record.getMessage() for record in logs.records],
            [
                "No collision shapes could be loaded; "
                "check_collision() will always return False. "
                "Use ManipulaPy.collision.CollisionModel instead."
            ],
        )

    def test_checker_with_shapes_does_not_warn(self) -> None:
        """A checker that loaded a shape stays quiet."""
        from ManipulaPy.potential_field import CollisionChecker

        geom = MagicMock()
        geom.mesh_data.vertices = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float
        )
        collision = MagicMock()
        collision.geometry = geom
        link = MagicMock()
        link.name = "shaped_link"
        link.collisions = [collision]
        robot = MagicMock()
        robot.links = [link]
        robot.joints = []

        with patch(
            "ManipulaPy.potential_field.collision.URDF.load", return_value=robot
        ):
            with self.assertNoLogs(_CHECKER_LOGGER, level="WARNING"):
                checker = CollisionChecker("mock_robot.urdf")

        self.assertIn("shaped_link", checker.convex_hulls)


if __name__ == "__main__":
    unittest.main()
