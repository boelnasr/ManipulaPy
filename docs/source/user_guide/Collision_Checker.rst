.. _user_guide_collision_checker:

Collision Checker Module User Guide
===================================

This guide covers the :class:`ManipulaPy.potential_field.CollisionChecker` class,
which performs geometry-based **self-collision detection** for serial manipulators
using URDF collision geometry.

.. note::
   **New in v1.4:** collision checking runs under every backend, but through
   **host-boundary conversion** — SciPy's ``ConvexHull`` is host-only. There is
   **no gradient guarantee** through this module. See the
   :doc:`Compute Backends guide <Backends>`.

.. note::
   ``CollisionChecker`` answers through
   :class:`~ManipulaPy.collision.CollisionModel` (see
   :doc:`its API reference <../api/collision>`). Use that class directly for
   obstacles, a clearance margin, ``mesh_dir`` or other allowed pairs.

.. contents:: **Quick navigation**
   :local:
   :depth: 2
   :backlinks: none

.. note::
   Examples target **Python 3.11+**, **SciPy 1.13+**, and ManipulaPy's native
   URDF parser. Mesh files of the bundled robots come with
   ``pip install "ManipulaPy[meshes]"`` or a repository clone; DAE meshes also
   need ``trimesh`` and ``pycollada``.

Introduction
------------

Collision checking is essential for safe motion planning. The
``CollisionChecker`` replaces each ``<collision>`` mesh by one or a few convex
hulls, keeps
boxes, spheres and cylinders exact, and tests the shapes for overlap at a given
robot configuration. Visual geometry is not used, and a link without collision
geometry is not checked.

Key features
~~~~~~~~~~~~

- **Convex hulls** of the URDF collision meshes, with their ``scale`` and origin;
  a mesh with hollows gets several, see :doc:`the API reference <../api/collision>`
- **Exact convex distance test** (GJK) between shapes
- **Self-collision detection** between links, by the rule below
- **No silent pass**: the constructor raises ``ValueError`` if there is no
  collision geometry or a mesh cannot be loaded

Which pairs are checked
~~~~~~~~~~~~~~~~~~~~~~~

Links joined by fixed joints are one body. Shapes of one body, and of two bodies
joined by one moving joint, are not checked. A pair that overlaps in every one of
200 configurations within the joint limits is also skipped, as such links overlap
by design: ``link_4`` and ``link_6`` of the ABB IRB 2400, and the finger linkages
of the bundled grippers. To choose the pairs yourself, use
``CollisionModel(..., allowed_pairs=...)``.

API Reference
-------------

.. currentmodule:: ManipulaPy.potential_field

.. autoclass:: CollisionChecker
   :no-members:
   :no-index:
   :undoc-members:
   :inherited-members:

Installation
------------

Ensure dependencies are installed:

.. code-block:: bash

   pip install ManipulaPy

Usage Examples
--------------

Basic collision check
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from ManipulaPy.potential_field import CollisionChecker

   # Initialize with your robot URDF
   # (optional: backend="builtin" | "pybullet", load_meshes=True)
   cc = CollisionChecker("robot.urdf")

   # Test a single joint configuration
   q = [0.0, -0.5, 0.3, 0.0, 0.2, -0.1]
   if cc.check_collision(q):
       print("In collision!")
   else:
       print("Collision-free.")

Batch checking
~~~~~~~~~~~~~~

.. code-block:: python

   from ManipulaPy.potential_field import CollisionChecker
   import numpy as np

   cc    = CollisionChecker("robot.urdf")
   poses = np.random.uniform(-0.5, 0.5, size=(100, 6))

   collisions = [cc.check_collision(q) for q in poses]
   print(f"{sum(collisions)} / {len(poses)} configurations in collision")

Integration with trajectory planning
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from ManipulaPy.path_planning import TrajectoryPlanning
   from ManipulaPy.potential_field import CollisionChecker

   planner = TrajectoryPlanning(robot, "robot.urdf", dynamics, joint_limits)
   cc      = CollisionChecker("robot.urdf")

   traj = planner.joint_trajectory(q_start, q_goal, Tf=2.0, N=200, method=3)
   safe = []
   for q in traj["positions"]:
       if not cc.check_collision(q):
           safe.append(q)
   print(f"{len(safe)} collision-free waypoints")

Advanced Topics
---------------

Input
~~~~~

``check_collision`` takes a joint array in the order of
``cc.robot.actuated_joint_names`` or a ``{joint_name: value}`` dict. A joint that
a dict omits keeps its value from the previous call (0 at the start).

In trajectory planning
~~~~~~~~~~~~~~~~~~~~~~

If a sample of its straight joint path collides, ``joint_trajectory()`` returns
a way around it and logs a warning; see
:ref:`trajectory-collision-avoidance`.

An arm without its gripper, such as the default Panda with 7 joints, is checked
with the gripper fully closed and fully open: a pose collides if it does in
either. **Positions in between are not checked.** Links that only the gripper
moves against each other are not checked either; two grippers on one arm are
checked against each other. The planner's
``collision_checker.check_collision`` then takes the arm joints only.

This needs the planner's ``serial_manipulator`` to have the joint axes of the
URDF's default chain, and only gripper joints to be left out (see
:attr:`~ManipulaPy.urdf.URDF.end_effector_link`). For any other partial chain
collision checking is OFF and the planner logs a warning.

Custom mesh precision
~~~~~~~~~~~~~~~~~~~~~

Simplify (decimate) meshes before hull construction to reduce hull size and speed
up intersection tests.

Troubleshooting
---------------

Mesh loading errors
~~~~~~~~~~~~~~~~~~~

Ensure your URDF’s ``<collision>`` ``<mesh>`` elements point to existing files.
Without them the constructor raises, and ``TrajectoryPlanning`` logs that
collision checking is OFF.

False negatives/positives
~~~~~~~~~~~~~~~~~~~~~~~~~

Convex hulls approximate concave geometry. Several hulls per mesh narrow the
hollows but can still fill part of them.

Performance bottlenecks
~~~~~~~~~~~~~~~~~~~~~~~

- Precompute and cache hulls.  
- Use fewer sample configurations in look-ahead checks.  
- Parallelize ``check_collision`` calls with multiprocessing.

See Also
--------

- :doc:`Trajectory_Planning` — generating joint trajectories
- :doc:`Perception` — environment sensing and obstacle extraction
- :doc:`Simulation` — PyBullet-based simulation

References
----------

- SciPy *ConvexHull* documentation:
  https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.ConvexHull.html
- Latombe, J.-C., *Robot Motion Planning*, Kluwer, 1991
- Ericson, C., *Real-Time Collision Detection*, Morgan Kaufmann, 2005
