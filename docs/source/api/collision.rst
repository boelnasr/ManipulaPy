.. _api-collision:

===============================
Collision Model API Reference
===============================

``ManipulaPy.collision`` checks whether a robot described by a URDF is free of
collisions with obstacles and with itself. Its ``CollisionModel.is_valid`` can
be given to :func:`~ManipulaPy.motion_planner.plan_motion`. The module uses host
NumPy and SciPy (``float64``) whatever compute backend is active, and needs no
extra dependency. For an example, see "Checking collisions with a URDF" in
:doc:`../user_guide/Path_Planning`.

.. versionadded:: 1.5.1

Behaviour
---------

- Lengths are in m and angles in rad. Poses and obstacles are in the frame of
  the URDF root link. ``q`` follows the order of ``joint_names``. Every other
  moving joint needs a value in ``fixed_positions``; mimic joints follow their
  driver.
- Only ``<collision>`` geometry is used. A mesh is replaced by convex hulls;
  boxes, spheres and cylinders keep their exact shape. ``<collision><origin>``,
  mesh scale and several elements per link are honoured.
- A mesh with hollows is cut by planes along its axes, into at most four parts
  with one hull each. The parts hold the whole surface of the mesh, and the
  inside of a closed mesh. A mesh that nearly fills its hull keeps one hull, and
  so does a mesh whose faces do not use exactly its vertices. Obstacles always
  use one hull.
- A distance of at most ``margin`` is a collision, for self pairs and obstacles
  alike. Touching at ``margin=0`` is a collision. Distances are resolved to
  about 1 nm.
- A pair counts as free only if a separating plane was found. A computation that
  does not converge ends as a collision.
- Links joined by fixed joints are one body. Shapes of one body, and of bodies
  joined by one moving joint, are not checked against each other. Obstacles are
  not checked against each other.
- Obstacles are fixed after construction. Build a new model when the scene
  changes.
- ``colliding_pairs(q)`` names every colliding pair, to show why a pose is
  blocked.

Errors
------

Construction raises ``ValueError``, naming the link, joint or obstacle, for: a
collision mesh that is missing, unreadable, truncated, empty or flat; an
unresolved ``package://`` path (give ``mesh_dir``); a mesh path that is still
relative, so that the current directory would decide which file is read; a
``.dae`` mesh without ``trimesh``; a ``<collision>`` without a supported shape;
a robot without any collision geometry; a link with collision geometry that no
chain of joints connects to the root link; unknown or duplicate names; a moving
joint without a value; a fixed or mimic joint in ``joint_names`` or
``fixed_positions``; a mimic joint without a usable driver; a planar or floating
joint; ``mesh_dir`` with a loaded ``URDF``; a negative or infinite margin, a
non-positive size or a pose that is not a rigid transform. At check time, a
``q`` of the wrong shape or with a non-finite value raises ``ValueError``.

A ``URDF`` object loaded with a ``mesh_dir`` needs an absolute one, or its mesh
paths may stay relative. Paths given to ``CollisionModel`` may be relative. The
parser does not follow a relative mesh path that leaves the URDF folder with
``..``.

Limitations
-----------

- **Links without a** ``<collision>`` **element are not checked.**
- The hulls can still fill part of a hollow, so contact can be reported too early
  near one.
  On the bundled xArm with gripper, the finger and the inner knuckle on each side
  collide in every pose tried; list such pairs in ``allowed_pairs``. Otherwise
  ``plan_motion`` reports ``start_invalid``. The same holds for the inner finger
  and the inner knuckle on each side of the bundled Robotiq 2F-85.
- Contact, real or from a hull, can block a whole range of a joint. On the bundled
  UR5e the base and upper arm meshes touch while the arm points straight down past
  the base. Goals on the two sides of such a range may be unreachable from each
  other, and ``plan_motion`` then runs until ``timeout``. Give it the joint range
  that the task needs, for example the shoulder lift above the table only.
- Each configuration is checked on its own, not the motion between two of them.
  A thin obstacle can slip between two path samples, so use a margin.
- The check is only as good as the collision meshes of the URDF. A collision
  ``<origin>`` that the parser cannot read is replaced by the identity, with a
  logged warning. A cut-off OBJ file cannot be told from a complete one.
- The ManipulaPy package on PyPI contains no meshes. Install them with
  ``pip install "ManipulaPy[meshes]"``. With them, or in a source checkout, all
  bundled robots load as they are; their collision meshes are STL or OBJ files,
  which need neither ``trimesh`` nor ``pycollada``.

Reference
---------

.. currentmodule:: ManipulaPy.collision

.. autoclass:: CollisionModel
   :members: is_valid, colliding_pairs

.. autoclass:: Box

.. autoclass:: Sphere

.. autoclass:: Cylinder

.. autoclass:: ConvexMesh
