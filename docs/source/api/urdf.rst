ManipulaPy.urdf — URDF Subpackage (v1.3.2+)
============================================

.. versionadded:: 1.3.2
   New native NumPy 2.0-compatible URDF parser introduced as the
   recommended alternative to the legacy ``urdf_processor`` module.

Module overview
---------------

``ManipulaPy.urdf`` is a self-contained, NumPy 2.0-compatible URDF
parser written specifically for ManipulaPy. It has zero hard
dependencies on third-party URDF libraries (``trimesh`` and
``pybullet`` are loaded lazily and only when meshes or alternative
backends are needed). The parser understands ``package://`` URIs,
``file://`` URIs, ROS 1 / ROS 2 package discovery, and Xacro macro
expansion. Loading a URDF returns a :class:`~ManipulaPy.urdf.URDF`
object that can be converted directly into a
:class:`~ManipulaPy.kinematics.SerialManipulator` or a
:class:`~ManipulaPy.dynamics.ManipulatorDynamics` instance.

URDF class
----------

.. autoclass:: ManipulaPy.urdf.URDF
   :members:
   :undoc-members:
   :show-inheritance:

Use :meth:`URDF.load` to parse a URDF (or Xacro) file from disk. The
``backend`` argument selects the parser implementation:

- ``"builtin"`` *(default)* — the native ManipulaPy parser. NumPy 2.0
  compatible, no extra installs required.
- ``"pybullet"`` — PyBullet-based loader. Requires the ``[simulation]``
  extra (``pip install ManipulaPy[simulation]``).

Once loaded, call :meth:`URDF.to_serial_manipulator` to obtain a
kinematics-ready :class:`SerialManipulator`, or
:meth:`URDF.to_manipulator_dynamics` to obtain a fully populated
:class:`ManipulatorDynamics` (mass, inertia, screw axes, joint
limits)::

   from ManipulaPy.urdf import URDF
   from ManipulaPy.ManipulaPy_data import get_robot_urdf

   robot = URDF.load(get_robot_urdf("ur5"), backend="builtin")
   serial = robot.to_serial_manipulator()
   dynamics = robot.to_manipulator_dynamics()

Choosing the end effector
~~~~~~~~~~~~~~~~~~~~~~~~~

.. versionchanged:: 1.4.2
   The default end effector no longer depends on ``PYTHONHASHSEED``,
   ``tip_link`` is validated, and only the joints on the root → tip chain
   become screw-axis columns.

:meth:`URDF.extract_screw_axes`, :meth:`URDF.to_serial_manipulator` and
:meth:`URDF.to_manipulator_dynamics` build the robot up to one tip link.
Only the first two accept ``tip_link``; :meth:`URDF.to_manipulator_dynamics`
takes no arguments and always uses the default tip. The tip is chosen as
follows:

- **Explicit tip.** Pass ``tip_link="<link name>"`` to
  :meth:`URDF.extract_screw_axes` or :meth:`URDF.to_serial_manipulator`. A
  ``ValueError`` is raised if the link does not exist, is not reachable from
  the root link, has no actuated joint between it and the root, or has a
  mimic joint on that chain. The screw-axis model has no column for a joint
  that moves with its driver, such as a Panda's ``panda_rightfinger``.
- **Default tip** (:attr:`URDF.end_effector_link`). Among the leaf links
  whose chain from the root contains at least one actuated joint, ManipulaPy
  picks the first by sorted name. A leaf attached to the base by fixed joints
  only, such as a UR5 ``base`` frame, never qualifies. Leaves without mimic
  joints on their chain are preferred, so a Panda defaults to
  ``panda_leftfinger``. When several preferred leaves qualify, a
  ``UserWarning`` names them once per URDF object. If every leaf is behind a
  mimic joint (Robotiq 2F grippers, xArm6 with gripper), the first by name is
  still used, and every conversion of it emits a ``UserWarning`` that the
  model holds those mimic joints at 0. Pass ``tip_link`` to choose a tip explicitly.

Only the actuated, non-mimic joints on the chain from the root to the tip
become columns, in chain order. ``S_list``, ``B_list``, ``omega_list``,
``r_list``, ``G_list``, ``Mlist_per_link`` and ``joint_limits`` have one
entry per chain joint. A joint's ``G_list`` entry and its CoM frame in
``Mlist_per_link`` describe its child link together with every link fixed
below it (a flange, tool or payload), merged by the parallel-axis theorem;
links behind another moving joint, such as gripper fingers, are not included.
``params["joint_names"]`` lists those joints in column order::

   panda = URDF.load(get_robot_urdf("panda"))
   params = panda.extract_screw_axes(tip_link="panda_hand")
   params["S_list"].shape    # (6, 7): the finger joints are not on this chain
   params["joint_names"]     # ['panda_joint1', ..., 'panda_joint7']

Use ``joint_names`` to map columns to joints. Don't use
:attr:`URDF.actuated_joints` for that, because it lists every actuated
joint in the URDF, including those on other branches.

PackageResolver class
---------------------

.. autoclass:: ManipulaPy.urdf.PackageResolver
   :members:
   :undoc-members:

Mesh path resolution
~~~~~~~~~~~~~~~~~~~~

When a URDF references meshes via ``package://<name>/<path>``,
``PackageResolver`` walks the following strategies, in order, to map
the URI to a real file on disk:

1. **Explicit** :meth:`PackageResolver.add_package` **mapping** —
   highest precedence. Once a package is pinned with
   ``add_package(name, path)``, the resolver never falls through to
   the other strategies for that package: if the requested file does
   not exist under the pinned root, the original URI is returned with
   a warning. This is the documented escape hatch for ambiguous
   workspaces.
2. **Search paths** — every entry in ``search_paths`` is tried in
   both *package-rooted* (``<search_path>/<package_name>/<rel>``) and
   *flat* (``<search_path>/<rel>``) form.
3. **ROS package discovery** — only when ``use_ros=True`` (the
   default). Uses ``ament_index_python`` (ROS 2), then ``rospkg`` /
   ``catkin_find`` (ROS 1), then any directories listed in
   ``ROS_PACKAGE_PATH`` and ``AMENT_PREFIX_PATH``.
4. **base_path fallback** — ``<base_path>/<rel>``, useful when the
   URDF lives next to its meshes.
5. **Ancestor heuristic** — checks up to three parent directory
   levels above ``base_path`` for either ``<ancestor>/<package>/<rel>``
   or ``<ancestor>/<rel>``. This catches the common
   ``package/urdf/robot.urdf`` and ``package/robots/model.urdf``
   layouts.
6. **Sibling meshes folder** — only when nothing above matched and the
   path starts with ``meshes/``: ``<base_path>/../<rel>``, for
   ``<root>/<robot>/x.urdf`` beside ``<root>/meshes/`` where ``<root>``
   is not named after the package (the bundled Universal Robots and
   KUKA iiwa models). Skipped if ``<root>`` has a ``package.xml`` or if the
   named package was found but lacks the file. For bundled URDFs, automatic
   workspace discovery stops at ``ManipulaPy_data``. Explicit search paths
   still apply.

Candidates from strategies 2-5 are deduplicated by their canonical
(symlink-resolved) path before the ambiguity check, so symlinked or
case-insensitive workspaces do not cause spurious "multiple matches"
warnings. If two genuinely distinct files match a single
``package://`` URI, the resolver refuses to guess and emits a warning
recommending an explicit :meth:`add_package` call to disambiguate.

Two security-conscious behaviours are worth noting:

- ``..`` traversal segments inside ``package://name/...`` paths are
  rejected with a warning — the resolver returns the original URI
  rather than escaping the package root.
- ``file://`` URIs are parsed via :func:`urllib.parse.urlparse` and
  :func:`urllib.request.url2pathname`, so Windows-style
  ``file:///C:/...`` URIs resolve correctly.

Examples
--------

.. code-block:: python

   from ManipulaPy.urdf import URDF, PackageResolver
   from ManipulaPy.ManipulaPy_data import get_robot_urdf

   # Default load with native parser (NumPy 2.0 compatible)
   robot = URDF.load(get_robot_urdf("ur5"))
   serial = robot.to_serial_manipulator()
   dynamics = robot.to_manipulator_dynamics()

   # Custom resolver for unbundled meshes — pass package_map through
   # the parser for the same effect as resolver.add_package(...).
   from ManipulaPy.urdf.parser import URDFParser
   robot = URDFParser.parse_file(
       "custom.urdf",
       package_map={"ur_description": "/opt/ros/jazzy/share/ur_description"},
       load_meshes=True,
   )

   # Or build a resolver directly for advanced use:
   resolver = PackageResolver()
   resolver.add_package("ur_description", "/opt/ros/jazzy/share/ur_description")
   resolved = resolver.resolve("package://ur_description/meshes/ur5/visual/base.dae")

   # Use PyBullet's loader when simulation interoperability is needed
   robot = URDF.load("custom.urdf", backend="pybullet")

See also
--------

- :doc:`urdf_processor` — legacy ``URDFToSerialManipulator`` API (still
  supported, but the native parser is recommended for new code).
