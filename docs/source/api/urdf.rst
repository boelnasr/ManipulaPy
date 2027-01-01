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

Checking a model before building dynamics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the whole-robot report to inspect a file before choosing a chain.
For example, the two moving links and base in the test arm total 1.8 kg.

.. code-block:: python

   from ManipulaPy.urdf import URDF

   robot = URDF.load("tests/urdf_fixtures/simple_arm.urdf")
   report = robot.validate_physics(expected_mass=1.8, mass_tolerance=0.10)
   print(report)
   for issue in report.issues:
       print(issue.code, issue.element_name, issue.remediation)
   dynamics = robot.to_manipulator_dynamics(strict=True)

The report gives separate results for kinematics, dynamics and simulation.
An error sets ``report.valid`` to false. Warnings leave it true.
``report.dynamics_valid`` considers only errors affecting dynamics.
``report.to_dict()`` provides the same information for JSON output.
The optional mass comparison sums all specified link masses, including the
base and tools. Use a reference for the same assembly. The default relative
tolerance is 10%. A matching total cannot verify individual link values.

The checks cover axes, position bounds, effort and velocity, mimic references,
mass properties and the presence of visual and collision mesh files.
Set ``check_meshes=False`` to skip file checks. The validator checks file
existence without loading geometry. A missing collision mesh is a simulation
error. A missing visual mesh is a warning.

Model self-check
^^^^^^^^^^^^^^^^

The checks above read only the data in the file. ``check_model=True``, or
``--check-model`` on the command line, also checks what ManipulaPy computes from
it.

.. code-block:: python

   report = robot.validate_physics(check_model=True)

It builds the default model and compares it at 10 joint positions: zero and 9
fixed random ones within the limits. Where a limit is missing or invalid, it
uses ±π rad or ±0.5 m. The references use only ``link_fk``, central differences
and the inertials of the URDF; for velocity-dependent forces they use the
computed mass matrix, which is itself compared. Gravity is ``[0, 0, -9.81]``. Everything runs in
NumPy float64. The active backend and ``robot.cfg`` do not change.

.. list-table::
   :header-rows: 1

   * - Comparison
     - Code of the error
     - Relative tolerance
   * - End-effector pose with ``link_fk``
     - ``model_pose_mismatch``
     - 1e-9
   * - Space and body Jacobian with central differences
     - ``model_jacobian_mismatch``
     - 1e-6
   * - Mass matrix with the sum of J\ :sup:`T` G J over the links, and its symmetry
     - ``model_mass_matrix_mismatch``
     - 1e-6, symmetry 1e-10
   * - Mass matrix is positive definite
     - ``model_mass_matrix_not_positive_definite``
     -
   * - Gravity torques with the change of potential energy
     - ``model_gravity_mismatch``
     - 1e-6
   * - Coriolis and centrifugal forces with the change of the mass matrix
     - ``model_velocity_force_mismatch``
     - 1e-6
   * - Forward dynamics returns the accelerations given to inverse dynamics
     - ``model_dynamics_roundtrip``
     - 1e-6

Two findings are warnings:

``model_mass_left_out``
   Links behind other moving joints are not in the model, for example the
   fingers of a turning gripper. The warning names them and their mass in kg.
   Torques are too small by what they weigh.

``model_ill_conditioned``
   The condition number of the mass matrix exceeds 1e8, so forward dynamics is
   numerically unreliable. The bundled robots stay below 1e5.

``model_check_skipped`` is information. It says which comparison did not run
and why: for example a robot without mass data gets only the kinematics. If the
default tip is behind a mimic joint, the motion of that joint is not compared.

What it does not prove:

- It shows that the computation agrees with the URDF. It does not show that the
  URDF agrees with the real robot.
- Only the default model is checked, not a model for another ``tip_link``.
- Tip wrenches are not checked.
- Only the NumPy backend is checked.

Plausibility warnings
^^^^^^^^^^^^^^^^^^^^^

These findings are always warnings, so ``report.valid`` and strict mode are not
affected.

``suspicious_units``
   A joint offset, or the collision geometry of a link, is 10 m or longer. This
   usually means millimetres.
``suspicious_mesh_scale``
   The scale of a visual or collision mesh is negative (mirrored) or not uniform,
   or a visual mesh has a zero scale.
``com_outside_geometry``
   The centre of mass lies outside the bounding box of the link's collision
   geometry by more than half of the box diagonal and 20 mm.
``inertia_too_large``, ``inertia_too_small``
   The largest principal moment divided by ``m * r**2``, with ``r`` half the box
   diagonal, is above 2 or below 0.01. The first also finds some tensors given
   about a point other than the centre of mass.
``home_pose_collision``
   Two links that :class:`~ManipulaPy.collision.CollisionModel` checks overlap
   with all joints at 0, or at the limit nearest to 0. Pairs that also overlap in
   all of 100 random configurations are taken to be built that way. Shallow
   overlaps are not reported: a ball of 0.8 times the inner radius of the thinner
   hull must fit into both.

Primitive shapes are always judged. Meshes are judged, and the home pose is
checked, only with ``load_collision_meshes=True``; the command line does not set
it. A link with a shape that cannot be read is not judged. With the collision
meshes loaded, the bundled iiwa 14 files give ``inertia_too_small`` for link 2
(4.5 kg, largest moment 0.00042 kg m\ :sup:`2`) and ``inertia_too_large`` for
link 7 (0.354 kg, 0.0109 kg m\ :sup:`2`).

Each moving body needs positive mass. Links fixed to the body can supply it.
An empty fixed frame is allowed. A positive mass requires an inertia tensor
with positive principal moments. The largest moment may exceed the sum of
the other two by at most 0.1% for rounding. This check also applies to the
published Panda and iiwa 14 tensors, which exceed that tolerance.

By default, conversion warns about missing mass and questionable tensors.
``strict=True`` raises ``ValueError`` for dynamics errors on the selected
chain, including its fixed attachments. Unrelated branches can still have
errors in the whole-robot report. Invalid joint axes or origins on that chain
prevent dynamics conversion in either mode. A negative mass or nonfinite
inertial data fails during parsing. Kinematics alone does not require mass data.
Strict conversion also rejects a default tip behind a mimic joint, because the
model would hold that joint at 0. At a driver angle of 0.3 rad the finger pad of
a Robotiq 2F-85 is then 11.7 mm and 17 degrees off.
Strict conversion does not enforce advisory findings, mesh availability or
actuator limits. ``Simulation(..., strict=True)`` checks those, see
:doc:`../user_guide/Simulation`.

Command-line checks
~~~~~~~~~~~~~~~~~~~

Run the installed command or use ``python -m ManipulaPy.urdf`` from a checkout.
Supply expanded URDF XML. The command does not execute Xacro or try to
repair malformed XML.

.. code-block:: console

   $ manipulapy-validate-urdf robot.urdf
   $ python -m ManipulaPy.urdf robot.urdf --expected-mass 12.5 --mass-tolerance 0.05 --json --fail-on-warning

The exit code is 0 for success, 1 for failed checks and 2 for input errors.
``--fail-on-warning`` also returns 1 for warnings. Use ``--skip-meshes``
when assets are absent by design. Redirect stdout to save the JSON report.
These checks do not certify a model for hardware control.

Choosing the end effector
~~~~~~~~~~~~~~~~~~~~~~~~~

.. versionchanged:: 1.4.2
   The default end effector no longer depends on ``PYTHONHASHSEED``,
   ``tip_link`` is validated, and only the joints on the root → tip chain
   become screw-axis columns.

:meth:`URDF.extract_screw_axes`, :meth:`URDF.to_serial_manipulator` and
:meth:`URDF.to_manipulator_dynamics` build the robot up to one tip link.
All three accept ``tip_link`` and ``strict``. The tip is chosen as follows:

- **Explicit tip.** Pass ``tip_link="<link name>"``. A
  ``ValueError`` is raised if the link does not exist, is not reachable from
  the root link, has no actuated joint between it and the root, or has a
  mimic joint on that chain. The screw-axis model has no column for a joint
  that moves with its driver, such as a Panda's ``panda_rightfinger``.
- **Default tip** (:attr:`URDF.end_effector_link`). Among the leaf links
  whose chain from the root contains at least one actuated joint, ManipulaPy
  picks the first by sorted name. A leaf attached to the base by fixed joints
  only, such as a UR5 ``base`` frame, never qualifies. Leaves without mimic
  joints on their chain are preferred.
- **Grippers.** The default chain stops where a gripper begins. A Panda ends
  at ``panda_hand`` with 7 joints. The gripper's base is the parent link of a
  sliding joint that drives mimic joints, if behind that link there are only this
  joint, its mimic joints and fixed joints, one mimic joint sits beside it
  (the second jaw), and the chain to the link still has an actuated joint. A
  parallel linkage with further joints behind it is therefore not cut, and a
  gripper without an arm keeps its joint. A gripper with turning fingers stays
  on the chain: an xArm6 with gripper has 7 joints, the last one its gripper. A last arm joint with
  a mimic partner beside it and nothing else behind looks like a gripper too;
  pass ``tip_link`` for such a robot.
- When several preferred tips remain, a ``UserWarning`` names them once per
  URDF object. The fingers of one gripper count as one tip. A default tip
  behind a mimic joint (Robotiq 2F grippers, xArm6 with gripper) is still
  used, and every conversion of it emits a ``UserWarning`` that the model
  holds those mimic joints at 0. With ``strict=True`` it raises
  ``ValueError`` instead. Pass ``tip_link`` to choose a tip explicitly.

Only the actuated, non-mimic joints on the chain from the root to the tip
become columns, in chain order. ``S_list``, ``B_list``, ``omega_list``,
``r_list``, ``G_list``, ``Mlist_per_link`` and ``joint_limits`` have one
entry per chain joint. A joint's ``G_list`` entry and its CoM frame in
``Mlist_per_link`` describe its child link together with every link fixed
below it (a flange, tool or payload), merged by the parallel-axis theorem;
links behind another moving joint are not included. One exception: with the
default tip, the last joint's body also carries the gripper, as it stands with
all joints at 0 (a closed Panda hand). With an explicit ``tip_link`` such as
``"panda_hand"`` the fingers are left out.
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
