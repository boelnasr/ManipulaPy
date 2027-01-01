.. _getting-started:

Getting Started with ManipulaPy
===============================

.. raw:: html

   <p class="mp-lede">Install ManipulaPy, load a robot, and work up through kinematics,
   trajectory planning, simulation, control and perception — each step a complete,
   runnable script.</p>

.. contents:: On this page
   :local:
   :depth: 2
   :backlinks: none

Installation
------------

Quick install
~~~~~~~~~~~~~

The fastest way to get started:

.. code-block:: bash

   pip install manipulapy

.. note::
   As of v1.3.2, the default install is intentionally lightweight — it
   pulls only the core numerical/plotting stack (NumPy, SciPy, matplotlib,
   numba, pillow, defusedxml). Heavier or platform-specific dependencies such as
   ``pybullet``, ``opencv-python``, ``torch``, ``scikit-learn``, and ``trimesh``
   now live in optional extras (see below) so that the base
   install succeeds on minimal images and platforms without prebuilt wheels
   (e.g., Apple Silicon).

Recommended install (with GPU acceleration)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For the best performance:

.. code-block:: bash

   pip install manipulapy[cuda]

Full installation (all features)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To unlock all capabilities:

.. code-block:: bash

   pip install manipulapy[all]

Development installation
~~~~~~~~~~~~~~~~~~~~~~~~

If you want to contribute or modify the library:

.. code-block:: bash

   git clone https://github.com/boelnasr/ManipulaPy.git
   cd ManipulaPy
   pip install -e .[dev]

.. note::
   **System Requirements:**

   - Python 3.11 or higher
   - Core (auto-installed): NumPy, SciPy, matplotlib, numba, pillow, defusedxml
   - Optional extras (install on demand):

     - ``[simulation]`` — PyBullet physics simulation
     - ``[urdf]`` — trimesh-based URDF mesh loading
     - ``[meshes]`` — mesh files of the bundled robots, needed to simulate them
       or check them for collisions without a repository clone
     - ``[vision]`` — OpenCV, Ultralytics/YOLO, PyTorch
     - ``[ml]`` — PyTorch + scikit-learn for learning-based components
     - ``[cuda]`` — CuPy 13.x (CUDA 12.x) for GPU acceleration
     - ``[pytorch]`` — PyTorch compute backend (new in v1.4)
     - ``[jax-cpu]`` / ``[jax-cuda]`` — JAX compute backend (new in v1.4)
     - ``[jax-tpu]`` — JAX compute backend on TPU, Linux and Python 3.12+ only
       (new in v1.5)
     - ``[all]`` — everything above except ``[jax-cuda]`` and ``[jax-tpu]``

.. tip::
   The ``[pytorch]`` and ``[jax-cpu]`` / ``[jax-cuda]`` extras select an
   alternative *array library* rather than adding features: the same
   kinematics and dynamics code then runs on PyTorch or JAX, with autodiff
   gradients on the core math. NumPy remains the default. See the
   :doc:`Compute Backends guide <../user_guide/Backends>`.

Verify your installation
~~~~~~~~~~~~~~~~~~~~~~~~

Let's make sure everything is working:

.. code-block:: python

   import ManipulaPy
   print(f"ManipulaPy {ManipulaPy.__version__} installed successfully")

Your First Robot
----------------

Load a robot model
~~~~~~~~~~~~~~~~~~

ManipulaPy comes with built-in robot models. Let's start with the xArm:

.. code-block:: python

   import numpy as np
   from ManipulaPy.urdf_processor import URDFToSerialManipulator
   from ManipulaPy.ManipulaPy_data.xarm import urdf_file as xarm_urdf_file

   # Load the built-in xArm robot
   urdf_processor = URDFToSerialManipulator(xarm_urdf_file)
   robot = urdf_processor.serial_manipulator
   dynamics = urdf_processor.dynamics

   print(f"Robot loaded with {len(robot.S_list[0])} degrees of freedom")

Forward kinematics
~~~~~~~~~~~~~~~~~~

Calculate where the robot's end-effector is:

.. code-block:: python

   # Robot at home position (all joints at 0°)
   home_angles = np.zeros(6)
   end_effector_pose = robot.forward_kinematics(home_angles, frame="space")

   print("Home position:")
   print(f"   Position: {end_effector_pose[:3, 3]}")
   print(f"   Orientation:\n{end_effector_pose[:3, :3]}")

Inverse kinematics
~~~~~~~~~~~~~~~~~~

Find joint angles to reach a target position:

.. code-block:: python

   # Define a target pose
   target_position = np.array([0.5, 0.3, 0.8, 0.0, 0.5, 0.0])
   T_target = robot.forward_kinematics(target_position)

   # Solve inverse kinematics
   solution, success, iterations = robot.iterative_inverse_kinematics(
       T_desired=T_target,
       thetalist0=np.zeros(6),
       max_iterations=1000
   )

   if success:
       print(f"Solution found in {iterations} iterations")
       print(f"Joint angles: {np.degrees(solution)}°")
   else:
       print("No solution found")

Your First Trajectory
---------------------

GPU-accelerated planning
~~~~~~~~~~~~~~~~~~~~~~~~

Plan smooth robot motions with CUDA acceleration. The CUDA kernels launch
only when the CuPy backend is active (``from ManipulaPy.backend import
set_backend; set_backend("cupy")``); with the default NumPy backend the same
code runs on the CPU:

.. code-block:: python

   from ManipulaPy.path_planning import TrajectoryPlanning

   # Set up trajectory planner
   joint_limits = np.array([[-np.pi, np.pi]] * 6)
   planner = TrajectoryPlanning(robot, xarm_urdf_file, dynamics, joint_limits)

   # Plan a smooth trajectory
   start_angles = np.zeros(6)
   end_angles = np.array([0.5, -0.3, 0.8, 0.0, 0.5, 0.0])

   trajectory = planner.joint_trajectory(
       thetastart=start_angles,
       thetaend=end_angles,
       Tf=5.0,          # 5 seconds
       N=100,           # 100 waypoints
       method=5         # Quintic (smooth) interpolation
   )

   print(f"Generated {trajectory['positions'].shape[0]} waypoints")
   print(f"Start velocity: {trajectory['velocities'][0]}")
   print(f"End velocity: {trajectory['velocities'][-1]}")

Visualize the trajectory
~~~~~~~~~~~~~~~~~~~~~~~~

See your robot's planned motion:

.. code-block:: python

   # Plot the trajectory
   planner.plot_trajectory(trajectory, 5.0, title="My First Robot Trajectory")

Your First Simulation
---------------------

PyBullet physics simulation
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. note::
   Simulation runs on CPU via PyBullet — no GPU or CUDA is required.
   You do, however, need the ``[simulation]`` extra:

   .. code-block:: bash

      pip install "ManipulaPy[simulation]"

Bring your robot to life with realistic physics:

.. code-block:: python

   from ManipulaPy.sim import Simulation

   # Create physics simulation
   sim = Simulation(
       urdf_file_path=xarm_urdf_file,
       joint_limits=joint_limits,
       torque_limits=np.array([[-50, 50]] * 6),
       time_step=0.01
   )

   # Initialize robot and controllers
   sim.initialize_robot()
   sim.initialize_planner_and_controller()

   # Execute the trajectory in simulation
   waypoints = trajectory["positions"][::10]  # Use every 10th point

   final_position = sim.run_trajectory(waypoints)
   print(f"Final end-effector position: {final_position}")

Your First Control System
-------------------------

Computed-torque control
~~~~~~~~~~~~~~~~~~~~~~~

.. note::
   The control module is pure NumPy/SciPy — it ships with the default
   install and does **not** require CUDA, a GPU, or any extras.

Control your robot with advanced algorithms:

.. code-block:: python

   from ManipulaPy.control import ManipulatorController

   controller = ManipulatorController(dynamics)

   # Current and desired robot states
   current_pos = np.zeros(6)
   current_vel = np.zeros(6)
   desired_pos = np.array([0.2, -0.1, 0.3, 0.0, 0.2, 0.0])
   desired_vel = np.zeros(6)

   # Auto-tune controller gains
   ultimate_gain = 50.0    # Experiment to find this
   ultimate_period = 0.5   # Measure from oscillations
   Kp, Ki, Kd = controller.tune_controller(ultimate_gain, ultimate_period, kind="PID")

   print("Auto-tuned gains:")
   print(f"   Kp: {Kp[0]:.2f}, Ki: {Ki[0]:.2f}, Kd: {Kd[0]:.2f}")

   # Compute control torques
   control_torques = controller.computed_torque_control(
       thetalistd=desired_pos,
       dthetalistd=desired_vel,
       ddthetalistd=np.zeros(6),
       thetalist=current_pos,
       dthetalist=current_vel,
       g=np.array([0, 0, -9.81]),
       dt=0.01,
       Kp=Kp, Ki=Ki, Kd=Kd
   )

   print(f"Control torques: {control_torques}")

Your First Vision System
------------------------

Detection and clustering
~~~~~~~~~~~~~~~~~~~~~~~~

.. note::
   The vision and perception modules pull in OpenCV, Ultralytics/YOLO,
   and PyTorch, which are *not* part of the default install. Install the
   ``[vision]`` extra first:

   .. code-block:: bash

      pip install "ManipulaPy[vision]"

Add eyes to your robot:

.. code-block:: python

   from ManipulaPy.vision import Vision
   from ManipulaPy.perception import Perception

   # Setup camera system
   camera_config = {
       "name": "workspace_camera",
       "translation": [0.0, 0.0, 1.0],  # 1m above workspace
       "rotation": [-135, 0, -90],       # Look down at 45°, towards +x
       "fov": 60,
       "distortion_coeffs": np.zeros(5, dtype=np.float32)
   }

   # Create vision system
   vision = Vision(camera_configs=[camera_config])
   perception = Perception(vision_instance=vision)

   # Detect objects in the workspace
   obstacle_points, cluster_labels = perception.detect_and_cluster_obstacles(
       camera_index=0,
       depth_threshold=3.0,  # Objects within 3m
       eps=0.1,              # Clustering parameter
       min_samples=3         # Minimum points per cluster
   )

   num_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
   print(f"Detected {len(obstacle_points)} obstacle points")
   print(f"Found {num_clusters} distinct objects")

What's Next
-----------

You now have a working robot system. These are the natural next steps:

.. raw:: html

   <div class="mp-grid">
      <div class="mp-card">
         <span class="mp-kicker">Fundamentals</span>
         <ul>
            <li><a href="../user_guide/Kinematics.html">Kinematics deep dive</a></li>
            <li><a href="../user_guide/Dynamics.html">Robot dynamics</a></li>
            <li><a href="../user_guide/Trajectory_Planning.html">Motion planning</a></li>
            <li><a href="../user_guide/Backends.html">Compute backends</a></li>
         </ul>
      </div>

      <div class="mp-card">
         <span class="mp-kicker">Tutorials</span>
         <ul>
            <li><a href="../tutorials/index.html">Notebook course</a></li>
            <li><a href="../tutorials/kinematics_guide.html">Kinematics walkthrough</a></li>
            <li><a href="../tutorials/dynamics_guide.html">Dynamics walkthrough</a></li>
         </ul>
      </div>

      <div class="mp-card">
         <span class="mp-kicker">API reference</span>
         <ul>
            <li><a href="../api/kinematics.html">kinematics</a></li>
            <li><a href="../api/dynamics.html">dynamics</a></li>
            <li><a href="../api/control.html">control</a></li>
            <li><a href="../api/path_planning.html">path_planning</a></li>
         </ul>
      </div>
   </div>

Common Issues
-------------

Installation problems
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   # If you get permission errors
   pip install --user manipulapy

   # If you need CUDA support
   pip install manipulapy[cuda]
   # Verify CUDA is available
   python -c "import cupy; print('CUDA available')"

Import errors
~~~~~~~~~~~~~

.. code-block:: python

   # If ManipulaPy modules aren't found
   import sys
   sys.path.append('/path/to/ManipulaPy')
   import ManipulaPy

Simulation failures
~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # If PyBullet simulation fails
   pip install pybullet

   # Test PyBullet installation
   import pybullet as p
   p.connect(p.DIRECT)
   print("PyBullet working")

Performance
~~~~~~~~~~~

.. code-block:: python

   # Check if CUDA acceleration is working
   try:
       import cupy
       print("CUDA acceleration available")
   except ImportError:
       print("Install CuPy for GPU acceleration")

Getting Help
------------

- Check the :doc:`../api/index` for exact signatures and defaults.
- Report bugs on `GitHub Issues <https://github.com/boelnasr/ManipulaPy/issues>`_.
- Contact the maintainers for anything the issue tracker cannot cover.

.. tip::
   Curious what changed in this release? See the
   `changelog <https://github.com/boelnasr/ManipulaPy/blob/main/CHANGELOG.md>`_
   for highlights — the unified compute backends and differentiable core math in
   v1.4, and the lightweight default install with ``[simulation]``, ``[urdf]``,
   ``[vision]`` and ``[ml]`` extras introduced in v1.3.2.
