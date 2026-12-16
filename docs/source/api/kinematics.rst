.. _api-kinematics:

=========================
Kinematics API Reference
=========================

This page documents **ManipulaPy.kinematics**, the module for manipulator kinematics computations.

.. tip::
   For conceptual explanations, see :doc:`../user_guide/Kinematics`.

.. contents::
   :local:
   :depth: 2
   :backlinks: none

-----------------------
SerialManipulator Class
-----------------------

.. currentmodule:: ManipulaPy.kinematics

.. autoclass:: SerialManipulator
   :no-members:
   :show-inheritance:

   Main class for serial manipulator kinematics using Product of Exponentials (PoE) formulation.

   .. rubric:: Constructor

   .. automethod:: __init__

      **Auto-computation:** Missing S_list or B_list computed from omega_list and r_list/b_list. A missing r_list is taken from S_list when S_list is given, otherwise it is empty and all joint axes pass through the origin (likewise b_list from B_list).

   .. rubric:: State Management

   .. automethod:: update_state

      **Purpose:** Updates internal state for stateful operations.

   .. rubric:: Forward Kinematics

   .. automethod:: forward_kinematics

      **Formula (Space):** T(θ) = e^{S₁θ₁} e^{S₂θ₂} ... e^{Sₙθₙ} M

      **Formula (Body):** T(θ) = M e^{B₁θ₁} e^{B₂θ₂} ... e^{Bₙθₙ}

      **Example:**
        >>> T = robot.forward_kinematics([0.1, 0.2, 0.3], frame="space")
        >>> position = T[:3, 3]  # Extract position
        >>> rotation = T[:3, :3]  # Extract rotation matrix

   .. automethod:: end_effector_pose

      **Components:** Position (meters) + Euler angles (radians)

   .. rubric:: Velocity Kinematics

   .. automethod:: jacobian

      **Structure:** J = [J_ω; J_v] where J_ω (rows 0-2) is the angular and J_v (rows 3-5) the linear velocity Jacobian, matching the screw-axis ordering [ω; v]. In the space frame J_v θ̇ is the twist's linear part, the velocity of the body point at the space-frame origin, not of the end effector: the end effector at p moves at (J_v - [p]× J_ω) θ̇. In the body frame J_v θ̇ is the end effector's velocity in its own axes.

      **Formula (Space):** J_s = [Ad_{T₁} S₁, Ad_{T₂} S₂, ..., Ad_{Tᵢ} Sᵢ, ...]

      **Formula (Body):** J_b = [Ad_{e^{-Bₙθₙ} ... e^{-Bᵢ₊₁θᵢ₊₁}} Bᵢ, ..., Bₙ]

   .. automethod:: end_effector_velocity

      **Formula:** V = J(θ) θ̇

   .. automethod:: joint_velocity

      **Formula:** θ̇ = J⁺(θ) V where J⁺ is Moore-Penrose pseudoinverse

   .. rubric:: Inverse Kinematics

   .. automethod:: iterative_inverse_kinematics

      **Parameters:**

        - **T_desired** (*numpy.ndarray*) -- Desired 4×4 transformation matrix
        - **thetalist0** (*array_like*) -- Initial guess for joint angles
        - **eomg** (*float*) -- Rotational error tolerance in radians (default: 1e-6)
        - **ev** (*float*) -- Translational error tolerance in meters (default: 1e-6)
        - **max_iterations** (*int*) -- Maximum iterations (default: 10000)
        - **plot_residuals** (*bool*) -- Save a convergence plot to ``png_name`` (default: False)
        - **damping** (*float*) -- Damped-least-squares damping factor (default: 0.02)
        - **step_cap** (*float*) -- Maximum joint step norm per iteration in radians (default: 0.3)
        - **png_name** (*str*) -- File name for the residual plot (default: "ik_residuals.png")
        - **weight_orientation** (*float*) -- Weight on the rotational rows of each least-squares step (default: 1.0)
        - **weight_position** (*float*) -- Weight on the translational rows of each least-squares step (default: 1.0)
        - **adaptive_tuning** (*bool*) -- Adapt damping and step cap during the run (default: False)
        - **backtracking** (*bool*) -- Line search over step scales (default: False)

      **Returns:**

        - **thetalist** (*numpy.ndarray*) -- Solution joint angles
        - **success** (*bool*) -- Convergence status
        - **num_iterations** (*int*) -- Iterations used

      **Algorithm:** Damped least squares on the space-frame Jacobian (SVD-based), with the step norm capped at ``step_cap`` and joint-limit clipping

      **Update:** θₖ₊₁ = clip(θₖ + Δθ), with Δθ = J⁺_λ(θₖ) V_error, where J⁺_λ is the damped pseudoinverse

      **Convergence:** ||V_trans|| < ev AND ||V_rot|| < eomg


--------------
Usage Examples
--------------

**Basic Setup**::

   from ManipulaPy.kinematics import SerialManipulator
   import numpy as np
   
   # Define robot parameters
   M = np.array([[1, 0, 0, 0.5],
                 [0, 1, 0, 0.0],
                 [0, 0, 1, 0.3],
                 [0, 0, 0, 1]])
   
   # One column per joint (3×n): joint 1 about Z, joints 2 and 3 about Y
   omega_list = np.array([[0, 0, 0],
                          [0, 1, 1],
                          [1, 0, 0]])
   
   robot = SerialManipulator(M_list=M, omega_list=omega_list)

**Forward Kinematics**::

   # Compute end-effector pose
   joint_angles = [0.5, -0.3, 0.8]
   T = robot.forward_kinematics(joint_angles, frame="space")
   
   print(f"Position: {T[:3, 3]}")
   print(f"Orientation:\n{T[:3, :3]}")
   
   # Get pose as [x, y, z, roll, pitch, yaw]
   pose = robot.end_effector_pose(joint_angles)

**Jacobian and Velocities**::

   # Compute Jacobian matrix
   J = robot.jacobian(joint_angles, frame="space")
   print(f"Jacobian shape: {J.shape}")
   
   # Forward velocity kinematics
   joint_velocities = [0.1, 0.2, -0.1]
   ee_velocity = robot.end_effector_velocity(joint_angles, joint_velocities)
   
   # Inverse velocity kinematics
   desired_velocity = [0.05, 0.0, 0.1, 0.0, 0.0, 0.2]
   required_joint_vel = robot.joint_velocity(joint_angles, desired_velocity)

**Inverse Kinematics**::

   # Define target pose
   T_target = np.array([[0, -1, 0, 0.3],
                        [1,  0, 0, 0.2],
                        [0,  0, 1, 0.4],
                        [0,  0, 0, 1]])
   
   # Solve inverse kinematics
   initial_guess = [0, 0, 0]
   solution, success, iterations = robot.iterative_inverse_kinematics(
       T_desired=T_target,
       thetalist0=initial_guess,
       eomg=1e-6,
       ev=1e-6,
       plot_residuals=True
   )
   
   if success:
       print(f"IK converged in {iterations} iterations")
       print(f"Solution: {solution}")
   else:
       print("IK failed to converge")

**State Management**::

   # Update robot state
   current_positions = [0.1, 0.2, 0.3]
   current_velocities = [0.05, 0.1, 0.0]
   
   robot.update_state(current_positions, current_velocities)
   
   # Access current state
   print(f"Current positions: {robot.joint_positions}")
   print(f"Current velocities: {robot.joint_velocities}")

**Joint Limits**::

   # Define joint limits
   joint_limits = [(-np.pi, np.pi),      # Joint 1: ±180°
                   (-np.pi/2, np.pi/2),   # Joint 2: ±90°
                   (-np.pi/4, np.pi/4)]   # Joint 3: ±45°
   
   robot = SerialManipulator(
       M_list=M,
       omega_list=omega_list,
       joint_limits=joint_limits
   )
   
   # Limits are enforced during IK solving

------------
Key Features
------------

- **Product of Exponentials** formulation for robust kinematics

- **Dual frame support** (space and body frames) for flexibility

- **Automatic screw axis** computation from joint parameters

- **Damped least squares** IK with singularity handling

- **Joint limit enforcement** during inverse kinematics

- **Comprehensive velocity** kinematics with pseudoinverse

- **Convergence visualization** for debugging IK problems

-----------------------
Mathematical Background
-----------------------

**Screw Theory Foundation:**

  - Uses 6D twist vectors to represent joint motion
  - Exponential coordinates for robust orientation handling
  - Adjoint transformations for frame conversions

**Jacobian Computation:**

  - Space Jacobian: J_s = [Ad_{T₁} S₁, ..., Ad_{Tᵢ} Sᵢ, ...]
  - Body Jacobian: J_b computed via inverse transformations
  - Pseudoinverse used for redundant/singular configurations

**Inverse Kinematics:**

  - Newton-Raphson iteration in twist coordinates
  - Separate convergence criteria for translation and rotation
  - Damped least squares with a capped step norm (``damping=0.02``, ``step_cap=0.3`` rad by default)

--------
See Also
--------

- :doc:`dynamics` -- Dynamics computations building on kinematics
- :doc:`control` -- Controllers using kinematic models
- :doc:`path_planning` -- Trajectory generation with kinematic constraints
- :doc:`../user_guide/Kinematics` -- Conceptual overview and theory
