Dynamics Tutorial  
=================

This tutorial covers robot dynamics and physics simulation using ManipulaPy.

Introduction
------------

Robot dynamics deals with the relationship between forces, torques, and motion.

Mass Matrix Computation
-----------------------

The processor builds a ``ManipulatorDynamics`` object from the bundled Franka
Panda URDF (seven arm joints; angles in radians, torques in N·m).

.. code-block:: python

    import numpy as np
    from ManipulaPy.ManipulaPy_data import get_robot_urdf
    from ManipulaPy.urdf_processor import URDFToSerialManipulator

    processor = URDFToSerialManipulator(
        get_robot_urdf("panda"), backend="builtin", load_meshes=False
    )
    dynamics = processor.dynamics  # ManipulatorDynamics

    # Compute mass matrix, shape (7, 7)
    joint_angles = np.array([0.0, -0.3, 0.0, -2.0, 0.0, 1.7, 0.785])
    M = dynamics.mass_matrix(joint_angles)

Inverse Dynamics
----------------

.. code-block:: python

    # Compute required torques, shape (7,)
    joint_velocities = np.zeros(7)
    joint_accelerations = np.array([1.0, 0.5, 0.3, 0.2, 0.1, 0.0, 0.0])
    gravity = [0, 0, -9.81]  # m/s^2, base frame
    external_forces = np.zeros(6)  # tip wrench (torque, force)

    torques = dynamics.inverse_dynamics(
        joint_angles,
        joint_velocities,
        joint_accelerations,
        gravity,
        external_forces,
    )

Forward Dynamics
----------------

.. code-block:: python

    # Joint accelerations produced by the applied torques, shape (7,)
    accelerations = dynamics.forward_dynamics(
        joint_angles,
        joint_velocities,
        torques,
        gravity,
        external_forces,
    )

See Also
--------

- :doc:`../user_guide/Dynamics` - Complete dynamics guide
- :doc:`../api/dynamics` - Dynamics API reference
