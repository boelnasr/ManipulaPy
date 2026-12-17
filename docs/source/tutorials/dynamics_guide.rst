Dynamics Tutorial  
=================

This tutorial covers robot dynamics and physics simulation using ManipulaPy.

Introduction
------------

Robot dynamics deals with the relationship between forces, torques, and motion.

Mass Matrix Computation
-----------------------

The examples build a ``ManipulatorDynamics`` object for the seven arm joints
of the bundled Franka Panda URDF (angles in radians, torques in N·m). The
default Panda tip, ``panda_leftfinger``, adds the prismatic finger joint and
gives an eight-joint model. Ending the chain at ``panda_hand`` keeps the seven
arm joints, so it matches the seven-element inputs below.
``URDF.to_manipulator_dynamics()`` and ``URDFToSerialManipulator`` take no
``tip_link``, so build the model from ``extract_screw_axes``.

.. note::
   The bundled Panda URDF has no ``<inertial>`` tags, so every link uses a
   unit placeholder spatial inertia (``np.eye(6)``). The results below show
   the API calls and shapes; they are not physical Panda torques.

.. code-block:: python

    import numpy as np
    from ManipulaPy.dynamics import ManipulatorDynamics
    from ManipulaPy.ManipulaPy_data import get_robot_urdf
    from ManipulaPy.urdf import URDF
    from ManipulaPy.utils import extract_omega_list, extract_r_list

    panda = URDF.load(get_robot_urdf("panda"))
    params = panda.extract_screw_axes(tip_link="panda_hand")  # 7 arm joints
    S = params["S_list"]  # shape (6, 7)
    dynamics = ManipulatorDynamics(
        M_list=params["M"],
        omega_list=extract_omega_list(S),
        r_list=extract_r_list(S),
        b_list=None,
        S_list=S,
        B_list=params["B_list"],
        Glist=params["G_list"],
        Mlist_per_link=params["Mlist_per_link"],
    )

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
