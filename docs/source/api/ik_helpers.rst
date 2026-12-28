.. _api-ik-helpers:

========================
IK Helpers API Reference
========================

This page documents **ManipulaPy.kinematics.ik_helpers**: start configurations
for iterative inverse kinematics, a cache of earlier solutions, and a solver loop
that tries several starts. The import path ``ManipulaPy.ik_helpers`` still works.

:meth:`ManipulaPy.kinematics.SerialManipulator.smart_inverse_kinematics` uses
these functions through its ``strategy`` argument. Call them directly to choose a
start for a solver of your own.

.. tip::
   For conceptual explanations, see :doc:`../user_guide/Kinematics`.

**Example**::

   import numpy as np
   from ManipulaPy.ik_helpers import IKInitialGuessCache, workspace_heuristic_guess
   from ManipulaPy.ManipulaPy_data import get_robot_urdf
   from ManipulaPy.urdf_processor import URDFToSerialManipulator

   robot = URDFToSerialManipulator(get_robot_urdf("ur5")).serial_manipulator
   T_target = robot.forward_kinematics(np.array([0.3, -1.2, 1.0, -0.8, 0.5, 0.2]))

   start = workspace_heuristic_guess(T_target, 6, robot.joint_limits)
   theta, success, iterations = robot.iterative_inverse_kinematics(T_target, start)

   cache = IKInitialGuessCache(max_size=200)
   if success:
       cache.add(T_target, theta)  # a start for the next target close to this one

.. currentmodule:: ManipulaPy.kinematics.ik_helpers

Start Configurations
--------------------

.. autofunction:: workspace_heuristic_guess
.. autofunction:: extrapolate_from_current
.. autofunction:: midpoint_of_limits
.. autofunction:: random_in_limits

Cache
-----

.. autoclass:: IKInitialGuessCache
   :members:

   .. automethod:: __init__

Multi-Start Solver
------------------

.. autofunction:: adaptive_multi_start_ik
