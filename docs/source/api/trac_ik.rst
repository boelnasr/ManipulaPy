.. _api-trac-ik:

=====================
TRAC-IK API Reference
=====================

This page documents **ManipulaPy.kinematics.trac_ik**, an inverse kinematics
solver that runs damped least squares (DLS) from several start configurations
and, if none converges, sequential quadratic programming (SQP) once, from the
best DLS result. The import path ``ManipulaPy.trac_ik`` still works.

Most code calls it through
:meth:`ManipulaPy.kinematics.SerialManipulator.trac_ik`. Use
:func:`~ManipulaPy.kinematics.trac_ik.trac_ik_solve` for the same as a function,
and :class:`~ManipulaPy.kinematics.trac_ik.TracIKSolver` for your own forward
kinematics, Jacobian or error function.

.. tip::
   For conceptual explanations, see :doc:`../user_guide/Kinematics`.

**Example**::

   import numpy as np
   from ManipulaPy.ManipulaPy_data import get_robot_urdf
   from ManipulaPy.trac_ik import trac_ik_solve
   from ManipulaPy.urdf_processor import URDFToSerialManipulator

   robot = URDFToSerialManipulator(get_robot_urdf("ur5")).serial_manipulator
   T_target = robot.forward_kinematics(np.array([0.3, -1.2, 1.0, -0.8, 0.5, 0.2]))

   theta, success, seconds = trac_ik_solve(robot, T_target)
   if success:
       print(theta)

.. note::
   ``timeout`` is 0.2 s by default. By default the DLS starts run one after the
   other and share 80 % of it, and SQP gets the rest. The share of each start
   is chosen so that the last start is tried only if an earlier one gave up.
   Up to 75 ms, the rest is too short for SQP and DLS gets the whole time.
   With ``use_parallel=True`` the DLS starts run in threads, a solve can take
   longer than ``timeout``, and SQP is skipped when no time is left. Use the
   NumPy backend: under JAX the solver is much slower and often does not converge
   even with ``timeout=5.0``, unless ``theta0`` is close to the solution.

.. currentmodule:: ManipulaPy.kinematics.trac_ik

.. autofunction:: trac_ik_solve

.. autoclass:: TracIKSolver
   :members: solve

   .. automethod:: __init__
