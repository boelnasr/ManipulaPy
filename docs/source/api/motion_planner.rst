.. _api-motion-planner:

===============================
Motion Planner API Reference
===============================

``ManipulaPy.motion_planner`` finds a joint-space motion around obstacles and
returns it with timing. You supply the validity check. The module uses host
NumPy (``float64``) whatever compute backend is active, and needs no extra
dependency. For an example, see "Planning around obstacles" in
:doc:`../user_guide/Path_Planning`.

Behaviour
---------

- Bad arguments raise ``ValueError`` before ``is_valid`` is called.
- No solution raises ``PlanningError`` with ``reason`` ``"start_invalid"``,
  ``"goal_invalid"`` or ``"timeout"``. A timeout does not prove that no path
  exists.
- Every returned position has passed ``is_valid``, exactly as returned. If one
  is blocked, the planner plans again, using finer steps if that keeps
  happening. If it cannot confirm a motion within ``timeout``, it raises
  ``PlanningError`` with ``reason`` ``"timeout"``. It never returns an
  unconfirmed motion.
- A falsy result from ``is_valid``, including ``None``, means blocked.
- Exceptions from ``is_valid`` are passed on unchanged. Raise from the check to
  cancel.
- ``timeout`` is tested before every check. One slow check can overrun it, and
  computing the timing between checks is not interrupted.
- Each returned sample costs one call of ``is_valid``. A very small
  ``sample_period`` or a slow check needs a longer ``timeout``.
- The motion starts and ends at rest, exactly at ``start`` and ``goal``. If they
  are equal, the plan has one sample at time 0.
- The same ``seed`` and check results give the same plan, unless the deadline
  cuts the search or the smoothing short.
- Joints move between their limits and never wrap around. Continuous joints need
  finite limits.

Limitations
-----------

- The path is checked at points where no joint moves more than
  ``max_joint_step`` from one to the next. An obstacle thinner than such a step
  can be missed if no returned sample hits it either.
- Contact between two samples or two path checks is still possible in theory.
  For a real robot, include a safety margin in ``is_valid``.
- Jerk and torque are not limited.
- Take ``acceleration_limits`` from the robot's data sheet. URDF files do not
  contain them.

Reference
---------

.. currentmodule:: ManipulaPy.motion_planner

.. autofunction:: plan_motion

.. autoclass:: MotionPlan

.. autoexception:: PlanningError
