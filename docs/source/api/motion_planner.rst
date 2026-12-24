.. _api-motion-planner:

===============================
Motion Planner API Reference
===============================

``ManipulaPy.motion_planner`` finds a joint-space motion around obstacles and
returns it with timing. You supply the validity check. The module uses host
NumPy (``float64``) whatever compute backend is active, and needs no extra
dependency. For an example, see "Planning around obstacles" in
:doc:`../user_guide/Path_Planning`.

.. versionadded:: 1.5.1

Behaviour
---------

- Bad arguments raise ``ValueError`` before ``is_valid`` is called.
- No solution raises ``PlanningError`` with ``reason`` ``"start_invalid"``,
  ``"goal_invalid"`` or ``"timeout"``. A timeout does not prove that no path
  exists.
- ``goal`` is one configuration ``(n,)`` or several alternatives ``(m, n)``, for
  example all IK solutions of one pose. Each must lie inside ``joint_limits``.
  The motion ends exactly at one of them, which ``positions[-1]`` tells you.
  Blocked goals are dropped; ``"goal_invalid"`` means that all are blocked.
- Straight lines are tried first, the fastest first. If none is free, one search
  grows from all goals at once. It does not look for the nearest goal.
- ``attempts`` asks for up to that many confirmed motions and returns the one
  with the shortest duration, ``times[-1]``. The call ends earlier when no goal
  can be reached faster, or at ``timeout`` with the best motion so far. A large
  value with a chosen ``timeout`` therefore means: keep improving until the time
  is up. It does not give an optimal motion.
- The checks grow roughly in proportion to ``attempts``. About 4 is a reasonable
  start.
- Several goals mainly help when you do not know which of them can be reached.
  With ``attempts=1`` the first motion found is returned, which may end at a far
  goal; ask for more attempts to choose well among them.
- "No goal can be reached faster" means that the confirmed duration is within
  0.1 % of the smallest time any goal's slowest joint would need moving on its
  own. A coarse timing grid can make a short straight move
  slower than this bound, so the search continues in that case.
  A free straight line often meets this, but not when one joint's speed limit
  and another joint's acceleration limit set its duration; further attempts are
  then made.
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
- The motion starts and ends at rest, exactly at ``start`` and a goal. If
  ``start`` equals a goal, the plan has one sample at time 0.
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
