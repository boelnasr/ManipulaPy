#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Host-side collision avoidance and planning mixin - ManipulaPy"""

import time
from typing import Any, Callable, Optional, Tuple

from ..collision import _BLOCK
from ..motion_planner import MotionPlan, PlanningError, plan_motion
from ..potential_field.collision import _checks_together
from . import _kernels as _runtime
from ._host import host_compute
from ._kernels import List, np

# Time to find a way around a self-collision, s. One check takes about 0.2 ms
# (UR5, iiwa14, xArm6), 0.4 ms for a Panda arm, which is checked with its
# gripper closed and open, and a successful search up to about 3 s, of which
# shortening the path needs up to 0.8 s. The planner gives that a quarter of the
# time, and a search that the deadline cuts short is not repeatable. A problem
# without a solution takes the whole time.
_REPAIR_TIMEOUT = 10.0
_REPAIR_ATTEMPTS = 3  # a finer search each time the returned samples collide
_REPAIR_STEP = 0.05  # rad between two checks, as plan_motion uses by default

_Motion = Tuple[np.ndarray, np.ndarray, np.ndarray]


def _resample(plan: MotionPlan, N: int, Tf: float) -> _Motion:
    """``N`` samples over ``Tf`` s of the planned motion, scaled uniformly in time.

    Between two planner samples the motion is the cubic (Hermite) polynomial of
    their positions and velocities, and the returned velocities and accelerations
    are its derivatives, so the three belong to one motion. The planner's
    accelerations jump where pieces of the path meet: interpolating them would
    not fit the velocities.
    """
    times = plan.times
    at = np.linspace(0.0, times[-1], N)
    i = np.clip(np.searchsorted(times, at, side="right") - 1, 0, len(times) - 2)
    h = (times[i + 1] - times[i])[:, None]
    u = (at - times[i])[:, None] / h
    p0, p1 = plan.positions[i], plan.positions[i + 1]
    v0, v1 = plan.velocities[i], plan.velocities[i + 1]
    c2 = 3 * (p1 - p0) / h - 2 * v0 - v1
    c3 = v0 + v1 - 2 * (p1 - p0) / h
    positions = p0 + h * u * (v0 + u * (c2 + u * c3))
    velocities = v0 + u * (2 * c2 + 3 * c3 * u)
    velocities[[0, -1]] = 0.0  # at rest, without rounding error
    accelerations = (2 * c2 + 6 * c3 * u) / h
    rate = times[-1] / Tf
    return positions, velocities * rate, accelerations * rate**2


def _colliding_samples(checker: Any, positions: np.ndarray) -> List[int]:
    """Indices of the (N, n) ``positions`` that ``checker`` reports."""
    if _checks_together(checker):
        return np.flatnonzero(checker._colliding(positions)).tolist()
    return [i for i, step in enumerate(positions) if checker.check_collision(step)]


def _all_free(checker: Any, positions: np.ndarray) -> bool:
    """Whether ``checker`` reports none of the (N, n) ``positions``."""
    if _checks_together(checker):
        # In blocks: a rejected detour needs no further samples.
        return not any(
            checker._colliding(positions[start : start + _BLOCK]).any()
            for start in range(0, len(positions), _BLOCK)
        )
    # One at a time, up to the first that collides.
    return not any(checker.check_collision(q) for q in positions)


def _chords_are_free(
    is_free: Callable[[np.ndarray], bool], positions: np.ndarray
) -> bool:
    """Whether the straight lines between neighbouring samples are free.

    With few samples the lines cut the corners of a detour: the samples can all
    be free while the motion through them is not.
    """
    for a, b in zip(positions[:-1], positions[1:]):
        steps = int(np.ceil(np.abs(b - a).max() / _REPAIR_STEP))
        if not all(is_free(a + (b - a) * (i / steps)) for i in range(1, steps)):
            return False
    return True


def _find_detour(
    checker: Any, requested: np.ndarray, joint_limits: np.ndarray, Tf: float
) -> Tuple[Optional[_Motion], str]:
    """A free motion between the ends of ``requested`` (N, n), rad, in ``Tf`` s.

    Returns the float32 positions, velocities and accelerations, or None and the
    reason why there is none.
    """
    N, size = requested.shape
    # Rounded to float32 like the samples, so that the ends are inside.
    limits = np.asarray(joint_limits[:size], dtype=np.float32).astype(float)
    if not np.isfinite(limits).all():
        return None, "the joint limits are not finite"

    def is_free(q: np.ndarray) -> bool:
        return not checker.check_collision(q)

    deadline = time.monotonic() + _REPAIR_TIMEOUT
    for seed in range(_REPAIR_ATTEMPTS):
        try:
            # Only the shape of the planned motion matters, because it is scaled
            # to Tf afterwards. So 1 rad/s and 1 rad/s^2 for every joint: equal,
            # neutral values, as the planner has no velocity limits of the robot.
            plan = plan_motion(
                requested[0],
                requested[-1],
                is_free,
                joint_limits=limits,
                velocity_limits=np.ones(size),
                acceleration_limits=np.ones(size),
                max_joint_step=_REPAIR_STEP / 2**seed,
                timeout=max(deadline - time.monotonic(), 1e-9),
                seed=seed,
            )
        except PlanningError as error:
            return None, f"no path was found ({error.reason})"
        positions, velocities, accelerations = (
            value.astype(np.float32) for value in _resample(plan, N, Tf)
        )
        np.clip(positions, *limits.T.astype(np.float32), out=positions)
        positions[[0, -1]] = requested[[0, -1]]
        # The planner has checked its own samples, not these.
        if _all_free(checker, positions) and _chords_are_free(is_free, positions):
            return (positions, velocities, accelerations), ""
    return None, f"no detour stayed free with {N} samples"


class _CollisionMixin:
    def _apply_collision_avoidance_gpu(
        self, traj_pos: Any, traj_vel: Any, traj_acc: Any, Tf: float
    ) -> Tuple[Any, Any, Any]:
        """Avoid self-collisions on the CUDA-enabled path.

        The check and the search run on the host, so this is the CPU routine.
        Kept as a distinct dispatch target so the GPU/CPU planning code paths
        stay symmetric.

        Args:
            traj_pos: (N, num_joints) joint positions, rad.
            traj_vel: (N, num_joints) joint velocities, rad/s.
            traj_acc: (N, num_joints) joint accelerations, rad/s^2.
            Tf (float): Duration of the trajectory, s.

        Returns:
            tuple: Positions, velocities and accelerations.
        """
        return self._apply_collision_avoidance_cpu(traj_pos, traj_vel, traj_acc, Tf)

    def _apply_collision_avoidance_cpu(
        self, traj_pos: Any, traj_vel: Any, traj_acc: Any, Tf: float
    ) -> Tuple[Any, Any, Any]:
        """Replace a self-colliding trajectory by a detour, if one is found.

        The detour comes from :func:`ManipulaPy.motion_planner.plan_motion`. It
        has the same start, goal, number of samples and duration, and is at rest
        at both ends; it does not keep the cubic or quintic time scaling. Single
        samples are never moved: either all three arrays are replaced or none.

        Args:
            traj_pos: (N, num_joints) joint positions, rad.
            traj_vel: (N, num_joints) joint velocities, rad/s.
            traj_acc: (N, num_joints) joint accelerations, rad/s^2.
            Tf (float): Duration of the trajectory, s.

        Returns:
            tuple: Positions, velocities and accelerations. The arguments
            themselves if no sample collides or there is no detour.
        """
        backend = _runtime.get_backend()
        # The checker and the planner are host NumPy code: cross over once.
        positions = backend.to_numpy(traj_pos)
        with host_compute(backend):
            colliding = _colliding_samples(self.collision_checker, positions)
            if not colliding:
                return traj_pos, traj_vel, traj_acc
            start = colliding[0] == 0
            goal = colliding[-1] == len(positions) - 1
            if start or goal:
                motion, reason = None, "the start or the goal collides"
            else:
                motion, reason = _find_detour(
                    self.collision_checker, positions, self.joint_limits, Tf
                )

        report = (
            f"Self-collision in {len(colliding)} of {len(positions)} trajectory "
            f"samples (first at index {colliding[0]}; start collides: {start}, "
            f"goal collides: {goal})."
        )
        if motion is None:
            _runtime.logger.warning(
                "%s The requested trajectory is returned unchanged: %s.",
                report,
                reason,
            )
            return traj_pos, traj_vel, traj_acc
        _runtime.logger.warning(
            "%s The returned trajectory is a detour, not the requested path. Its "
            "highest joint speed is %.3g rad/s, on the requested path %.3g rad/s.",
            report,
            np.abs(motion[1]).max(),
            np.abs(backend.to_numpy(traj_vel)).max(),
        )
        return tuple(backend.asarray(value) for value in motion)

    def plan_trajectory(
        self, start_position, target_position, obstacle_points
    ) -> List[List[float]]:
        """
        Interpolate in joint space from start to target (6 configurations).

        This does not avoid obstacles in the workspace. To plan around them, use
        :func:`ManipulaPy.motion_planner.plan_motion`.

        Args:
            start_position (list): Initial joint configuration, rad.
            target_position (list): Desired joint configuration, rad.
            obstacle_points (list): Joint configurations (rad), not points in
                the workspace. If given, the returned configurations, the first
                included, are nudged by a joint-space potential field; further
                steps for a self-collision are never applied to the first. The
                result is not guaranteed to stay clear of them. May be empty.

        Returns:
            list: Joint trajectory as a list of joint configurations, rad.
        """
        _runtime.logger.info(
            f"Planning trajectory from {len(start_position)} to "
            f"{len(target_position)} DOF"
        )

        # Enhanced trajectory planning with multiple waypoints
        # This is a simple interpolation - can be extended with RRT*, PRM, etc.
        num_waypoints = 5
        joint_trajectory = []

        backend = _runtime.get_backend()
        start_pos = backend.asarray(start_position)
        target_pos = backend.asarray(target_position)
        # The potential field and collision checker are host NumPy boundaries.
        # Keep host copies of the goal and obstacles so every field/checker call
        # and the gradient nudge stay on the host (no backend-native / NumPy
        # mixed arithmetic), then re-enter the backend with the result.
        target_host = backend.to_numpy(target_pos)

        for i in range(num_waypoints + 1):
            alpha = i / num_waypoints
            waypoint = (1 - alpha) * start_pos + alpha * target_pos

            # Simple collision avoidance - move away from obstacles.
            if obstacle_points and self.potential_field:
                waypoint_host = backend.to_numpy(waypoint)
                obstacles_host = [backend.to_numpy(o) for o in obstacle_points]
                for _ in range(10):  # Max adjustment iterations
                    gradient = self.potential_field.compute_gradient(
                        waypoint_host, target_host, obstacles_host
                    )
                    # Host arithmetic at the waypoint dtype (no in-place writes)
                    waypoint_host = _runtime.np.asarray(
                        waypoint_host - 0.01 * gradient, dtype=waypoint_host.dtype
                    )

                    # Check if waypoint is collision-free; without a checker
                    # one step is taken. So does the start (i == 0): the robot
                    # is there, a self-collision report must not move it.
                    if not (
                        i
                        and self.collision_checker
                        and self.collision_checker.check_collision(waypoint_host)
                    ):
                        break
                waypoint = backend.asarray(waypoint_host)

            joint_trajectory.append(backend.to_numpy(waypoint).tolist())

        _runtime.logger.info(
            f"Planned trajectory with {len(joint_trajectory)} waypoints"
        )
        return joint_trajectory
