#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Host-side collision avoidance and planning mixin - ManipulaPy"""

from . import _kernels as _runtime
from ._kernels import List, np


class _CollisionMixin:
    def _apply_collision_avoidance_gpu(
        self, traj_pos: np.ndarray, thetaend: np.ndarray
    ) -> np.ndarray:
        """Report self-collisions on the CUDA-enabled path.

        The check runs on the host, so this is the CPU routine. Kept as a
        distinct dispatch target so the GPU/CPU planning code paths stay
        symmetric.

        Args:
            traj_pos: (N, num_joints) ndarray of joint positions (rad).
            thetaend: (num_joints,) ndarray of goal joint angles (rad), unused.

        Returns:
            np.ndarray: ``traj_pos``, unchanged.
        """
        return self._apply_collision_avoidance_cpu(traj_pos, thetaend)

    def _apply_collision_avoidance_cpu(
        self, traj_pos: np.ndarray, thetaend: np.ndarray
    ) -> np.ndarray:
        """Warn about self-colliding samples; no sample is moved.

        Moving single samples in joint space breaks the time scaling: positions
        jump and no longer match the velocities and accelerations.

        Args:
            traj_pos: (N, num_joints) ndarray of joint positions (rad).
            thetaend: (num_joints,) ndarray of goal joint angles (rad), unused.

        Returns:
            np.ndarray: ``traj_pos``, unchanged.
        """
        backend = _runtime.get_backend()
        # The collision checker is a host NumPy boundary: cross it once.
        colliding = [
            i
            for i, step in enumerate(backend.to_numpy(traj_pos))
            if self.collision_checker.check_collision(step)
        ]
        if colliding:
            _runtime.logger.warning(
                "Self-collision in %d of %d trajectory samples (first at index %d; "
                "start collides: %s, goal collides: %s). The trajectory is returned "
                "unchanged; ManipulaPy.motion_planner.plan_motion plans around "
                "obstacles.",
                len(colliding),
                len(traj_pos),
                colliding[0],
                colliding[0] == 0,
                colliding[-1] == len(traj_pos) - 1,
            )
        return traj_pos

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
