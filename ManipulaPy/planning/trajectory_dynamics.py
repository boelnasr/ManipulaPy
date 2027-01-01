#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Inverse/forward dynamics trajectory mixin - ManipulaPy"""

from .._joint_limits import _stop_velocity
from ..dynamics import ManipulatorDynamics, rnea
from . import _kernels as _runtime
from ._host import host_model, on_host
from ._kernels import Any, Dict, Tuple, np


def _as_numpy_dtype(backend, dtype):
    """NumPy dtype equivalent of a backend-native dtype handle.

    ``np.can_cast`` only understands NumPy dtypes and raises ``TypeError`` on a
    backend-native handle such as ``torch.float64``. Round-tripping a zero-size
    array through the backend maps any backend dtype onto its NumPy equivalent
    without copying data.
    """
    return backend.to_numpy(backend.zeros((0,), dtype=dtype)).dtype


def _can_cast_same_kind(backend, source_dtype, target_dtype) -> bool:
    """True iff ``source_dtype`` casts to ``target_dtype`` under NumPy's
    ``same_kind`` rule, for dtypes of any backend."""
    return _runtime.np.can_cast(
        _as_numpy_dtype(backend, source_dtype),
        _as_numpy_dtype(backend, target_dtype),
        casting="same_kind",
    )


# What rnea._inverse_dynamics_batch stands in for.
_BATCHED_METHODS = tuple(
    (name, getattr(ManipulatorDynamics, name))
    for name in ("inverse_dynamics", "_rnea", "jacobian")
)


def _in_one_pass(
    backend: Any,
    dynamics: Any,
    motion: Tuple[Any, Any, Any],
    gravity_vector: Any,
    Ftip: Any,
) -> bool:
    """Whether the samples of ``motion`` (q, dq, ddq) can be computed together.

    Only for the library's own model and methods on NumPy, with inputs that no
    sample can reject. Everything else is computed one sample at a time.
    """
    if (
        type(backend).__name__ != "NumpyBackend"
        or type(dynamics) is not ManipulatorDynamics
        or any(
            getattr(dynamics, name) != method.__get__(dynamics)
            for name, method in _BATCHED_METHODS
        )
        or dynamics.Mlist_per_link is None
    ):
        return False
    S = dynamics.S_list
    if not (isinstance(S, np.ndarray) and S.dtype == np.float64 and S.ndim == 2):
        return False
    vectors = [np.asarray(gravity_vector), np.asarray(Ftip)]
    shape = getattr(motion[0], "shape", ())
    n = S.shape[1]
    return (
        all(
            type(value) is np.ndarray
            and value.shape == shape
            and value.dtype.kind in "fiu"
            for value in motion
        )
        and len(shape) == 2
        and shape[1] == n > 0
        and min(len(dynamics.Mlist_per_link), len(dynamics.Glist)) >= n
        and all(
            value.shape == (size,)
            and value.dtype.kind in "fiu"
            and np.isfinite(value).all()
            for value, size in zip(vectors, (3, 6))
        )
    )


class _DynamicsMixin:
    def inverse_dynamics_trajectory(
        self,
        thetalist_trajectory,
        dthetalist_trajectory,
        ddthetalist_trajectory,
        gravity_vector=None,
        Ftip=None,
    ) -> np.ndarray:
        """
        Compute the joint torques along a trajectory.

        Runs on the CPU path whatever ``cuda_threshold`` is: the CUDA
        inverse-dynamics kernel is a deprecated placeholder.

        Args:
            thetalist_trajectory (np.ndarray): Joint angles over the trajectory.
            dthetalist_trajectory (np.ndarray): Joint velocities over the
                trajectory.
            ddthetalist_trajectory (np.ndarray): Joint accelerations over the
                trajectory.
            gravity_vector (np.ndarray, optional): Gravity vector affecting the system.
            Ftip (list, optional): External forces applied at the end effector.

        Returns:
            np.ndarray: Array of joint torques required to follow the trajectory.
        """
        if gravity_vector is None:
            gravity_vector = _runtime.np.array([0, 0, -9.81])
        if Ftip is None:
            Ftip = [0, 0, 0, 0, 0, 0]

        num_points = thetalist_trajectory.shape[0]
        num_joints = thetalist_trajectory.shape[1]

        _runtime.logger.info(
            f"Computing inverse dynamics: {num_points} points, {num_joints} joints"
        )

        return self._inverse_dynamics_cpu(
            thetalist_trajectory,
            dthetalist_trajectory,
            ddthetalist_trajectory,
            gravity_vector,
            Ftip,
        )

    @on_host
    def _inverse_dynamics_cpu(
        self,
        thetalist_trajectory,
        dthetalist_trajectory,
        ddthetalist_trajectory,
        gravity_vector,
        Ftip,
    ) -> np.ndarray:
        """CPU-based inverse dynamics over a trajectory.

        Two or more points of a ``ManipulatorDynamics`` on NumPy are computed
        together, in blocks. Otherwise, and for a point that is not finite or a
        block that raises, ``self.dynamics.inverse_dynamics`` is called at each
        point (using zero torques for any point that raises). The result is
        clipped to ``self.torque_limits``.

        Args:
            thetalist_trajectory: (num_points, num_joints) ndarray of joint
                angles, radians.
            dthetalist_trajectory: (num_points, num_joints) ndarray of joint
                velocities, rad/s.
            ddthetalist_trajectory: (num_points, num_joints) ndarray of joint
                accelerations, rad/s^2.
            gravity_vector: (3,) ndarray of gravitational acceleration, m/s^2.
            Ftip: length-6 sequence of the external wrench at the end effector.

        Returns:
            np.ndarray: (num_points, num_joints) array of joint torques,
            clipped to the configured torque limits.
        """
        backend = _runtime.get_backend()
        dynamics = host_model(self.dynamics)
        start_time = _runtime.time.time()

        num_points = thetalist_trajectory.shape[0]
        num_joints = thetalist_trajectory.shape[1]

        def torques_at(i):
            try:
                torques = dynamics.inverse_dynamics(
                    thetalist_trajectory[i],
                    dthetalist_trajectory[i],
                    ddthetalist_trajectory[i],
                    gravity_vector,
                    Ftip,
                )
                return backend.asarray(torques, dtype=backend.float32)
            except Exception as e:
                _runtime.logger.warning(f"Error in inverse dynamics at point {i}: {e}")
                # Use zero torques for problematic points
                return backend.zeros((num_joints,), dtype=backend.float32)

        motion = (
            thetalist_trajectory,
            dthetalist_trajectory,
            ddthetalist_trajectory,
        )
        together = False
        if num_points > 1:  # a single sample is faster on its own
            try:
                together = _in_one_pass(backend, dynamics, motion, gravity_vector, Ftip)
            except Exception:
                pass  # inputs it cannot read: the loop below warns per sample
        if together:
            torques_trajectory = np.empty((num_points, num_joints), dtype=np.float32)
            for first in range(0, num_points, rnea._BLOCK):
                block = slice(first, first + rnea._BLOCK)
                part = [value[block] for value in motion]
                finite = np.logical_and.reduce(
                    [np.isfinite(value).all(axis=1) for value in part]
                )
                rows = first + np.flatnonzero(finite)
                alone = first + np.flatnonzero(~finite)
                try:
                    torques_trajectory[rows] = rnea._inverse_dynamics_batch(
                        dynamics,
                        *(value[finite] for value in part),
                        gravity_vector,
                        Ftip,
                    )
                except Exception:
                    # One at a time, to find the samples that raise.
                    alone = range(first, first + len(finite))
                for i in alone:
                    torques_trajectory[i] = torques_at(i)
        else:
            # Compute each waypoint's torques, then stack (no in-place row writes).
            torque_rows = [torques_at(i) for i in range(num_points)]
            if torque_rows:
                torques_trajectory = backend.stack(torque_rows)
            else:
                # Base preallocated (0, num_joints) zeros for an empty trajectory.
                torques_trajectory = backend.zeros(
                    (num_points, num_joints), dtype=backend.float32
                )

        # Apply torque limits (broadcast, no in-place writes)
        torques_trajectory = backend.clip(
            torques_trajectory,
            backend.asarray(self.torque_limits[:, 0]),
            backend.asarray(self.torque_limits[:, 1]),
        )

        elapsed = _runtime.time.time() - start_time
        self.performance_stats["cpu_calls"] += 1
        self.performance_stats["total_cpu_time"] += elapsed

        _runtime.logger.info(f"CPU inverse dynamics completed in {elapsed:.4f}s")
        return torques_trajectory

    def forward_dynamics_trajectory(
        self, thetalist, dthetalist, taumat, g, Ftipmat, dt, intRes
    ) -> Dict[str, np.ndarray]:
        """
        Enhanced forward dynamics trajectory computation.

        Runs on the CPU path whatever ``cuda_threshold`` is: the CUDA
        forward-dynamics kernel is a deprecated placeholder.

        At each joint stop, outward velocity is zeroed initially and after
        every substep. Accelerations are the free dynamics values before
        this projection, excluding the impulse at a stop, with two
        exceptions: the first row is always zero, since no dynamics are
        evaluated at the initial state, and a step whose last substep fails
        (the dynamics call raises, or an integer state refuses the update)
        records a zero row.

        Args:
            thetalist (np.ndarray): Initial joint angles.
            dthetalist (np.ndarray): Initial joint velocities.
            taumat (np.ndarray): Array of joint torques over the trajectory.
            g (np.ndarray): Gravity vector.
            Ftipmat (np.ndarray): Array of external forces.
            dt (float): Time step.
            intRes (int): Integration resolution.

        Returns:
            dict: Dictionary containing positions, velocities, and accelerations.
        """
        num_steps = taumat.shape[0]
        num_joints = thetalist.shape[0]

        _runtime.logger.info(
            f"Computing forward dynamics: {num_steps} steps, {num_joints} joints"
        )

        return self._forward_dynamics_cpu(
            thetalist, dthetalist, taumat, g, Ftipmat, dt, intRes
        )

    @on_host
    def _forward_dynamics_cpu(
        self, thetalist, dthetalist, taumat, g, Ftipmat, dt, intRes
    ) -> Dict[str, np.ndarray]:
        """CPU-based forward dynamics integration over a trajectory.

        Integrates joint motion step by step using
        ``self.dynamics.forward_dynamics`` with ``intRes`` Euler sub-steps per
        outer step (``dt / intRes`` each), clamping joint angles to
        ``self.joint_limits`` and using zero acceleration for any step that
        raises.

        Args:
            thetalist: (num_joints,) ndarray of initial joint angles, radians.
            dthetalist: (num_joints,) ndarray of initial joint velocities,
                rad/s.
            taumat: (num_steps, num_joints) ndarray of applied joint torques.
            g: (3,) ndarray of gravitational acceleration, m/s^2.
            Ftipmat: (num_steps, 6) ndarray of end-effector wrenches per step.
            dt (float): Outer time step between trajectory points, seconds.
            intRes (int): Number of integration sub-steps per outer step.

        Returns:
            Dict[str, np.ndarray]: Dict with keys ``"positions"``,
            ``"velocities"`` and ``"accelerations"``, each a
            ``(num_steps, num_joints)`` array.
        """
        backend = _runtime.get_backend()
        dynamics = host_model(self.dynamics)
        start_time = _runtime.time.time()

        num_steps = taumat.shape[0]
        num_joints = thetalist.shape[0]

        if num_steps == 0:
            # Base seeded row 0 unconditionally (``thetamat[0, :] = ...``) into a
            # length-0 preallocation, so a zero-step request raised IndexError.
            raise IndexError("index 0 is out of bounds for axis 0 with size 0")

        # Integrated state; keep its dtype fixed so the accumulation matches the
        # original in-place ``+=`` semantics (which cast back to the state dtype).
        current_theta = backend.asarray(thetalist)
        current_dtheta = backend.asarray(dthetalist)
        theta_dtype = current_theta.dtype
        dtheta_dtype = current_dtheta.dtype

        limit_dtype = (
            backend.float64 if theta_dtype == backend.float64 else backend.float32
        )
        lower = backend.asarray(self.joint_limits[:, 0], dtype=limit_dtype)
        upper = backend.asarray(self.joint_limits[:, 1], dtype=limit_dtype)
        current_dtheta = _stop_velocity(
            backend, current_theta, current_dtheta, lower, upper
        )

        # Seed step 0; per-step rows are collected and stacked at the end.
        theta_rows = [backend.asarray(current_theta, dtype=backend.float32)]
        dtheta_rows = [backend.asarray(current_dtheta, dtype=backend.float32)]
        ddtheta_rows = [backend.zeros((num_joints,), dtype=backend.float32)]

        dt_step = dt / intRes

        for i in range(1, num_steps):
            ddtheta_step = backend.zeros((num_joints,), dtype=backend.float32)
            for _ in range(intRes):
                # Only the dynamics call is tolerated: a failure in the loop's
                # own integration bookkeeping must surface rather than be
                # masked into a silently zero-acceleration trajectory.
                try:
                    # Compute forward dynamics
                    ddtheta = dynamics.forward_dynamics(
                        current_theta, current_dtheta, taumat[i], g, Ftipmat[i]
                    )
                except Exception as e:
                    _runtime.logger.warning(
                        f"Error in forward dynamics at step {i}: {e}"
                    )
                    ddtheta_step = backend.zeros((num_joints,))
                    continue

                # Integrate (functional; cast back to the state dtype so the
                # numerics match the original in-place accumulation). The
                # original ``+=`` used same-kind casting, which refuses e.g.
                # a float update into an integer state; reproduce that refusal
                # as explicit control flow so it stays distinguishable from a
                # genuine error in the dtype check itself.
                new_dtheta = current_dtheta + ddtheta * dt_step
                if not _can_cast_same_kind(backend, new_dtheta.dtype, dtheta_dtype):
                    _runtime.logger.warning(
                        f"Error in forward dynamics at step {i}: Cannot cast "
                        f"ufunc 'add' output from {new_dtheta.dtype!r} to "
                        f"{dtheta_dtype!r} with casting rule 'same_kind'"
                    )
                    ddtheta_step = backend.zeros((num_joints,))
                    continue
                current_dtheta = backend.asarray(new_dtheta, dtype=dtheta_dtype)

                new_theta = current_theta + current_dtheta * dt_step
                if not _can_cast_same_kind(backend, new_theta.dtype, theta_dtype):
                    _runtime.logger.warning(
                        f"Error in forward dynamics at step {i}: Cannot cast "
                        f"ufunc 'add' output from {new_theta.dtype!r} to "
                        f"{theta_dtype!r} with casting rule 'same_kind'"
                    )
                    ddtheta_step = backend.zeros((num_joints,))
                    # The velocity update above was applied.
                    current_dtheta = _stop_velocity(
                        backend, current_theta, current_dtheta, lower, upper
                    )
                    continue
                current_theta = backend.asarray(new_theta, dtype=theta_dtype)

                # Apply joint limits. The original ``np.clip`` against the
                # float32 limits promoted the state dtype (e.g. float16 ->
                # float32) and later updates accumulated in that promoted
                # dtype, so track the live post-clip dtype rather than the
                # initial one.
                current_theta = backend.clip(current_theta, lower, upper)
                current_dtheta = _stop_velocity(
                    backend, current_theta, current_dtheta, lower, upper
                )
                theta_dtype = current_theta.dtype

                ddtheta_step = ddtheta

            theta_rows.append(backend.asarray(current_theta, dtype=backend.float32))
            dtheta_rows.append(backend.asarray(current_dtheta, dtype=backend.float32))
            ddtheta_rows.append(backend.asarray(ddtheta_step, dtype=backend.float32))

        thetamat = backend.stack(theta_rows)
        dthetamat = backend.stack(dtheta_rows)
        ddthetamat = backend.stack(ddtheta_rows)

        elapsed = _runtime.time.time() - start_time
        self.performance_stats["cpu_calls"] += 1
        self.performance_stats["total_cpu_time"] += elapsed

        _runtime.logger.info(f"CPU forward dynamics completed in {elapsed:.4f}s")

        return {
            "positions": thetamat,
            "velocities": dthetamat,
            "accelerations": ddthetamat,
        }

    def calculate_derivatives(
        self, positions, dt
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calculate the velocity, acceleration, and jerk of a trajectory.

        Parameters:
            positions (list or numpy.ndarray): A list or array of positions.
            dt (float): The time step between each position.

        Returns:
            velocity (numpy.ndarray): An array of velocities.
            acceleration (numpy.ndarray): An array of accelerations.
            jerk (numpy.ndarray): An array of jerks.
        """
        backend = _runtime.get_backend()
        positions = backend.asarray(positions)
        # First differences along the time axis (np.diff equivalent).
        velocity = (positions[1:] - positions[:-1]) / dt
        acceleration = (velocity[1:] - velocity[:-1]) / dt
        jerk = (acceleration[1:] - acceleration[:-1]) / dt
        return velocity, acceleration, jerk
