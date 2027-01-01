#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Joint- and Cartesian-space trajectory generation mixin - ManipulaPy"""

from ..utils.time_scaling import _validate_duration
from . import _kernels as _runtime
from ._host import host_compute, host_scope_needed, on_host
from ._kernels import (
    Dict,
    Tuple,
    njit,
    np,
    prange,
)


@njit(parallel=True, fastmath=True)
def _trajectory_cpu_fallback(
    thetastart, thetaend, Tf, N, method
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Numba-optimised CPU trajectory generation (parallel).

    Computes joint-space position, velocity and acceleration trajectories by
    point-to-point time scaling between ``thetastart`` and ``thetaend``. The
    nested (timestep, joint) iteration is flattened into a single ``prange``
    loop so Numba can parallelise it.

    Args:
        thetastart: (num_joints,) ndarray of starting joint angles, radians.
        thetaend: (num_joints,) ndarray of ending joint angles, radians.
        Tf (float): Total trajectory duration, seconds.
        N (int): Number of trajectory points (timesteps).
        method (int): Time-scaling method; 3 for cubic, 5 for quintic. Any
            other value yields zero scaling.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: ``(traj_pos, traj_vel,
        traj_acc)``, each an ``(N, num_joints)`` float32 array of positions
        (rad), velocities (rad/s) and accelerations (rad/s^2).
    """
    num_joints = len(thetastart)

    traj_pos = np.zeros((N, num_joints), dtype=np.float32)
    traj_vel = np.zeros((N, num_joints), dtype=np.float32)
    traj_acc = np.zeros((N, num_joints), dtype=np.float32)

    if N == 1:  # a single sample is the start, at rest
        for j in range(num_joints):
            traj_pos[0, j] = thetastart[j]
        return traj_pos, traj_vel, traj_acc

    # Flatten (idx, j) → k  to avoid nested loops that block parallelisation
    total_elems = N * num_joints
    for k in prange(total_elems):
        idx = k // num_joints  # timestep
        j = k % num_joints  # joint index

        t = idx * (Tf / (N - 1))
        tau = t / Tf

        # Time-scaling
        if method == 3:  # cubic
            s = 3.0 * tau * tau - 2.0 * tau * tau * tau
            s_dot = 6.0 * tau * (1.0 - tau) / Tf
            s_ddot = 6.0 / (Tf * Tf) * (1.0 - 2.0 * tau)
        elif method == 5:  # quintic
            tau2 = tau * tau
            tau3 = tau2 * tau
            tau4 = tau2 * tau2
            tau5 = tau4 * tau
            s = 10.0 * tau3 - 15.0 * tau4 + 6.0 * tau5
            s_dot = (30.0 * tau2 - 60.0 * tau3 + 30.0 * tau4) / Tf
            s_ddot = (60.0 * tau - 180.0 * tau2 + 120.0 * tau3) / (Tf * Tf)
        else:  # unsupported method
            s = s_dot = s_ddot = 0.0

        dtheta = thetaend[j] - thetastart[j]
        traj_pos[idx, j] = s * dtheta + thetastart[j]
        traj_vel[idx, j] = s_dot * dtheta
        traj_acc[idx, j] = s_ddot * dtheta

    return traj_pos, traj_vel, traj_acc


@njit(fastmath=True)
def _traj_cpu_njit(
    thetastart, thetaend, Tf, N, method
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dispatch to the optimized CPU fallback kernel.

    Thin ``@njit`` wrapper that forwards its arguments to
    :func:`_trajectory_cpu_fallback`, keeping a stable public entry point for
    the CPU trajectory path.

    Args:
        thetastart: (num_joints,) ndarray of starting joint angles, radians.
        thetaend: (num_joints,) ndarray of ending joint angles, radians.
        Tf (float): Total trajectory duration, seconds.
        N (int): Number of trajectory points (timesteps).
        method (int): Time-scaling method; 3 for cubic, 5 for quintic.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: ``(traj_pos, traj_vel,
        traj_acc)``, each an ``(N, num_joints)`` float32 array.
    """
    return _trajectory_cpu_fallback(thetastart, thetaend, Tf, N, method)


def _validate_endpoints(start, end, limits, *, batch=False):
    """Validate host inputs before dispatch so CUDA fallback cannot hide errors."""
    ndim = 2 if batch else 1
    if start.ndim != ndim or start.shape != end.shape:
        raise ValueError("Expected matching start and end joint vectors")
    if not batch:
        # A single trajectory may cover the first N joints of a larger model.
        limits = limits[: len(start)]
    if start.shape[-1] != len(limits):
        raise ValueError("Endpoint joint count does not match joint limits")
    for name, angles in (("thetastart", start), ("thetaend", end)):
        # Float32 callers can supply the nearest representable boundary.
        bounds = limits.astype(np.float32) if angles.dtype == np.float32 else limits
        valid = (
            np.isfinite(angles) & (angles >= bounds[:, 0]) & (angles <= bounds[:, 1])
        )
        if not valid.all():
            index = np.unravel_index(valid.argmin(), valid.shape)
            joint = index[-1]
            row = f" batch {index[0]}" if batch else ""
            lo, hi = limits[joint]
            raise ValueError(
                f"{name}{row} joint {joint} angle {angles[index]} "
                f"outside joint limits [{lo}, {hi}]"
            )


class _GenerationMixin:
    def joint_trajectory(
        self,
        thetastart,
        thetaend,
        Tf,
        N,
        method,
        kernel_type=None,
        enable_monitoring=None,
    ) -> Dict[str, np.ndarray]:
        """
        Enhanced joint trajectory generation with advanced CUDA optimizations.

        Args:
            thetastart (numpy.ndarray): The starting joint angles.
            thetaend (numpy.ndarray): The ending joint angles.
            Tf (float): The final time for the trajectory.
            N (int): The number of steps in the trajectory.
            method (int): The method to use (3=cubic, 5=quintic).
            kernel_type (str, optional): Override default kernel selection.
            enable_monitoring (bool, optional): Override default monitoring.

        Returns:
            dict: A dictionary containing positions, velocities, and accelerations.

            If a sample of the requested straight joint path collides with the
            robot itself, all three describe a detour instead, with the same
            start, goal, ``N`` and ``Tf`` and at rest at both ends. It does not
            follow the cubic or quintic profile, and its joints can move faster:
            check them against the robot's velocity and acceleration limits. If
            there is no detour, the requested trajectory is returned.
            A warning is logged in both cases. A search takes up to 10 s;
            checking the samples comes on top and grows with ``N``.

        Raises:
            ValueError: For nonfinite or out-of-range start or end angles, or a
                ``Tf`` that is not a finite number greater than zero.
        """
        _validate_duration(Tf)
        # Use instance defaults if not specified, with safety checks
        if kernel_type is None:
            kernel_type = getattr(self, "kernel_type", "auto")
        if enable_monitoring is None:
            enable_monitoring = getattr(self, "enable_profiling", False)

        _runtime.logger.info(
            f"Generating joint trajectory: N={N}, joints={len(thetastart)}, "
            f"method={method}, kernel={kernel_type}"
        )

        # Keep host NumPy inputs here: the unchanged CUDA path
        # (_joint_trajectory_gpu -> _runtime.optimized_trajectory_generation_monitored,
        # np.ascontiguousarray, pinned H2D) requires real NumPy. Callers may pass
        # backend-native arrays, so force them to host through the backend before
        # the float32 cast (a no-op for NumPy inputs; np.array() alone would
        # raise on a CuPy array). The backend domain is re-entered inside
        # _joint_trajectory_cpu; entering it before _should_use_gpu would feed
        # device arrays to the GPU path and force a silent CPU fallback.
        backend = _runtime.get_backend()
        thetastart = backend.to_numpy(backend.asarray(thetastart))
        thetaend = backend.to_numpy(backend.asarray(thetaend))
        _validate_endpoints(thetastart, thetaend, self.joint_limits)
        thetastart = thetastart.astype(np.float32)
        thetaend = thetaend.astype(np.float32)
        num_joints = len(thetastart)

        # Print performance recommendations if beneficial
        total_work = N * num_joints
        if self.cuda_available and total_work >= 10000:
            _runtime.print_performance_recommendations(N, num_joints)

        # Decide on execution strategy
        # The kernels keep the cubic's start acceleration for one sample.
        use_gpu = N > 1 and self._should_use_gpu(N, num_joints)

        if use_gpu:
            result = self._joint_trajectory_gpu(
                thetastart, thetaend, Tf, N, method, kernel_type, enable_monitoring
            )
        else:
            result = self._joint_trajectory_cpu(thetastart, thetaend, Tf, N, method)

        # Here, not in the two paths: an error must not make the CUDA path fall
        # back to the CPU and search a second time.
        if self.collision_checker and self.potential_field:
            avoid = (
                self._apply_collision_avoidance_gpu
                if use_gpu
                else self._apply_collision_avoidance_cpu
            )
            keys = ("positions", "velocities", "accelerations")
            result = dict(zip(keys, avoid(*(result[key] for key in keys), Tf)))
        return result

    def _joint_trajectory_gpu(
        self, thetastart, thetaend, Tf, N, method, kernel_type, enable_monitoring
    ) -> Dict[str, np.ndarray]:
        """GPU joint trajectory generation with optimal kernel selection.

        Runs the monitored GPU trajectory generator, clips positions to the
        configured joint limits, updates performance stats, and falls back to the
        CPU path on any error.

        Args:
            thetastart: (num_joints,) ndarray of starting joint angles (rad).
            thetaend: (num_joints,) ndarray of ending joint angles (rad).
            Tf (float): Total trajectory duration, seconds.
            N (int): Number of trajectory points.
            method (int): Time-scaling method; 3 for cubic, 5 for quintic.
            kernel_type (str): Kernel selection strategy passed to the GPU
                generator (e.g. "auto", "vectorized").
            enable_monitoring (bool): If True, enable CUDA profiling/logging.

        Returns:
            Dict[str, np.ndarray]: Dict with keys ``"positions"``,
            ``"velocities"`` and ``"accelerations"``, each an
            ``(N, num_joints)`` array.
        """
        start_time = _runtime.time.time()

        try:
            # Use the monitored high-level wrapper for maximum performance
            traj_pos_host, traj_vel_host, traj_acc_host = (
                _runtime.optimized_trajectory_generation_monitored(
                    thetastart,
                    thetaend,
                    Tf,
                    N,
                    method,
                    use_pinned=True,
                    kernel_type=kernel_type,
                    enable_monitoring=enable_monitoring,
                )
            )

            # Guard only against roundoff at a valid boundary.
            num_joints = len(thetastart)
            for i in range(num_joints):
                traj_pos_host[:, i] = _runtime.np.clip(
                    traj_pos_host[:, i],
                    self.joint_limits[i, 0],
                    self.joint_limits[i, 1],
                )

            # Calculate achieved speedup
            elapsed = _runtime.time.time() - start_time
            if hasattr(self, "_last_cpu_time") and self._last_cpu_time > 0:
                speedup = self._last_cpu_time / elapsed
                self.performance_stats["speedup_achieved"] = speedup
                if enable_monitoring:
                    _runtime.logger.info(
                        f"🎯 Achieved {speedup:.1f}x speedup over CPU!"
                    )
            else:
                # No previous CPU time to compare against
                if enable_monitoring:
                    _runtime.logger.info(
                        "🚀 GPU execution completed (no CPU baseline for comparison)"
                    )

            # Update performance stats
            self.performance_stats["gpu_calls"] += 1
            self.performance_stats["total_gpu_time"] += elapsed
            self.performance_stats["kernel_launches"] += 1

            # Update best kernel used
            config = self._get_optimal_kernel_config(N, len(thetastart))
            if config:
                self.performance_stats["best_kernel_used"] = config.get(
                    "kernel_type", "unknown"
                )

            _runtime.logger.info(
                f"GPU trajectory generation completed in {elapsed:.4f}s"
            )

            # Normalize into one domain: the GPU arrays are host NumPy, so wrap
            # every entry with backend.asarray (a no-op under the NumPy backend).
            backend = _runtime.get_backend()
            return {
                "positions": backend.asarray(traj_pos_host),
                "velocities": backend.asarray(traj_vel_host),
                "accelerations": backend.asarray(traj_acc_host),
            }

        except Exception as e:
            _runtime.logger.warning(
                f"GPU trajectory generation failed: {e}, falling back to CPU"
            )
            return self._joint_trajectory_cpu(thetastart, thetaend, Tf, N, method)

    @on_host
    def _joint_trajectory_cpu(
        self, thetastart, thetaend, Tf, N, method
    ) -> Dict[str, np.ndarray]:
        """CPU joint trajectory generation with performance tracking.

        Generates the trajectory via the Numba CPU kernel, clips positions to
        the configured joint limits, and records the elapsed time as the CPU
        baseline used for speedup reporting.

        Args:
            thetastart: (num_joints,) ndarray of starting joint angles (rad).
            thetaend: (num_joints,) ndarray of ending joint angles (rad).
            Tf (float): Total trajectory duration, seconds.
            N (int): Number of trajectory points.
            method (int): Time-scaling method; 3 for cubic, 5 for quintic.

        Returns:
            Dict[str, np.ndarray]: Dict with keys ``"positions"``,
            ``"velocities"`` and ``"accelerations"``, each an
            ``(N, num_joints)`` array.
        """
        backend = _runtime.get_backend()
        start_time = _runtime.time.time()

        # Optimized CPU fallback: the Numba kernel is a host (real-NumPy)
        # boundary, so convert at the call site and re-enter the backend.
        traj_pos, traj_vel, traj_acc = _runtime._traj_cpu_njit(
            backend.to_numpy(thetastart), backend.to_numpy(thetaend), Tf, N, method
        )

        # Guard against float32 roundoff before re-entering the backend. The
        # kernel's outputs are fresh host arrays this function owns, so clip
        # each column in place: no full-size temporary, which at 100k points
        # costs page faults on every call. Clipping one column at a time is
        # faster than broadcasting a per-column bound over the short inner axis.
        limits = self.joint_limits.astype(np.float32)
        for j in range(traj_pos.shape[1]):
            column = traj_pos[:, j]
            np.clip(column, limits[j, 0], limits[j, 1], out=column)

        traj_pos = backend.asarray(traj_pos)
        traj_vel = backend.asarray(traj_vel)
        traj_acc = backend.asarray(traj_acc)

        # Store CPU time for speedup calculations
        elapsed = _runtime.time.time() - start_time
        self._last_cpu_time = elapsed

        # Update performance stats
        self.performance_stats["cpu_calls"] += 1
        self.performance_stats["total_cpu_time"] += elapsed

        _runtime.logger.info(f"CPU trajectory generation completed in {elapsed:.4f}s")

        return {
            "positions": traj_pos,
            "velocities": traj_vel,
            "accelerations": traj_acc,
        }

    def batch_joint_trajectory(
        self, thetastart_batch, thetaend_batch, Tf, N, method, kernel_type=None
    ) -> Dict[str, np.ndarray]:
        """
        Enhanced batch trajectory generation with optimal kernel selection.

        Args:
            thetastart_batch (numpy.ndarray): Starting angles (batch_size, num_joints)
            thetaend_batch (numpy.ndarray): Ending angles (batch_size, num_joints)
            Tf (float): Final time for all trajectories
            N (int): Number of trajectory points
            method (int): Time scaling method
            kernel_type (str, optional): Override kernel selection

        Returns:
            dict: Batch trajectory data with shape (batch_size, N, num_joints)

        Raises:
            ValueError: For nonfinite or out-of-range start or end angles, or a
                ``Tf`` that is not a finite number greater than zero.
        """
        _validate_duration(Tf)
        if kernel_type is None:
            kernel_type = getattr(self, "kernel_type", "auto")

        # Same host boundary as joint_trajectory: the CUDA batch launcher runs
        # np.ascontiguousarray, which refuses a CuPy array, and the broad
        # handler below would turn that refusal into a silent CPU rerun. Force
        # callers' backend-native batches to host first (a no-op for NumPy).
        # _batch_joint_trajectory_cpu re-enters the backend on its own returns.
        backend = _runtime.get_backend()
        thetastart_batch = backend.to_numpy(backend.asarray(thetastart_batch))
        thetaend_batch = backend.to_numpy(backend.asarray(thetaend_batch))
        _validate_endpoints(
            thetastart_batch, thetaend_batch, self.joint_limits, batch=True
        )

        batch_size, num_joints = thetastart_batch.shape
        _runtime.logger.info(
            f"Generating batch trajectories: batch_size={batch_size}, "
            f"N={N}, joints={num_joints}, kernel={kernel_type}"
        )

        if not self.cuda_available:
            _runtime.logger.warning(
                "Batch processing requires CUDA. Falling back to sequential processing."
            )
            return self._batch_joint_trajectory_cpu(
                thetastart_batch, thetaend_batch, Tf, N, method
            )

        # Same routing rule as joint_trajectory, over every point of the batch.
        # One sample per trajectory stays on the CPU, as in joint_trajectory.
        if N <= 1 or not self._should_use_gpu(batch_size * N, num_joints):
            return self._batch_joint_trajectory_cpu(
                thetastart_batch, thetaend_batch, Tf, N, method
            )

        # Print performance recommendations for batch processing
        total_work = batch_size * N * num_joints
        if total_work >= 50000:
            _runtime.print_performance_recommendations(N * batch_size, num_joints)

        start_time = _runtime.time.time()

        try:
            # Use optimized batch trajectory generation
            traj_pos_host, traj_vel_host, traj_acc_host = (
                _runtime.optimized_batch_trajectory_generation(
                    thetastart_batch, thetaend_batch, Tf, N, method, use_pinned=True
                )
            )

            # Apply joint limits for all trajectories
            for batch_idx in range(batch_size):
                for i in range(num_joints):
                    traj_pos_host[batch_idx, :, i] = _runtime.np.clip(
                        traj_pos_host[batch_idx, :, i],
                        self.joint_limits[i, 0],
                        self.joint_limits[i, 1],
                    )

            elapsed = _runtime.time.time() - start_time
            throughput = total_work / elapsed / 1e6  # Million elements per second

            self.performance_stats["gpu_calls"] += 1
            self.performance_stats["total_gpu_time"] += elapsed
            self.performance_stats["kernel_launches"] += 1

            _runtime.logger.info(
                f"Batch GPU trajectory generation completed in {elapsed:.4f}s"
            )
            _runtime.logger.info(f"📊 Throughput: {throughput:.1f} M elements/sec")

            # Re-enter the backend domain: the launcher returns host NumPy, and
            # the documented contract is that a non-default backend yields its
            # own native arrays (a no-op under NumPy).
            return {
                "positions": backend.asarray(traj_pos_host),
                "velocities": backend.asarray(traj_vel_host),
                "accelerations": backend.asarray(traj_acc_host),
            }

        except Exception as e:
            _runtime.logger.warning(
                f"Batch GPU trajectory generation failed: {e}, falling back to CPU"
            )
            return self._batch_joint_trajectory_cpu(
                thetastart_batch, thetaend_batch, Tf, N, method
            )

    @on_host
    def _batch_joint_trajectory_cpu(
        self, thetastart_batch, thetaend_batch, Tf, N, method
    ) -> Dict[str, np.ndarray]:
        """CPU fallback for batch trajectory generation.

        Generates each trajectory in the batch sequentially with the Numba CPU
        kernel and clips positions to the configured joint limits (matching the
        GPU batch path).

        Args:
            thetastart_batch: (batch_size, num_joints) ndarray of starting
                joint angles, radians.
            thetaend_batch: (batch_size, num_joints) ndarray of ending joint
                angles, radians.
            Tf (float): Total trajectory duration, seconds.
            N (int): Number of trajectory points per trajectory.
            method (int): Time-scaling method; 3 for cubic, 5 for quintic.

        Returns:
            Dict[str, np.ndarray]: Dict with keys ``"positions"``,
            ``"velocities"`` and ``"accelerations"``, each a
            ``(batch_size, N, num_joints)`` array.
        """
        backend = _runtime.get_backend()
        start_time = _runtime.time.time()

        batch_size, num_joints = thetastart_batch.shape

        # Numba kernel is a host (real-NumPy) boundary; convert at the call site.
        start_host = backend.to_numpy(thetastart_batch)
        end_host = backend.to_numpy(thetaend_batch)

        # Process each trajectory in the batch, then stack into one array
        pos_rows, vel_rows, acc_rows = [], [], []
        for i in range(batch_size):
            traj_pos, traj_vel, traj_acc = _runtime._traj_cpu_njit(
                start_host[i], end_host[i], Tf, N, method
            )
            pos_rows.append(backend.asarray(traj_pos))
            vel_rows.append(backend.asarray(traj_vel))
            acc_rows.append(backend.asarray(traj_acc))

        if pos_rows:
            traj_pos_batch = backend.stack(pos_rows)
            traj_vel_batch = backend.stack(vel_rows)
            traj_acc_batch = backend.stack(acc_rows)

            # Enforce joint limits column-wise (broadcast, parity with GPU path)
            lower = backend.asarray(self.joint_limits[:, 0], dtype=traj_pos_batch.dtype)
            upper = backend.asarray(self.joint_limits[:, 1], dtype=traj_pos_batch.dtype)
            traj_pos_batch = backend.clip(traj_pos_batch, lower, upper)
        else:
            # Base preallocated (0, N, num_joints) zeros and skipped the per-row
            # and per-limit loops for an empty batch.
            shape = (0, N, num_joints)
            traj_pos_batch = backend.zeros(shape, dtype=backend.float32)
            traj_vel_batch = backend.zeros(shape, dtype=backend.float32)
            traj_acc_batch = backend.zeros(shape, dtype=backend.float32)

        elapsed = _runtime.time.time() - start_time
        self.performance_stats["cpu_calls"] += 1
        self.performance_stats["total_cpu_time"] += elapsed

        _runtime.logger.info(
            f"Batch CPU trajectory generation completed in {elapsed:.4f}s"
        )

        return {
            "positions": traj_pos_batch,
            "velocities": traj_vel_batch,
            "accelerations": traj_acc_batch,
        }

    def cartesian_trajectory(
        self, Xstart, Xend, Tf, N, method
    ) -> Dict[str, np.ndarray]:
        """
        Enhanced Cartesian trajectory generation with optimal kernel selection.

        Args:
            Xstart (np.ndarray): Initial end-effector configuration (SE(3) matrix).
            Xend (np.ndarray): Final end-effector configuration (SE(3) matrix).
            Tf (float): Total time of motion.
            N (int): Number of trajectory points.
            method (int): Time-scaling method (3=cubic, 5=quintic).

        Returns:
            dict: Positions, velocities, accelerations, and orientations.

        Raises:
            ValueError: ``Tf`` is not a finite number greater than zero.
        """
        _validate_duration(Tf)
        _runtime.logger.info(f"Generating Cartesian trajectory: N={N}, method={method}")

        backend = _runtime.get_backend()
        N = int(N)
        # A single sample is the start pose.
        timegap = Tf / (N - 1.0) if N != 1 else 0.0
        # Callers may pass backend-native transforms, and TransToRp only
        # slices,
        # so force pstart/pend to host NumPy for the unchanged GPU velocity path
        # (see _cartesian_trajectory_gpu). This is a no-op for NumPy inputs. The
        # assembly below runs on the backend copies (``*_b``), or on NumPy
        # copies under CuPy (see below).
        Rstart, pstart = _runtime.TransToRp(Xstart)
        Rend, pend = _runtime.TransToRp(Xend)
        pstart = backend.to_numpy(backend.asarray(pstart))
        pend = backend.to_numpy(backend.asarray(pend))
        Rstart_b = backend.asarray(Rstart)
        Rend_b = backend.asarray(Rend)
        pstart_b = backend.asarray(pstart)
        pend_b = backend.asarray(pend)
        if host_scope_needed(backend):
            Rstart_b = backend.to_numpy(Rstart_b)
            Rend_b = backend.to_numpy(Rend_b)
            pstart_b = pstart
            pend_b = pend

        # Compute orientation interpolation on the host (complex matrix ops).
        # The straight-line position at step i is the SE(3) translation column,
        # so it is assembled directly instead of building the full 4x4 pose.
        # The loop is N small 3x3 operations: under CuPy each would be a device
        # launch, so there it runs on NumPy and converts once afterwards.
        orientation_rows = []
        position_rows = []
        with host_compute(backend):
            host = _runtime.get_backend()
            # The relative rotation's log is the same at every point: only the
            # scale s changes, so take it once instead of N times.
            rotation_log = _runtime.MatrixLog3(host.matmul(Rstart_b.T, Rend_b))
            for i in range(N):
                if method == 3:
                    s = _runtime.CubicTimeScaling(Tf, timegap * i)
                else:
                    s = _runtime.QuinticTimeScaling(Tf, timegap * i)

                orientation_rows.append(
                    host.matmul(
                        Rstart_b,
                        _runtime.MatrixExp3(rotation_log * s),
                    )
                )
                position_rows.append(s * pend_b + (1 - s) * pstart_b)

            if position_rows:
                orientations = host.asarray(
                    host.stack(orientation_rows), dtype=host.float32
                )
                traj_pos = host.asarray(host.stack(position_rows), dtype=host.float32)
            else:
                # N <= 0: base built np.zeros((N, 3, 3)) and np.array([]) (shape
                # (0,)). Route N through the orientation preallocation so N == 0
                # yields (0, 3, 3) while N < 0 raises ValueError exactly as base
                # did.
                orientations = host.zeros((N, 3, 3), dtype=host.float32)
                traj_pos = host.zeros((0,), dtype=host.float32)

        # Use GPU for position/velocity/acceleration computation if beneficial
        # The kernels keep the cubic's start acceleration for one sample.
        use_gpu = N > 1 and self._should_use_gpu(N, 3)  # 3 coordinates (x,y,z)

        if use_gpu:
            traj_vel, traj_acc = self._cartesian_trajectory_gpu(
                pstart, pend, Tf, N, method
            )
        else:
            traj_vel, traj_acc = self._cartesian_trajectory_cpu(
                pstart, pend, Tf, N, method
            )

        # Normalize into one domain: the assembled positions/orientations are
        # backend-native, but the GPU velocity path returns host NumPy, so wrap
        # every entry with backend.asarray (a no-op under the NumPy backend).
        return {
            "positions": backend.asarray(traj_pos),
            "velocities": backend.asarray(traj_vel),
            "accelerations": backend.asarray(traj_acc),
            "orientations": backend.asarray(orientations),
        }

    def _cartesian_trajectory_gpu(
        self, pstart, pend, Tf, N, method
    ) -> Tuple[np.ndarray, np.ndarray]:
        """GPU computation of Cartesian linear velocity and acceleration.

        Launches the Cartesian trajectory kernel to compute the time-scaled
        translational velocity and acceleration of the straight-line path from
        ``pstart`` to ``pend``. Falls back to the CPU implementation on error.

        Args:
            pstart: (3,) ndarray of the start position, metres.
            pend: (3,) ndarray of the end position, metres.
            Tf (float): Total trajectory duration, seconds.
            N (int): Number of trajectory points.
            method (int): Time-scaling method; 3 for cubic, 5 for quintic.

        Returns:
            Tuple[np.ndarray, np.ndarray]: ``(traj_vel, traj_acc)``, each an
            ``(N, 3)`` array of linear velocity (m/s) and acceleration
            (m/s^2).
        """
        start_time = _runtime.time.time()

        try:
            pstart = _runtime.np.ascontiguousarray(pstart.astype(_runtime.np.float32))
            pend = _runtime.np.ascontiguousarray(pend.astype(_runtime.np.float32))

            traj_vel = _runtime.get_cuda_array((N, 3), dtype=_runtime.np.float32)
            traj_acc = _runtime.get_cuda_array((N, 3), dtype=_runtime.np.float32)
            traj_pos_dummy = _runtime.get_cuda_array((N, 3), dtype=_runtime.np.float32)

            # Transfer data using pinned memory
            d_pstart = _runtime._h2d_pinned(pstart)
            d_pend = _runtime._h2d_pinned(pend)

            # Get optimal launch configuration
            grid_config = _runtime.get_optimal_kernel_config(N, 3, "warp_optimized")
            if grid_config:
                blocks_per_grid = grid_config["grid"]
                threads_per_block = grid_config["block"]
                _runtime.logger.info(
                    f"Using {grid_config['kernel_type']} for Cartesian trajectory"
                )
            else:
                blocks_per_grid, threads_per_block = _runtime._best_2d_config(N, 3)

            # Launch Cartesian trajectory kernel
            _runtime.cartesian_trajectory_kernel[blocks_per_grid, threads_per_block](
                d_pstart, d_pend, traj_pos_dummy, traj_vel, traj_acc, Tf, N, method
            )

            # Copy results back
            traj_vel_host = traj_vel.copy_to_host()
            traj_acc_host = traj_acc.copy_to_host()

            elapsed = _runtime.time.time() - start_time
            self.performance_stats["gpu_calls"] += 1
            self.performance_stats["total_gpu_time"] += elapsed
            self.performance_stats["kernel_launches"] += 1

            _runtime.logger.info(
                f"GPU Cartesian trajectory completed in {elapsed:.4f}s"
            )

            return traj_vel_host, traj_acc_host

        except Exception as e:
            _runtime.logger.warning(
                f"GPU Cartesian trajectory failed: {e}, falling back to CPU"
            )
            return self._cartesian_trajectory_cpu(pstart, pend, Tf, N, method)
        finally:
            # Return memory to pool
            if "traj_vel" in locals():
                _runtime.return_cuda_array(traj_vel)
            if "traj_acc" in locals():
                _runtime.return_cuda_array(traj_acc)
            if "traj_pos_dummy" in locals():
                _runtime.return_cuda_array(traj_pos_dummy)

    @on_host
    def _cartesian_trajectory_cpu(
        self, pstart, pend, Tf, N, method
    ) -> Tuple[np.ndarray, np.ndarray]:
        """CPU computation of Cartesian linear velocity and acceleration.

        Evaluates the time-scaling derivatives at each point and applies them to
        the straight-line displacement ``pend - pstart`` to obtain the
        translational velocity and acceleration profiles.

        Args:
            pstart: (3,) ndarray of the start position, metres.
            pend: (3,) ndarray of the end position, metres.
            Tf (float): Total trajectory duration, seconds.
            N (int): Number of trajectory points.
            method (int): Time-scaling method; 3 for cubic, 5 for quintic.

        Returns:
            Tuple[np.ndarray, np.ndarray]: ``(traj_vel, traj_acc)``, each an
            ``(N, 3)`` array of linear velocity (m/s) and acceleration
            (m/s^2).
        """
        backend = _runtime.get_backend()
        start_time = _runtime.time.time()

        dp = backend.asarray(pend) - backend.asarray(pstart)
        vel_rows = []
        acc_rows = []
        for i in range(N):
            t = i * (Tf / (N - 1)) if N > 1 else 0.0
            tau = t / Tf

            if N == 1:  # a single sample is at rest
                s_dot = s_ddot = 0.0
            elif method == 3:
                s_dot = 6.0 * tau * (1.0 - tau) / Tf
                s_ddot = 6.0 / (Tf * Tf) * (1.0 - 2.0 * tau)
            elif method == 5:
                tau2 = tau * tau
                tau3 = tau2 * tau
                tau4 = tau2 * tau2
                s_dot = (30.0 * tau2 - 60.0 * tau3 + 30.0 * tau4) / Tf
                s_ddot = (60.0 * tau - 180.0 * tau2 + 120.0 * tau3) / (Tf * Tf)
            else:
                s_dot = s_ddot = 0.0

            vel_rows.append(s_dot * dp)
            acc_rows.append(s_ddot * dp)

        if vel_rows:
            traj_vel = backend.asarray(backend.stack(vel_rows), dtype=backend.float32)
            traj_acc = backend.asarray(backend.stack(acc_rows), dtype=backend.float32)
        else:
            # N <= 0: base preallocated np.zeros((N, 3)); route N through the
            # shape so N == 0 yields (0, 3) and N < 0 raises ValueError.
            traj_vel = backend.zeros((N, 3), dtype=backend.float32)
            traj_acc = backend.zeros((N, 3), dtype=backend.float32)

        elapsed = _runtime.time.time() - start_time
        self.performance_stats["cpu_calls"] += 1
        self.performance_stats["total_cpu_time"] += elapsed

        _runtime.logger.info(f"CPU Cartesian trajectory completed in {elapsed:.4f}s")

        return traj_vel, traj_acc
