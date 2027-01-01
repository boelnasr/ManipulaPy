.. _api-path-planning:

===============================
Path Planning API Reference
===============================

This page documents **ManipulaPy.path_planning**, the module for optimized trajectory generation with adaptive GPU/CPU execution, CUDA acceleration, and collision avoidance.

.. tip::
   For conceptual explanations, see :doc:`../user_guide/Trajectory_Planning`.

.. contents::
   :local:
   :depth: 2
   :backlinks: none

---------------------------------
OptimizedTrajectoryPlanning Class
---------------------------------

.. currentmodule:: ManipulaPy.path_planning

.. autoclass:: OptimizedTrajectoryPlanning
   :no-members:
   :show-inheritance:

   Highly optimized trajectory planning class with adaptive GPU/CPU execution, memory pooling, and batch processing capabilities.

   .. note::
      The GPU path is only taken when CUDA is available **and** the active
      backend is CuPy, the only backend with ``gpu_capable = True`` (see
      :doc:`backend`). Under NumPy, PyTorch and JAX the planner runs on the CPU.
      The planner also needs an integer ``cuda_threshold``. The default
      ``cuda_threshold=None`` keeps every trajectory on the CPU.
      ``inverse_dynamics_trajectory`` and ``forward_dynamics_trajectory``
      always run on the CPU.

   .. rubric:: Constructor

   .. automethod:: __init__

   .. rubric:: Core Trajectory Generation

   .. automethod:: joint_trajectory

      **Adaptive Execution:** Automatically chooses GPU or CPU based on problem size and hardware availability.

      **CUDA Acceleration:** Uses optimized 2D parallelized kernels with shared memory optimization.

      **Self-collisions:** If a sample collides, a detour with the same ends, ``Tf`` and ``N`` is returned,
      with a warning. Without a detour the requested trajectory is returned.

   .. automethod:: batch_joint_trajectory

      **3D Parallelization:** Uses CUDA 3D grids for (batch, time, joint) parallel computation.

      **Memory Optimization:** Efficient memory pooling for large batch processing.

   .. automethod:: cartesian_trajectory

      **Hybrid Computation:** Uses GPU for position derivatives, CPU for complex orientation interpolation.

      **SE(3) Interpolation:** Matrix logarithms and exponentials for smooth orientation changes.

   .. rubric:: Dynamics Integration

   .. automethod:: inverse_dynamics_trajectory

      Always runs on the CPU path, whatever ``cuda_threshold`` is.

   .. automethod:: forward_dynamics_trajectory

      The CPU integrator zeros outward velocity at a joint stop while
      preserving motion back into the allowed interval.

   .. rubric:: Private GPU/CPU Methods

   .. automethod:: _joint_trajectory_gpu

      GPU-accelerated joint trajectory generation with optimized memory management.

   .. automethod:: _joint_trajectory_cpu

      CPU-based joint trajectory generation with Numba optimization.

   .. automethod:: _apply_collision_avoidance_gpu

      The same step after the GPU path; it runs on the host.

   .. automethod:: _apply_collision_avoidance_cpu

      Replace a self-colliding trajectory by a detour, if one is found.

   .. automethod:: _inverse_dynamics_cpu

      CPU-based inverse dynamics computation.

   .. automethod:: _forward_dynamics_cpu

      CPU-based forward dynamics computation.

   .. automethod:: _cartesian_trajectory_gpu

      GPU-accelerated Cartesian trajectory computation.

   .. automethod:: _cartesian_trajectory_cpu

      CPU-based Cartesian trajectory computation.

   .. automethod:: _batch_joint_trajectory_cpu

      CPU fallback for batch trajectory generation.

   .. automethod:: _should_use_gpu

      Determine if GPU should be used based on problem size and availability.

   .. automethod:: _get_or_resize_gpu_array

      Return a pooled CUDA array with the requested shape/dtype.

   .. rubric:: Performance Monitoring

   .. automethod:: get_performance_stats

      Get comprehensive performance statistics for GPU vs CPU usage.

   .. automethod:: reset_performance_stats

      Reset all performance statistics to zero.

   .. automethod:: benchmark_performance

      Benchmark the performance of GPU vs CPU implementations.

   .. rubric:: Memory Management

   .. automethod:: cleanup_gpu_memory

      Clean up GPU memory pools and cached arrays.

   .. rubric:: Visualization Methods

   .. automethod:: plot_trajectory

   .. automethod:: plot_tcp_trajectory

   .. automethod:: plot_cartesian_trajectory

   .. automethod:: plot_ee_trajectory

   .. rubric:: Utility Methods

   .. automethod:: calculate_derivatives

   .. automethod:: plan_trajectory

------------------------
TrajectoryPlanning Class
------------------------

.. autoclass:: TrajectoryPlanning
   :members:
   :show-inheritance:

   Backward compatibility alias for OptimizedTrajectoryPlanning.

   This ensures existing code continues to work while providing access to all optimizations.

-------------------
Utility Functions
-------------------

.. autofunction:: create_optimized_planner

   Factory function to create an optimized trajectory planner with recommended settings.

.. autofunction:: compare_implementations

   Compare performance between CPU and GPU implementations.

--------------------------
CPU Optimization Functions
--------------------------

.. autofunction:: _trajectory_cpu_fallback

   Numba-optimized CPU trajectory generation with parallel execution.

   **Optimization:** Uses Numba's parallel prange for CPU parallelization.

.. autofunction:: _traj_cpu_njit

   Thin wrapper for Numba-optimized trajectory computation.

--------------
Usage Examples
--------------

**Optimized Trajectory Planning**::

   from ManipulaPy.path_planning import OptimizedTrajectoryPlanning
   from ManipulaPy.urdf_processor import URDFToSerialManipulator
   
   # Setup with optimization options
   processor = URDFToSerialManipulator("robot.urdf")
   planner = OptimizedTrajectoryPlanning(
       processor.serial_manipulator,
       "robot.urdf",
       processor.dynamics,
       joint_limits=[(-np.pi, np.pi)] * 6,
       use_cuda=None,  # Auto-detect
       cuda_threshold=100,  # GPU from N * joints >= 100 (default None: always CPU)
       memory_pool_size_mb=256,  # 256MB GPU memory pool
       enable_profiling=True
   )
   
   # Generate trajectory with automatic GPU/CPU selection
   trajectory = planner.joint_trajectory(
       thetastart=[0, 0, 0, 0, 0, 0],
       thetaend=[0.5, -0.3, 0.8, 0.1, -0.2, 0.4],
       Tf=3.0,
       N=2000,  # Large enough to trigger GPU
       method=5
   )
   
   # Check performance stats
   stats = planner.get_performance_stats()
   print(f"GPU usage: {stats['gpu_usage_percent']:.1f}%")
   print(f"Average GPU time: {stats['avg_gpu_time']*1000:.2f}ms")

**Factory Function Usage**::

   from ManipulaPy.path_planning import create_optimized_planner
   
   # Create planner with auto-optimized settings
   planner = create_optimized_planner(
       serial_manipulator=processor.serial_manipulator,
       urdf_path="robot.urdf",
       dynamics=processor.dynamics,
       joint_limits=[(-np.pi, np.pi)] * 6,
       gpu_memory_mb=512,
       enable_profiling=False
   )

**Batch Trajectory Processing**::

   # Generate 10 trajectories simultaneously
   batch_size = 10
   num_joints = 6
   
   starts = np.random.uniform(-np.pi, np.pi, (batch_size, num_joints))
   ends = np.random.uniform(-np.pi, np.pi, (batch_size, num_joints))
   
   # GPU only with an integer cuda_threshold, compared with batch_size * N * joints
   batch_trajectories = planner.batch_joint_trajectory(
       thetastart_batch=starts,
       thetaend_batch=ends,
       Tf=2.0,
       N=500,
       method=3
   )
   
   print(f"Batch shape: {batch_trajectories['positions'].shape}")  # (10, 500, 6)

**Performance Comparison**::

   from ManipulaPy.path_planning import compare_implementations
   
   # Compare CPU vs GPU performance
   results = compare_implementations(
       serial_manipulator=processor.serial_manipulator,
       urdf_path="robot.urdf",
       dynamics=processor.dynamics,
       joint_limits=[(-np.pi, np.pi)] * 6,
       test_params={"N": 5000, "Tf": 3.0, "method": 5}
   )
   
   print(f"CPU time: {results['cpu']['mean_time']:.4f}s")
   if "speedup" in results['gpu']:  # {"available": False} when no GPU
       print(f"GPU time: {results['gpu']['mean_time']:.4f}s")
       print(f"Speedup: {results['gpu']['speedup']:.2f}x")
       print(f"Max position difference: {results['accuracy']['max_pos_diff']:.2e}")

**Advanced Dynamics Integration**::

   # Generate trajectory
   trajectory = planner.joint_trajectory(
       thetastart=[0, 0, 0, 0, 0, 0],
       thetaend=[1.0, -0.5, 0.8, 0.2, -0.3, 0.6],
       Tf=4.0,
       N=1000,
       method=5
   )
   
   # Compute required torques (always on the CPU path)
   torques = planner.inverse_dynamics_trajectory(
       trajectory["positions"],
       trajectory["velocities"],
       trajectory["accelerations"],
       gravity_vector=[0, 0, -9.81],
       Ftip=[0, 0, -10, 0, 0, 0]  # 10N downward force
   )
   
   # Forward dynamics simulation
   simulation = planner.forward_dynamics_trajectory(
       thetalist=[0, 0, 0, 0, 0, 0],
       dthetalist=[0, 0, 0, 0, 0, 0],
       taumat=torques,
       g=[0, 0, -9.81],
       Ftipmat=np.zeros((1000, 6)),
       dt=0.004,
       intRes=5
   )

**Performance Monitoring**::

   # Run multiple operations
   for i in range(5):
       trajectory = planner.joint_trajectory(
           thetastart=np.random.uniform(-1, 1, 6),
           thetaend=np.random.uniform(-1, 1, 6),
           Tf=2.0,
           N=1000,
           method=3
       )
   
   # Analyze performance
   stats = planner.get_performance_stats()
   print(f"Total operations: {stats['gpu_calls'] + stats['cpu_calls']}")
   print(f"GPU efficiency: {stats['gpu_usage_percent']:.1f}%")
   print(f"Memory transfers: {stats['memory_transfers']}")
   
   # Benchmark different problem sizes
   benchmark_results = planner.benchmark_performance([
       {"N": 100, "joints": 6, "name": "Small"},
       {"N": 2000, "joints": 6, "name": "Large"},
       {"N": 1000, "joints": 12, "name": "Many joints"},
   ])
   
   for name, result in benchmark_results.items():
       print(f"{name}: {result['mean_time']:.4f}s (GPU: {result['used_gpu']})")

**Memory Management**::

   # Clean up GPU resources explicitly
   planner.cleanup_gpu_memory()
   
   # Reset performance stats
   planner.reset_performance_stats()

**Cartesian Space Planning with Hybrid Computation**::

   # Define start and end poses
   T_start = np.eye(4)
   T_start[:3, 3] = [0.5, 0.2, 0.3]
   
   T_end = np.eye(4)
   T_end[:3, 3] = [0.3, 0.4, 0.5]
   # Add rotation
   from ManipulaPy.utils import rotation_matrix_z
   T_end[:3, :3] = rotation_matrix_z(np.pi/3)
   
   # Generate Cartesian trajectory (GPU for derivatives, CPU for orientations)
   cart_traj = planner.cartesian_trajectory(
       Xstart=T_start,
       Xend=T_end,
       Tf=3.0,
       N=1000,
       method=5
   )
   
   # Visualize
   planner.plot_cartesian_trajectory(cart_traj, Tf=3.0)

**GPU Routing Opt-in**::

   # The default cuda_threshold=None keeps every trajectory on the CPU, so the
   # planner collects no GPU timings and never re-tunes a threshold. To use the
   # GPU, select CuPy on a CUDA machine and pass an integer threshold. The
   # planner uses that value exactly and never re-tunes it.
   from ManipulaPy.backend import set_backend
   set_backend("cupy")

   gpu_planner = OptimizedTrajectoryPlanning(
       processor.serial_manipulator,
       "robot.urdf",
       processor.dynamics,
       joint_limits=[(-np.pi, np.pi)] * 6,
       cuda_threshold=0,  # every joint, batch and Cartesian trajectory to the GPU
   )
   trajectory = gpu_planner.joint_trajectory(
       thetastart=np.zeros(6),
       thetaend=np.full(6, 0.5),
       Tf=2.0,
       N=800,
       method=3
   )
   print(f"GPU calls: {gpu_planner.get_performance_stats()['gpu_calls']}")

-------------
Key Features
-------------

**Adaptive Execution:**

  - GPU/CPU selection by problem size once you pass an integer ``cuda_threshold``
  - Graceful fallback on GPU errors or memory constraints

**CUDA Acceleration:**

  - 2D parallelized kernels for optimal GPU utilization
  - Shared memory optimization for time-scaling computations
  - Memory pooling to reduce allocation overhead
  - Pinned memory transfers for maximum PCIe bandwidth

**Memory Management:**

  - Per-instance GPU array caching
  - Global memory pool with automatic cleanup
  - Configurable memory pool sizes
  - Explicit memory management controls

**Performance Monitoring:**

  - Detailed timing statistics for GPU vs CPU usage
  - Automatic performance tracking and analysis
  - Built-in benchmarking capabilities

**Batch Processing:**

  - 3D parallelized batch trajectory generation
  - Efficient memory management for large batches
  - Automatic load balancing across GPU cores

**Robust Operation:**

  - Comprehensive error handling with fallbacks
  - Automatic recovery from GPU memory issues
  - Extensive logging for debugging and optimization

---------------------------
Performance Characteristics
---------------------------

**GPU Acceleration Thresholds:**

  - **Default** (``cuda_threshold=None``): every trajectory runs on the CPU,
    at any size and on any backend

  - **Integer** ``cuda_threshold``: used exactly as ``cpu_threshold`` and never
    re-tuned. The work is N × joints for a joint trajectory,
    batch_size × N × joints for a batch and N × 3 for a Cartesian trajectory.

    - **Below the threshold**: CPU (lower overhead)

    - **At or above it**: GPU, if CUDA is available and the CuPy backend is active

  - **Dynamics**: ``inverse_dynamics_trajectory`` and
    ``forward_dynamics_trajectory`` always run on the CPU

**Memory Usage:**

  - **Joint trajectory**: ~12 bytes per (time, joint) element

  - **Cartesian trajectory**: ~36 bytes per time step

  - **Dynamics computation**: ~20 bytes per (time, joint) element

**Measured Speed:**

  - On an RTX 5070 Ti with ManipulaPy 1.5.0, the CPU path was faster for joint
    trajectories, and the GPU path was 1.14 to 1.17 times faster for Cartesian
    trajectories. See the Performance Guidelines in
    :doc:`../user_guide/CUDA_Kernels` for the timings.

------------------------
Configuration Guidelines
------------------------

**GPU Memory Pool Sizing:**

  - Small robots (≤6 DOF): 128-256 MB
  - Medium robots (7-12 DOF): 256-512 MB  
  - Large robots (>12 DOF): 512+ MB

**CUDA Threshold:**

  - The planner does not tune ``cuda_threshold``; it uses the value you pass.
  - Keep the default ``None`` (CPU path) unless you have measured a GPU gain
    on your hardware. ``0`` routes every trajectory to the GPU.

**Batch Size Recommendations:**

  - Memory-limited: batch_size ≤ 50
  - Compute-limited: batch_size ≤ 200
  - High-memory systems: batch_size ≤ 1000

-----------------
See Also
-----------------

- :doc:`cuda_kernels` -- Low-level CUDA acceleration functions
- :doc:`kinematics` -- Forward and inverse kinematics for trajectory execution
- :doc:`dynamics` -- Dynamics computations for torque calculation
- :doc:`control` -- Controllers for trajectory following
- :doc:`potential_field` -- Collision avoidance and path optimization
- :doc:`../user_guide/Path_Planning` -- Conceptual overview and planning strategies
