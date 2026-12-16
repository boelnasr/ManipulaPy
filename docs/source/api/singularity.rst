.. _api-singularity:

===============================
Singularity API Reference
===============================

This page documents **ManipulaPy.singularity**, the module for comprehensive singularity analysis of robotic manipulators including detection, visualization, and workspace analysis with optional CUDA acceleration.

.. tip::
   For conceptual explanations, see :doc:`../user_guide/Singularity_Analysis`.

---

.. contents::
   :local:
   :depth: 2
   :backlinks: none

---

Singularity Class
=================

.. currentmodule:: ManipulaPy.singularity

.. autoclass:: Singularity
   :no-members:
   :show-inheritance:

   Main class for singularity analysis of robotic manipulators providing detection, manipulability analysis, workspace visualization, and condition number computations.

   .. rubric:: Constructor

   .. automethod:: __init__

---

Singularity Detection
=====================

Primary Detection Methods
-------------------------

.. automethod:: Singularity.singularity_analysis

   Analyzes if the manipulator is at a singularity from the singular values of the space-frame Jacobian
   (works for any Jacobian shape). Flags a singularity when the smallest singular value is below 1e-4.

.. automethod:: Singularity.near_singularity_detection

   Detects proximity to singularities using condition number analysis.
   
   A singular Jacobian has an infinite condition number and always returns True.
   The condition number mixes linear (m/s) and angular (rad/s) rows, so it depends on the length unit.

Condition Analysis
------------------

.. automethod:: Singularity.condition_number

   Computes the condition number of the Jacobian matrix using singular value decomposition.
   
   Returns ``inf`` when the ratio is NaN (for example a fully rank-deficient Jacobian).

---

Manipulability Analysis
=======================

Ellipsoid Visualization
-----------------------

.. automethod:: Singularity.manipulability_ellipsoid

   Generates and plots manipulability ellipsoids for linear and angular velocity components.
   Uses SVD to compute ellipsoid radii and orientations from Jacobian submatrices.

   **Technical Details:**
   
   - Splits the space Jacobian ``[ω; v]`` into the angular rows ``J[:3,:]`` and the
     end-effector linear Jacobian ``J[3:,:] - [p]× J[:3,:]``, where ``p`` is the
     end-effector position from forward kinematics
   - Computes SVD for each component: U, S, V = svd(J_component)
   - Ellipsoid radii are the singular values: ``J v_i = σ_i u_i``, so the image of
     unit joint rates has semi-axes ``σ_i`` along ``u_i`` (m/s per rad/s for the
     linear block); a direction with ``σ_i = 0`` is flat
   - Generates sphere points and transforms using U and radii
   - Creates dual plot with blue (linear) and red (angular) ellipsoids

---

Workspace Analysis
==================

Monte Carlo Methods
-------------------

.. automethod:: Singularity.plot_workspace_monte_carlo

   Estimates robot workspace using Monte Carlo sampling.
   Generates random joint configurations and computes reachable end-effector positions.
   The samples are drawn on the GPU when CUDA is available
   (``ManipulaPy.cuda_kernels.CUDA_AVAILABLE``) and with
   ``numpy.random.default_rng(1234)`` otherwise, so the method also runs on
   CPU-only machines.

   **CUDA Path Details:**
   
   - Uses numba.cuda for GPU acceleration
   - Random number generation via xoroshiro128p_uniform_float32
   - Parallel joint angle sampling with configurable thread blocks
   - Thread block size: 256 threads per block
   - Grid size: (num_samples + 255) // 256 blocks

   **Processing Pipeline:**
   
   1. Draw uniform joint samples within the limits: a CUDA kernel with
      xoroshiro128+ states, or NumPy without CUDA
   2. Copy the samples to the host (CUDA path only)
   3. Compute forward kinematics for every sample on the host
   4. Generate convex hull from workspace points
   5. Visualize using matplotlib plot_trisurf

---

Mathematical Implementation
===========================

Jacobian Analysis
-----------------

All methods rely on the Jacobian matrix computation from the SerialManipulator:

- **Frame**: Uses "space" frame for consistency

- **Dimensions**: 6×n matrix (6 DOF × n joints)

- **Components**: Rows 0-2 are the angular velocity and rows 3-5 the linear velocity of the point at the space-frame origin, in the screw-axis ordering [ω; v] (see :doc:`kinematics`). The end effector moves at v + ω × p, so ``manipulability_ellipsoid`` uses ``J[3:,:] - [p]× J[:3,:]`` as its linear block

Singularity Threshold
-----------------------

Singularity detection uses the smallest singular value of the Jacobian (backend ``svdvals``):

- **Threshold**: 1e-4 (configurable in source)

- **Method**: Smallest singular value below the threshold

- **Precision**: Double precision floating point

Condition Number Calculation
----------------------------

Matches numpy.linalg.cond() (2-norm condition number):

- **Method**: Ratio of largest to smallest singular values

- **Algorithm**: SVD-based computation

- **Stability**: Numerically stable for ill-conditioned matrices

SVD Implementation
------------------

Manipulability ellipsoid generation uses numpy.linalg.svd():

- **Decomposition**: J = U @ diag(S) @ V.T

- **Radii computation**: S (the singular values)

- **Transformation**: Ellipsoid points = U @ diag(radii) @ sphere_points

Convex Hull Generation
----------------------

Workspace visualization uses scipy.spatial.ConvexHull:

- **Algorithm**: Quickhull algorithm

- **Input**: N×3 array of workspace points

- **Output**: Triangulated surface mesh

- **Visualization**: Matplotlib plot_trisurf with viridis colormap

---

Performance Characteristics
===========================

Computational Complexity
------------------------

.. list-table::
   :header-rows: 1
   :widths: 35 20 45

   * - Method
     - Complexity
     - Primary Operations
   * - ``singularity_analysis``
     - O(n³)
     - Jacobian + SVD (singular values only)
   * - ``condition_number``
     - O(n³)
     - Jacobian + SVD
   * - ``manipulability_ellipsoid``
     - O(n³ + m)
     - 2×SVD + sphere generation
   * - ``plot_workspace_monte_carlo``
     - O(k×n²)
     - k×forward_kinematics + convex_hull

Memory Requirements
-------------------

CUDA kernel memory allocation (CUDA path only):

- **joint_samples**: num_samples × num_joints × float32

- **rng_states**: num_samples × state_size

- **device_joint_limits**: num_joints × 2 × float32

Thread Configuration
--------------------

CUDA kernel execution parameters (CUDA path only):

- **threads_per_block**: 256 (fixed)

- **blocks_per_grid**: ceil(num_samples / 256)

- **total_threads**: blocks_per_grid × threads_per_block

---

Data Flow Architecture
======================

Singularity Analysis Pipeline
-----------------------------

1. **Input**: Joint angles (numpy.ndarray)

2. **Jacobian Computation**: SerialManipulator.jacobian()

3. **Analysis**: Smallest singular value or condition number calculation

4. **Output**: Boolean or float result

Manipulability Ellipsoid Pipeline
---------------------------------

1. **Input**: Joint angles + optional axis

2. **Jacobian Decomposition**: Split into linear/angular components

3. **SVD Analysis**: Compute singular values and vectors

4. **Ellipsoid Generation**: Transform unit sphere using SVD results

5. **Visualization**: Matplotlib 3D surface plotting

Workspace Analysis Pipeline
---------------------------

1. **Sampling setup**: Device memory and random states on the GPU, or a seeded NumPy generator without CUDA

2. **Sampling**: Generate random joint configurations

3. **Host Transfer**: Copy samples from GPU to CPU (CUDA path only)

4. **Forward Kinematics**: Batch computation of end-effector positions

5. **Convex Hull**: Geometric analysis of workspace boundary

6. **Visualization**: 3D triangulated surface rendering

---

Error Handling and Validation
=============================

Input Validation
----------------

- **Joint angles**: Verified as numpy arrays with correct dimensions

- **Joint limits**: Validated as list of tuples with numeric values

- **Thresholds**: Checked for positive numeric values

Numerical Stability
-------------------

- **Singular matrices**: Handled gracefully in condition number computation

- **Zero singular values**: Reported as an infinite condition number

- **Ill-conditioned systems**: SVD provides robust decomposition

CUDA Error Management
---------------------

- **Memory allocation**: Automatic cleanup on kernel completion

- **Thread synchronization**: Implicit synchronization after kernel launch

- **Device compatibility**: Runtime detection of CUDA availability; without it the samples come from NumPy

---

See Also
========

* :doc:`kinematics` -- SerialManipulator class for Jacobian computation
* :doc:`utils` -- Mathematical utilities and matrix operations
* :doc:`path_planning` -- Trajectory planning with singularity considerations
* :doc:`control` -- Control algorithms affected by singularities
