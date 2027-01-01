==========================
Control Module User Guide
==========================

The ManipulaPy Control Module provides comprehensive control algorithms for robotic manipulators. The control laws run on the active compute backend (NumPy by default; CuPy, PyTorch or JAX when selected). This guide covers all available control methods, their parameters, and usage examples.

.. note::
   **New in v1.4:** the control laws and metrics dispatch through the compute
   backend, so they run on NumPy, CuPy, PyTorch or JAX. They carry **no
   gradient guarantee** — the differentiable contract covers
   ``utils``/``kinematics``/``dynamics``/``singularity`` only. See the
   :doc:`Compute Backends guide <Backends>`.

.. contents:: Table of Contents
   :depth: 3
   :local:
   :backlinks: none

Overview
========

The control module implements various control strategies:

- **PID Control**: Classic feedback control

- **Computed Torque Control**: Model-based linearizing control

- **Model Predictive Control**: Joint tracking with optional position, velocity and torque limits

- **Adaptive Control**: Integrated joint torque correction

- **Robust Control**: Disturbance rejection

- **Feedforward Control**: Open-loop compensation

- **Kalman Filter**: Joint position and velocity estimation

Control uses the active array backend (see the :doc:`Compute Backends guide <Backends>`).
The MPC optimizer runs on the CPU and returns its predictions on the active backend.

Mathematical Foundation
=======================

This section summarizes the key control-law equations implemented in the ``ManipulatorController`` class.

Computed-Torque (Inverse Dynamics) Control
-------------------------------------------

Compute the required joint-torques to achieve a desired trajectory while compensating for the robot's nonlinear dynamics:

.. math::

   e &= q_d - q, \quad \dot{e} = \dot{q}_d - \dot{q}, \quad \int e\,dt = \sum e\,dt \\
   \tau &= M(q)\,\bigl(\ddot{q}_d + K_d\,\dot{e} + K_p\,e + K_i\,\!\!\int e\,dt\bigr) + C(q,\dot{q})\,\dot{q} + G(q) + J(q)^T F_{\rm tip}

Where:

- :math:`q,\dot{q},\ddot{q}` – actual joint angles, velocities, accelerations  
- :math:`q_d,\dot{q}_d,\ddot{q}_d` – desired joint trajectory  
- :math:`M(q)` – mass-inertia matrix  
- :math:`C(q,\dot{q})` – Coriolis/centrifugal matrix  
- :math:`G(q)` – gravity vector  
- :math:`K_p,K_i,K_d` – proportional, integral, derivative gains  

PID Control
-----------

A simpler joint-space PID law (no dynamics compensation):

.. math::

   \tau_{PID} = K_p\,e + K_i\,\int e\,dt + K_d\,\dot{e}

PD Feedforward Control
----------------------

Combine a PD feedback term with pure feedforward dynamics:

.. math::

   \tau = K_p\,e + K_d\,\dot{e} + \underbrace{M(q_d)\,\ddot{q}_d + C(q_d,\dot{q}_d)\,\dot{q}_d + G(q_d) + J(q_d)^T\,F_{ext}}_{\text{feedforward torque}}

Adaptive and robust tracking
----------------------------

Use desired minus measured position and velocity for both tracking modes.
Write :math:`e=q_d-q` and let :math:`\lambda>0` be ``tracking_rate`` in
inverse seconds. Both laws use a filtered error and a reference acceleration.

.. math::

   s = \dot e + \lambda e,\qquad
   a_r = \ddot q_d + \lambda\dot e + \lambda s

Let :math:`h` include the modeled velocity, gravity and tip-wrench terms.
An unknown opposing joint load :math:`d` enters the plant as
:math:`M\ddot q+h+d=\tau`.

**Adaptive tracking** estimates a constant load. Supply ``velocity_error``
and ``dt`` and choose a constant positive definite gain :math:`\Gamma`.
The implementation updates the estimate once per sample.

.. math::

   \hat d_{k+1} = \hat d_k + \Delta t\,\Gamma M^{-T}s,\qquad
   \tau = M a_r + h + \hat d_{k+1}

For the continuous-time law with exact nominal dynamics, the cross terms
cancel in the derivative of the following energy function.

.. math::

   V = \tfrac12 s^Ts + \tfrac12(d-\hat d)^T\Gamma^{-1}(d-\hat d),
   \qquad \dot V = -\lambda s^Ts

Omitting ``velocity_error`` retains the original integral correction.
Switching between modes resets the stored estimate. The estimate has
joint torque units and does not identify the robot's inertial parameters.
Tracking checks the adaptation gain on the host.

**Robust tracking** adds a bounded correction. Supply both errors, a
positive acceleration bound :math:`\rho` and a positive filtered velocity
width :math:`\phi`. The estimated compensation torque :math:`u_d` is the
disturbance estimate multiplied by its gain.

.. math::

   \tau = M\left[a_r + \rho\,\operatorname{clip}(s/\phi,-1,1)\right]+h+u_d

If every component of :math:`M^{-1}(d-u_d)` is bounded by :math:`\rho`
in magnitude, the continuous-time dynamics drive each component of
:math:`s` toward the boundary layer. A persistent load can leave a
residual tracking error inside it. Omitting the tracking inputs retains
feedforward compensation only.

Both arguments assume continuous feedback and unconstrained actuators.
Check the sampled response at the intended period, gains and torque limits.
A large sample period or actuator saturation can invalidate these results.

Kalman-Filter State Estimation
-------------------------------

Predict-update loop for joint state :math:`x = [q;\dot{q}]`:

1. **Prediction**  
   
   .. math::
   
      f(x,u) &= x + \Delta t\,[\dot q;\ddot q(x,u)] \\
      \hat{x}^- &= f(\hat{x},u), \quad F = \frac{\partial f}{\partial x},
      \quad P^- = F\,P\,F^T + Q

2. **Update**  
   
   .. math::
   
      K &= P^-\,H^T(H\,P^-\,H^T + R)^{-1} \\
      \hat{x} &= \hat{x}^- + K(y - H\,\hat{x}^-) \\
      P &= (I - KH)P^-(I - KH)^T + KRK^T

The extended Kalman filter observes the full state, so :math:`H=I`.
Use per-step process covariance :math:`Q` and measurement covariance :math:`R`.
Central differences of acceleration require four extra forward dynamics
evaluations per joint at each prediction. ``kalman_filter_control`` returns
estimates. Pass them to a tracking controller to compute torque.

Installation and Setup
=======================

Prerequisites
-------------

.. code-block:: bash

   pip install numpy matplotlib
   # Optional, only for the CuPy backend:
   pip install cupy-cuda11x  # or cupy-cuda12x for CUDA 12

Basic Import
------------

.. code-block:: python

   import numpy as np
   from ManipulaPy.control import ManipulatorController
   from ManipulaPy.dynamics import ManipulatorDynamics

Quick Start
===========

Initialize Controller
---------------------

.. code-block:: python

   # Assuming you have a dynamics object
   controller = ManipulatorController(dynamics)

   # Basic PID control example
   Kp = np.array([10.0, 8.0, 5.0, 3.0, 2.0, 1.0])  # Proportional gains
   Ki = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1])   # Integral gains
   Kd = np.array([1.0, 0.8, 0.5, 0.3, 0.2, 0.1])   # Derivative gains

   # Desired and current states
   thetalistd = np.array([0.5, 0.3, -0.2, 0.1, 0.0, 0.0])  # Desired angles
   thetalist = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])    # Current angles
   dthetalistd = np.zeros(6)  # Desired velocities
   dthetalist = np.zeros(6)   # Current velocities

   # Control signal
   tau = controller.pid_control(
       thetalistd, dthetalistd, thetalist, dthetalist, 
       dt=0.01, Kp=Kp, Ki=Ki, Kd=Kd
   )

Controller Types
================

PID Control
-----------

**Description**: Classic Proportional-Integral-Derivative control for joint space regulation.

.. automethod:: ManipulaPy.control.ManipulatorController.pid_control
   :no-index:

.. note::

   Both ``pid_control`` and ``computed_torque_control`` accept an optional ``i_clamp``
   keyword argument (default ``None``) that caps the
   integral error term to prevent windup during sustained tracking error. When
   provided, it must be a **positive scalar** — every joint's integral term is
   independently clamped to ``[-i_clamp, +i_clamp]``. Passing an array raises
   ``ValueError`` ("i_clamp must be a scalar"), as do negative, zero, ``nan``, or
   otherwise non-finite values. Rejected calls do not advance the integral.
   Switching between these two laws resets it. Gains can be scalars,
   joint vectors or square matrices that couple the joints.

**Example**:

.. code-block:: python

   # Define gains for 6-DOF manipulator
   Kp = np.array([15.0, 12.0, 8.0, 5.0, 3.0, 2.0])
   Ki = np.array([0.5, 0.4, 0.3, 0.2, 0.1, 0.1])
   Kd = np.array([2.0, 1.5, 1.0, 0.8, 0.5, 0.3])

   tau = controller.pid_control(
       thetalistd=desired_angles,
       dthetalistd=desired_velocities,
       thetalist=current_angles,
       dthetalist=current_velocities,
       dt=0.01,
       Kp=Kp, Ki=Ki, Kd=Kd
   )

PD Control
----------

**Description**: Proportional-Derivative control without integral term.

.. automethod:: ManipulaPy.control.ManipulatorController.pd_control
   :no-index:

**Example**:

.. code-block:: python

   Kp = np.array([20.0, 15.0, 10.0, 8.0, 5.0, 3.0])
   Kd = np.array([3.0, 2.5, 2.0, 1.5, 1.0, 0.5])

   tau = controller.pd_control(
       desired_position=desired_angles,
       desired_velocity=desired_velocities,
       current_position=current_angles,
       current_velocity=current_velocities,
       Kp=Kp, Kd=Kd
   )

Computed Torque Control
-----------------------

**Description**: Model-based control that linearizes the nonlinear robot dynamics.

.. automethod:: ManipulaPy.control.ManipulatorController.computed_torque_control
   :no-index:

**Example**:

.. code-block:: python

   # Supply the space wrench as moment about the world origin, then force.
   Kp = np.array([50.0, 40.0, 30.0, 20.0, 15.0, 10.0])
   Ki = np.array([1.0, 0.8, 0.6, 0.4, 0.3, 0.2])
   Kd = np.array([8.0, 6.0, 4.0, 3.0, 2.0, 1.0])

   gravity = np.array([0, 0, -9.81])

   tau = controller.computed_torque_control(
       thetalistd=desired_angles,
       dthetalistd=desired_velocities,
       ddthetalistd=desired_accelerations,
       thetalist=current_angles,
       dthetalist=current_velocities,
       g=gravity,
       dt=0.01,
       Kp=Kp, Ki=Ki, Kd=Kd,
       Ftip=np.zeros(6),
   )

The following experiment applies one Panda joint target under identical plant,
disturbance, integration, and torque-limit conditions. ``open-loop`` means
inverse-dynamics feedforward without state feedback; the comparison describes
this deterministic experiment rather than a universal controller ranking.

.. literalinclude:: ../../examples/robotics_motion_studies.py
   :language: python
   :dedent: 0
   :start-after: # [control-study-start]
   :end-before: # [control-study-end]

.. only:: html and not epub

   .. raw:: html

      <figure class="mp-tutorial-study">
         <picture>
            <source media="(prefers-reduced-motion: reduce)" srcset="../_static/tutorials/control/panda_controller_comparison.png">
            <img src="../_static/tutorials/control/panda_controller_comparison.gif" width="960" height="540" loading="lazy" alt="Open-loop feedforward, PID, and computed-torque Panda responses track the same joint target under identical disturbance and torque limits.">
         </picture>
         <figcaption>Three controllers respond to the same Panda step experiment.</figcaption>
      </figure>

.. only:: epub

   .. figure:: ../_static/tutorials/control/panda_controller_comparison.png
      :alt: Open-loop feedforward, PID, and computed-torque Panda responses track the same joint target under identical disturbance and torque limits.

      Three controllers respond to the same Panda step experiment.

.. only:: latex

   .. figure:: ../_static/tutorials/control/panda_controller_comparison.png
      :alt: Open-loop feedforward, PID, and computed-torque Panda responses track the same joint target under identical disturbance and torque limits.

      Three controllers respond to the same Panda step experiment.

**What to notice:** open-loop feedforward cannot correct accumulated state error.
PID reduces the error using feedback; computed torque also compensates the
nonlinear model in this specific, torque-limited run.

Feedforward Control
-------------------

**Description**: Open-loop control based on desired trajectory dynamics.

.. automethod:: ManipulaPy.control.ManipulatorController.feedforward_control
   :no-index:

**Example**:

.. code-block:: python

   gravity = np.array([0, 0, -9.81])
   external_forces = np.zeros(6)  # No external forces

   tau_ff = controller.feedforward_control(
       desired_position=trajectory_positions[i],
       desired_velocity=trajectory_velocities[i],
       desired_acceleration=trajectory_accelerations[i],
       g=gravity,
       Ftip=external_forces
   )

PD + Feedforward Control
------------------------

**Description**: Combines feedback PD control with feedforward compensation.

.. automethod:: ManipulaPy.control.ManipulatorController.pd_feedforward_control
   :no-index:

**Example**:

.. code-block:: python

   tau = controller.pd_feedforward_control(
       desired_position=trajectory_positions[i],
       desired_velocity=trajectory_velocities[i],
       desired_acceleration=trajectory_accelerations[i],
       current_position=current_angles,
       current_velocity=current_velocities,
       Kp=Kp, Kd=Kd,
       g=gravity,
       Ftip=external_forces
   )

Robust Control
--------------

Use ``disturbance_bound`` to bound the residual joint acceleration after
load compensation. The ``boundary_layer`` sets the width of the linear
region in filtered velocity units. Each accepts a positive finite scalar
for all joints or a vector of shape ``(n,)`` with one positive finite
value per joint. For example, on a two-joint arm you can combine
``disturbance_bound=[0.6, 0.8]`` with a shared ``boundary_layer=0.02``.
Column vectors of shape ``(n, 1)`` raise ``ValueError``.

.. automethod:: ManipulaPy.control.ManipulatorController.robust_control
   :no-index:

**Example**:

.. code-block:: python

   disturbance_estimate = np.array([0.1, -0.05, 0.08, 0.0, 0.02, -0.01])
   adaptation_gain = 0.5

   tau = controller.robust_control(
       thetalist=current_angles,
       dthetalist=current_velocities,
       ddthetalist=desired_accelerations,
       g=gravity,
       Ftip=external_forces,
       disturbance_estimate=disturbance_estimate,
       adaptation_gain=adaptation_gain,
       position_error=desired_angles - current_angles,
       velocity_error=desired_velocities - current_velocities,
       tracking_rate=4.0,
       disturbance_bound=1.0,
       boundary_layer=0.02,
   )

Adaptive Control
----------------

Estimate a constant opposing torque from the filtered tracking error.
Supply both ``velocity_error`` and ``dt`` to enable tracking. Use a positive
adaptation gain for each joint or a symmetric positive definite gain matrix.
Switching between tracking and legacy modes clears the stored load estimate.

.. warning::

   Omitting ``velocity_error`` selects legacy integral compensation, even
   when you pass ``dt``. It adds no position or velocity feedback beyond
   the integral term. Used alone on an undamped unit-inertia joint with
   positive integral gain :math:`\gamma`, the continuous-time error obeys
   :math:`e^{(3)} + \gamma e = 0`. Two roots have positive real parts,
   so the joint is unstable. Use this mode only with an independently
   stabilizing feedback loop and check stability with the added integral term.

.. automethod:: ManipulaPy.control.ManipulatorController.adaptive_control
   :no-index:

**Example**:

.. code-block:: python

   measurement_error = desired_angles - current_angles
   adaptation_gain = 0.1

   tau = controller.adaptive_control(
       thetalist=current_angles,
       dthetalist=current_velocities,
       ddthetalist=desired_accelerations,
       g=gravity,
       Ftip=external_forces,
       measurement_error=measurement_error,
       velocity_error=desired_velocities - current_velocities,
       tracking_rate=4.0,
       adaptation_gain=adaptation_gain,
       dt=0.01
   )

Advanced Features
=================

Joint and Torque Limit Enforcement
-----------------------------------

.. automethod:: ManipulaPy.control.ManipulatorController.enforce_limits
   :no-index:

**Example**:

.. code-block:: python

   # Define limits
   joint_limits = np.array([
       [-np.pi, np.pi],     # Joint 1
       [-np.pi/2, np.pi/2], # Joint 2
       [-np.pi, np.pi],     # Joint 3
       [-np.pi, np.pi],     # Joint 4
       [-np.pi/2, np.pi/2], # Joint 5
       [-np.pi, np.pi]      # Joint 6
   ])

   torque_limits = np.array([
       [-50, 50],  # Joint 1 torque limits (Nm)
       [-40, 40],  # Joint 2
       [-30, 30],  # Joint 3
       [-20, 20],  # Joint 4
       [-15, 15],  # Joint 5
       [-10, 10]   # Joint 6
   ])

   # At a stop, keep only velocities directed back into the allowed range.
   safe_angles, safe_velocities, safe_torques = controller.enforce_limits(
       thetalist=current_angles,
       dthetalist=current_velocities,
       tau=computed_torques,
       joint_limits=joint_limits,
       torque_limits=torque_limits
   )

Joint-space model predictive control
-------------------------------------

Use ``MPCController`` to track a joint target or preview a trajectory. At each
sample, the controller evaluates the inertia :math:`M` and the inverse
dynamics at zero acceleration :math:`h` at the measured state. It holds
both fixed over the horizon. For each interval of duration :math:`T`,
it predicts the next state under constant joint acceleration.

.. math::

   q_{k+1} = q_k + T v_k + \tfrac12 T^2 a_k, \qquad
   v_{k+1} = v_k + T a_k, \qquad
   \tau_k = M a_k + h

The objective sums the squared position and velocity tracking errors at
the end of each interval and the squared acceleration during it. Tune
``position_weight``, ``velocity_weight`` and ``acceleration_weight`` to trade
tracking accuracy against acceleration. Each reference can be a joint
vector or a ``(horizon, joints)`` array beginning one sample ahead.
Desired velocity defaults to zero.

.. code-block:: python

   import numpy as np
   from ManipulaPy.control import MPCController
   from ManipulaPy.ManipulaPy_data import get_robot_urdf
   from ManipulaPy.urdf_processor import URDFToSerialManipulator

   robot = URDFToSerialManipulator(get_robot_urdf("ur5"), load_meshes=False)
   mpc = MPCController(
       robot.dynamics, dt=0.04, horizon=10,
       velocity_limits=[(-0.5, 0.5)] * 6,
   )
   q = np.array([0.1, -0.5, 0.7, -0.9, 0.3, -0.1])
   v = np.zeros(6)
   goal = q + np.array([0.1, -0.1, 0.2, 0.1, 0.1, -0.1])
   plan = mpc.solve(q, v, goal)
   torque = plan.torque  # First interval only

Call ``solve`` again with fresh measurements after each interval.
``plan.positions``, ``plan.velocities``, ``plan.accelerations`` and ``plan.torques``
contain the full prediction. Supply ``joint_limits``, ``velocity_limits`` and
``torque_limits`` explicitly as one finite lower/upper pair per joint.
Omitted limits are unconstrained. A failed or infeasible solve raises
``RuntimeError``.
The NumPy/SciPy solve requires host transfers for device arrays and
does not support differentiation or JIT compilation.

To take the torque limits from the URDF, pass
``URDFToSerialManipulator.get_torque_limits()``. It returns
``(-effort, effort)`` pairs in ``joint_names`` order, in N m for revolute and
N for prismatic joints. It raises ``ValueError`` and names the joint if an
effort rating is missing, zero, negative or not finite.

.. code-block:: python

   mpc = MPCController(
       robot.dynamics, dt=0.04, horizon=10,
       torque_limits=robot.get_torque_limits(),
   )

.. warning::
   Bounds apply only to predicted samples. Holding a torque while the
   robot moves changes the acceleration as inertia and load change.
   Under a tip load, even a small change in the moment at a low-inertia
   wrist can produce a large velocity excursion within one interval.
   Check the nonlinear response at the intended sample period and load.
   Use independent limit enforcement for hardware.

Kalman Filter State Estimation
-------------------------------

.. automethod:: ManipulaPy.control.ManipulatorController.kalman_filter_predict
   :no-index:

.. automethod:: ManipulaPy.control.ManipulatorController.kalman_filter_update
   :no-index:

.. automethod:: ManipulaPy.control.ManipulatorController.kalman_filter_control
   :no-index:

**Example**:

.. code-block:: python

   # Define noise covariances
   Q = np.eye(12) * 0.01  # Process noise (12x12 for 6 positions + 6 velocities)
   R = np.eye(12) * 0.1   # Measurement noise

   # Use Kalman filter for state estimation
   estimated_angles, estimated_velocities = controller.kalman_filter_control(
       thetalistd=desired_angles,
       dthetalistd=desired_velocities,
       thetalist=measured_angles,
       dthetalist=measured_velocities,
       taulist=applied_torques,
       g=gravity,
       Ftip=external_forces,
       dt=0.01,
       Q=Q, R=R
   )

Tuning Methods
==============

Ziegler-Nichols Tuning
----------------------

.. automethod:: ManipulaPy.control.ManipulatorController.ziegler_nichols_tuning
   :no-index:

The parallel PI gains are :math:`K_p=0.45K_u` and
:math:`K_i=K_p/(T_u/1.2)=0.54K_u/T_u`.
Use independently established gains and periods when available. PI and
PID require a positive finite period. The P-only branch ignores it.

Estimating the ultimate gain from trials
----------------------------------------

.. automethod:: ManipulaPy.control.ManipulatorController.find_ultimate_gain_and_period
   :no-index:

.. automethod:: ManipulaPy.control.ManipulatorController.tune_controller
   :no-index:

An undamped rigid joint under proportional feedback can oscillate for
every positive gain. Its period alone cannot identify a unique limiting
gain. Supply recorded proportional-only position traces from the same
plant under the same step. Use one array per gain with shape
``(samples, joints)``. By default, ``max_steps=None`` uses the full recording.
An explicit positive integer limits both the analysis and returned error
norms to the first ``max_steps`` samples of each trial. A short window
can miss slow cycles or hide later decay or growth.

The estimator checks the last three cycles of signed error on each
excited joint. It looks for a continuous group of approximately sustained
trials with decay immediately below the group and growth immediately above
it on the same joint. A trial qualifies as sustained when its smallest
half-cycle swing is at least 95% of its largest. On a dense gain grid,
the estimator selects the measured gain with the least fractional amplitude
drift per second and returns that trial's period. If several joints qualify,
it returns the lowest qualifying gain. If no joint has an unambiguous
bracket, including when the best candidates tie, it raises ``RuntimeError``.

This example uses synthetic traces to illustrate the input format.

.. code-block:: python

   import numpy as np
   from ManipulaPy.control import ManipulatorController

   controller = ManipulatorController(None)
   t = np.arange(600) * 0.01
   trials = {
       gain: (1 - np.exp(rate * t) * np.cos(2 * np.pi * t))[:, None]
       for gain, rate in [(1, -0.2), (1.95, -0.01), (2, 0), (2.05, 0.01), (3, 0.2)]
   }
   Ku, Tu, gains, errors = controller.find_ultimate_gain_and_period(
       [0.0], [1.0], dt=0.01, gain_trials=trials
   )
   # The measured gain 2.0 has zero amplitude drift and a period of 1 second.
   Kp, Ki, Kd = controller.tune_controller(Ku, Tu, kind="PI")

Plotting and Analysis
=====================

Steady-State Response Analysis
------------------------------

.. automethod:: ManipulaPy.control.ManipulatorController.plot_steady_state_response
   :no-index:

**Example**:

.. code-block:: python

   # Simulate control response
   time_steps = np.linspace(0, 5, 500)
   response_data = []  # Your simulation data
   set_point = 0.5

   controller.plot_steady_state_response(
       time=time_steps,
       response=response_data,
       set_point=set_point,
       title="Joint 1 Step Response"
   )

Performance Metrics
-------------------

Calculate control performance metrics:

.. automethod:: ManipulaPy.control.ManipulatorController.calculate_rise_time
   :no-index:

.. automethod:: ManipulaPy.control.ManipulatorController.calculate_percent_overshoot
   :no-index:

.. automethod:: ManipulaPy.control.ManipulatorController.calculate_settling_time
   :no-index:

.. note::

   **v1.3.2 semantics:** ``calculate_settling_time`` returns the *first* time the
   response enters and stays within the tolerance band around the setpoint — using
   ``abs(set_point) * tolerance`` as the half-width so the band is correct for
   negative setpoints. The previous implementation used the signed
   ``set_point * tolerance`` threshold (wrong sign for negative targets) and returned
   the index of the last in-band sample rather than the first settled time
   (off-by-one for oscillatory responses). Callers upgrading from v1.3.1 may see
   different numeric return values for negative setpoints or oscillatory traces.

.. automethod:: ManipulaPy.control.ManipulatorController.calculate_steady_state_error
   :no-index:

**Example**:

.. code-block:: python

   # Calculate individual metrics
   rise_time = controller.calculate_rise_time(time, response, set_point)
   overshoot = controller.calculate_percent_overshoot(response, set_point)
   settling_time = controller.calculate_settling_time(time, response, set_point)
   steady_error = controller.calculate_steady_state_error(response, set_point)

   print(f"Rise Time: {rise_time:.3f}s")
   print(f"Overshoot: {overshoot:.2f}%")
   print(f"Settling Time: {settling_time:.3f}s")
   print(f"Steady-State Error: {steady_error:.4f}")

.. only:: html and not epub

   .. raw:: html

      <figure class="mp-tutorial-study">
         <picture>
            <source media="(prefers-reduced-motion: reduce)" srcset="../_static/tutorials/control/panda_control_metrics.png">
            <img src="../_static/tutorials/control/panda_control_metrics.gif" width="960" height="540" loading="lazy" alt="A computed-torque Panda step response is synchronized with its two-percent tolerance band, tracking error, torque effort, rise time, overshoot, settling time, and steady-state error.">
         </picture>
         <figcaption>Tracking response, effort, error, and public performance metrics share one timeline.</figcaption>
      </figure>

.. only:: epub

   .. figure:: ../_static/tutorials/control/panda_control_metrics.png
      :alt: A computed-torque Panda step response is synchronized with its two-percent tolerance band, tracking error, torque effort, rise time, overshoot, settling time, and steady-state error.

      Tracking response, effort, error, and public performance metrics share one timeline.

.. only:: latex

   .. figure:: ../_static/tutorials/control/panda_control_metrics.png
      :alt: A computed-torque Panda step response is synchronized with its two-percent tolerance band, tracking error, torque effort, rise time, overshoot, settling time, and steady-state error.

      Tracking response, effort, error, and public performance metrics share one timeline.

**What to notice:** rise time and overshoot describe the transient, settling
time requires the response to remain inside the ±2% tolerance band, and
steady-state error uses the final sample. A metric that never becomes defined is
shown as **not reached**, never as zero.

Cartesian Space Control
=======================

Joint Space Control
-------------------

.. automethod:: ManipulaPy.control.ManipulatorController.joint_space_control
   :no-index:

Cartesian Space Control
-----------------------

.. automethod:: ManipulaPy.control.ManipulatorController.cartesian_space_control
   :no-index:

Examples
========

Complete Control Loop Example
------------------------------

.. code-block:: python

   import numpy as np
   from ManipulaPy.backend import get_backend
   from ManipulaPy.control import ManipulatorController

   def control_loop_example(controller, dynamics):
       # Controllers and dynamics return arrays of the active backend (CuPy
       # arrays under CuPy). Convert each result to NumPy once; this is a
       # no-op under the default NumPy backend.
       backend = get_backend()

       # Initialize states
       current_angles = np.zeros(6)
       current_velocities = np.zeros(6)
       desired_angles = np.array([0.5, 0.3, -0.2, 0.1, 0.4, -0.1])
       
       # Control parameters
       Kp = np.array([20.0, 15.0, 12.0, 8.0, 5.0, 3.0])
       Ki = np.array([0.5, 0.4, 0.3, 0.2, 0.1, 0.1])
       Kd = np.array([2.0, 1.5, 1.2, 0.8, 0.5, 0.3])
       
       dt = 0.01
       simulation_time = 5.0
       steps = int(simulation_time / dt)
       
       # Storage for plotting
       time_history = []
       angle_history = []
       torque_history = []
       
       for step in range(steps):
           # Compute control signal
           tau = controller.computed_torque_control(
               thetalistd=desired_angles,
               dthetalistd=np.zeros(6),
               ddthetalistd=np.zeros(6),
               thetalist=current_angles,
               dthetalist=current_velocities,
               g=np.array([0, 0, -9.81]),
               dt=dt,
               Kp=Kp, Ki=Ki, Kd=Kd
           )
           tau = backend.to_numpy(tau)  # host array for dynamics and history

           # Simulate dynamics (simplified)
           accelerations = backend.to_numpy(dynamics.forward_dynamics(
               current_angles, current_velocities,
               tau, np.array([0, 0, -9.81]),
               np.zeros(6)
           ))
           
           # Update states
           current_velocities += accelerations * dt
           current_angles += current_velocities * dt
           
           # Store data
           time_history.append(step * dt)
           angle_history.append(current_angles.copy())
           torque_history.append(tau)
       
       return np.array(time_history), np.array(angle_history), np.array(torque_history)

Trajectory Tracking Example
----------------------------

.. code-block:: python

   def trajectory_tracking_example(controller, trajectory):
       """
       Example of tracking a predefined trajectory using PD+Feedforward control
       """
       positions = trajectory["positions"]
       velocities = trajectory["velocities"] 
       accelerations = trajectory["accelerations"]
       
       # Control gains
       Kp = np.array([25.0, 20.0, 15.0, 10.0, 8.0, 5.0])
       Kd = np.array([3.0, 2.5, 2.0, 1.5, 1.0, 0.8])
       
       current_state = np.zeros(6)
       current_velocity = np.zeros(6)
       
       tracking_errors = []
       
       for i in range(len(positions)):
           # Compute control with feedforward
           tau = controller.pd_feedforward_control(
               desired_position=positions[i],
               desired_velocity=velocities[i],
               desired_acceleration=accelerations[i],
               current_position=current_state,
               current_velocity=current_velocity,
               Kp=Kp, Kd=Kd,
               g=np.array([0, 0, -9.81]),
               Ftip=np.zeros(6)
           )
           
           # Calculate tracking error
           error = np.linalg.norm(positions[i] - current_state)
           tracking_errors.append(error)
           
           # Update state (simplified integration)
           # In practice, you would use your robot's dynamics
           current_state = positions[i]  # Perfect tracking for demo
       
       return tracking_errors

Troubleshooting
===============

Common Issues and Solutions
---------------------------

1. **Controller Instability**
   
   - **Cause**: Gains too high or improper tuning

   - **Solution**: Use Ziegler-Nichols tuning or reduce gains systematically

2. **CuPy Memory Errors** (only with the CuPy backend selected)
   
   - **Cause**: GPU memory exhaustion

   - **Solution**: Use smaller batch sizes or convert to CPU arrays when needed

3. **Numerical Issues**
   
   - **Cause**: Ill-conditioned matrices or extreme values

   - **Solution**: Add regularization or use more robust numerical methods

4. **Slow Performance**
   
   - **Cause**: Frequent CPU-GPU transfers (with a GPU backend selected)

   - **Solution**: Keep computations on GPU as much as possible

Best Practices
--------------

1. **Gain Tuning**:
   
   - Start with conservative gains and increase gradually
   - Use automatic tuning methods when possible
   - Test stability margins before deployment

2. **GPU Usage**:
   
   - With a GPU backend selected, convert inputs to its arrays early in the pipeline
   - Minimize data transfers between CPU and GPU
   - Use batch operations when possible

3. **Safety**:
   
   - Always enforce joint and torque limits
   - Implement emergency stops
   - Validate control signals before application

4. **Performance**:
   
   - Profile your control loop to identify bottlenecks
   - Use appropriate time steps for your application
   - Consider predictive control for better performance

Error Handling
--------------

.. code-block:: python

   from ManipulaPy.backend import get_backend

   try:
       # Convert the backend result (a CuPy array under CuPy) to NumPy once
       tau = get_backend().to_numpy(controller.computed_torque_control(...))

       # Check for NaN or infinite values
       if not np.all(np.isfinite(tau)):
           raise ValueError("Control signal contains invalid values")
           
       # Enforce safety limits
       safe_tau = np.clip(tau, torque_limits[:, 0], torque_limits[:, 1])
       
   except Exception as e:
       print(f"Control error: {e}")
       # Implement fallback strategy
       tau = np.zeros(6)  # Safe fallback

API Reference
=============

.. autoclass:: ManipulaPy.control.ManipulatorController
   :no-members:
   :no-index:
   :undoc-members:
   :show-inheritance:

Additional Resources
====================
- :doc:`Trajectory_Planning` - Motion planning and trajectory generation
- :doc:`../api/control` - Complete API reference

For issues and questions:

- GitHub Issues: `ManipulaPy Issues <https://github.com/boelnasr/ManipulaPy/issues>`_
- Documentation: `ManipulaPy Docs <https://boelnasr.github.io/ManipulaPy/>`_
