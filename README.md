# ManipulaPy

<div align="center">

[![PyPI](https://img.shields.io/pypi/v/ManipulaPy)](https://pypi.org/project/ManipulaPy/)
[![Downloads](https://static.pepy.tech/badge/ManipulaPy)](https://pepy.tech/project/ManipulaPy)
[![GitHub stars](https://img.shields.io/github/stars/boelnasr/ManipulaPy?style=flat&color=yellow)](https://github.com/boelnasr/ManipulaPy/stargazers)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)

[![CI](https://github.com/boelnasr/ManipulaPy/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/boelnasr/ManipulaPy/actions/workflows/test.yml)
[![Coverage badge](https://raw.githubusercontent.com/boelnasr/ManipulaPy/python-coverage-comment-action-data/badge.svg)](https://github.com/boelnasr/ManipulaPy/tree/python-coverage-comment-action-data)
[![Google TPU v5e via JAX](https://img.shields.io/badge/Google%20TPU-v5e-4285F4?logo=googlecloud&logoColor=white)](#tpu-with-jax)
[![status](https://joss.theoj.org/papers/e0e68c2dcd8ac9dfc1354c7ee37eb7aa/status.svg)](https://joss.theoj.org/papers/e0e68c2dcd8ac9dfc1354c7ee37eb7aa)

**Model, plan, simulate, and control robot arms in Python.**

Run kinematics and dynamics on a CPU, GPU, or Google TPU v5e with the same API. Add camera simulation and object detection for perception tasks.

[Quick start](#quick-start) • [Documentation](https://manipulapy.readthedocs.io/) • [Examples](Examples/) • [Changelog](CHANGELOG.md) • [Contributing](CONTRIBUTING.md)

<img src="https://raw.githubusercontent.com/boelnasr/ManipulaPy/main/docs/source/_static/gifs/ur5_pick_motion.gif" alt="UR5 executing a quintic-timed reach trajectory in PyBullet" width="540">

</div>

---

## Why ManipulaPy

Most Python robotics packages cover one slice well — kinematics, simulation, or perception — and force you to glue the rest together. ManipulaPy ships the full stack with a consistent API:

- **Unified surface** — kinematics, dynamics, control, planning, simulation, and vision share the same `SerialManipulator` / `ManipulatorDynamics` objects.
- **Differentiable, on four backends** — the same kinematics and dynamics run on NumPy, CuPy, PyTorch, or JAX behind one dispatch API. Under PyTorch and JAX the core math is autodiff-safe, so `∂FK/∂θ` and `∂(inverse dynamics)/∂θ` come straight from `torch.autograd` or `jax.grad` — no finite differences, no second implementation to keep in sync.
- **CPU by default** — choose [JAX on TPU v5e](#tpu-with-jax) for kinematics and dynamics, or [CuPy on CUDA](#gpu-acceleration) for trajectory generation. The planner uses CUDA only when you select CuPy and set an integer `cuda_threshold`. Trajectory dynamics stay on the CPU.
- **Production-ready URDF** — native NumPy 2.0–compatible parser with `package://`, `file://`, and ROS package discovery built in.
- **[URDF physics checks](docs/source/api/urdf.rst)** — inspect mass, inertia, joint limits and mesh references with `python -m ManipulaPy.urdf robot.urdf`. Use `robot.to_manipulator_dynamics(strict=True)` to reject unreliable chain dynamics.
- **25 bundled robots** — Universal Robots, Fanuc, KUKA, Kinova, Franka, UFactory, Robotiq, ABB. Load any of them by name.

---

## Updated during the submission period

Fixes shipped in [1.4.2](CHANGELOG.md#142--2026-10-13):

- **Deterministic default end effector**: no longer depends on `PYTHONHASHSEED`, and it follows a documented rule. ([7c7c27f](https://github.com/boelnasr/ManipulaPy/commit/7c7c27f09b9d8c756d7191fe9c77fc8ac4d82043))
- **`tip_link` validated against the joint chain**: an unreachable link, or one with no actuated joint to the root, raises `ValueError`. ([7c7c27f](https://github.com/boelnasr/ManipulaPy/commit/7c7c27f09b9d8c756d7191fe9c77fc8ac4d82043))
- **`extract_screw_axes(tip_link=...)` uses only the root → tip chain**: a Panda to `panda_grasptarget` now gives 7 columns, not 8, and the new `joint_names` key lists them. ([7c7c27f](https://github.com/boelnasr/ManipulaPy/commit/7c7c27f09b9d8c756d7191fe9c77fc8ac4d82043))
- **`near_singularity_detection` fixed**: it used to report every configuration as near-singular. The default threshold is now 1e3 on the condition number. ([7e686ee](https://github.com/boelnasr/ManipulaPy/commit/7e686ee003fba28ffe2b3fac443ac6375e22f6eb))
- **ASCII import greeting on stderr**: this fixes the crash on Windows cp1252 consoles, and stdout stays clean. ([847b963](https://github.com/boelnasr/ManipulaPy/commit/847b9639d6599a296f4d1299d671eccce3b39d42))
- **`extract_omega_list` returns 3 × n rotation axes for 6 × n screws**: this fixes `omega_list` in `URDF.to_serial_manipulator()`. ([1bf3b1e](https://github.com/boelnasr/ManipulaPy/commit/1bf3b1ecf860ffc18f85bd98a269eb4fe9a1a577))

---

## Quick start

### Install

```bash
# Lightweight default — kinematics, dynamics, control, native URDF parser, CPU trajectories
pip install ManipulaPy

# Add the features you need:
pip install "ManipulaPy[simulation]"   # PyBullet physics + visualization
pip install "ManipulaPy[urdf]"         # trimesh-backed mesh loading
pip install "ManipulaPy[meshes]"       # mesh files of the bundled robots
pip install "ManipulaPy[vision]"       # OpenCV + Ultralytics YOLO + torch
pip install "ManipulaPy[ml]"           # scikit-learn (DBSCAN clustering)
pip install "ManipulaPy[cuda]"         # CuPy 13.x for CUDA 12.x toolchains
pip install "ManipulaPy[pytorch]"      # PyTorch backend — differentiable core math
pip install "ManipulaPy[jax-cpu]"      # JAX backend (CPU); [jax-cuda] for CUDA 12
pip install "ManipulaPy[jax-tpu]"      # JAX backend for TPU v5e on Linux, Python 3.12+
pip install "ManipulaPy[all]"          # all of the above but [meshes] and the JAX GPU/TPU wheels
```

For CUDA 11.x toolchains use `[gpu-cuda11]`; for AMD/ROCm use `[gpu-rocm]`. Full matrix in the [Installation Guide](docs/source/Installation%20Guide.rst).

#### TPU with JAX

On a **Google TPU v5e** runtime with Linux and Python 3.12+, install `ManipulaPy[jax-tpu]` as shown above. Select JAX in your Python session and check the active devices before running kinematics or dynamics.

```python
import jax
from ManipulaPy.backend import set_backend

set_backend("jax")
print(jax.devices())  # Look for TPU devices here.
```

TPU v5e emulates float64, so numerical tolerances vary with the operation and input. See the [accuracy tiers](docs/source/user_guide/Backends.rst). TPU v6e has not been validated.

#### Apple Silicon (M1/M2/M3)

The default `pip install ManipulaPy` installs cleanly — all CPU features (kinematics, IK, dynamics, trajectory planning) work natively on macOS ARM. PyPI ships no `pybullet` wheel for Apple Silicon, so a source build can fail under Clang; if you need the `[simulation]` extra, install PyBullet from conda-forge first:

```bash
conda install -c conda-forge pybullet
pip install ManipulaPy            # or: pip install "ManipulaPy[simulation]"
```

CUDA/GPU features are not available on macOS — the `[cuda]` extra is skipped automatically (`sys_platform != 'darwin'`).

### Requirements

| | Supported | Notes |
|---|---|---|
| **Python** | 3.11 – 3.14 | CI matrix runs all four; 3.13 and 3.14 added, 3.9 and 3.10 dropped in v1.5.0 |
| **OS** | Linux (primary) · macOS · Windows | CUDA extras Linux-only |
| **CPU stack** | NumPy ≥ 2.0,< 3.0 · SciPy ≥ 1.13 · Numba ≥ 0.60 · Matplotlib ≥ 3.9 · Pillow ≥ 8.0 · defusedxml ≥ 0.7.1 | Installed by default |
| **GPU stack** | CUDA 12.x via `[cuda]` · CUDA 11.x via `[gpu-cuda11]` | NVIDIA, compute capability ≥ 6.0 |
| **Simulation** | PyBullet ≥ 3.2 | Optional, `[simulation]` extra |
| **Vision** | OpenCV ≥ 4.8.1 · Ultralytics ≥ 8.4 · PyTorch ≥ 2.7.1 | Optional, `[vision]` extra |
| **Backends** | PyTorch ≥ 2.7.1 via `[pytorch]` · JAX ≥ 0.6 via `[jax-cpu]` / `[jax-cuda]` · JAX ≥ 0.11.2 via `[jax-tpu]` (Linux, Python ≥ 3.12) | Optional, differentiable core math |

### Verify

```python
import ManipulaPy
ManipulaPy.check_dependencies()    # ✅/❌ for each feature
```

`import ManipulaPy` prints a one-line ASCII greeting to stderr (since 1.4.2), and nothing to stdout. Set `MANIPULAPY_QUIET=1` to hide it.

### 30-second demo

```python
import numpy as np
from ManipulaPy.urdf import URDF
from ManipulaPy.ManipulaPy_data import get_robot_urdf
from ManipulaPy.path_planning import OptimizedTrajectoryPlanning

# Load any of the 25 bundled robots by name
robot_urdf = get_robot_urdf("ur5")
robot = URDF.load(robot_urdf)
serial = robot.to_serial_manipulator()
dynamics = robot.to_manipulator_dynamics()

# Forward kinematics
joint_angles = np.array([0.1, 0.2, -0.3, -0.5, 0.2, 0.1])
T = serial.forward_kinematics(joint_angles)
print("end-effector:", T[:3, 3])

# Trajectory planning — runs on the CPU unless you opt in to the GPU (see below)
planner = OptimizedTrajectoryPlanning(
    serial, robot_urdf, dynamics, joint_limits=[(-np.pi, np.pi)] * 6,
)
traj = planner.joint_trajectory(
    thetastart=np.zeros(6), thetaend=joint_angles,
    Tf=5.0, N=1000, method=5,   # 5 = quintic; 3 = cubic; 1 = linear
)
print(f"trajectory: {traj['positions'].shape[0]} points")
```

That snippet runs end-to-end on a default `pip install ManipulaPy` — no GPU required. The default `cuda_threshold=None` keeps every trajectory on the CPU, even with CuPy selected on a CUDA machine. To use the CUDA kernels, install the `[cuda]` extra, select the CuPy backend (`from ManipulaPy.backend import set_backend; set_backend("cupy")`; NumPy stays the default) and pass an integer threshold, such as `cuda_threshold=0` to route every trajectory. Measured on an RTX 5070 Ti, the CPU path is faster for joint trajectories and the GPU is at most 1.2 times faster for Cartesian ones; see [GPU acceleration](#gpu-acceleration).

---

## Guided tour

The same `serial` / `dynamics` objects from the demo above feed every module. The snippets below build on that setup.

### Inverse kinematics — three solvers, one interface

```python
from ManipulaPy.kinematics import SerialManipulator  # already loaded as `serial`

# Target pose: 30 cm forward, 20 cm up, no rotation change
T_target = serial.forward_kinematics(np.zeros(6))
T_target[:3, 3] += np.array([0.30, 0.0, 0.20])

# 1. Damped least-squares (fast, single seed)
q_dls, ok, _iters = serial.iterative_inverse_kinematics(
    T_target, thetalist0=np.zeros(6),
)

# 2. Smart IK — picks an initial guess based on a workspace heuristic
q_smart, ok, _iters = serial.smart_inverse_kinematics(
    T_target, strategy="workspace_heuristic", theta_current=np.zeros(6),
)

# 3. Robust multi-start for tough poses
q_robust, ok, _attempts, solver_name = serial.robust_inverse_kinematics(
    T_target, max_attempts=10,
)
```

`smart_inverse_kinematics` picks an initial guess strategy (workspace heuristic, cached previous solution, etc.) for the damped least-squares solver; `trac_ik` adds an SQP fallback.

### Dynamics — mass matrix, gravity, inverse/forward

```python
q  = np.array([0.1, 0.2, -0.3, -0.5, 0.2, 0.1])
qd = np.zeros(6)
qdd_des = np.array([0.1, 0.0, -0.1, 0.0, 0.0, 0.0])
g = np.array([0.0, 0.0, -9.81])
F_ext = np.zeros(6)

M = dynamics.mass_matrix(q)                              # (n, n)
c = dynamics.velocity_quadratic_forces(q, qd)            # (n,)
g_forces = dynamics.gravity_forces(q, g)                 # (n,)
tau = dynamics.inverse_dynamics(q, qd, qdd_des, g, F_ext)  # required torques
qdd = dynamics.forward_dynamics(q, qd, tau, g, F_ext)      # resulting accel
```

### Control — PID and computed-torque in one line each

```python
from ManipulaPy.control import ManipulatorController

ctrl = ManipulatorController(dynamics)
Kp, Ki, Kd = np.full(6, 80.0), np.full(6, 1.5), np.full(6, 20.0)
q_des = np.array([0.2, -0.1, 0.4, -0.3, 0.1, 0.0])

# PID step (joint-space)
tau_pid = ctrl.pid_control(
    thetalistd=q_des, dthetalistd=np.zeros(6),
    thetalist=q,      dthetalist=qd,
    dt=0.01, Kp=Kp, Ki=Ki, Kd=Kd,
)

# Computed-torque step (cancels the nonlinear dynamics)
tau_ctc = ctrl.computed_torque_control(
    thetalistd=q_des, dthetalistd=np.zeros(6), ddthetalistd=np.zeros(6),
    thetalist=q,      dthetalist=qd,
    g=g, dt=0.01, Kp=Kp, Ki=Ki, Kd=Kd,
)

# Ziegler-Nichols auto-tuning from a measured ultimate gain/period
Kp_t, Ki_t, Kd_t = ctrl.ziegler_nichols_tuning(Ku=120.0, Tu=0.65, kind="PID")
```

Also available: `robust_control`, `adaptive_control`, `feedforward_control`, `kalman_filter_control`, plus settling-time / overshoot / rise-time analysis helpers.

### Planning around obstacles

`OptimizedTrajectoryPlanning` does not avoid obstacles in the workspace. `plan_motion` does: give it a validity check, such as the one `CollisionModel` builds from the collision geometry of a URDF.

```python
from ManipulaPy.collision import Box, CollisionModel
from ManipulaPy.motion_planner import plan_motion

panda = URDF.load(get_robot_urdf("panda"))   # meshes: source checkout, not the PyPI package
post = np.eye(4)
post[:3, 3] = [0.45, 0.0, 0.25]              # m, centre of the box in the base frame

model = CollisionModel(
    panda,
    [f"panda_joint{i}" for i in range(1, 8)],         # the order of q
    fixed_positions={"panda_finger_joint1": 0.02},    # m
    obstacles=[Box(size=(0.1, 0.1, 0.5), pose=post, name="post")],
    margin=0.01,                                      # m
)
plan = plan_motion(
    np.array([-0.9, 0.3, 0.0, -1.9, 0.0, 2.2, 0.8]),  # start, rad
    np.array([0.9, 0.3, 0.0, -1.9, 0.0, 2.2, 0.8]),   # goal, rad
    model.is_valid,
    joint_limits=panda.joint_limits[:7],
    velocity_limits=np.full(7, 2.0),                  # rad/s
    acceleration_limits=np.full(7, 4.0),              # rad/s^2
    timeout=20.0,
    seed=0,
)
print(f"{plan.times[-1]:.2f} s, {len(plan.times)} samples")
```

Meshes are replaced by convex hulls, links without collision geometry are not checked, and jerk is not limited. Read the [limitations](https://manipulapy.readthedocs.io/en/latest/api/collision.html) before you use a plan on a real robot.

### Simulation — PyBullet, with or without GUI

```python
from ManipulaPy.sim import Simulation

sim = Simulation(
    urdf_file_path=robot_urdf,
    joint_limits=[(-np.pi, np.pi)] * 6,
    torque_limits=[(-150, 150)] * 6,
    time_step=1/240,
)
sim.initialize_robot()
sim.set_robot_models(serial, dynamics)
sim.run_trajectory(traj["positions"])     # replay the planner output
sim.close_simulation()
```

`Simulation` works headlessly through PyBullet DIRECT mode (CI-friendly) or with the GUI sliders enabled. Trajectory replay, joint-parameter sliders, end-effector trail visualization, and a reset button are all built in.

### Vision — capture, detect, cluster

```python
from ManipulaPy.vision import Vision
from ManipulaPy.perception import Perception

# A virtual camera in the PyBullet scene, 2 m above the origin, looking down
vision = Vision(camera_configs=[{"translation": [0, 0, 2], "rotation": [180, 0, 0]}])
rgb, depth = vision.capture_image(camera_index=0)   # depth in metres

# YOLOv8 detection + depth back-projection in one call (requires [vision]).
# Positions are in the camera frame: +X right, +Y down, +Z forward.
positions, orientations = vision.detect_obstacles(
    depth_image=depth, rgb_image=rgb, depth_threshold=5.0,
)

# Or go one level up: capture + detect + DBSCAN cluster (requires [vision, ml])
perception = Perception(vision_instance=vision)
points, cluster_labels = perception.detect_and_cluster_obstacles(
    camera_index=0, depth_threshold=5.0, eps=0.05, min_samples=10,
)
```

Stereo rectification, disparity, and 3D point-cloud generation live on the same `Vision` class — see [`Examples/advanced_examples/stereo_vision_advanced_demo.py`](Examples/advanced_examples/stereo_vision_advanced_demo.py).

---

## Package layout

```
ManipulaPy/
├── backend/             # Array-backend protocol + registry — NumPy · CuPy · PyTorch · JAX
├── utils/               # SO(3)/SE(3) screw math, exponentials, logarithms, time scaling
├── kinematics/          # SerialManipulator — FK, IK (DLS/TRAC-IK/smart), Jacobians
├── dynamics/            # ManipulatorDynamics — M, C, g, inverse / forward dynamics
├── control/             # ManipulatorController — PID, CTC, adaptive, robust, Kalman
├── planning/            # OptimizedTrajectoryPlanning — CPU/GPU quintic·cubic·linear
├── motion_planner.py    # plan_motion — joint-space planning around obstacles
├── collision.py         # CollisionModel — robot vs. obstacles and itself, from a URDF
├── singularity/         # Manipulability ellipsoid, condition number, MC workspace
├── potential_field/     # Attractive + repulsive fields (sign-corrected in v1.3.2)
├── urdf/                # Native URDF parser — package://, file://, ROS discovery
│   ├── parser.py        #   v1.3.2: NumPy 2.0 compatible, no urchin dependency
│   ├── resolver.py      #   PackageResolver — explicit overrides + auto-discovery
│   └── scene.py         #   Visualization / kinematic tree introspection
├── sim/                 # PyBullet wrapper                        [simulation]
├── vision.py            # OpenCV + Ultralytics YOLO + stereo      [vision]
├── perception.py        # Depth → obstacles + DBSCAN clustering   [vision, ml]
├── cuda_kernels/        # Numba/CuPy kernel registry              [cuda]
└── ManipulaPy_data/     # 25 bundled robot URDFs (meshes: repository only)
```

The library is layered: every higher-level module depends only on the ones above it in this list. You can use `kinematics` / `dynamics` / `control` / `planning` end-to-end with zero optional dependencies installed.

Most of these were single modules before v1.4 and became packages during the backend migration. **Existing imports keep working** — `ManipulaPy.path_planning` and `ManipulaPy.ik_helpers` remain importable as compatibility shims, and the public API is frozen by a regression test.

---

## What it looks like

### UR5 trajectory planning

A five-second quintic trajectory moves all six joints together. Forward kinematics maps those joint angles to the tool path on the right.

![UR5 joint angles over five seconds and the corresponding curved tool path in the horizontal plane](https://raw.githubusercontent.com/boelnasr/ManipulaPy/main/docs/source/_static/images/ur5-quintic.png)

### Franka Panda near a singularity

As the arm extends, the smallest singular value of its Jacobian falls and the condition number rises. Near the final pose, even a small change in tool velocity can require large changes in joint velocities.

![Three poses of the Panda arm reaching upward, with the final pose marked in orange](https://raw.githubusercontent.com/boelnasr/ManipulaPy/main/docs/source/_static/images/panda-singularity.webp)

![The smallest singular value falls below the study threshold of 0.0001 as the condition number reaches 28,202](https://raw.githubusercontent.com/boelnasr/ManipulaPy/main/docs/source/_static/images/panda-jacobian.png)

### Motion examples

<table>
<tr>
<td width="50%" align="center">

<img src="https://raw.githubusercontent.com/boelnasr/ManipulaPy/main/docs/source/_static/gifs/pick_and_place.gif" alt="Franka Panda picking a cube and placing it at a new location" width="100%">

**Pick and place**

Panda lifts a cube to a new pose along a quintic-timed path.

</td>
<td width="50%" align="center">

<img src="https://raw.githubusercontent.com/boelnasr/ManipulaPy/main/docs/source/_static/gifs/joint_trajectory.gif" alt="Six joint angles unrolling through a quintic-timed trajectory" width="100%">

**Trajectory planning**

Quintic time-scaled joint trajectory, CPU or CUDA.

</td>
</tr>
<tr>
<td width="50%" align="center">

<img src="https://raw.githubusercontent.com/boelnasr/ManipulaPy/main/docs/source/_static/gifs/ee_path.gif" alt="UR5 end-effector tracing the same path in 3D" width="100%">

**Forward kinematics**

End-effector path computed from the same trajectory.

</td>
<td width="50%" align="center">

<img src="https://raw.githubusercontent.com/boelnasr/ManipulaPy/main/docs/source/_static/gifs/workspace.gif" alt="Monte-Carlo reachable workspace of the UR5" width="100%">

**Workspace analysis**

Monte-Carlo reachable workspace; joint samples are drawn on the GPU when CUDA is available.

</td>
</tr>
</table>

The animations above are rendered from the live API — joint and trajectory plots through `matplotlib.animation`, robot bodies through `ManipulaPy.urdf.URDF` + PyBullet's headless renderer.

---

## Features

### Core (always available — pure NumPy/SciPy/Numba)

- **Kinematics** — forward + inverse (DLS, SQP, TRAC-IK, multi-start), Jacobians, geometric error model
- **Dynamics** — mass matrix, Coriolis/centrifugal, gravity, inverse/forward dynamics
- **Control** — PID, computed torque, adaptive, robust, Kalman filtering, Ziegler-Nichols auto-tuning
- **Motion planning** — joint-space paths around obstacles (RRT-Connect), timed within velocity and acceleration limits
- **Collision check** — a robot against itself and against box, sphere, cylinder and convex-mesh obstacles, from URDF collision geometry
- **Singularity analysis** — manipulability ellipsoid, condition number, Monte-Carlo workspace
- **Native URDF parser** — `package://`, `file://`, ROS package discovery, explicit `PackageResolver` overrides

### With optional extras

- **`[simulation]`** — PyBullet physics, GUI sliders, collision checking, trajectory replay
- **`[urdf]`** — trimesh-backed mesh loading for visualization
- **`[meshes]`** — the mesh files of the bundled robots (about 55 MB), in the separate package `manipulapy-meshes`; their licences differ per robot and are not ManipulaPy's
- **`[vision]`** — OpenCV + Ultralytics YOLO + stereo + 3D point clouds
- **`[ml]`** — DBSCAN-based obstacle clustering on top of vision
- **`[cuda]`** — CuPy/Numba CUDA kernels for trajectory generation, batch trajectories and Monte-Carlo workspace sampling; measured speeds under [GPU acceleration](#gpu-acceleration)
- **`[pytorch]` / `[jax-cpu]` / `[jax-cuda]` / [`[jax-tpu]`](#tpu-with-jax)** — differentiate kinematics and inverse dynamics with `torch.autograd` or `jax.grad`

### Bundled robots

UR3 / UR5 / UR10 / UR3e / UR5e / UR10e / UR16e · Fanuc LR Mate 200iB, M-16iB, CRX-5/10/20/30iA · KUKA iiwa7 / iiwa14 · Kinova Gen3, Jaco 6-DOF, Jaco 7-DOF · Franka Panda · UFactory xArm6 (± gripper) · Robotiq 2F-85 / 2F-140 · ABB IRB 2400.

<p align="center">
  <img src="https://raw.githubusercontent.com/boelnasr/ManipulaPy/main/docs/source/_static/gifs/robot_zoo.gif" alt="UR5, Panda, iiwa14, and xArm6 in PyBullet — bundled URDFs rendered via ManipulaPy.urdf.PackageResolver" width="540">
</p>

Every model loads through `ManipulaPy.urdf.URDF.load(...)` without a ROS workspace. The ManipulaPy package on PyPI holds the URDF files only. To show a robot, check it for collisions or simulate it, install the meshes with `pip install "ManipulaPy[meshes]"` or clone the repository.

Three models have no mass data, so only their kinematics are usable: ABB IRB 2400, Fanuc LR Mate 200iB and M-16iB. The data of the Robotiq 2F-140 leaves out its coupling, so add the coupling's weight for the load on a robot wrist. That of the iiwa7 is a CAD estimate.

```python
from ManipulaPy.ManipulaPy_data import list_robots, print_robot_catalog
print(list_robots())          # iterable of robot keys
print_robot_catalog()         # printable table with specs
```

Full inventory and per-robot details in [`ManipulaPy/ManipulaPy_data/MANIFEST.md`](ManipulaPy/ManipulaPy_data/MANIFEST.md).

---

## Documentation

| | |
|---|---|
| **Tutorials & user guide** | [manipulapy.readthedocs.io](https://manipulapy.readthedocs.io/) |
| **API reference** | [API docs](https://manipulapy.readthedocs.io/en/latest/api/index.html) |
| **Installation matrix** | [`docs/source/Installation Guide.rst`](docs/source/Installation%20Guide.rst) |
| **Runnable examples** | [`Examples/`](Examples/) — basic, intermediate, advanced tracks |
| **Package layout** | [README section](#package-layout) |
| **Release history** | [`CHANGELOG.md`](CHANGELOG.md) |

The `Examples/` tree is the fastest way in. Start at `Examples/basic_examples/` (no extras required), move to `Examples/intermediate_examples/`, then `Examples/advanced_examples/` for the full GPU + vision pipelines.

---

## Examples

The [`Examples/`](Examples/) directory has three tracks — each script is self-contained and runnable directly. Full details in [`Examples/README.md`](Examples/README.md).

### Basic (⭐) — CPU, no extras

| Script | Demonstrates |
|---|---|
| [`kinematics_basic_demo.py`](Examples/basic_examples/kinematics_basic_demo.py) | Forward & inverse kinematics fundamentals |
| [`dynamics_basic_demo.py`](Examples/basic_examples/dynamics_basic_demo.py) | Mass matrix, Coriolis, gravity, inverse/forward dynamics |
| [`control_basic_demo.py`](Examples/basic_examples/control_basic_demo.py) | PID and computed-torque control basics |
| [`urdf_processing_basic_demo.py`](Examples/basic_examples/urdf_processing_basic_demo.py) | Loading & inspecting a robot from URDF |
| [`visualization_basic_demo.py`](Examples/basic_examples/visualization_basic_demo.py) | Robot analysis and Matplotlib plotting |

### Intermediate (⭐⭐)

| Script | Demonstrates | Needs |
|---|---|---|
| [`trajectory_planning_intermediate_demo.py`](Examples/intermediate_examples/trajectory_planning_intermediate_demo.py) | Quintic/cubic trajectories; passes `cuda_threshold=100`, so the GPU path runs only under the CuPy backend | core · `[cuda]` optional |
| [`motion_planner_intermediate_demo.py`](Examples/intermediate_examples/motion_planner_intermediate_demo.py) | Joint-space planning around an obstacle | core |
| [`control_comparison_intermediate_demo.py`](Examples/intermediate_examples/control_comparison_intermediate_demo.py) | Side-by-side PID / computed-torque / robust control | core |
| [`singularity_analysis_intermediate_demo.py`](Examples/intermediate_examples/singularity_analysis_intermediate_demo.py) | Manipulability ellipsoid, condition number, workspace | core |
| [`simulation_intermediate_demo.py`](Examples/intermediate_examples/simulation_intermediate_demo.py) | PyBullet physics and trajectory replay | `[simulation]` |
| [`perception_intermediate_demo.py`](Examples/intermediate_examples/perception_intermediate_demo.py) | YOLO detection + obstacle clustering | `[vision]` |

### Advanced (⭐⭐⭐)

| Script | Demonstrates | Needs |
|---|---|---|
| [`gpu_acceleration_advanced_demo.py`](Examples/advanced_examples/gpu_acceleration_advanced_demo.py) | CUDA kernels and CPU↔GPU speedup comparison | core · `[cuda]` for GPU |
| [`batch_processing_advanced_demo.py`](Examples/advanced_examples/batch_processing_advanced_demo.py) | Batched trajectory generation across many goals | core · `[cuda]` optional |
| [`optimal_control_advanced_demo.py`](Examples/advanced_examples/optimal_control_advanced_demo.py) | Trajectory-tracking control comparison | core |
| [`collision_avoidance_advanced_demo.py`](Examples/advanced_examples/collision_avoidance_advanced_demo.py) | Potential-field collision avoidance | core |
| [`real_robot_integration_advanced_demo.py`](Examples/advanced_examples/real_robot_integration_advanced_demo.py) | End-to-end robot integration in PyBullet | `[simulation]` |
| [`stereo_vision_advanced_demo.py`](Examples/advanced_examples/stereo_vision_advanced_demo.py) | Stereo rectification, disparity, and 3D point clouds | `[vision]` |

```bash
# basic — works on any install
python Examples/basic_examples/kinematics_basic_demo.py

# intermediate / advanced — install the extra the script needs first
python Examples/intermediate_examples/simulation_intermediate_demo.py   # [simulation]
```

---

## What's new in v1.5.3

The full release notes are in [CHANGELOG.md](CHANGELOG.md).

**Check these before you update:**

- **Panda with 7 joints** — a Franka Panda loads without its finger joint. Pass 7
  joint values instead of 8, or load it with `tip_link="panda_leftfinger"`.
- **Cameras** — `translation` and `rotation` are the camera's pose in the world, and
  depth is in metres. Check `depth_threshold` and `eps` values that you tuned before.
- **Self-collisions** — `joint_trajectory` returns a detour if the requested path
  would collide with the robot itself, and logs a warning.

**New:**

- **Meshes from PyPI** — `pip install "ManipulaPy[meshes]"` installs the mesh files
  of the bundled robots.
- **Model self-check** — `robot.validate_physics(check_model=True)` compares the
  computed kinematics and dynamics with references made from the URDF alone.
- **Faster long trajectories on the CPU** — inverse dynamics about 95 to 100 times
  and the self-collision check about 2 to 18 times, at 1,000 samples.

## What's new in v1.5.2

The full release notes are in [CHANGELOG.md](CHANGELOG.md).

- **Corrected robot data** — 16 bundled robot files had wrong or missing masses
  and inertias, among them the Panda, all UR, xArm6 and iiwa models. Dynamics
  results change: recompute stored torques and check the gains of model-based
  controllers. Kinematics do not change.
- **URDF checks** — `robot.validate_physics()` and the command
  `manipulapy-validate-urdf` report problems in a robot file. Use
  `--fail-on-warning` to make the command fail on warnings. Pass `strict=True`
  to `robot.to_manipulator_dynamics()` or `Simulation(...)` to reject models
  that fail their checks.
- **Safer simulation** — `Simulation` loads every bundled robot from a clone of
  the repository, uses the inertias, effort and velocity limits of the URDF, and
  refuses commands that are NaN or infinite.
- **Meshes** — the repository now has the meshes of every bundled robot. The
  PyPI package contains none.

## What's new in v1.5.1

The full release notes are in [CHANGELOG.md](CHANGELOG.md).

- **Joint-space motion planner** — `ManipulaPy.motion_planner.plan_motion` finds
  a path around obstacles and returns it timed within your velocity and
  acceleration limits. Jerk is not limited.
- **Collision check** — `ManipulaPy.collision.CollisionModel` checks a robot
  against itself and against box, sphere, cylinder and convex-mesh obstacles.
  Give its `is_valid` to the planner. Meshes are replaced by convex hulls;
  a real robot needs a safety margin.
- **Corrected robot data** — the FANUC CRX models had wrong geometry and inertial
  data, and several KUKA and Kinova models had wrong joint limits. Recompute
  stored plans, IK solutions and dynamics for these robots.

## What's new in v1.5.0

The full release notes are in [CHANGELOG.md](CHANGELOG.md).

- **TPU support** — `pip install "ManipulaPy[jax-tpu]"`, Linux and Python 3.12+
  only. Validated on Google Cloud TPU v5e; TPU v6e is not validated. The
  float64 API is unchanged, but float64 is emulated on TPU, so TPU results
  carry documented accuracy tiers. Error grows with the condition number; the
  near-singular tier is weaker than on CPU or GPU. The tiers, and the inputs
  each one covers, are in the [Backends guide](docs/source/user_guide/Backends.rst).
- **Python 3.11–3.14 and NumPy 2.5** — Python 3.9 and 3.10 are dropped, and
  `numba` is bounded `>=0.60,<0.68` so NumPy 2.5 installs.
- **Security hardening** — URDF and xacro XML is parsed through `defusedxml`
  (XML that declares entities is refused), and every CI install except the TPU contract run on the remote Colab or TPU VM is hash-locked.

## What's new in v1.4.0

The full release notes are in [CHANGELOG.md](CHANGELOG.md). The headline is the
**unified backend system**: one dispatch API over NumPy, CuPy, PyTorch, and JAX.

```python
from ManipulaPy.backend import use_backend

with use_backend("jax"):
    T = robot.forward_kinematics(theta)      # same call, JAX arrays out

# gradients come from the framework, not from finite differences
import jax
dT_dtheta = jax.jacrev(robot.forward_kinematics)(theta)
```

- **Four backends, one API** — `set_backend(...)` / `use_backend(...)` select the
  array library. The default stays NumPy, and the public return contract under
  the default backend is frozen, so existing code and the ROS wrapper are
  unaffected.
- **A tested differentiable contract** — `utils`, `kinematics`, `dynamics`, and
  `singularity` are trace-safe and carry autodiff gradient tests on both PyTorch
  and JAX. Every other module *runs* on all four backends via host-boundary
  conversion, but carries no gradient guarantee — see the backend guide for
  exactly where that line sits.
- **Optional accelerator extras** — `[pytorch]`, `[jax-cpu]`, and `[jax-cuda]`.
  The base install remains NumPy-only.
- **Core math fixes that affect every backend** — building the gradient contract
  exposed three real defects in the shipped SE(3)/SO(3) code: `MatrixLog6`
  discarded small rotations, log gradients were NaN near the identity, and the
  rotation angle was ill-conditioned near π. All three produced wrong or
  non-finite results on NumPy too, not just on the new backends.
- **URDF `package://` containment** — a mesh reference can no longer resolve
  outside the robot-description directory. Non-ROS sibling directories are no
  longer auto-discovered by name; pin those with `add_package()` or
  `add_search_path()`.

---

## Performance

Numbers below come from artifacts generated by the bundled `Benchmark/` suite. Hardware: 6-DOF xArm6, CPU path (no CUDA), Python 3.10.

### CPU latencies (per call)

From a local `accuracy_benchmark_results/accuracy_benchmark_results.json` artifact generated by `python -m Benchmark.accuracy_benchmark`:

| Component | Mean time | Accuracy |
|---|---|---|
| Forward kinematics | **0.29 ms** | 100 % success, consistency error 0.0 |
| Jacobian | **0.27 ms** | 100 % success |
| Mass matrix + Coriolis + gravity | **1.19 ms** | consistency 2.8 × 10⁻¹⁵ |
| Inverse dynamics | **1.19 ms** | 100 % success |
| Forward dynamics | **1.17 ms** | 100 % success |
| Trajectory planning (N = 200, quintic) | **0.053 ms** | boundary err 2.1 × 10⁻⁷ |
| Trajectory planning (N = 500, cubic) | **0.060 ms** | boundary err 2.0 × 10⁻⁷ |
| PID control step | **0.008 ms** | 100 % success |
| Singularity detection | **0.83 ms** | 100 % known-singular detection |

### IK solver comparison (50 random reachable targets, CPU)

From `Benchmark/ik_branch_benchmark_results.json` — v1.3.2 production code path:

| Solver | Success rate | Median | Mean | p95 |
|---|---:|---:|---:|---:|
| `iterative_inverse_kinematics` (DLS) | 90 % | **11 ms** | 210 ms | 1929 ms |
| `smart_inverse_kinematics` | 96 % | **29 ms** | 1870 ms | 5944 ms |
| `robust_inverse_kinematics` | 96 % | **27 ms** | 908 ms | — |

Median is the right number for typical poses; mean is dragged up by the long tail of hard targets that hit the max-iterations cap. `smart_inverse_kinematics` has the highest success rate but pays for it in retries — pick by your latency vs. coverage budget.

### GPU acceleration

With the `[cuda]` extra installed (`pip install "ManipulaPy[cuda]"`) and the CuPy backend selected (`set_backend("cupy")`), the trajectory planner and batch trajectory generator can route through Numba / CuPy CUDA kernels. The planner also needs an integer `cuda_threshold`. It then uses the GPU when `N * joints` (`batch_size * N * joints` for a batch) is at least that value, and `0` routes every trajectory. The default `cuda_threshold=None` keeps every trajectory on the CPU. The planner's `inverse_dynamics_trajectory` and `forward_dynamics_trajectory` always run on the CPU.

The Monte-Carlo workspace sampler (`plot_workspace_monte_carlo`) works differently: it draws its joint samples with a Numba CUDA kernel whenever CUDA is available, whatever the array backend, and with NumPy otherwise. Forward kinematics for those samples then runs on the active array backend.

Measured with ManipulaPy 1.5.0 (35825a3) on an RTX 5070 Ti and a Ryzen 7 7800X3D (median of 3 calls after a warm-up; [method, 1.1.3 comparison and raw data](docs/benchmarks/2026-12-15-gpu-1.1.3-vs-1.5.0.md)), the CPU path is faster for joint trajectories and the GPU is at most 1.2 times faster for Cartesian trajectories:

| Workload (6 joints) | CPU | GPU (CuPy backend) |
|---|---:|---:|
| Joint trajectory, 10,000 points | 0.51 ms | 2.1 ms |
| Joint trajectory, 100,000 points | 1.8 ms | 23.9 ms |
| Cartesian trajectory, 10,000 points | 0.15 s | 0.13 s |
| Cartesian trajectory, 100,000 points | 1.50 s | 1.28 s |
| Inverse dynamics over 100,000 points | 89.5 s | runs on the CPU |

The GPU inverse-dynamics kernel is a simplified placeholder that does not compile with Numba 0.67, so that workload always falls back to the CPU, with correct results. The inverse-dynamics time is for the benchmark's synthetic robot, which has no per-link frames and so takes the legacy dynamics path. Keep the default NumPy backend for planning: the GPU does not pay off here.

Reproduce on your own hardware with:

```bash
python -m Benchmark.performance_benchmark   # full CPU vs GPU sweep
python -m Benchmark.quick_benchmark         # CI-friendly subset
```

The full benchmark suite (`Benchmark/README.MD`) covers kinematics, dynamics, trajectory planning, control, vision, and singularity analysis across problem sizes from N = 100 to N = 50,000.

---

## Contributing

Bug reports, feature requests, and pull requests welcome. The flow is documented in [`CONTRIBUTING.md`](CONTRIBUTING.md); the short version:

1. Fork → branch → make the change → `python -m pytest tests/ -q --ignore=tests/test_tpu_contract.py` should be green (the TPU contract needs a real TPU).
2. New behavior needs a regression test in `tests/test_v132_regressions.py` (or a sibling file).
3. Surgical edits over speculative refactors.
4. Open a PR against `main`. CI runs Python 3.11 – 3.14.

---

## Citation

If you use ManipulaPy in academic work, please cite the JOSS paper:

```bibtex
@article{aboelnasr2025manipulapy,
  title   = {ManipulaPy: A GPU-Accelerated Python Framework for Robotic Manipulation, Perception, and Control},
  author  = {AboElNasr, M. I. M.},
  journal = {Journal of Open Source Software},
  year    = {2025},
  volume  = {10},
  number  = {114},
  pages   = {8490},
  doi     = {10.21105/joss.08490},
  url     = {https://doi.org/10.21105/joss.08490}
}
```

Paper source: [`paper/paper.md`](paper/paper.md) · published in JOSS: [10.21105/joss.08490](https://doi.org/10.21105/joss.08490).

---

## License

[AGPL-3.0-or-later](LICENSE.md). Free for research, education, and AGPL-compatible commercial use; network-deployed services must publish source.

All runtime dependencies are AGPL-compatible: NumPy/SciPy/Matplotlib (BSD), Numba/CuPy (BSD/MIT), Pillow (HPND), PyBullet (Zlib), OpenCV (Apache 2.0), Ultralytics (AGPL-3.0), Trimesh (MIT).

---

## Support

- 📚 [Documentation](https://manipulapy.readthedocs.io/)
- 🐛 [Issues](https://github.com/boelnasr/ManipulaPy/issues)
- 💬 [Discussions](https://github.com/boelnasr/ManipulaPy/discussions)
- 📧 [aboelnasr1997@gmail.com](mailto:aboelnasr1997@gmail.com)

Maintained by [Mohamed Aboelnasr](https://github.com/boelnasr).
