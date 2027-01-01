# Architecture

This document describes the internal architecture of ManipulaPy: class hierarchy,
data flow, lazy loading, GPU/CPU strategy, and the URDF parser backends.

## Class Hierarchy & Data Flow

```
URDF File → URDFToSerialManipulator (factory, composition)
                    │
                    ├→ SerialManipulator (base: FK/IK, Jacobian)
                    │         │
                    └→ ManipulatorDynamics(SerialManipulator) (adds mass matrix, Coriolis, gravity)
                                  │
                                  └→ ManipulatorController (composition, wraps dynamics)
                                         └→ 14+ control algorithms (PID, computed torque, adaptive, etc.)
```

- `SerialManipulator` is the core class. Uses product-of-exponentials with screw axes (S_list/B_list) and home config (M_list).
- `ManipulatorDynamics` **inherits** from `SerialManipulator`, adding Glist (inertia matrices) and cached mass matrix / Coriolis computations.
- `ManipulatorController` uses **composition** (wraps a `ManipulatorDynamics` instance).
- `URDFToSerialManipulator` is a **factory** — it parses URDF and creates `SerialManipulator` or `ManipulatorDynamics` instances.

## Lazy Loading System

`__init__.py` uses `__getattr__` to load modules on-demand. `import ManipulaPy` is ~50ms; heavy modules (vision, sim, cuda_kernels) only load when accessed. The `_module_cache` dict prevents re-imports. Feature availability is detected lazily via `importlib.util.find_spec()` without actually importing dependencies.

## Compute Backends

All core math dispatches through one process-wide array backend
(`ManipulaPy/backend/`): `get_backend()`, `set_backend(name)` and the scoped
`use_backend(name)`. NumPy is the default and the only backend imported
eagerly; `cupy`, `torch` and `jax` register lazily on first request and raise
`ImportError` if the library is missing. The Torch and JAX backends make
`utils`, `kinematics`, `dynamics` and `singularity` differentiable; they run on
CPU, CUDA or (JAX only) TPU, but only CuPy sets `gpu_capable = True`. JAX on TPU
emulates float64, so TPU results carry the accuracy tiers in the Backends guide
(`docs/source/user_guide/Backends.rst`).

## GPU/CPU Fallback Strategy

`ManipulaPy/cuda_kernels/` is a package (`_runtime`, `memory`,
`trajectory_kernels`, `field_kernels`, `registry`). `_runtime.py` probes CUDA
once at import (`CUDA_AVAILABLE`), in a throwaway subprocess so a broken driver
cannot crash the interpreter. `NUMBA_DISABLE_CUDA=1` skips the probe and forces
CPU mode.

The names that exist depend on the result:
- **CUDA available:** `_GlobalCudaMemoryPool`, `_auto_tune_kernel_config`,
  `jit_kwargs` and `matrix_vector_multiply_6x6` exist, and the `@cuda.jit`
  kernels are compiled.
- **CUDA unavailable:** `MockCuda` and `_MockMemoryPool` exist instead, and a
  `MockCuda` kernel raises `RuntimeError` if it is launched.

Trajectory planning (`ManipulaPy/planning/`; `ManipulaPy.path_planning` is a
compatibility shim) picks one of two paths per call, transparent to the caller:
1. **GPU (Numba CUDA kernels):** only when CUDA is available, the active
   backend is `gpu_capable` (the CuPy backend), the planner was built with an
   integer `cuda_threshold`, and the work is at least that value. The work is
   `N * joints` for a joint trajectory, `batch_size * N * joints` for a batch
   and `N * 3` for a Cartesian trajectory. `cuda_threshold=0` routes every
   trajectory to the GPU.
2. **CPU (vectorized NumPy):** `trajectory_cpu_fallback` in
   `cuda_kernels/trajectory_kernels.py`; always available.

The default `cuda_threshold=None` keeps every trajectory on the CPU path, even
with CuPy selected on a CUDA machine. `inverse_dynamics_trajectory` and
`forward_dynamics_trajectory` always run on the CPU path.

The **control laws follow the active backend.** `computed_torque_control`, the
PID/PD and feedforward laws, `enforce_limits`, joint- and Cartesian-space
control, robust and adaptive control and the Kalman filter normalize inputs
with `_as_backend_array()` and return backend arrays (NumPy under the default
backend). `_to_host_array()` (defined in `control/__init__.py`) converts to
NumPy only at host-only boundaries: argument validation (`i_clamp`, robust and
adaptive gain checks), the response metrics and tuning helpers
(`calculate_*`, `ziegler_nichols_tuning`, `find_ultimate_gain_and_period`,
`plot_steady_state_response`) and `MPCController`, whose optimizer runs on the
CPU.

## URDF Parser Backends

`urdf_processor.py` supports two backends (set via `parser_backend` parameter):
- `"builtin"` (default): Native parser in `ManipulaPy/urdf/`, NumPy 2.0+ compatible, zero external deps
- `"pybullet"`: Uses PyBullet for parsing

The `"urchin"` backend was removed in v1.3.0; no urchin import remains in the codebase.

## Optional Dependency Contract

`ManipulaPy.sim` and `ManipulaPy.control` must remain importable even when
`cupy` and/or `pybullet` are absent. Neither module raises `ImportError` at
module load time; the error is deferred to the moment a feature that actually
needs the missing dependency is called.

- Methods that require `pybullet` call the module-level `_check_pybullet_available()`
  helper at entry, before touching any `p.*` symbol. The helper raises
  `ImportError` with a clear install hint (`pip install 'ManipulaPy[simulation]'`).
- `cupy` absence needs no special handling in `sim`: host conversion of any
  possibly device-side trajectory is routed through
  `ManipulaPy.backend.get_backend().to_numpy()`, which resolves to the NumPy
  backend when `cupy`/GPU are unavailable.

**Contributor rule:** every new method added to `ManipulaPy.sim` that calls into
PyBullet must begin with `_check_pybullet_available()`, AND must have an
accompanying regression test in
`tests/test_v132_regressions.py::TestSimPybulletGuards` that verifies the guard
fires before any PyBullet symbol is reached.

## Self-Collision

`Simulation.__init__` accepts two opt-in parameters (both default to disabled,
preserving v1.3.1 behavior):

- `enable_self_collision: bool = False` — when `True`, passes PyBullet's
  `URDF_USE_SELF_COLLISION` flag to `loadURDF`.
- `disable_pairs: list[tuple[str, str]] | None = None` — per-link-pair
  exclusions applied via `setCollisionFilterPair` after the robot is loaded.

`Simulation.check_collisions()` returns `list[tuple[int, int, tuple]]` —
each element is `(linkA, linkB, position)` from PyBullet contact points
queried without a per-joint filter so base-link (index −1) contacts are
included.

`potential_field.CollisionChecker` answers self-collision for a URDF through
`ManipulaPy.collision.CollisionModel` (hulls of `<collision>` meshes, several
per mesh where one would fill a hollow, exact primitives, GJK). It allows only link pairs that overlap in every one of 200
sampled configurations. The convex-hull/bounding-box path (`build_link_adjacency`,
`_create_convex_hulls`, `_points_intersect`) remains only for stand-in robot
objects without a file.

`joint_trajectory` checks its samples with it. If one collides,
`planning/collision_host.py` searches for a detour with
`motion_planner.plan_motion` and returns it at the same `Tf` and `N`.

## Code Conventions

- **Formatting**: black + isort, both line-length 88, isort profile "black". All configs in `pyproject.toml`.
- **Linting**: flake8 (config in `.flake8`, ignores F403/F405 for wildcard imports in `__init__.py`)
- **Tests**: pytest with `unittest.TestCase` style (not pure pytest functions). Google-style docstrings.
- **Version**: Must be updated in sync in `pyproject.toml` and `ManipulaPy/__init__.py`

## Test Infrastructure

`tests/conftest.py` implements a smart mocking system:
- **Unconditionally mocked**: `pycuda`, `pycuda.driver`, `pycuda.autoinit`, `torchvision` (plus `torchvision.ops`/`transforms`/`io`)
- **Mocked when `FORCE_CPU_ONLY` is active** (no GPU detected via `/dev/nvidiactl` + `nvidia-smi`, or `MANIPULAPY_FORCE_CPU=1` / `NUMBA_DISABLE_CUDA=1` set): `cupy`, `numba.cuda`, `numba.cuda.random`
- **Tested when available, mocked only when not importable**: `torch`, `cv2`, `sklearn`, `ultralytics`, `numba`, `pybullet`, `pybullet_data` (`MOCK_IN_CI` is empty, so a real PyBullet is used in CI too)

`FORCE_CPU_ONLY` is determined at conftest load time: if `/dev/nvidiactl` or `/dev/nvidia[0-9]*` devices are absent and `nvidia-smi` is not on `$PATH`, the flag is set and `MANIPULAPY_FORCE_CPU=1` and `NUMBA_DISABLE_CUDA=1` are written to the environment. Users can also set `MANIPULAPY_FORCE_CPU=1` explicitly to force CPU mode regardless of hardware. On NVIDIA hosts the real CuPy / Numba CUDA paths are allowed to load and decide availability for themselves. Never import cupy/pycuda directly in tests — conftest handles it.

### Module-to-Test Mapping

- kinematics → test_kinematics.py, test_robust_ik_demo.py
- dynamics → test_dynamics.py
- control → test_control.py, test_control_unit.py
- path_planning → test_path_planning_cpu.py, test_path_planning_unit.py, test_trajectory_planning.py
- potential_field → test_potential_field.py, test_potential_field_extended.py
- singularity → test_singularity.py, test_singularity_extended.py
- urdf_processor → test_urdf_processor.py, test_urdf_native.py, test_urdf_accuracy.py, test_urdf_comparison.py
- sim → test_sim.py | vision → test_vision.py | perception → test_perception.py
- cuda_kernels → test_cuda_kernels.py, test_cuda_kernels_cpu.py | utils → test_utils.py

## Gotchas

- `ManipulaPy_data/` contains 25 robot URDFs (~143MB with meshes) — exclude from searches
- `.venv/` exists at project root — exclude from searches
- Wildcard imports in `__init__.py` are intentional (F403/F405 ignored in flake8/ruff)
- mypy overrides ignore all third-party robotics/ML packages (pybullet, cupy, torch, etc.)
- URDF test fixtures depend on `ManipulaPy_data` package data being installed
