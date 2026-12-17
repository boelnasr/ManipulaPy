# Kinematics and dynamics speed by backend (ManipulaPy 1.5.0)

Measured with `Benchmark/backend_speed_benchmark.py` on the bundled Franka
Panda: its 8-joint chain (7 arm joints and a finger joint), float64, space
frame. Two runs on the same machine and interpreter:

- **Before**: 2026-12-15 at dc08fc5, before the 1.5.0 dynamics optimisations.
- **After**: 2026-12-16 at 669af3d. Later 1.5.0 commits (up to 35825a3)
  change the IK solver, URDF fixed-joint handling and link-graph validation,
  the CPU joint trajectory and control input checks; none of them touches the
  four timed functions, and the numbers were not re-measured.

| | |
|---|---|
| Machine | AMD Ryzen 7 7800X3D (8 cores / 16 threads), NVIDIA GeForce RTX 5070 Ti 16 GB (driver 610.88), Ubuntu under WSL2 |
| Software (both runs) | Python 3.12.15, NumPy 2.5.5, PyTorch 2.15.0+cu132, JAX/jaxlib 0.12.1 with the CUDA 12 plugin, CuPy 13.6.0 |
| ManipulaPy | before: 1.5.0 (dc08fc5); after: 1.5.0 (669af3d) |
| TPU | before only, Colab v5e (see below); not re-measured after |
| Raw results, before | `data/2026-12-15-backend-{numpy,cupy,torch-cpu,torch-cuda,jax-cpu,jax-cuda}.json`, `data/2026-12-15-backend-jax-tpu-v5e.json` |
| Raw results, after | `data/2026-12-16-backend-{numpy,cupy,torch-cpu,torch-cuda,jax-cpu,jax-cuda}.json` |

## Summary (after, 669af3d)

- **For batches, JAX with `jit(vmap)` is the fast path.** Per configuration,
  against a NumPy loop:

  | Operation | NumPy loop | JAX CPU `jit(vmap)` | JAX on the RTX `jit(vmap)` |
  |---|---:|---:|---:|
  | Forward kinematics | 252 µs | 1.25 µs (200×) | 0.067 µs (3,800×) |
  | Space Jacobian | 341 µs | 1.39 µs (240×) | 0.089 µs (3,800×) |
  | Mass matrix | 2.76 ms | 7.55 µs (370×) | 0.74 µs (3,800×) |
  | Inverse dynamics | 1.15 ms | 2.75 µs (420×) | 0.16 µs (7,000×) |

  NumPy is a loop over 1,000 configurations; JAX is one call over 100,000.
- **PyTorch batches with `torch.func.vmap` come second.** Per configuration
  at the largest batch: forward kinematics 0.67 µs on the CPU (10,000) and
  0.16 µs on the RTX (100,000); inverse dynamics 4.39 µs and 0.95 µs.
  `torch.compile` is slower than eager PyTorch for every operation, on the
  CPU and on the RTX.
- **For one configuration, JAX `jit` on the CPU is fastest**: 2.2 times NumPy
  for forward kinematics, 16 times for the mass matrix, 9.6 times for inverse
  dynamics. On this machine every jitted GPU call costs at least about 1.3 ms,
  so single GPU calls are slower than NumPy.
- **Eager calls on a GPU backend are slow.** Each small array operation is a
  separate kernel launch: CuPy takes about 48 to 116 times as long as NumPy,
  PyTorch on CUDA about 31 to 59 times, and eager JAX on the GPU longer still
  (432 ms for one inverse-dynamics call).
- **The first jitted call compiles.** Inverse dynamics takes 0.44 s (CPU) to
  0.88 s (GPU) to compile; the mass matrix 0.66 s (CPU) to 2.7 s (GPU).
- **Inverse dynamics got about 40 times faster on NumPy.** One call takes
  1.13 ms, against 45.13 ms at dc08fc5. Before, it took the Coriolis terms
  from finite differences of the mass matrix, 2n = 16 mass-matrix evaluations
  per call; 1.5.0 makes one recursive Newton-Euler pass. The mass matrix
  itself is unchanged (2.51 ms against 2.42 ms).

### Before and after, one call, one configuration (inverse dynamics)

| Backend | Before (dc08fc5) | After (669af3d) | Change |
|---|---:|---:|---:|
| NumPy | 45.13 ms | 1.13 ms | 40× |
| CuPy | 2.52 s | 105.50 ms | 24× |
| torch CPU eager | 196.10 ms | 4.84 ms | 41× |
| torch CUDA eager | 1.48 s | 44.21 ms | 34× |
| JAX CPU eager | 3.10 s | 89.94 ms | 34× |
| JAX CUDA eager | 16.57 s | 432.41 ms | 38× |
| JAX CPU `jit` | 1.08 ms | 119 µs | 9.1× |
| JAX CUDA `jit` | 36.43 ms | 1.28 ms | 28× |
| torch CPU `torch.compile` | fails | 25.44 ms | – |
| torch CUDA `torch.compile` | 1.98 s | 71.86 ms | 28× |

First-call time of inverse dynamics (includes compilation): JAX CPU `jit`
13.78 s before, 0.44 s after; JAX CUDA `jit` 16.10 s before, 0.88 s after.
Inverse dynamics over 100,000 configurations on the RTX with `jit(vmap)` ran
out of memory before and now completes (0.16 µs per configuration).

## Method

- Every row reports the first call apart from the steady state, the median of
  at least `--min-reps` calls that also add up to at least 0.5 s. Both runs
  used 5 calls for NumPy and JAX and 3 for CuPy and PyTorch (`--min-reps 3`
  in the Reproduce commands). Results are synchronised inside the timed
  region (`block_until_ready` for JAX, a stream sync for CuPy).
- The dynamics caches are cleared before every call, so each call computes
  from scratch. Without that, repeated calls on the same configuration time a
  dictionary lookup (4 µs instead of 2.4 ms for the mass matrix, measured at
  dc08fc5).
- NumPy, CuPy and PyTorch also run a batch as a Python loop; CuPy and CUDA
  PyTorch loops were capped at 10 configurations and CPU PyTorch at 100,
  because single calls are slow. PyTorch `vmap` batches on the CPU stop at
  10,000 to stay inside the machine's 15 GB of RAM.
- Inputs are seeded (`numpy.random.default_rng(0)`): joint angles in ±1 rad,
  velocities ±0.5 rad/s, accelerations ±0.1 rad/s².
- Both runs used the same flags (see Reproduce), interpreter and packages.
- A first after run overlapped a CI job on the same machine and differed from
  this one by up to about 2.5× on the eager GPU rows; the published after run
  was repeated with the machine otherwise idle. Single runs: treat small
  differences as noise.

## Results, after (669af3d)

#### One call, one configuration (steady-state median)

| Operation | NumPy eager | CuPy eager | torch CPU eager | torch CUDA eager | JAX CPU eager | JAX CUDA eager | torch CPU `torch.compile` | torch CUDA `torch.compile` | JAX CPU `jit` | JAX CUDA `jit` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Forward kinematics | 185 µs | 8.80 ms | 828 µs | 5.68 ms | 14.96 ms | 78.45 ms | 2.65 ms | 8.08 ms | 84.8 µs | 1.27 ms |
| Space Jacobian | 322 µs | 18.02 ms | 1.36 ms | 19.09 ms | 24.42 ms | 128.99 ms | 6.95 ms | 19.19 ms | 89 µs | 1.28 ms |
| Mass matrix | 2.51 ms | 291.36 ms | 10.68 ms | 88.53 ms | 183.17 ms | 898.04 ms | 43.30 ms | 175.83 ms | 153 µs | 5.39 ms |
| Inverse dynamics | 1.13 ms | 105.50 ms | 4.84 ms | 44.21 ms | 89.94 ms | 432.41 ms | 25.44 ms | 71.86 ms | 119 µs | 1.28 ms |

#### Batches: time per configuration

| Operation | Backend | N = 10 | N = 100 | N = 1,000 | N = 10,000 | N = 100,000 |
|---|---|---:|---:|---:|---:|---:|
| Forward kinematics | NumPy loop | – | 201 µs | 252 µs | – | – |
| Forward kinematics | CuPy loop | 13.86 ms | – | – | – | – |
| Forward kinematics | torch CPU `vmap` | – | 19 µs | 2.89 µs | 0.665 µs | – |
| Forward kinematics | torch CUDA `vmap` | 620 µs | 66.6 µs | 6.51 µs | 0.656 µs | 0.157 µs |
| Forward kinematics | JAX CPU `jit(vmap)` | – | 3.53 µs | 2.37 µs | 1.45 µs | 1.25 µs |
| Forward kinematics | JAX CUDA `jit(vmap)` | – | 12.7 µs | 1.27 µs | 0.128 µs | 0.0669 µs |
| Space Jacobian | NumPy loop | – | 349 µs | 341 µs | – | – |
| Space Jacobian | CuPy loop | 31.75 ms | – | – | – | – |
| Space Jacobian | torch CPU `vmap` | – | 31.2 µs | 5.21 µs | 1.69 µs | – |
| Space Jacobian | torch CUDA `vmap` | 1.05 ms | 128 µs | 9.71 µs | 1.4 µs | 0.321 µs |
| Space Jacobian | JAX CPU `jit(vmap)` | – | 3.51 µs | 2.29 µs | 1.24 µs | 1.39 µs |
| Space Jacobian | JAX CUDA `jit(vmap)` | – | 12.7 µs | 1.28 µs | 0.127 µs | 0.0887 µs |
| Mass matrix | NumPy loop | – | 2.52 ms | 2.76 ms | – | – |
| Mass matrix | CuPy loop | 141.46 ms | – | – | – | – |
| Mass matrix | torch CPU `vmap` | – | 288 µs | 39.8 µs | 8.83 µs | – |
| Mass matrix | torch CUDA `vmap` | 8.64 ms | 829 µs | 99.2 µs | 11.4 µs | 2.73 µs |
| Mass matrix | JAX CPU `jit(vmap)` | – | 11.8 µs | 7.32 µs | 7.72 µs | 7.55 µs |
| Mass matrix | JAX CUDA `jit(vmap)` | – | 35 µs | 10.2 µs | 0.97 µs | 0.735 µs |
| Inverse dynamics | NumPy loop | – | 1.17 ms | 1.15 ms | – | – |
| Inverse dynamics | CuPy loop | 101.40 ms | – | – | – | – |
| Inverse dynamics | torch CPU `vmap` | – | 125 µs | 20 µs | 4.39 µs | – |
| Inverse dynamics | torch CUDA `vmap` | 4.16 ms | 337 µs | 33 µs | 5.24 µs | 0.951 µs |
| Inverse dynamics | JAX CPU `jit(vmap)` | – | 6.41 µs | 4.71 µs | 2.54 µs | 2.75 µs |
| Inverse dynamics | JAX CUDA `jit(vmap)` | – | 12.8 µs | 1.28 µs | 0.238 µs | 0.164 µs |

#### First call (includes compilation for compiled rows)

| Operation | torch CPU `torch.compile` | torch CUDA `torch.compile` | JAX CPU `jit` | JAX CUDA `jit` |
|---|---:|---:|---:|---:|
| Forward kinematics | 4.39 s | 2.54 s | 133.01 ms | 391.23 ms |
| Space Jacobian | 1.37 s | 1.61 s | 153.39 ms | 485.92 ms |
| Mass matrix | 1.59 s | 1.95 s | 655.27 ms | 2.71 s |
| Inverse dynamics | 1.47 s | 1.72 s | 440.52 ms | 881.43 ms |

## Results, before (dc08fc5)

Measured 2026-12-15, before the dynamics optimisations. The Summary of that
run read: JAX `jit(vmap)` per configuration against a NumPy loop (forward
kinematics 199 µs, Jacobian 333 µs, mass matrix 2.48 ms, inverse dynamics
44.1 ms), `torch.compile` failing on the CPU for the mass matrix and inverse
dynamics (`'torch.dtype' object has no attribute 'byteorder'` in the backend's
NumPy conversion), and inverse dynamics compiling in 14 s (CPU) to 16 s (GPU).
The `byteorder` failure is fixed in 1.5.0 (see the CHANGELOG).

#### One call, one configuration (steady-state median)

| Operation | NumPy eager | CuPy eager | torch CPU eager | torch CUDA eager | JAX CPU eager | JAX CUDA eager | torch CPU `torch.compile` | torch CUDA `torch.compile` | JAX CPU `jit` | JAX CUDA `jit` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Forward kinematics | 179 µs | 9.91 ms | 874 µs | 4.50 ms | 14.05 ms | 77.98 ms | 2.76 ms | 8.06 ms | 72.8 µs | 1.28 ms |
| Space Jacobian | 311 µs | 15.17 ms | 1.43 ms | 6.85 ms | 25.47 ms | 131.74 ms | 7.62 ms | 14.91 ms | 75 µs | 1.28 ms |
| Mass matrix | 2.42 ms | 135.27 ms | 10.59 ms | 88.69 ms | 175.74 ms | 875.33 ms | fails | 140.44 ms | 123 µs | 3.99 ms |
| Inverse dynamics | 45.13 ms | 2.52 s | 196.10 ms | 1.48 s | 3.10 s | 16.57 s | fails | 1.98 s | 1.08 ms | 36.43 ms |

#### Batches: time per configuration

| Operation | Backend | N = 10 | N = 100 | N = 1,000 | N = 10,000 | N = 100,000 |
|---|---|---:|---:|---:|---:|---:|
| Forward kinematics | NumPy loop | – | 194 µs | 199 µs | – | – |
| Forward kinematics | CuPy loop | 12.29 ms | – | – | – | – |
| Forward kinematics | torch CPU `vmap` | – | 18.8 µs | 3.03 µs | 0.608 µs | – |
| Forward kinematics | torch CUDA `vmap` | 1.50 ms | 127 µs | 6.19 µs | 1.04 µs | 0.202 µs |
| Forward kinematics | JAX CPU `jit(vmap)` | – | 3.28 µs | 2.28 µs | 1.24 µs | 1.23 µs |
| Forward kinematics | JAX CUDA `jit(vmap)` | – | 12.8 µs | 1.28 µs | 0.127 µs | 0.0668 µs |
| Space Jacobian | NumPy loop | – | 332 µs | 333 µs | – | – |
| Space Jacobian | CuPy loop | 15.43 ms | – | – | – | – |
| Space Jacobian | torch CPU `vmap` | – | 32.2 µs | 5.2 µs | 1.68 µs | – |
| Space Jacobian | torch CUDA `vmap` | 1.25 ms | 92.8 µs | 9.06 µs | 0.996 µs | 0.302 µs |
| Space Jacobian | JAX CPU `jit(vmap)` | – | 3.34 µs | 2.31 µs | 1.16 µs | 1.37 µs |
| Space Jacobian | JAX CUDA `jit(vmap)` | – | 12.9 µs | 1.28 µs | 0.128 µs | 0.0884 µs |
| Mass matrix | NumPy loop | – | 2.72 ms | 2.48 ms | – | – |
| Mass matrix | CuPy loop | 132.09 ms | – | – | – | – |
| Mass matrix | torch CPU `vmap` | – | 231 µs | 33.8 µs | 9.74 µs | – |
| Mass matrix | torch CUDA `vmap` | 15.97 ms | 1.49 ms | 76.7 µs | 9.47 µs | 2.5 µs |
| Mass matrix | JAX CPU `jit(vmap)` | – | 11.7 µs | 7.57 µs | 7.12 µs | 7.57 µs |
| Mass matrix | JAX CUDA `jit(vmap)` | – | 49.1 µs | 8.14 µs | 1.02 µs | 0.742 µs |
| Inverse dynamics | NumPy loop | – | 45.46 ms | 44.14 ms | – | – |
| Inverse dynamics | CuPy loop | 2.63 s | – | – | – | – |
| Inverse dynamics | torch CPU `vmap` | – | 4.43 ms | 683 µs | 172 µs | – |
| Inverse dynamics | torch CUDA `vmap` | 249.17 ms | 19.77 ms | 1.78 ms | 223 µs | 49.2 µs |
| Inverse dynamics | JAX CPU `jit(vmap)` | – | 178 µs | 213 µs | 233 µs | 248 µs |
| Inverse dynamics | JAX CUDA `jit(vmap)` | – | 442 µs | 29.8 µs | 14 µs | out of memory |

#### First call (includes compilation for compiled rows)

| Operation | torch CPU `torch.compile` | torch CUDA `torch.compile` | JAX CPU `jit` | JAX CUDA `jit` |
|---|---:|---:|---:|---:|
| Forward kinematics | 3.02 s | 2.70 s | 128.68 ms | 398.82 ms |
| Space Jacobian | 1.48 s | 1.57 s | 158.15 ms | 447.40 ms |
| Mass matrix | fails | 1.89 s | 672.66 ms | 2.73 s |
| Inverse dynamics | fails | 3.56 s | 13.78 s | 16.10 s |

## TPU (Colab v5e)

Measured once, at dc08fc5, on a Colab v5e TPU (`data/2026-12-15-backend-jax-tpu-v5e.json`).
It was not re-measured at 669af3d, so no TPU number here reflects the 1.5.0
dynamics optimisations. To repeat it, the same script runs on a Colab TPU with
ManipulaPy installed at the tested commit:

```bash
colab run --tpu v5e1 --timeout 900 Benchmark/backend_speed_benchmark.py \
    --backend jax --out tpu.json \
    --pip "ManipulaPy[jax-tpu] @ git+https://github.com/boelnasr/ManipulaPy@<sha>"
```

## Reproduce

Both runs used these commands (the after run set `JAX_PLATFORMS=cuda` for the
JAX GPU run):

```bash
python Benchmark/backend_speed_benchmark.py --backend numpy --out numpy.json
JAX_PLATFORMS=cpu python Benchmark/backend_speed_benchmark.py --backend jax --out jax-cpu.json
python Benchmark/backend_speed_benchmark.py --backend jax --out jax-cuda.json
python Benchmark/backend_speed_benchmark.py --backend cupy \
    --batch-sizes 10 --loop-max 10 --min-reps 3 --out cupy.json
python Benchmark/backend_speed_benchmark.py --backend torch --device cpu \
    --batch-sizes 100 1000 10000 --loop-max 100 --min-reps 3 --out torch-cpu.json
python Benchmark/backend_speed_benchmark.py --backend torch --device cuda \
    --batch-sizes 10 100 1000 10000 100000 --loop-max 10 --min-reps 3 --out torch-cuda.json
```
