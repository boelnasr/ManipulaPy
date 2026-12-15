# Kinematics and dynamics speed by backend (ManipulaPy 1.5.0)

Measured 2026-12-15 with `Benchmark/backend_speed_benchmark.py` on the bundled
Franka Panda: its 8-joint chain (7 arm joints and a finger joint), float64,
space frame.

| | |
|---|---|
| Machine | AMD Ryzen 7 7800X3D (8 cores / 16 threads), NVIDIA GeForce RTX 5070 Ti 16 GB (driver 610.88), Ubuntu under WSL2 |
| Software | Python 3.12.15, NumPy 2.5.5, PyTorch 2.15.0+cu132, JAX/jaxlib 0.12.1 with the CUDA 12 plugin, CuPy 13.6.0 |
| ManipulaPy | 1.5.0 (dc08fc5) |
| TPU | pending (see below) |
| Raw results | `data/2026-12-15-backend-{numpy,cupy,torch-cpu,torch-cuda,jax-cpu,jax-cuda}.json` |

## Summary

- **For batches, JAX with `jit(vmap)` is the fast path.** Per configuration,
  against a NumPy loop:

  | Operation | NumPy loop | JAX CPU `jit(vmap)` | JAX on the RTX `jit(vmap)` |
  |---|---:|---:|---:|
  | Forward kinematics | 199 µs | 1.23 µs (160×) | 0.067 µs (3,000×) |
  | Space Jacobian | 333 µs | 1.37 µs (240×) | 0.088 µs (3,800×) |
  | Mass matrix | 2.48 ms | 7.57 µs (330×) | 0.74 µs (3,300×) |
  | Inverse dynamics | 44.1 ms | 248 µs (180×) | 14 µs (3,200×) |

  NumPy is a loop over 1,000 configurations; JAX is one call over 100,000
  (10,000 for inverse dynamics on the GPU, where 100,000 runs out of the 16 GB).
- **PyTorch batches with `torch.func.vmap` come second.** Per configuration
  at the largest batch: forward kinematics 0.61 µs on the CPU (10,000) and
  0.20 µs on the RTX (100,000); inverse dynamics 172 µs and 49 µs.
  `torch.compile` is slower than eager PyTorch here, and on the CPU it fails
  for the mass matrix and inverse dynamics (`'torch.dtype' object has no
  attribute 'byteorder'` in the backend's NumPy conversion).
- **For one configuration, JAX `jit` on the CPU is fastest**: 2.5 times NumPy
  for forward kinematics, 20 times for the mass matrix, 42 times for inverse
  dynamics. On this machine every jitted GPU call costs at least about 1.3 ms,
  so single GPU calls are slower than NumPy.
- **Eager calls on a GPU backend are slow.** Each small array operation is a
  separate kernel launch: CuPy takes about 50 to 56 times as long as NumPy,
  PyTorch on CUDA about 22 to 37 times, and eager JAX on the GPU longer still (16.6 s for one inverse-dynamics call).
- **The first jitted call compiles.** Inverse dynamics takes 14 s (CPU) to
  16 s (GPU) to compile; forward kinematics under 0.5 s.
- **Inverse dynamics is slow on NumPy because of the algorithm.** It gets the
  Coriolis terms from finite differences of the mass matrix, so one call
  evaluates the mass matrix 2n = 16 times. That is also why its JAX graph takes
  long to compile.

## Method

- Every row reports the first call apart from the steady state, the median of
  at least 5 calls and at least 0.5 s. Results are synchronised inside the
  timed region (`block_until_ready` for JAX, a stream sync for CuPy).
- The dynamics caches are cleared before every call, so each call computes
  from scratch. Without that, repeated calls on the same configuration time a
  dictionary lookup (4 µs instead of 2.4 ms for the mass matrix).
- NumPy, CuPy and PyTorch also run a batch as a Python loop; CuPy and CUDA
  PyTorch loops were capped at 10 configurations and CPU PyTorch at 100,
  because single calls are slow. PyTorch `vmap` batches on the CPU stop at
  10,000 to stay inside the machine's 15 GB of RAM.
- Inputs are seeded (`numpy.random.default_rng(0)`): joint angles in ±1 rad,
  velocities ±0.5 rad/s, accelerations ±0.1 rad/s².

## Results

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

Pending. The same script runs on a Colab TPU with ManipulaPy installed at the
tested commit:

```bash
colab run --tpu v5e1 --timeout 900 Benchmark/backend_speed_benchmark.py \
    --backend jax --out tpu.json \
    --pip "ManipulaPy[jax-tpu] @ git+https://github.com/boelnasr/ManipulaPy@<sha>"
```

## Reproduce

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
