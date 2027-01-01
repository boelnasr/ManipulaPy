#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Time ManipulaPy's kinematics and dynamics on one array backend.

Measures the bundled Franka Panda (its 8-joint chain: 7 arm joints and a
finger joint; float64, space frame) on NumPy, CuPy, PyTorch (``--device``
cpu or cuda) or JAX (whichever device JAX finds: CPU, CUDA or TPU):

* ``eager``: one call on one configuration.
* ``eager_loop``: a Python loop over N configurations (NumPy, CuPy and PyTorch,
  up to ``--loop-max``), which is how those backends handle a batch.
* ``vmap`` and ``compile`` (PyTorch only): ``torch.func.vmap`` over a batch of
  N configurations, and one ``torch.compile`` call.
* ``jit``, ``jit_vmap`` and ``jit_jacrev`` (JAX only): one compiled call, one
  compiled call over a batch of N configurations, and the compiled reverse-mode
  Jacobian of forward kinematics.

Every row reports the first call apart from the steady state: for ``jit`` rows
the first call includes XLA compilation, and for ``compile`` rows TorchDynamo
compilation. The steady state is the median of at least ``--min-reps`` calls
(and at least ``--min-time`` seconds). Results are synchronised
(``block_until_ready`` for JAX, a stream sync for CuPy and CUDA PyTorch) inside
the timed region. A row that raises (for example, out of device memory for a
large batch) is recorded with its error, and the run continues.

Examples::

    python Benchmark/backend_speed_benchmark.py --backend numpy --out numpy.json
    python Benchmark/backend_speed_benchmark.py --backend jax --out jax.json
    python Benchmark/backend_speed_benchmark.py --backend torch --device cuda

    # On a Colab TPU, installing ManipulaPy at one commit first:
    colab run --tpu v5e1 --timeout 900 Benchmark/backend_speed_benchmark.py \\
        --backend jax \\
        --pip "ManipulaPy[jax-tpu] @ git+https://github.com/boelnasr/ManipulaPy@<sha>"

Copyright (c) 2026 Mohamed Aboelnasr
Licensed under the GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import statistics
import subprocess  # nosec B404  # fixed argv, no shell; only with --pip
import sys
import time
from typing import Any, Callable, Dict, List, Optional

GRAVITY = [0.0, 0.0, -9.81]  # m/s^2, space frame
SEED = 0
JSON_BEGIN, JSON_END = "BENCHMARK_JSON_BEGIN", "BENCHMARK_JSON_END"


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--backend", choices=("numpy", "cupy", "torch", "jax"), required=True
    )
    parser.add_argument(
        "--device", default="cpu", help="PyTorch device, such as cpu or cuda"
    )
    parser.add_argument(
        "--batch-sizes", type=int, nargs="+", default=[100, 1_000, 10_000, 100_000]
    )
    parser.add_argument(
        "--loop-max",
        type=int,
        default=1_000,
        help="largest N timed as an eager Python loop (NumPy, CuPy, PyTorch)",
    )
    parser.add_argument("--min-reps", type=int, default=5)
    parser.add_argument("--min-time", type=float, default=0.5, help="seconds")
    parser.add_argument("--out", help="write the results as JSON to this path")
    parser.add_argument(
        "--pip",
        help="pip requirement to install before importing ManipulaPy (Colab runs)",
    )
    return parser.parse_args(argv)


def measure(fn: Callable[[], Any], sync: Callable[[Any], None], args) -> Dict:
    """Time the first call, then the median of the steady-state calls (s)."""
    start = time.perf_counter()
    sync(fn())
    first = time.perf_counter() - start
    times: List[float] = []
    while len(times) < args.min_reps or sum(times) < args.min_time:
        start = time.perf_counter()
        sync(fn())
        times.append(time.perf_counter() - start)
    return {"first_s": first, "median_s": statistics.median(times), "reps": len(times)}


def make_sync(backend: str, device: str) -> Callable[[Any], None]:
    """Return a function that waits until a result is computed."""
    if backend == "torch" and device != "cpu":
        import torch

        return lambda _value: torch.cuda.synchronize(device)
    if backend == "jax":
        import jax

        return jax.block_until_ready
    if backend == "cupy":
        import cupy

        return lambda _value: cupy.cuda.get_current_stream().synchronize()
    return lambda _value: None


def device_info(backend: str, device: str) -> Dict[str, Any]:
    """Describe the device the backend computes on."""
    if backend == "torch":
        import torch

        on_gpu = device != "cpu"
        return {
            "platform": "gpu" if on_gpu else "cpu",
            "device_kind": torch.cuda.get_device_name(device) if on_gpu else "cpu",
            "torch": torch.__version__,
        }
    if backend == "jax":
        import jax
        import jaxlib

        device = jax.devices()[0]
        return {
            "platform": device.platform,
            "device_kind": device.device_kind,
            "device_count": jax.device_count(),
            "jax": jax.__version__,
            "jaxlib": jaxlib.__version__,
        }
    if backend == "cupy":
        import cupy

        props = cupy.cuda.runtime.getDeviceProperties(0)
        return {
            "platform": "gpu",
            "device_kind": props["name"].decode(),
            "cupy": cupy.__version__,
        }
    return {"platform": "cpu", "device_kind": platform.processor() or "cpu"}


def run(args: argparse.Namespace) -> Dict[str, Any]:
    os.environ.setdefault("MANIPULAPY_QUIET", "1")
    import numpy as np

    import ManipulaPy
    from ManipulaPy.ManipulaPy_data import get_robot_urdf
    from ManipulaPy.backend import use_backend
    from ManipulaPy.urdf_processor import URDFToSerialManipulator

    # Meshes are not loaded, so the unresolved mesh-URI warnings are noise.
    logging.getLogger("ManipulaPy.urdf").setLevel(logging.ERROR)
    processor = URDFToSerialManipulator(
        get_robot_urdf("panda"),
        load_meshes=False,
        tip_link="panda_leftfinger",  # the 8-joint chain of earlier reports
    )
    robot, dynamics = processor.serial_manipulator, processor.dynamics
    dof = len(robot.joint_limits)
    rng = np.random.default_rng(SEED)
    n_max = max(args.batch_sizes)
    q_all = rng.uniform(-1.0, 1.0, (n_max, dof))  # rad
    dq_all = rng.uniform(-0.5, 0.5, (n_max, dof))  # rad/s
    ddq_all = rng.uniform(-0.1, 0.1, (n_max, dof))  # rad/s^2

    sync = make_sync(args.backend, args.device)
    backend_name = args.backend
    if args.backend == "torch" and args.device != "cpu":
        # The built-in "torch" backend is CPU-only; register one on the device.
        from ManipulaPy.backend import register
        from ManipulaPy.backend.torch_backend import TorchBackend

        backend_name = f"torch-{args.device}"
        register(backend_name, TorchBackend(device=args.device))
    rows: List[Dict[str, Any]] = []

    def record(op: str, mode: str, n: int, fn: Callable[[], Any]) -> None:
        try:
            result = measure(fn, sync, args)
        except Exception as exc:
            # One failing row (say, out of device memory for a large batch)
            # is a result; it must not end the run and lose the others.
            first_line = (str(exc).splitlines() or [""])[0][:200]
            message = f"{type(exc).__name__}: {first_line}"
            rows.append({"op": op, "mode": mode, "n": n, "error": message})
            print(f"{op:18s} {mode:10s} N={n:>7} FAILED {message}", flush=True)
            return
        row = {"op": op, "mode": mode, "n": n, **result}
        row["per_item_s"] = result["median_s"] / n
        rows.append(row)
        print(
            f"{op:18s} {mode:10s} N={n:>7} first={result['first_s']:.4g}s "
            f"median={result['median_s']:.4g}s per_item={row['per_item_s']:.3g}s",
            flush=True,
        )

    def uncached(fn: Callable[..., Any]) -> Callable[..., Any]:
        """Clear the dynamics caches first, so every call computes from scratch.

        The NumPy and CuPy backends memoise mass matrices by configuration;
        without this the steady state would time dictionary lookups.
        """

        def call(*arrays: Any) -> Any:
            for name in ("_mass_matrix_cache", "_mass_matrix_derivative_cache"):
                getattr(dynamics, name, {}).clear()
            return fn(*arrays)

        return call

    with use_backend(backend_name) as backend:
        g = backend.asarray(np.asarray(GRAVITY))
        ftip = backend.asarray(np.zeros(6))
        ops: Dict[str, Callable[..., Any]] = {
            "forward_kinematics": lambda q, dq, ddq: robot.forward_kinematics(
                q, frame="space"
            ),
            "jacobian": lambda q, dq, ddq: robot.jacobian(q, frame="space"),
            "mass_matrix": uncached(lambda q, dq, ddq: dynamics.mass_matrix(q)),
            "inverse_dynamics": uncached(
                lambda q, dq, ddq: dynamics.inverse_dynamics(q, dq, ddq, g, ftip)
            ),
        }
        q1, dq1, ddq1 = (backend.asarray(a[0]) for a in (q_all, dq_all, ddq_all))

        for op, fn in ops.items():
            record(op, "eager", 1, lambda fn=fn: fn(q1, dq1, ddq1))

        if args.backend in ("numpy", "cupy", "torch"):
            for n in [n for n in args.batch_sizes if n <= args.loop_max]:
                qs = [backend.asarray(a) for a in q_all[:n]]
                dqs = [backend.asarray(a) for a in dq_all[:n]]
                ddqs = [backend.asarray(a) for a in ddq_all[:n]]
                for op, fn in ops.items():
                    record(
                        op,
                        "eager_loop",
                        n,
                        lambda fn=fn, qs=qs, dqs=dqs, ddqs=ddqs: [
                            fn(*x) for x in zip(qs, dqs, ddqs)
                        ],
                    )

        if args.backend == "torch":
            import torch

            for op, fn in ops.items():
                record(op, "compile", 1, lambda c=torch.compile(fn): c(q1, dq1, ddq1))
            for n in args.batch_sizes:
                q, dq, ddq = (backend.asarray(a[:n]) for a in (q_all, dq_all, ddq_all))
                for op, fn in ops.items():
                    batched = torch.func.vmap(fn)
                    record(op, "vmap", n, lambda c=batched: c(q, dq, ddq))

        if args.backend == "jax":
            import jax

            for op, fn in ops.items():
                record(op, "jit", 1, lambda c=jax.jit(fn): c(q1, dq1, ddq1))

            def fk_flat(q: Any) -> Any:
                return robot.forward_kinematics(q, frame="space").reshape(-1)

            record(
                "forward_kinematics",
                "jit_jacrev",
                1,
                lambda c=jax.jit(jax.jacrev(fk_flat)): c(q1),
            )
            for n in args.batch_sizes:
                q, dq, ddq = (
                    jax.device_put(backend.asarray(a[:n]))
                    for a in (q_all, dq_all, ddq_all)
                )
                for op, fn in ops.items():
                    batched = jax.jit(jax.vmap(fn))
                    record(op, "jit_vmap", n, lambda c=batched: c(q, dq, ddq))

    return {
        "meta": {
            "backend": args.backend,
            "device_arg": args.device,
            "device": device_info(args.backend, args.device),
            "robot": "panda",
            "dof": dof,
            "dtype": "float64",
            "manipulapy": ManipulaPy.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "host_cpu_count": os.cpu_count(),
            "pip": args.pip,
            "min_reps": args.min_reps,
            "min_time_s": args.min_time,
            "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "results": rows,
    }


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.pip:
        cmd = [sys.executable, "-m", "pip", "install", "-q", args.pip]
        subprocess.run(cmd, check=True)  # nosec B603  # list argv, no shell
    report = run(args)
    text = json.dumps(report, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    # Delimited, so the JSON can be cut out of a remote (Colab) log.
    print(JSON_BEGIN, text, JSON_END, sep="\n", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
