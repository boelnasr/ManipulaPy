"""Time the planner with Benchmark/performance_benchmark.py's suite; save the rows as JSON.

    python Benchmark/planner_version_sweep.py Benchmark/performance_benchmark.py out.json

Runs the joint, inverse-dynamics, Cartesian and batch trajectory workloads with
the harness's PathPlanningBenchmark, with the timeout disabled so slow CPU rows
are kept, and writes the rows and the library versions to out.json. Run it once
per ManipulaPy version, in an environment with that version installed, to
compare versions (see docs/benchmarks/2026-12-15-gpu-1.1.3-vs-1.5.0.md). GPU
inverse-dynamics rows are skipped unless --gpu-id is given, because no version
runs that kernel on the GPU. --skip-inverse-dynamics drops that stage entirely
(fast reruns; combine rounds with Benchmark/planner_merge_runs.py). Needs CuPy
and Numba.
"""
import argparse
import importlib.util
import json
import platform

parser = argparse.ArgumentParser()
parser.add_argument("harness")
parser.add_argument("out")
parser.add_argument("--points", type=int, nargs="+", default=[10_000, 50_000, 100_000])
parser.add_argument("--joints", type=int, nargs="+", default=[3, 6])
parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 3])
parser.add_argument("--runs", type=int, default=3)
parser.add_argument("--gpu-id", action="store_true",
                    help="also time GPU inverse dynamics (falls back to the CPU)")
parser.add_argument("--skip-inverse-dynamics", action="store_true",
                    help="omit the seconds-scale inverse-dynamics stage, for fast "
                    "reruns of the other rows; it draws from the seeded random "
                    "stream, so the later stages get different random inputs "
                    "(same sizes) than in a full run")
args = parser.parse_args()

spec = importlib.util.spec_from_file_location("perfbench", args.harness)
pb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pb)

import ManipulaPy, numpy, numba, cupy  # noqa: E401,E402

config = pb.BenchmarkConfig(
    test_name="version_sweep",
    trajectory_points=args.points,
    joint_counts=args.joints,
    batch_sizes=args.batches,
    num_runs=args.runs,
    timeout_seconds=1e9,  # keep slow rows; the timeout only discards data
    enable_profiling=False,
    save_results=False,
    output_dir="results",
)
bench = pb.PathPlanningBenchmark(config)
# run_all_benchmarks' order and seed, so both versions see the same inputs.
import numpy as _np  # noqa: E402
_np.random.seed(1234)
bench.benchmark_joint_trajectory()
if not args.skip_inverse_dynamics:
    if not args.gpu_id:
        pb.CUDA_AVAILABLE = False  # CPU rows only; the GPU kernel is a fallback
    bench.benchmark_inverse_dynamics()
    pb.CUDA_AVAILABLE = True
bench.benchmark_cartesian_trajectory()
bench.benchmark_batch_processing()
rows = [vars(r) for r in bench.results]
meta = {
    "manipulapy": ManipulaPy.__version__,
    "python": platform.python_version(),
    "numpy": numpy.__version__,
    "numba": numba.__version__,
    "cupy": cupy.__version__,
    "gpu": cupy.cuda.runtime.getDeviceProperties(0)["name"].decode(),
    "system": bench.system_info,
    "config": vars(config),
    "gpu_inverse_dynamics_timed": args.gpu_id,
}
json.dump({"meta": meta, "results": rows}, open(args.out, "w"), indent=2)
for r in rows:
    print(f"{r['test_name']:22s} {r['implementation']:3s} N={r['n_points']:>6} J={r['n_joints']} "
          f"b={r['batch_size']} t={r['execution_time']:.5f}s ok={r['success']} path={r['path']} "
          f"{r['error_message'] or ''}")
