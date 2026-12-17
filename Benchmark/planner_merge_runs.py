"""Merge planner_version_sweep.py runs into one result file.

    python Benchmark/planner_merge_runs.py out.json --rounds r1.json r2.json r3.json \
        --inverse-dynamics-from full.json

Each round is a run with --skip-inverse-dynamics. The output keeps full.json's
meta and its inverse_dynamics rows (seconds-scale, so per-call log cost is
negligible) and replaces every other row's execution_time and memory_usage_mb
with the median across the rounds. See docs/benchmarks/2026-12-15-gpu-1.1.3-vs-1.5.0.md.
"""

import argparse
import json
import statistics

parser = argparse.ArgumentParser()
parser.add_argument("out")
parser.add_argument("--rounds", nargs="+", required=True)
parser.add_argument("--inverse-dynamics-from", required=True)
args = parser.parse_args()

KEY = ("test_name", "implementation", "n_points", "n_joints", "batch_size")


def load(path):
    with open(path) as f:
        return json.load(f)


rounds = [load(p) for p in args.rounds]
full = load(args.inverse_dynamics_from)
by_round = [{tuple(r[k] for k in KEY): r for r in d["results"]} for d in rounds]

results = []
for row in full["results"]:
    key = tuple(row[k] for k in KEY)
    if row["test_name"] != "inverse_dynamics":
        row = dict(by_round[0][key])
        # A failed row is stored with zero times, so a median over a mixed set
        # would be wrong. Any failed round, or a round on a different path,
        # fails the merged row instead.
        bad = []
        for name, r in zip(args.rounds, by_round):
            if not r[key]["success"]:
                bad.append(f"{name}: failed ({r[key]['error_message']})")
            elif r[key]["path"] != row["path"]:
                bad.append(f"{name}: path {r[key]['path']}")
        if bad:
            row.update(
                success=False,
                execution_time=0.0,
                memory_usage_mb=0.0,
                error_message="not merged, " + "; ".join(bad),
            )
        else:
            for field in ("execution_time", "memory_usage_mb"):
                row[field] = statistics.median(r[key][field] for r in by_round)
    results.append(row)

meta = dict(full["meta"])
meta["note"] = (
    f"Non-inverse-dynamics rows: median across {len(rounds)} fresh-process runs "
    f"({', '.join(args.rounds)}) made with --skip-inverse-dynamics. "
    f"inverse_dynamics rows and meta: {args.inverse_dynamics_from}."
)
with open(args.out, "w") as f:
    json.dump({"meta": meta, "results": results}, f, indent=2)
