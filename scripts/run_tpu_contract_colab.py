#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run ManipulaPy's TPU contract on a Colab TPU runtime and print the evidence.

Usage:  python scripts/run_tpu_contract_colab.py SHA [--workdir DIR] [--suite NAME]...
Colab:  colab run --tpu v5e1 --timeout 900 scripts/run_tpu_contract_colab.py SHA

Clones the repository at SHA, installs the ``jax-tpu`` extra, runs every suite
with ``--maxfail=0`` so one run records the state of all of them, checks each
JUnit report for skips and for a test count equal to the collected count, then
probes which linalg ops XLA:TPU supports. The raw-JAX probe cases are
informational; a ``JaxBackend.`` case runs a production op, and its failure
fails the run. All child output streams line by line so Colab's idle timer
keeps resetting.

Only the standard library is imported here: JAX is imported inside the child
processes, because the unit tests import this file on a NumPy-only CI.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess  # nosec B404  # release-evidence script, list argv, no shell
import sys
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

REPO_URL = "https://github.com/boelnasr/ManipulaPy.git"
CLONE_MARKER = ".tpu-contract-driver-clone"
PROBE_TIMEOUT_S = 60.0

SUITES: dict[str, list[str]] = {
    "contract": ["tests/test_tpu_contract.py"],
    "freeze": ["tests/test_public_api_freeze.py"],
    "callsites": ["tests/test_jax_call_sites.py"],
    # `-k jax` also matches the torch-vs-JAX parity tests. They need a working
    # torch beside JAX, which a TPU host lacks (jax[tpu] pins libtpu 0.0.48,
    # Colab's torch-tpu needs 0.0.50), so they would skip and fail the no-skip
    # check. The marker's rule deselects them on single-backend axes, as the
    # jax-cuda job does; the hosted cross-framework-parity job runs them.
    "gradients": [
        "tests/test_gradient_contract.py",
        "-k",
        "jax",
        "-m",
        "not cross_framework",
    ],
}

# --maxfail=0 comes after the repo's addopts (--maxfail=10), so it wins: a
# failing test must not hide the results of the tests after it.
PYTEST_FLAGS = [
    "-q",
    "-rfEs",
    "--tb=short",
    "-p",
    "no:cacheprovider",
    "--maxfail=0",
    "--timeout=900",
]

ENV = {
    "JAX_PLATFORMS": "tpu",
    "JAX_ENABLE_X64": "1",
    "NUMBA_DISABLE_CUDA": "1",
    "MPLBACKEND": "Agg",
    "PYTHONUNBUFFERED": "1",
}

# Child process: argv[1] is a probe case. Which linalg ops lower on XLA:TPU per
# dtype, and their relative error against NumPy float64.
PROBE_SRC = r"""
import sys
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

case = sys.argv[1]
rng = np.random.default_rng(0)
a = rng.standard_normal((7, 7))
spd = a @ a.T + 7 * np.eye(7)  # well-conditioned, like a mass matrix
u, _, vt = np.linalg.svd(a)
ill = u @ np.diag(np.logspace(0, -6, 7)) @ vt  # cond ~1e6, like J near a singularity
b = rng.standard_normal(7)
hi = jax.lax.Precision.HIGHEST


def rel(got, ref):
    got = np.asarray(got, np.float64)
    return float(np.linalg.norm(got - ref) / np.linalg.norm(ref))


def rebuild(usv):
    # The input again from a full SVD with U and V, the decomposition that the
    # float32 pinv which crashed XLA:TPU is built on.
    u, s, vh = usv
    return jnp.matmul(u * s, vh, precision=hi)


ops = {
    "matmul": (lambda m: jnp.matmul(m, m, precision=hi), lambda m: m @ m, spd),
    "inv(spd)": (jnp.linalg.inv, np.linalg.inv, spd),
    "solve(spd)": (
        lambda m: jnp.linalg.solve(m, jnp.asarray(b, m.dtype)),
        lambda m: np.linalg.solve(m, b),
        spd,
    ),
    "solve(ill)": (
        lambda m: jnp.linalg.solve(m, jnp.asarray(b, m.dtype)),
        lambda m: np.linalg.solve(m, b),
        ill,
    ),
    "cholesky": (jnp.linalg.cholesky, np.linalg.cholesky, spd),
    "qr.R": (
        lambda m: jnp.abs(jnp.linalg.qr(m)[1]),
        lambda m: np.abs(np.linalg.qr(m)[1]),
        spd,
    ),
    "svd.s": (
        lambda m: jnp.linalg.svd(m, compute_uv=False),
        lambda m: np.linalg.svd(m, compute_uv=False),
        spd,
    ),
    "svd(full)": (lambda m: rebuild(jnp.linalg.svd(m)), lambda m: m, spd),
    "pinv(ill)": (jnp.linalg.pinv, np.linalg.pinv, ill),
}

try:
    if case.startswith(("int64 dot", "int32 dot")):
        dt = jnp.int64 if case.startswith("int64") else jnp.int32
        x = jnp.arange(9, dtype=dt).reshape(3, 3)
        jax.block_until_ready(jnp.dot(x, x))
        print("ok")
    elif case == "JaxBackend.matmul int64":
        from ManipulaPy.backend.jax_backend import JaxBackend

        x = jnp.arange(9, dtype=jnp.int64).reshape(3, 3)
        jax.block_until_ready(JaxBackend().matmul(x, x))
        print("ok")
    elif case == "JaxBackend.pinv float32":
        from ManipulaPy.backend.jax_backend import JaxBackend

        m = jnp.asarray(ill, jnp.float32)
        got = jax.block_until_ready(JaxBackend().pinv(m))
        print(f"ok rel_err={rel(got, np.linalg.pinv(ill)):.2e}")
    elif case == "JaxBackend.svd float32":
        from ManipulaPy.backend.jax_backend import JaxBackend

        m = jnp.asarray(ill, jnp.float32)
        got = jax.block_until_ready(rebuild(JaxBackend().svd(m)))
        print(f"ok rel_err={rel(got, ill):.2e}")
    else:
        dtype_name, op = case.split(" ", 1)
        jfn, nfn, m = ops[op]
        got = jax.block_until_ready(jfn(jnp.asarray(m, getattr(jnp, dtype_name))))
        print(f"ok rel_err={rel(got, nfn(m)):.2e}")
except Exception as exc:
    first = (str(exc).splitlines() or [""])[0]  # some errors carry no message
    print(f"FAIL {type(exc).__name__}: {first[:110]}")
"""

_OPS = (
    "matmul",
    "inv(spd)",
    "solve(spd)",
    "solve(ill)",
    "cholesky",
    "qr.R",
    "svd.s",
    "svd(full)",
    "pinv(ill)",
)
PROBE_CASES = (
    [f"{dt} {op}" for dt in ("float32", "float64") for op in _OPS]
    + ["int64 dot", "int32 dot"]
    + ["JaxBackend.matmul int64", "JaxBackend.pinv float32"]
    + ["JaxBackend.svd float32"]
)

_SHA_RE = re.compile(r"[0-9a-f]{40}")


def validate_sha(sha: str) -> str:
    """Return ``sha`` if it is 40 lowercase hex characters, else raise."""
    if not _SHA_RE.fullmatch(sha):
        raise ValueError(f"expected a full 40-character lowercase hex SHA, got {sha!r}")
    return sha


def collected_node_ids(collect_output: str) -> list[str]:
    """Return the node ids in ``pytest --collect-only -q`` output."""
    return [line.strip() for line in collect_output.splitlines() if "::" in line]


def summarize_tolerances(lines: Iterable[str]) -> dict[str, dict[str, Any]]:
    """Summarise tolerance-log JSON lines per tier.

    A row whose errors are null (inputs that could not be compared) counts as
    unmeasured and stays out of the maxima. ``max_rel``/``max_abs`` cover every
    measured row; ``passed_max_rel``/``passed_max_abs`` only the passing ones,
    the rows a tier's tolerance is set from.
    """
    tiers: dict[str, dict[str, Any]] = {}
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        tier = tiers.setdefault(
            row["tier"],
            {
                "count": 0,
                "failed": 0,
                "unmeasured": 0,
                "max_rel": 0.0,
                "max_abs": 0.0,
                "passed_max_rel": 0.0,
                "passed_max_abs": 0.0,
                "worst_rel_test": None,
            },
        )
        tier["count"] += 1
        tier["failed"] += 0 if row["passed"] else 1
        if row["max_abs"] is None or row["max_rel"] is None:
            tier["unmeasured"] += 1
            continue
        tier["max_abs"] = max(tier["max_abs"], row["max_abs"])
        if row["passed"]:
            tier["passed_max_rel"] = max(tier["passed_max_rel"], row["max_rel"])
            tier["passed_max_abs"] = max(tier["passed_max_abs"], row["max_abs"])
        if tier["worst_rel_test"] is None or row["max_rel"] > tier["max_rel"]:
            tier["max_rel"] = row["max_rel"]
            tier["worst_rel_test"] = row["test"]
    return tiers


def _stream(
    cmd: Sequence[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: float | None = None,
) -> tuple[int, str]:
    """Run ``cmd``, echoing output line by line; return (returncode, output).

    On timeout the child is killed and ``subprocess.TimeoutExpired`` is raised;
    every line the child printed before that has already been echoed.
    """
    proc = subprocess.Popen(  # nosec B603  # list argv, no shell, fixed commands
        list(cmd),
        cwd=cwd,
        env={**os.environ, **(env or {})},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",  # a decode error would kill the reader thread
    )
    chunks: list[str] = []

    def pump() -> None:
        for line in proc.stdout or ():
            print(line, end="", flush=True)
            chunks.append(line)

    # The reader thread echoes lines as they come while this one keeps time.
    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    try:
        rc = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        reader.join(timeout=5)  # bounded: a grandchild may hold the pipe open
        raise
    reader.join()
    return rc, "".join(chunks)


def _prepare_clone(clone: Path) -> bool:
    """Free the clone path; refuse to delete anything this driver did not make."""
    if clone.exists() or clone.is_symlink():
        if not (clone / CLONE_MARKER).is_file():
            print(
                f"error: {clone} exists and is not a clone made by this driver; "
                "move it or pass a different --workdir",
                file=sys.stderr,
            )
            return False
        shutil.rmtree(clone)
    return True


def _running_driver() -> tuple[str, str, bytes] | None:
    """Return ``(path, how it was found, source bytes)`` of this driver, or None.

    ``colab run`` executes the source without defining ``__file__``, so
    ``sys.argv[0]`` is tried next if it names a readable file.
    """
    candidates = []
    try:
        candidates.append((__file__, "__file__"))
    except NameError:
        pass
    if sys.argv and sys.argv[0]:
        candidates.append((sys.argv[0], "sys.argv[0]"))
    for path, how in candidates:
        try:
            return path, how, Path(path).read_bytes()
        except OSError:  # missing, unreadable, or a directory
            continue
    return None


def _driver_copy_line(clone: Path) -> str:
    """Say whether this running driver is byte-identical to the clone's copy.

    ``colab run`` uploads the local file, which can differ from the driver at
    the tested SHA, so the evidence log records which of the two ran. If the
    running copy cannot be read, the line gives the tested copy's sha256 for
    the owner to compare with the local file.
    """
    tested = clone / "scripts" / "run_tpu_contract_colab.py"
    try:
        tested_bytes = tested.read_bytes()
    except OSError as exc:
        return f"Driver: cannot compare with {tested} ({exc})"
    running = _running_driver()
    if running is None:
        digest = hashlib.sha256(tested_bytes).hexdigest()
        return (
            f"Driver: running copy not found; sha256 of {tested} is {digest}, "
            "compare it with a local `sha256sum scripts/run_tpu_contract_colab.py`"
        )
    path, how, running_bytes = running
    verdict = "identical to" if running_bytes == tested_bytes else "DIFFERS from"
    return f"Driver: {verdict} {tested} (running copy {path}, from {how})"


def _git(*args: str, cwd: Path | None = None) -> tuple[int, str]:
    git = shutil.which("git")
    if git is None:
        raise FileNotFoundError("git is required but was not found on PATH")
    return _stream([git, *args], cwd=cwd)


def _pytest_env(env: dict[str, str]) -> dict[str, str]:
    """Return ``env`` with any inherited ``PYTEST_ADDOPTS`` cleared.

    An inherited ``--deselect`` or ``-k`` would remove a test from both the
    collected baseline and the run, so the count check could not see it.
    """
    return {**env, "PYTEST_ADDOPTS": ""}


def _collect(
    clone: Path, args: list[str], env: dict[str, str]
) -> tuple[int, list[str]]:
    # The repo's addopts carry -v, which cancels a -q and turns the listing into
    # a <Module>/<Function> tree. --verbosity=-1 is the plain -q listing, set
    # outright, and wins because addopts are prepended to the command line.
    cmd = [sys.executable, "-m", "pytest", *args, "--collect-only"]
    cmd += ["-p", "no:cacheprovider", "--verbosity=-1"]
    rc, out = _stream(cmd, cwd=clone, env=_pytest_env(env))
    return rc, collected_node_ids(out)


def _rerun_nodes(clone: Path, nodes: list[str], env: dict[str, str]) -> None:
    """Re-run each node in its own process to isolate a crashing test."""
    for node in nodes:
        rc, _ = _stream(
            [sys.executable, "-m", "pytest", node, *PYTEST_FLAGS],
            cwd=clone,
            env=_pytest_env(env),
        )
        if rc == 0:
            verdict = "passed"
        elif rc < 0 or rc == 134:
            verdict = f"crashed({rc})"
        else:
            verdict = "failed"
        print(f"NODE {node} -> {verdict}", flush=True)


def _run_suite(name: str, clone: Path, env: dict[str, str]) -> bool:
    args = SUITES[name]
    print(f"\n=================== suite: {name}", flush=True)
    collect_rc, nodes = _collect(clone, args, env)
    if collect_rc != 0 or not nodes:
        print(
            f"suite {name}: collection failed (rc={collect_rc}, "
            f"{len(nodes)} node ids); not running it",
            flush=True,
        )
        return False
    xml = clone / f"tpu-{name}.xml"
    xml.unlink(missing_ok=True)
    rc, _ = _stream(
        [sys.executable, "-m", "pytest", *args, *PYTEST_FLAGS, f"--junitxml={xml}"],
        cwd=clone,
        env=_pytest_env(env),
    )
    ok = rc == 0
    if rc < 0 or rc == 134 or not xml.exists():
        print(f"suite {name}: pytest rc={rc}, re-running each node alone", flush=True)
        _rerun_nodes(clone, nodes, env)
        return False
    check_rc, _ = _stream(
        [
            sys.executable,
            str(clone / "scripts" / "assert_junit_no_skips.py"),
            str(xml),
            "--expected-tests",
            str(len(nodes)),
        ],
        cwd=clone,
    )
    return ok and check_rc == 0


def _probe(clone: Path, env: dict[str, str]) -> list[str]:
    """Run one process per case, so a crash only loses that case.

    Return the ``JaxBackend.`` cases that did not print ``ok`` (FAIL, CRASH,
    TIMEOUT or any other last line): they run production ops, so they gate
    the result. Raw-JAX cases only record what XLA:TPU supports.
    """
    print("\n=================== op probe (JaxBackend cases gate RESULT)", flush=True)
    failed: list[str] = []
    for case in PROBE_CASES:
        try:
            rc, out = _stream(
                [sys.executable, "-u", "-c", PROBE_SRC, case],
                cwd=clone,
                env=env,
                timeout=PROBE_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            result = f"TIMEOUT after {PROBE_TIMEOUT_S:.0f}s"
        else:
            if rc < 0:
                result = f"CRASH signal {-rc}"
            else:
                lines = out.strip().splitlines()
                result = lines[-1] if lines else f"FAIL rc={rc}"
                # An ok line counts only from a child that then exited 0.
                if rc != 0 and result.split()[:1] == ["ok"]:
                    result = f"FAIL rc={rc} after: {result}"
        print(f"{case:26s} {result}", flush=True)
        if case.startswith("JaxBackend.") and result.split()[:1] != ["ok"]:
            failed.append(case)
    return failed


def _print_tolerances(log: Path) -> None:
    lines = log.read_text().splitlines() if log.exists() else []
    for line in lines:
        print(f"TOL {line}")
    print("\nTolerance summary by tier")
    summary = summarize_tolerances(lines)
    for tier, s in sorted(summary.items()):
        print(
            f"  {tier:14s} count={s['count']} failed={s['failed']} "
            f"unmeasured={s['unmeasured']} "
            f"max_rel={s['max_rel']:.3e} max_abs={s['max_abs']:.3e} "
            f"passed_max_rel={s['passed_max_rel']:.3e} "
            f"passed_max_abs={s['passed_max_abs']:.3e} "
            f"worst_rel_test={s['worst_rel_test']}"
        )
    if not summary:
        print("  (no tolerance records)")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sha", help="full 40-character commit SHA to test")
    parser.add_argument("--workdir", type=Path, default=Path.home())
    parser.add_argument("--suite", action="append", choices=sorted(SUITES))
    try:
        args = parser.parse_args(argv)
        sha = validate_sha(args.sha)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 2  # --help exits 0, a usage error 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    # Children run inside the clone, so every path handed to them is absolute.
    workdir = args.workdir.resolve()
    clone = workdir / "ManipulaPy"
    if not _prepare_clone(clone):
        return 2
    workdir.mkdir(parents=True, exist_ok=True)
    log = clone / "tpu-tolerances.jsonl"
    env = {**ENV, "MANIPULAPY_TOLERANCE_LOG": str(log)}

    if _git("clone", "-q", REPO_URL, str(clone))[0] != 0:
        print("RESULT: FAIL (clone)")
        return 1
    (clone / CLONE_MARKER).write_text("created by run_tpu_contract_colab.py\n")
    if _git("checkout", "-q", sha, cwd=clone)[0] != 0:
        print("RESULT: FAIL (checkout)")
        return 1
    head = _git("rev-parse", "HEAD", cwd=clone)[1].strip()
    if head != sha:
        print(f"RESULT: FAIL (checked out {head}, wanted {sha})")
        return 1
    print(f"Tested commit: {sha}", flush=True)
    print(_driver_copy_line(clone), flush=True)

    pip = [sys.executable, "-m", "pip", "install", "-q", "-e", ".[dev,jax-tpu]"]
    if _stream(pip, cwd=clone)[0] != 0:
        print("RESULT: FAIL (pip install)")
        return 1
    if _stream([sys.executable, "-c", "import jax"], cwd=clone, env=env)[0] != 0:
        print(f"python {sys.version.split()[0]}")
        print("RESULT: FAIL (python<3.12)")
        return 1
    banner = (
        "import sys, importlib.metadata as md, jax, jaxlib\n"
        "print('python', sys.version.split()[0], '| jax', jax.__version__,"
        " '| jaxlib', jaxlib.__version__)\n"
        "for p in ('libtpu', 'libtpu-nightly'):\n"
        "    try:\n"
        "        print(p, md.version(p))\n"
        "    except md.PackageNotFoundError:\n"
        "        pass\n"
        "print('devices', jax.devices())\n"
    )
    _stream([sys.executable, "-c", banner], cwd=clone, env=env)

    suites = list(dict.fromkeys(args.suite or SUITES))  # once each, in order
    failed = [n for n in suites if not _run_suite(n, clone, env)]
    failed += [f"probe {case}" for case in _probe(clone, env)]
    _print_tolerances(log)
    if failed:
        print(f"RESULT: FAIL ({', '.join(failed)})")
        return 1
    not_run = [name for name in SUITES if name not in suites]
    if not_run:
        # A --suite subset is not release evidence, so it never reads as PASS.
        print(
            f"RESULT: PARTIAL (passed: {', '.join(suites)}; "
            f"not run: {', '.join(not_run)})"
        )
    else:
        print(f"RESULT: PASS ({', '.join(suites)})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
