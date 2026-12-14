# Official TPU support for the JAX backend (1.5.0) — design

Status: approved by the owner, 2026-12-12. Branch: `release/v1.5.0` (renamed
from `release/v1.4.3`). The release also carries the security fixes being made
on the same branch. Implemented on `release/v1.5.0`; the tier numbers were set
from the v5e run at a57cedb, and the final run on the release commit is
pending.

## Intent

Make Google Cloud TPU an officially supported platform for the JAX backend,
with an installable `jax-tpu` extra and a documented TPU accuracy level that
differs from CPU/GPU. TPU users are expected to run batched and differentiable
workloads (rollouts, forward kinematics, gradients), where TPU throughput is the
reason to be there.

TPU support was withdrawn on 2026-08-09 (commit `93333b6`) because, on JAX at
the time, XLA:TPU had no float64 LU decomposition (so `inv`, `solve`,
`mass_matrix` and `inverse_dynamics` raised `UNIMPLEMENTED`) and no int64 dot.

A re-run on 2026-12-12 changed the picture. Setup: TPU v5e via the Colab CLI,
JAX 0.11.2, libtpu 0.0.48.1, Python 3.13, commit `6ccc202`. Log:
`/tmp/claude-1000/s/400981786210/scratchpad/tpu-run.log`, to be copied into the
repo as evidence.

| Suite | Result |
|---|---|
| `tests/test_tpu_contract.py` | 13 pass, 5 fail (August: 9 fail) |
| `tests/test_public_api_freeze.py` | 11/11 pass |
| `tests/test_jax_call_sites.py` | Process abort (SIGABRT) in `test_pinv_float32_cutoff_matches_numpy`; the first test (`test_workspace_heuristic_guess_builds_a_vector_under_jax`) also failed, reason not captured |
| `tests/test_gradient_contract.py -k jax` | 23 pass, 10 fail |

**This baseline is incomplete.** `pyproject.toml` sets `--maxfail=10`, so the
gradient suite stopped after 10 failures: 33 of its 126 selected tests ran, and
93 never ran. The call-sites suite aborted at about test 10 of 39. The op probe
crashed before its buffered output was flushed. `assert_junit_no_skips.py`
cannot catch tests that never ran, because they never appear in the JUnit file.
The failures below are therefore a lower bound.

The remaining failures seen so far, by cause:

1. **int64 matmul**: still `UNIMPLEMENTED` (s64 `dot_general`).
2. **float32 `pinv`**: hard crash, an XLA compiler `Check failed: buffer != nullptr`
   in `TransposeFolding`. It kills the Python process instead of raising.
3. **Emulated float64 accuracy**: FK, Jacobian, jitted FK and `pinv` are at about
   2–5e-8 relative error, against contract tolerances of 1e-10 to 1e-12. SE(3) log
   is at about 1.1e-6 against 1e-9. Mass matrix and inverse dynamics already pass
   at rtol 1e-7.
4. **Gradient finite-difference references** computed *on the TPU* with
   `step = 1e-6` (`tests/test_gradient_contract.py:347`). Emulation noise of about
   3e-8 divided by the step gives 5e-4 to 2.7 relative error. This is a test
   artefact, not an autodiff bug.

## Goals

- `pip install "ManipulaPy[jax-tpu]"` installs a working TPU stack on Linux with
  Python 3.12+.
- The public API on TPU is unchanged: float64 in, float64 out, with x64 enabled
  exactly as today.
- No hard crashes: every backend op on TPU either returns a result or raises a
  Python exception.
- All four TPU suites pass on a real TPU v5e with zero skips, judged against the
  TPU accuracy tier below.
- The README, Installation Guide, Backends user guide and CHANGELOG state plainly
  that TPU accuracy differs from CPU/GPU, with the numbers.

## Non-goals

- A float32 execution mode or per-platform precision domain (option B, deferred).
- TPU performance tuning, multi-chip, `pmap` or sharding.
- Validating TPU v6e. v5e is the gate; a v6e run is optional and only documented
  if done.
- Any change to CPU or GPU behaviour or tolerances. If fixing a TPU failure would
  change a CPU/GPU result beyond floating-point rounding, stop and raise it with
  the owner.
- The security fixes that ship in the same release. They are tracked separately
  and are already in progress.

## Anti-goals

- Loosening CPU or GPU tolerances to make TPU pass.
- Silently returning wrong results on TPU, such as an int64 matmul that loses
  exactness.
- Making TPU evidence a hard publish gate that needs interactive OAuth.

## Constraints

- JAX 0.11.2 requires Python >= 3.12 and pins `libtpu==0.0.48.*` via `jax[tpu]`.
  The package itself supports Python >= 3.9, so the extra carries markers.
- `jax_enable_x64` stays process-global and is set on backend import, as today.
- The base install stays NumPy-only.
- GCP TPU quota (`tpu-release.yml`) is not granted. The Colab CLI path works but
  needs interactive Google OAuth each run, because WSL has no keyring.

## Approaches

- **A — keep the float64 API, add a documented TPU accuracy tier (chosen).** The
  re-run shows every float64 op except int64 dot now lowers on TPU. The work is
  two backend fixes, TPU-aware test tolerances, and docs. Smallest change, and
  nothing new for users to learn.
- **B — float32 execution mode on TPU.** Faster on TPU hardware, but adds a mode
  users must choose, a second contract, and many dtype paths to verify. Deferred.

## Design

### 1. Backend (`ManipulaPy/backend/jax_backend.py`)

- **Integer matmul on TPU.** Compute exactly without an s64 `dot_general`, using
  elementwise s64 ops, which XLA:TPU does rewrite. Applied only when
  `jax.default_backend() == "tpu"`, the same pattern as `_reject_tpu_complex`.
  CPU and GPU are unchanged.
- **float32 `pinv` on TPU.** Isolate which op triggers the compiler crash, then
  route around it on TPU only. One candidate: compute in float64 and cast back,
  which also matches NumPy's float64 cutoff comparison.
- Update the module comments that say TPU is unsupported.

### 0. Order of work and scope rule (owner decisions)

1. **Complete discovery run on a real TPU v5e.** Override `--maxfail` so every
   selected test runs. Probe each linalg op in its own process with unbuffered
   output, so one compiler crash cannot hide the others. Record which tests fail,
   which ops crash, and the measured error of every passing comparison.
2. **Fix everything that run finds** (owner: "fix everything"). That covers
   unimplemented ops, compiler crashes, real accuracy bugs in production code, and
   test artefacts. Nothing is shipped as a documented exclusion. The non-goal on
   CPU/GPU behaviour still applies.
3. **Set the tier numbers** from the complete run's measurements.
4. **Write the docs** using those numbers.
5. **Final run of all four suites on the release commit.** It goes last, because
   every run needs an interactive OAuth sign-in and any later commit would force
   another run.

### 2. TPU accuracy tiers (documented contract)

There are three published tiers (owner decision). The numbers below are
**provisional**: they come from the partial 2026-12-12 run and are replaced by
step 3 above.

| Tier | Applies to | Provisional rtol / atol |
|---|---|---|
| Standard | Well-conditioned kinematics, Jacobians, dynamics, `inv`/`solve`/`pinv`, IK results | 1e-6 / 1e-7 |
| Logarithms and gradients | SO(3)/SE(3) log/exp, autodiff output (`jacrev`, `grad`) | 5e-6 / 5e-6 |
| Near-singular | Inputs within a stated distance of a singularity: SE(3) log near pi, angles below about 1e-4 rad, half-turn IK branches, cond(J) ≥ 1e4 | set from the run |

- **Near-singular tier.** The docs state the inputs it covers and its numbers.
  They also say plainly that error grows with the condition number, and that this
  tier is weaker than CPU/GPU.
- **Tests.** Tests choose the tier by platform through one shared helper; CPU and
  GPU keep their current tolerances. A test belongs to a tier because of the
  inputs it uses, written next to the test, not because it failed. No test is
  deselected or skipped on TPU.

### 3. Tests

- `tests/test_tpu_contract.py`: assertions use the TPU tier, and the STATUS
  docstring is updated.
- `tests/test_gradient_contract.py`: finite-difference references are computed in
  NumPy float64 on the host, not on the accelerator.
- `tests/test_jax_call_sites.py`: whatever the re-run shows after the `pinv` fix.
- `tests/test_packaging_metadata.py`: assert the `jax-tpu` extra exists with the
  Linux and Python >= 3.12 markers. `all` still installs CPU JAX only.

### 4. Packaging

- `pyproject.toml`:
  `jax-tpu = ["jax[tpu]>=0.11.2; sys_platform == 'linux' and python_version >= '3.12'"]`.
  The floor is the validated version.
- Keep `setup.py`'s legacy metadata in sync, as in commit `5ea42f6`.

### 5. Evidence and CI

- Add `scripts/run_tpu_contract_colab.py`, a cleaned-up version of the
  2026-12-12 driver: `colab run --tpu v5e1 --timeout 900 scripts/run_tpu_contract_colab.py <SHA>`.
  It clones the given pushed SHA, installs `.[dev,jax-tpu]`, runs the four suites
  with the no-skip check, and exits non-zero on any failure. It overrides
  `--maxfail` and checks the collected-vs-reported test count, so "zero skips"
  also means "everything ran". The op probe runs one op per process with
  unbuffered output.
- `tpu-release.yml`: install `.[dev,jax-tpu]`, apply the same `--maxfail`
  override, and update the STATUS header. It stays `workflow_dispatch`-only and is
  not wired into `publish.yml`.
- Release evidence is the Colab log for the release SHA, attached to the GitHub
  release. Publishing stays gated on GPU evidence alone (my call).

### 6. Docs

- **README**: replace "TPU is not supported" with the install command and the
  accuracy note.
- **Installation Guide**: the `jax-tpu` extra and its Python/Linux limits.
- **Backends user guide**: the warning becomes an accuracy note with the tier
  table and the condition-number caveat.
- **CHANGELOG**: `[1.5.0]` entry, with TPU under Added and the security fixes
  under Security.
- **Versioning**: bump all declaration sites listed in `VERSIONING.md` to 1.5.0.
- **CONTRIBUTING and `ACCELERATOR_CI_SETUP.md`**: how to run the Colab driver.

## Verification

1. The full CPU suite passes locally with no tolerance changes on CPU/GPU paths.
2. All four TPU suites pass on a Colab TPU v5e with zero skips, for the release
   commit. Log kept.
3. Optional: the same on v6e.

## Left to the builder

- The exact int64 matmul technique, and the `pinv` workaround once the crashing
  op is isolated.
- The structure of the tolerance helper.
- The finite-difference reference rewrite.

## Decisions (owner, 2026-12-12)

- **Approach:** A. Keep the float64 API and add documented TPU accuracy tiers.
- **Scope:** fix everything the complete TPU run finds; no documented exclusions.
- **Edge-case tests:** a third, published near-singular tier. No skipping on TPU.
- **Version:** 1.5.0, shipping both TPU support and the security fixes from one
  branch.

## Calls made by the author (check these)

- The order of work in §0: discovery run → fixes → numbers → docs → final run.
- Tier rows for IK results and autodiff output; IK is grouped with Standard, and
  gradients with logarithms.
- The provisional tier numbers.
- v5e is the only gate; v6e is optional.
- TPU evidence is attached to the GitHub release and does not gate publishing.
- `jax-tpu` floor of `jax[tpu]>=0.11.2`.
