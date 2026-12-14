# TPU v5e discovery run: findings (plan Task 11)

Log: `2026-12-12-af02440-v5e-discovery.log`, from a run of commit `af02440` on a Colab TPU v5e (JAX 0.11.2, libtpu 0.0.48.1, Python 3.13.18, NumPy 2.4.6).
Result: `RESULT: FAIL (contract, callsites, gradients)`. Each suite ran to completion. No test process crashed and no test was skipped.

## Suites

| Suite | Selected | Passed | Failed | Crashed |
|---|---|---|---|---|
| contract | 23 | 21 | 2 | 0 |
| freeze | 11 | 11 | 0 | 0 |
| callsites | 64 | 58 | 6 | 0 |
| gradients (`-k jax -m "not cross_framework"`) | 119 (of 261; 142 deselected) | 110 | 9 | 0 |

## Op probe (one process per case)

| Case | Result |
|---|---|
| float32 matmul, inv(spd), solve(spd), cholesky, qr.R, svd.s | ok, rel_err 5e-8 to 1.4e-7 |
| float32 solve(ill) | ok, rel_err 7.0e-4 |
| float32 svd(full) | **CRASH** signal 6 (`shape.h:847 Check failed: buffer != nullptr`) |
| float32 pinv(ill) | **CRASH** signal 6 (same check). Expected: this crash is why `JaxBackend.pinv` routes float32 through float64. |
| float64 matmul, inv, solve(spd), cholesky, qr.R, svd.s | ok, rel_err 1e-15 to 8e-15 |
| float64 solve(ill) | ok, rel_err 4.8e-11 |
| float64 svd(full) | ok, rel_err 3.6e-9 |
| float64 pinv(ill) | ok, rel_err 7.6e-5 |
| int64 dot | FAIL, `UNIMPLEMENTED` (X64 rewrite). Expected: this is why `JaxBackend.matmul` has its int64 route. |
| int32 dot | ok |
| JaxBackend.matmul int64 | ok |
| JaxBackend.pinv float32 | ok, rel_err 1.35e-4 |
| JaxBackend.svd float32 | **CRASH** signal 6, a production backend op |

## Tolerance summary (driver output)

| Tier | Rows | Failed | max_rel | max_abs |
|---|---|---|---|---|
| standard | 45 | 5 | 5.6e14 | 9.6e-3 |
| log_grad | 63 | 4 | 29 | 8.3e-4 |
| near_singular | 94 | 4 | NaN | 3.1e13 |

These maxima include the failed rows. They also take `max_rel` over elements whose expected value is close to zero. For example, a mass-matrix test that passed through atol logs `max_rel` 17.7, and an inverse-dynamics test that passed logs 5.6e14. As logged, `max_rel` cannot set a tier (see D9).

## Failing tests by cause

**D1. Crash in a backend op.** `JaxBackend.svd` on float32 aborts the process (probe). This is the same XLA check as the raw float32 full SVD and pinv. No suite caught it, because no test runs a float32 SVD on TPU.

**D2. Accuracy beyond the tier, production code: float64 pinv of a singular matrix.**
- Test: `test_pinv_float64_of_a_singular_jacobian_matches_numpy[space|body]`.
- The space-frame result is all NaN, and the body-frame result has entries up to -3.1e13 where NumPy gives -0.0135.
- Cause (expected before the run): `pinv` keeps NumPy's 1e-15 relative cutoff. On TPU the null singular value comes out at about 1e-8 of the largest, survives the cutoff, and is inverted.
- The NaN in the space-frame case is not yet explained.

**D3. Accuracy beyond the tier, production code: velocity-dependent dynamics.**
- Tests:
  - `test_core_math_matches_numpy_under_jax[velocity_quadratic_forces]`: rel 5.9e-2
  - `[inverse_dynamics]`: abs 1.3e-3
  - `[forward_dynamics]`: abs 9.6e-3
  - `test_inverse_dynamics_jacobian_nonzero_velocity`: abs 8.3e-4
- Cause: `_mass_matrix_derivatives` (`ManipulaPy/dynamics/cache.py`) takes central finite differences of the mass matrix with epsilon 1e-6. TPU's float64 error of about 1e-8, divided by that step, comes out near 1e-2.
- The zero-velocity golden tests pass at 2e-14, because the Coriolis term vanishes there.

**D4. NaN gradients at exactly zero rotation, production code.**
- Tests:
  - `test_matrix_log3_gradient_is_correct_near_the_identity[0.0]`
  - `test_matrix_log6_gradient_recovers_the_screw[0.0]`
  - `test_matrix_log6_translational_gradient_with_fixed_translation[0.0]`
  - `test_matrix_log6_translational_gradient_at_zero_is_exact`
  - `test_extrapolate_from_current_gradient_keeps_the_angular_part`
- All five are finite on CPU and all NaN on TPU.
- Likely cause, not yet confirmed: at the identity, the emulated float64 trace is not exactly 3. The exact-zero guard then misses, and the arccos derivative at 1 is infinite.

**D5. Accuracy beyond the tier, log gradients away from singularities.**
- Tests, with errors between 1.8e-5 and 9.9e-5 against the tier's 5e-6:
  - `test_jax_log_gradient_matches_finite_difference_in_smooth_interior[arbitrary-high]`
  - `test_matrix_log6_translational_gradient_in_the_exact_branch[0.1001]`
  - `[3.0]`
- FK is accurate to 5e-8 on TPU, while float64 matmul reaches 1e-15. This suggests float64 transcendentals carry only about 1e-8 relative accuracy on TPU, and arccos-based logs amplify that error.
- To find out: whether a formulation such as atan2 removes the amplification, or whether this is TPU float64's own accuracy and so belongs in the tier.

**D6. Possible test artefact: IK equality.**
- Tests: `test_iterative_inverse_kinematics_runs_under_jax` and `_weighted_twist_scales_both_halves`.
- They differ from the NumPy IK by 7.6e-7 abs (2.5e-6 rel).
- Both solvers stop at the solver's tolerance, so they are expected to agree only to within it. To check: the tolerances these tests use.

**D7. Half-turn IK branch.**
- Test: `test_iterative_inverse_kinematics_exact_half_turn_branch[axis0]` differs by 0.30 rad.
- At an exact half-turn, TPU noise can select the other branch. To check: whether both branches reach the target pose (the test should then compare poses) or the branch choice is unstable (a production fix).

**D8. Driver.** The driver-copy line prints `cannot compare ... (name '__file__' is not defined)`, because `colab run` executes the script without `__file__`.

**D9. Driver and helper metric.** `max_rel` must exclude elements that pass through atol, or the log must record the smallest rtol that would pass. Without that, Task 13's rule has no usable input.

**D10. Torch on the TPU host.**
- The gradients suite deselects the 7 `cross_framework` tests. Codex rated that a spec violation, and the ruling now restores them.
- On this host, `torch-tpu 0.2.0` requires `libtpu>=0.0.50`, `jax[tpu]` installs 0.0.48.1, and PyTorch does not import.
- To restore the tests, the driver must make CPU torch importable next to jax[tpu].

## Not a finding

- The 900 s Colab timeout did not cut the run.
- The suites took about 6 minutes in total: contract 88 s, freeze 3 s, call sites 111 s, gradients 145 s. On top of that come the install and the 23 probe processes.
