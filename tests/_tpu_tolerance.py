# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-platform tolerances for the TPU accuracy tiers.

On CPU and GPU every test keeps the tolerance it already has. On a TPU the
float64 results carry a documented, weaker accuracy, so a test names a tier and
the helper widens its tolerance there. It never tightens one.

A test belongs to a tier because of the inputs it uses, never because it
failed on TPU:

* ``standard``: well-conditioned kinematics, Jacobians, dynamics,
  ``inv``/``solve``/``pinv`` and IK results (``cond(J) < ILL_CONDITIONED``).
* ``log_grad``: SO(3)/SE(3) log/exp and autodiff output (``jacrev``, ``grad``)
  away from the singular angles below.
* ``near_singular``: a rotation angle within ``SMALL_ANGLE`` of 0 or
  ``NEAR_PI`` of pi, half-turn IK branches, or ``cond(J) >= ILL_CONDITIONED``.

The tier numbers come from the complete TPU v5e run (a57cedb, every row
passed). Only rows where the tier's own pair was the applied tolerance measure
it. Each such row is judged by the criterion it passed on (relative or absolute
error, whichever had the larger margin). A tier's rtol is the smallest
{1, 2, 5} x 10^k that is at least 5x the worst relative error so judged, and
likewise its atol, but never tighter than the provisional pair: one run is the
only evidence. Worst measured errors (relative / absolute): standard 9.6e-8 /
3.0e-8, log_grad 2.2e-7 / 2.6e-6, near_singular 1.3e-7 / 1.9e-5. See the
Backends user guide (``docs/source/user_guide/Backends.rst``) for the published
contract.

Set ``MANIPULAPY_TOLERANCE_LOG`` to a file path to append one JSON line per
:func:`assert_close` call with the measured error, so the run can set the tiers.
``max_abs`` covers every element and ``max_rel`` only the elements above the
applied ``atol`` (see :func:`_measure`), so near-zero expected values that
pass through ``atol`` do not dominate ``max_rel``.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

# (rtol, atol), set from the v5e run as the module docstring describes. The
# provisional pairs were (1e-6, 1e-7), (5e-6, 5e-6) and (1e-4, 1e-4).
TIERS: dict[str, tuple[float, float]] = {
    "standard": (1e-6, 2e-7),
    "log_grad": (5e-6, 2e-5),
    "near_singular": (1e-4, 1e-4),
}

SMALL_ANGLE = 1e-4  # rad, distance from 0
NEAR_PI = 1e-3  # rad, distance from pi
ILL_CONDITIONED = 1e4  # cond(J)


def on_tpu() -> bool:
    """Return True only when an already-imported JAX runs on a TPU.

    It never imports JAX, so CPU-only and NumPy-only runs stay unaffected.
    """
    jax = sys.modules.get("jax")
    return jax is not None and jax.default_backend() == "tpu"


def log_tier(angle: float) -> str:
    """Tier for a log/exp test whose rotation angle is ``angle`` (rad)."""
    if abs(angle) <= SMALL_ANGLE or abs(np.pi - abs(angle)) <= NEAR_PI:
        return "near_singular"
    return "log_grad"


def cond_tier(cond: float) -> str:
    """Tier for a test whose Jacobian has condition number ``cond``."""
    return "near_singular" if cond >= ILL_CONDITIONED else "standard"


def tolerance(tier: str, *, rtol: float, atol: float) -> dict[str, float]:
    """Return the effective ``rtol``/``atol``; on TPU never tighter than given."""
    if tier not in TIERS:
        raise ValueError(f"unknown tolerance tier: {tier!r}")
    if not on_tpu():
        return {"rtol": rtol, "atol": atol}
    tier_rtol, tier_atol = TIERS[tier]
    return {"rtol": max(rtol, tier_rtol), "atol": max(atol, tier_atol)}


def _measure(
    actual: np.ndarray, desired: np.ndarray, atol: float
) -> tuple[float | None, float | None]:
    """Return ``(max_abs, max_rel)``, or ``(None, None)`` if not measurable.

    ``max_abs`` is taken over every element. ``max_rel`` is taken only over
    elements whose ``|desired|`` exceeds ``atol``, the absolute tolerance the
    assertion applied: an element at or below it is judged by ``max_abs``
    alone, and a near-zero ``desired`` would otherwise dominate ``max_rel``.
    With no such element ``max_rel`` is 0.0.

    Bool and integer pairs are differenced as exact Python integers, so
    unsigned inputs neither wrap around nor lose precision above 2**53. Any
    other pair is promoted to at least float64. Shapes that cannot broadcast
    (or non-numeric data) give ``None``: the assertion outcome stays NumPy's.
    """
    try:
        if actual.dtype.kind in "biu" and desired.dtype.kind in "biu":
            dtype = object
        else:
            dtype = np.result_type(actual, desired, np.float64)
        actual = actual.astype(dtype)
        desired = desired.astype(dtype)
        with np.errstate(invalid="ignore", divide="ignore"):
            diff = np.abs(actual - desired)
            if dtype is not object:
                # Equal infs, and the NaN pairs assert_allclose counts as
                # equal, pass the assertion: measure them as 0, not as the
                # NaN that inf - inf gives.
                matched = (actual == desired) | (np.isnan(actual) & np.isnan(desired))
                diff = np.where(matched, 0.0, diff)
            desired = np.broadcast_to(desired, diff.shape)
            above_atol = np.abs(desired) > atol
            max_abs = float(np.max(diff)) if diff.size else 0.0
            max_rel = (
                float(np.max(diff[above_atol] / np.abs(desired[above_atol])))
                if np.any(above_atol)
                else 0.0
            )
    except (TypeError, ValueError):
        return None, None
    return max_abs, max_rel


def _log_measurement(
    tier: str,
    actual: np.ndarray,
    desired: np.ndarray,
    tol: dict[str, float],
    passed: bool,
) -> None:
    path = os.environ.get("MANIPULAPY_TOLERANCE_LOG")
    if not path:
        return
    max_abs, max_rel = _measure(actual, desired, tol["atol"])
    entry = {
        "test": os.environ.get("PYTEST_CURRENT_TEST", "").removesuffix(" (call)"),
        "tier": tier,
        "max_abs": max_abs,
        "max_rel": max_rel,
        "rtol": tol["rtol"],
        "atol": tol["atol"],
        "passed": passed,
    }
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def assert_close(
    actual,
    desired,
    *,
    tier: str,
    rtol: float = 1e-7,
    atol: float = 0.0,
    err_msg: str = "",
) -> None:
    """``np.testing.assert_allclose`` with the tier's tolerance on TPU.

    The measured error is logged before any assertion error is raised.
    """
    actual = np.asarray(actual)
    desired = np.asarray(desired)
    tol = tolerance(tier, rtol=rtol, atol=atol)
    try:
        np.testing.assert_allclose(actual, desired, err_msg=err_msg, **tol)
    except AssertionError:
        _log_measurement(tier, actual, desired, tol, False)
        raise
    _log_measurement(tier, actual, desired, tol, True)
