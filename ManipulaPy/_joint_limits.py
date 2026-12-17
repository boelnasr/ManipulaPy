# SPDX-License-Identifier: AGPL-3.0-or-later
"""Joint-stop projection shared by controllers and trajectory integration."""


def _stop_velocity(backend, q, v, lower, upper):
    """Remove only motion into a joint stop, leaving inward motion free."""
    outward = ((q <= lower) & (v < 0)) | ((q >= upper) & (v > 0))
    return backend.where(outward, backend.asarray(0, dtype=v.dtype), v)
