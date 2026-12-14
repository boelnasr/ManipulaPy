#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
NumPy array backend - ManipulaPy

The default :class:`ArrayBackend` implementation. Every method is a thin
forward to the corresponding NumPy primitive, preserving NumPy semantics so
call sites can dispatch through the backend without behavioural change.

Copyright (c) 2025 Mohamed Aboelnasr

This file is part of ManipulaPy.

ManipulaPy is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

ManipulaPy is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with ManipulaPy. If not, see <https://www.gnu.org/licenses/>.
"""

from typing import Any, Optional, Tuple

import numpy as np

from .base import ArrayBackend


def _cross(a: Any, b: Any) -> Any:
    """np.cross with its pre-2.0 meaning for 2-component operands.

    NumPy 2.0 deprecated and NumPy 2.5 removed 2-component vectors in
    np.cross. Keep their old result on every NumPy version: a missing z
    component is 0, and two 2-vectors give the scalar z-component.

    The components use the old formulas, which drop every product with the
    missing z: padding it with 0 would turn ``0 * inf`` into NaN. Ufuncs,
    not scalar operators, keep integer wraparound silent, as it was.
    """
    a, b = np.asarray(a), np.asarray(b)
    la = a.shape[-1] if a.ndim else None
    lb = b.shape[-1] if b.ndim else None
    if 2 not in (la, lb) or la not in (2, 3) or lb not in (2, 3):
        return np.cross(a, b)
    dtype = np.result_type(a, b)
    a, b = a.astype(dtype, copy=False), b.astype(dtype, copy=False)
    mul = np.multiply
    z = np.subtract(mul(a[..., 0], b[..., 1]), mul(a[..., 1], b[..., 0]))
    if la == lb:
        return z
    if la == 2:
        x, y = mul(a[..., 1], b[..., 2]), np.negative(mul(a[..., 0], b[..., 2]))
    else:
        x, y = np.negative(mul(a[..., 2], b[..., 1])), mul(a[..., 2], b[..., 0])
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


class NumpyBackend(ArrayBackend):
    """Host-CPU backend backed by NumPy."""

    float32 = np.float32
    float64 = np.float64
    #: NumPy arrays are concrete host values, so value-keyed caches are valid.
    is_concrete = True
    #: Host-CPU backend: never routes to the GPU kernel path.
    gpu_capable = False

    def cache_token(self) -> Any:
        """Namespace cached arrays to this backend instance."""
        return self

    # -- construction ---------------------------------------------------
    def array(self, obj: Any, dtype: Optional[Any] = None) -> Any:
        return np.array(obj, dtype=dtype)

    def asarray(self, obj: Any, dtype: Optional[Any] = None) -> Any:
        return np.asarray(obj, dtype=dtype)

    def zeros(self, shape: Any, dtype: Optional[Any] = None) -> Any:
        return np.zeros(shape, dtype=dtype)

    def eye(self, n: int, dtype: Optional[Any] = None) -> Any:
        return np.eye(n, dtype=dtype)

    def stack(self, arrays: Any, axis: int = 0) -> Any:
        return np.stack(arrays, axis=axis)

    def concatenate(self, arrays: Any, axis: int = 0) -> Any:
        return np.concatenate(arrays, axis=axis)

    def diag(self, v: Any) -> Any:
        return np.diag(v)

    # -- linalg ---------------------------------------------------------
    def svd(self, a: Any, full_matrices: bool = False) -> Tuple[Any, Any, Any]:
        return np.linalg.svd(a, full_matrices=full_matrices)

    def svdvals(self, a: Any) -> Any:
        try:
            return np.linalg.svd(a, compute_uv=False)
        except np.linalg.LinAlgError:
            # NumPy >= 2.5.4 raises for any non-finite input. Before that, svd
            # worked per matrix: one holding inf but no NaN gave NaN singular
            # values, and the finite matrices of a batch kept theirs. Callers
            # rely on that (Singularity.condition_number reports it as an
            # infinite condition number, as np.linalg.cond still does). Keep
            # it so it does not change with the NumPy version; a NaN anywhere
            # raises on every version.
            a = np.asarray(a)
            # Below 2-D the error is about the shape, not the values: keep it.
            if a.ndim < 2 or np.isnan(a).any() or not np.isinf(a).any():
                raise
            # 1x1 probe: exactly the dtype svd would have returned.
            probe = np.linalg.svd(np.ones((1, 1), dtype=a.dtype), compute_uv=False)
            out = np.full(a.shape[:-2] + (min(a.shape[-2:]),), np.nan, probe.dtype)
            finite = ~np.isinf(a).any(axis=(-2, -1))
            if finite.any():
                out[finite] = np.linalg.svd(a[finite], compute_uv=False)
            return out

    def inv(self, a: Any) -> Any:
        return np.linalg.inv(a)

    def pinv(self, a: Any) -> Any:
        return np.linalg.pinv(a)

    def solve(self, a: Any, b: Any) -> Any:
        return np.linalg.solve(a, b)

    def norm(
        self, x: Any, ord: Optional[Any] = None, axis: Optional[Any] = None
    ) -> Any:
        return np.linalg.norm(x, ord=ord, axis=axis)

    def trace(self, a: Any) -> Any:
        return np.trace(a)

    # -- elementwise ----------------------------------------------------
    def sin(self, x: Any) -> Any:
        return np.sin(x)

    def cos(self, x: Any) -> Any:
        return np.cos(x)

    def sqrt(self, x: Any) -> Any:
        return np.sqrt(x)

    def arccos(self, x: Any) -> Any:
        return np.arccos(x)

    def arctan2(self, y: Any, x: Any) -> Any:
        return np.arctan2(y, x)

    def abs(self, x: Any) -> Any:
        return np.abs(x)

    def clip(self, x: Any, a_min: Any, a_max: Any) -> Any:
        return np.clip(x, a_min, a_max)

    def maximum(self, x1: Any, x2: Any) -> Any:
        return np.maximum(x1, x2)

    def minimum(self, x1: Any, x2: Any) -> Any:
        return np.minimum(x1, x2)

    def where(self, condition: Any, x: Any, y: Any) -> Any:
        return np.where(condition, x, y)

    def cross(self, a: Any, b: Any) -> Any:
        return _cross(a, b)

    def matmul(self, a: Any, b: Any) -> Any:
        return np.matmul(a, b)

    # -- reductions -----------------------------------------------------
    def sum(self, x: Any, axis: Optional[Any] = None) -> Any:
        return np.sum(x, axis=axis)

    def amax(self, x: Any, axis: Optional[Any] = None) -> Any:
        return np.amax(x, axis=axis)

    def amin(self, x: Any, axis: Optional[Any] = None) -> Any:
        return np.amin(x, axis=axis)

    def mean(self, x: Any, axis: Optional[Any] = None) -> Any:
        return np.mean(x, axis=axis)

    def argmax(self, x: Any, axis: Optional[Any] = None) -> Any:
        return np.argmax(x, axis=axis)

    def all(self, x: Any, axis: Optional[Any] = None) -> Any:
        return np.all(x, axis=axis)

    def any(self, x: Any, axis: Optional[Any] = None) -> Any:
        return np.any(x, axis=axis)

    def isfinite(self, x: Any) -> Any:
        return np.isfinite(x)

    # -- device ---------------------------------------------------------
    def to_device(self, x: Any) -> Any:
        return np.asarray(x)

    def to_numpy(self, x: Any) -> Any:
        return np.asarray(x)

    def ascontiguous(self, x: Any) -> Any:
        return np.ascontiguousarray(x)

    # -- predicate ------------------------------------------------------
    def is_backend_array(self, x: Any) -> bool:
        return isinstance(x, np.ndarray)
