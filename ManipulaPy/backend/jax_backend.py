#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
JAX array backend - ManipulaPy

:class:`ArrayBackend` implementation backed by JAX. This module imports ``jax``
at the top level and therefore must never be imported eagerly: the backend
package registers it lazily behind an import probe (see
``ManipulaPy/backend/__init__.py``) so that ManipulaPy remains importable on
machines with only NumPy installed.

Like the Torch backend, JAX arrays can be traced values (``jax.jit`` /
``jax.grad`` tracers), so this backend reports ``is_concrete = False``: the
value-keyed caches (e.g. the mass-matrix cache) are gated off rather than keyed
on a host-synced value that a tracer cannot provide. ``gpu_capable = False``
keeps numeric work off the Numba CUDA kernel path regardless of the JAX
platform, which is a separate acceleration route. JAX arrays are immutable, so
every operation here allocates a new array; nothing is updated in place.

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

import functools
from typing import Any, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from .base import ArrayBackend

# JAX defaults every floating-point array to float32; ManipulaPy's numerics (and
# every float64 parity assertion against the NumPy backend) require float64, so
# x64 is enabled here, at import time, before this backend can build an array.
# This flips process-global JAX state: it affects all JAX code in the process,
# not just ManipulaPy's. It is set on import of this module -- which only
# happens when the 'jax' backend is actually requested -- and is not reverted.
jax.config.update("jax_enable_x64", True)


# --- NumPy dtype promotion bridge -------------------------------------------
# JAX has its own promotion lattice, which deliberately avoids widening to
# float64: ``int64 + float32 -> float32`` where NumPy gives ``float64``. Every
# multi-operand op therefore computes its result dtype with ``numpy.result_type``
# and casts the operands to it, so the answer matches the NumPy backend by
# construction. Casts are ``convert_element_type`` primitives, so they stay
# traceable and differentiable.
def _np_result_dtype(*operands: Any) -> "np.dtype":
    """NumPy's promoted dtype for ``operands`` (NEP 50 rules).

    Arrays (JAX or NumPy) contribute their dtype with strong semantics while
    Python scalars contribute weak-scalar semantics, exactly as NumPy sees the
    same operands. ``None`` operands (e.g. an omitted clip bound) are skipped.
    """
    np_args: List[Any] = []
    for op in operands:
        if op is None:
            continue
        if isinstance(op, (bool, int, float, complex)):
            np_args.append(op)
        elif hasattr(op, "dtype"):
            np_args.append(np.dtype(op.dtype))
        else:
            np_args.append(jnp.asarray(op).dtype)
    return np.result_type(*np_args)


def _is_complex(operand: Any) -> bool:
    """True if ``operand`` carries a complex dtype."""
    dtype = getattr(operand, "dtype", None)
    return dtype is not None and np.issubdtype(np.dtype(dtype), np.complexfloating)


def _np_inexact_dtype(*operands: Any) -> "np.dtype":
    """Dtype NumPy's transcendental ufuncs produce for ``operands``.

    NumPy promotes integer/boolean input to a *width-dependent* float
    (bool/int8/uint8 -> float16, int16/uint16 -> float32, int32/int64 ->
    float64), which ``np.result_type(..., float16)`` reproduces exactly; JAX
    would instead send every narrow integer to float32. Floating and complex
    input passes through unchanged, so a float32 input keeps its precision.
    """
    return np.result_type(_np_result_dtype(*operands), np.float16)


def _on_tpu() -> bool:
    """True when JAX's default backend is a TPU."""
    return jax.default_backend() == "tpu"


def _matmul_without_s64_dot(a: Any, b: Any) -> Any:
    """``np.matmul`` for 64-bit integer operands without an s64 ``dot_general``.

    XLA:TPU rewrites elementwise s64 ops but not an s64 ``dot_general``, so the
    product is built from an elementwise multiply and a sum. Wrapping integer
    arithmetic is associative modulo 2**64, so the result is bit-identical to
    NumPy's, overflow included.

    Memory: the product materialises an ``(..., m, k, n)`` intermediate (``k``
    times the size of the output) before the sum, unlike a fused ``dot``.
    """
    if a.ndim == 0 or b.ndim == 0:
        raise ValueError("matmul does not support scalar operands")
    # Check the contraction axis up front: the elementwise multiply below would
    # otherwise broadcast a size-1 axis and silently accept malformed shapes.
    # TypeError matches what jnp.matmul raises for the same mismatch.
    k_a, k_b = a.shape[-1], b.shape[0 if b.ndim == 1 else -2]
    if k_a != k_b:
        raise TypeError(
            "matmul requires contracting dimensions to have the same shape, "
            f"got {k_a} and {k_b}"
        )
    try:
        np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    except ValueError:
        # jnp.matmul reports unbroadcastable batch dimensions as ValueError;
        # the multiply below would raise TypeError instead.
        raise ValueError(
            f"Incompatible shapes for matmul arguments: {a.shape} and {b.shape}"
        ) from None
    a2 = a[None, :] if a.ndim == 1 else a  # NumPy's 1-D promotion
    b2 = b[:, None] if b.ndim == 1 else b
    out = jnp.sum(a2[..., :, :, None] * b2[..., None, :, :], axis=-2)
    if a.ndim == 1:
        out = out[..., 0, :]
    if b.ndim == 1:
        out = out[..., 0]
    return out


# --- SVD and pinv on TPU ----------------------------------------------------
# XLA:TPU's SVD runs QR, then QDWH (the polar decomposition R = U_p H), then a
# Jacobi eigh of H. A Jacobian with an exactly zero row gives H a zero
# diagonal, which disables the Jacobi's tiny-off-diagonal guard
# (|h_pq| <= 0.1 * float32_eps * min(|h_pp|, |h_qq|)); a later rotation's
# tau**2 then leaves float32's exponent range, which TPU float64 shares, and
# the SVD returns NaN. The route below runs the same three steps through public
# jax.lax.linalg calls but hands eigh H + shift * I. Every diagonal of a matrix
# orthogonally similar to that is at least the shift, so the guard stays live
# and |tau| stays below about 4e15. Subtracting the shift from the eigenvalues
# afterwards is exact up to its rounding, at most eps * shift.
_TPU_EIGH_SHIFT = 1e-8  # times max|H|
# pinv on TPU also zeroes singular values up to this fraction of the largest.
# A Jacobian built on the TPU carries FK-level float64 error (~3e-8), which
# lifts a structural null singular value to ~1e-8..5e-8 of the largest; NumPy's
# 1e-15 cutoff would invert it. A matrix with cond < 1e7 loses nothing.
_TPU_PINV_RTOL_FLOOR = 1e-7


def _tpu_svd_input(a: Any) -> bool:
    """True if ``a`` takes the TPU SVD route.

    That is a non-empty float32 or float64 matrix, or stack of matrices, while
    JAX runs on a TPU. Anything else keeps ``jnp.linalg``'s own handling.
    """
    return (
        _on_tpu()
        and a.dtype in (jnp.float32, jnp.float64)
        and a.ndim >= 2
        and 0 not in a.shape[-2:]
    )


def _tpu_svd_matrix(a: Any, full_matrices: bool, compute_uv: bool) -> Any:
    """SVD of one float64 matrix from QR, QDWH and a shifted eigh (see above)."""
    flip = a.shape[0] < a.shape[1]
    x = a.T if flip else a
    n = x.shape[1]
    q, r = jax.lax.linalg.qr(x, full_matrices=full_matrices)
    q, q_null, r = q[:, :n], q[:, n:], r[:n]
    u_p, h, _, _ = jax.lax.linalg.qdwh(r, is_hermitian=False, max_iterations=10)
    shift = _TPU_EIGH_SHIFT * jnp.max(jnp.abs(h))
    v, w = jax.lax.linalg.eigh(
        h + shift * jnp.eye(n, dtype=h.dtype), sort_eigenvalues=False
    )
    order = jnp.argsort(w, descending=True)
    # Singular values are >= 0; eigh can put a null value just below the shift.
    # A non-finite input gives NaN results, as XLA:TPU's own SVD does.
    finite = jnp.all(jnp.isfinite(x))
    s = jnp.where(finite, jnp.maximum(w[order] - shift, 0.0), jnp.nan)
    if not compute_uv:
        return s
    # For a rank-deficient input QDWH returns a partial isometry, so U_p V has
    # a zero column. Re-orthonormalising it by QR (Nakatsukasa and Higham 2013,
    # section 5.5) is done for every input: JAX does it only when
    # s_min <= n * eps * s_max, and TPU rounding can lift a null value above it.
    v = v[:, order]
    qw, rw = jax.lax.linalg.qr(u_p @ v, full_matrices=False)
    u = jnp.concatenate([q @ (qw * jnp.where(jnp.diag(rw) >= 0, 1.0, -1.0)), q_null], 1)
    u, v = jnp.where(finite, u, jnp.nan), jnp.where(finite, v, jnp.nan)
    return (v, s, u.T) if flip else (u, s, v.T)


@functools.partial(jax.custom_jvp, nondiff_argnums=(1, 2))
def _tpu_svd(a: Any, full_matrices: bool, compute_uv: bool) -> Any:
    """``jnp.linalg.svd`` of float64 ``a`` with shape (..., M, N) on the TPU route.

    QDWH runs a ``while_loop``, which reverse mode cannot transpose, so the
    derivative is JAX's SVD JVP rule (``_tpu_svd_jvp``) rather than the steps'.
    """
    fn = functools.partial(
        _tpu_svd_matrix, full_matrices=full_matrices, compute_uv=compute_uv
    )
    for _ in range(a.ndim - 2):
        fn = jax.vmap(fn)
    return fn(a)


@_tpu_svd.defjvp
def _tpu_svd_jvp(
    full_matrices: bool, compute_uv: bool, primals: Any, tangents: Any
) -> Any:
    """``jax.lax.linalg``'s SVD JVP rule, for the real input the TPU accepts."""
    (a,), (da,) = primals, tangents
    if compute_uv and full_matrices:
        # The same limitation as JAX's own rule, on every platform.
        raise NotImplementedError(
            "Singular value decomposition JVP not implemented for full matrices"
        )
    u, s, vh = _tpu_svd(a, False, True)
    v = vh.mT
    ds_mat = u.mT @ da @ v
    ds = jnp.diagonal(ds_mat, axis1=-2, axis2=-1)
    if not compute_uv:
        return s, ds
    s_row = s[..., None, :]
    eye = jnp.eye(s.shape[-1], dtype=s.dtype)
    f = 1 / ((s_row + s_row.mT) * (s_row - s_row.mT) + eye) - eye
    dss = s_row * ds_mat
    sds = s_row.mT * ds_mat
    du = u @ (f * (dss + dss.mT))
    dv = v @ (f * (sds + sds.mT))
    m, n = a.shape[-2:]
    if m > n:
        dav = da @ v
        du = du + (dav - u @ (u.mT @ dav)) / s_row
    if n > m:
        dahu = da.mT @ u
        dv = dv + (dahu - v @ (vh @ dahu)) / s_row
    return (u, s, vh), (du, ds, dv.mT)


def _tpu_pinv_svd(a: Any, rtol: float) -> Tuple[Any, Any, Any, Any, Any]:
    """The route's ``u, s, vh`` of float64 ``a``, the kept mask and ``1/s``.

    pinv keeps the singular values above ``max(rtol, 1e-7) * s_max``; ``1/s``
    is 0 for the others. The 1e-7 floor (``_TPU_PINV_RTOL_FLOOR``) sits above
    the null singular value of a Jacobian built on the TPU.
    """
    u, s, vh = _tpu_svd(a, False, True)
    keep = s > max(rtol, _TPU_PINV_RTOL_FLOOR) * s[..., :1]
    return u, s, vh, keep, jnp.where(keep, 1.0 / jnp.where(keep, s, 1.0), 0.0)


@functools.partial(jax.custom_jvp, nondiff_argnums=(1,))
def _tpu_pinv(a: Any, rtol: float) -> Any:
    """Pseudo-inverse of float64 ``a`` from the TPU SVD route (``_tpu_pinv_svd``)."""
    u, _, vh, _, s_inv = _tpu_pinv_svd(a, rtol)
    return (vh.mT * s_inv[..., None, :]) @ u.mT


@_tpu_pinv.defjvp
def _tpu_pinv_jvp(rtol: float, primals: Any, tangents: Any) -> Any:
    """Derivative of the truncated pseudo-inverse ``V_k S_k^-1 U_k^T`` returned.

    The Golub-Pereyra rule ``jnp.linalg.pinv`` uses assumes the Moore-Penrose
    inverse, so it misses how ``da`` turns the kept singular vectors towards
    dropped ones whose singular value is nonzero, which the 1e-7 floor makes
    common. In the SVD basis, with ``dP = U^T da V`` and ``Y = V^T dpinv U``,
    ``Y_ab`` is ``-dP_ab / (s_a s_b)`` for two kept values,
    ``(dP_ba + q dP_ab) / (r**2 (1 - q**2))`` for a kept ``r`` and a dropped
    ``q * r``, and 0 for two dropped ones. Outside U's and V's span it is
    Golub-Pereyra's, which this equals when every dropped value is 0. The
    kept set changes only where a value crosses the cutoff, and pinv is not
    differentiable there.
    """
    (a,), (da,) = primals, tangents
    u, s, vh, keep, s_inv = _tpu_pinv_svd(a, rtol)
    v = vh.mT
    p = (v * s_inv[..., None, :]) @ u.mT
    dp = u.mT @ da @ v
    inv_a, inv_b = s_inv[..., :, None], s_inv[..., None, :]
    mixed = keep[..., :, None] != keep[..., None, :]
    # In a mixed pair only the kept value has a nonzero 1/s, and it is the
    # larger of the two.
    r_inv = jnp.maximum(inv_a, inv_b)
    q = jnp.where(mixed, jnp.minimum(s[..., :, None], s[..., None, :]) * r_inv, 0.0)
    y = jnp.where(
        mixed, (dp.mT + q * dp) * r_inv**2 / ((1 - q) * (1 + q)), -inv_a * dp * inv_b
    )
    dpinv = v @ y @ u.mT
    m, n = a.shape[-2:]
    if m > n:
        dpinv = dpinv + (p @ p.mT) @ (da.mT - (da.mT @ u) @ u.mT)
    if n > m:
        dpinv = dpinv + (da.mT - v @ (vh @ da.mT)) @ (p.mT @ p)
    return p, dpinv


class JaxBackend(ArrayBackend):
    """Backend backed by JAX arrays.

    Runs on whichever platform JAX selects by default (CPU unless a GPU/TPU
    jaxlib is installed). ``gpu_capable`` stays ``False`` regardless because the
    Numba CUDA kernel routing is a separate acceleration path.

    Every method funnels its operands through :meth:`asarray` first: JAX's
    operations reject Python lists and tuples outright ("requires ndarray or
    scalar arguments") and reject byte-swapped NumPy dtypes, whereas the backend
    contract mirrors NumPy and accepts any array-like.
    """

    float32 = jnp.float32
    float64 = jnp.float64
    #: JAX arrays may be ``jax.jit``/``jax.grad`` tracers, whose values are not
    #: host-readable, so value-keyed caches (e.g. the mass-matrix cache) must be
    #: bypassed rather than keyed on a host-synced value.
    is_concrete = False
    #: Never routes to the Numba CUDA kernel path, whatever platform JAX uses.
    gpu_capable = False

    def cache_token(self) -> Any:
        """Namespace cached arrays to this backend instance and JAX platform."""
        return (self, jax.default_backend())

    # -- promotion helpers ----------------------------------------------
    @staticmethod
    def _native_byteorder(obj: Any) -> Any:
        """Return NumPy input in native byte order, passing anything else through.

        JAX rejects a byte-swapped dtype outright ("Dtype >f8 is not a valid JAX
        array type") where NumPy operates on it happily, so such an array is
        converted before it reaches JAX.
        """
        if isinstance(obj, np.ndarray) and obj.dtype.byteorder not in ("=", "|"):
            return obj.astype(obj.dtype.newbyteorder("="))
        return obj

    def _promote(self, *operands: Any) -> List[Any]:
        """Return ``operands`` as arrays of their joint ``np.result_type``."""
        target = _np_result_dtype(*operands)
        return [self.asarray(op, dtype=target) for op in operands]

    def _numpy_fallback(self, np_func: Any, *operands: Any, **kwargs: Any) -> Any:
        """Run ``np_func`` on the host and convert the result back.

        JAX declines the handful of complex operations NumPy defines by
        lexicographic ``(real, imag)`` ordering: it truth-tests a complex value
        on its real part alone, and refuses to order complex values at all.
        Delegating those to NumPy gives parity by construction rather than by
        reimplementation, which is the same strategy the Torch backend uses for
        the dtypes Torch handles differently.

        Complex values bake into a trace and are never differentiated anywhere
        in ManipulaPy, so nothing is lost by leaving the accelerator here.
        """
        host = [np.asarray(op) if hasattr(op, "dtype") else op for op in operands]
        return self.asarray(np_func(*host, **kwargs))

    def _promote_float(self, x: Any) -> Any:
        """Promote integer/boolean input to ``float64`` to match NumPy.

        NumPy's ``mean`` and linear-algebra operations return ``float64`` for
        integer (or boolean) input, whereas JAX returns ``float32`` for every
        integer narrower than int64. Floating and complex input passes through
        unchanged, exactly as NumPy preserves it.
        """
        x = self.asarray(x)
        return x if jnp.issubdtype(x.dtype, jnp.inexact) else x.astype(jnp.float64)

    # -- construction ---------------------------------------------------
    @staticmethod
    def _reject_tpu_complex(obj: Any, dtype: Optional[Any] = None) -> None:
        """Reject complex values before JAX transfers them to a TPU.

        Complex device transfer is not part of the TPU contract and has
        hung on TPU runtimes instead of returning a useful unsupported-dtype
        error.  CPU and GPU behavior is deliberately unchanged; only a live
        TPU backend applies this fail-fast boundary.
        """
        if not _on_tpu():
            return
        obj_dtype = getattr(obj, "dtype", None)
        source_dtype = (
            np.dtype(obj_dtype) if obj_dtype is not None else np.asarray(obj).dtype
        )
        requested_dtype = np.dtype(dtype) if dtype is not None else None
        if np.issubdtype(source_dtype, np.complexfloating) or (
            requested_dtype is not None
            and np.issubdtype(requested_dtype, np.complexfloating)
        ):
            raise TypeError(
                "complex inputs are not supported by the ManipulaPy JAX "
                "backend on TPU; use real float32, float64, or int64 inputs"
            )

    def array(self, obj: Any, dtype: Optional[Any] = None) -> Any:
        self._reject_tpu_complex(obj, dtype)
        return jnp.array(self._native_byteorder(obj), dtype=dtype)

    def asarray(self, obj: Any, dtype: Optional[Any] = None) -> Any:
        self._reject_tpu_complex(obj, dtype)
        return jnp.asarray(self._native_byteorder(obj), dtype=dtype)

    def zeros(self, shape: Any, dtype: Optional[Any] = None) -> Any:
        return jnp.zeros(shape, dtype=dtype)

    def eye(self, n: int, dtype: Optional[Any] = None) -> Any:
        return jnp.eye(n, dtype=dtype)

    def stack(self, arrays: Any, axis: int = 0) -> Any:
        return jnp.stack(self._promote_operands(arrays), axis=axis)

    def concatenate(self, arrays: Any, axis: int = 0) -> Any:
        return jnp.concatenate(self._promote_operands(arrays), axis=axis)

    def _promote_operands(self, arrays: Any) -> Any:
        """Cast a stack/concatenate operand sequence to its joint dtype.

        np.stack/np.concatenate promote all inputs together (e.g. int64 + float32
        -> float64), whereas JAX would keep float32. An empty sequence is passed
        through so JAX raises its own "need at least one array" error.
        """
        arrays = list(arrays)
        if not arrays:
            return arrays
        return self._promote(*arrays)

    def diag(self, v: Any) -> Any:
        return jnp.diag(self.asarray(v))

    # -- linalg ---------------------------------------------------------
    def svd(self, a: Any, full_matrices: bool = False) -> Tuple[Any, Any, Any]:
        a = self._promote_float(a)
        if _tpu_svd_input(a):
            # XLA:TPU's own float64 SVD returns NaN for a Jacobian with a zero
            # row (see _tpu_svd_matrix), and it aborts compiling a float32 SVD
            # that returns U/V (``Check failed: buffer != nullptr`` in
            # TransposeFolding). Both dtypes take the float64 route, and
            # float32 gets NumPy's float32 dtypes back.
            u, s, vh = _tpu_svd(a.astype(jnp.float64), full_matrices, True)
            return u.astype(a.dtype), s.astype(a.dtype), vh.astype(a.dtype)
        return jnp.linalg.svd(a, full_matrices=full_matrices)

    def svdvals(self, a: Any) -> Any:
        a = self._promote_float(a)
        if _tpu_svd_input(a) and a.dtype == jnp.float64:
            # The float32 values-only SVD compiles on TPU and stays native.
            return _tpu_svd(a, False, False)
        return jnp.linalg.svd(a, compute_uv=False)

    def inv(self, a: Any) -> Any:
        return jnp.linalg.inv(self._promote_float(a))

    def pinv(self, a: Any) -> Any:
        """Pseudo-inverse with NumPy's cutoff, ``s <= 1e-15 * s_max`` zeroed.

        On TPU the cutoff is ``max(1e-15, 1e-7) * s_max``: float64 there is
        emulated, and a Jacobian built on the TPU carries FK-level error that
        lifts a structural null singular value to about 1e-8..5e-8 of the
        largest, which NumPy's cutoff would invert. Only a matrix with
        cond >= 1e7 can give a different result than NumPy's.
        """
        # np.linalg.pinv zeroes singular values <= rcond * largest_sv with a
        # default rcond of 1e-15. jnp.linalg.pinv's default rtol is larger
        # (max(M, N) * eps), so a small sv NumPy keeps would be zeroed instead;
        # pass the NumPy-compatible relative cutoff as rtol to match.
        a = self._promote_float(a)
        if _tpu_svd_input(a):
            # The float64 SVD route (see _tpu_svd_matrix). float32 takes it
            # too: XLA:TPU aborts compiling the float32 pinv (``Check failed:
            # buffer != nullptr`` in TransposeFolding), and computing in
            # float64 makes the float32 nextafter step below unnecessary.
            return _tpu_pinv(a.astype(jnp.float64), 1e-15).astype(a.dtype)
        rtol = 1e-15
        if a.dtype == jnp.float32:
            # NumPy evaluates ``s > rcond * max(s)`` in float64 even for float32
            # input, while JAX compares in the input precision. A float32
            # singular value landing exactly on the cutoff is therefore dropped
            # here but kept by NumPy; stepping the tolerance one ulp toward zero
            # restores the strict inequality NumPy effectively applies.
            rtol = float(np.nextafter(np.float32(1e-15), np.float32(0)))
        return jnp.linalg.pinv(a, rtol=rtol)

    def solve(self, a: Any, b: Any) -> Any:
        # Mixed precisions promote jointly by np.result_type (so e.g.
        # solve(float32, int64) -> float64 like NumPy), then integer/boolean
        # operands upcast to float64 as NumPy's solve does.
        a, b = self._promote(a, b)
        return jnp.linalg.solve(self._promote_float(a), self._promote_float(b))

    def norm(
        self, x: Any, ord: Optional[Any] = None, axis: Optional[Any] = None
    ) -> Any:
        return jnp.linalg.norm(self._promote_float(x), ord=ord, axis=axis)

    def trace(self, a: Any) -> Any:
        return jnp.trace(self.asarray(a))

    # -- elementwise ----------------------------------------------------
    def _transcendental(self, jnp_func: Any, x: Any) -> Any:
        """Apply a float-producing unary op, matching NumPy's dtype promotion."""
        return jnp_func(self.asarray(x, dtype=_np_inexact_dtype(x)))

    def sin(self, x: Any) -> Any:
        return self._transcendental(jnp.sin, x)

    def cos(self, x: Any) -> Any:
        return self._transcendental(jnp.cos, x)

    def sqrt(self, x: Any) -> Any:
        return self._transcendental(jnp.sqrt, x)

    def arccos(self, x: Any) -> Any:
        return self._transcendental(jnp.arccos, x)

    def arctan2(self, y: Any, x: Any) -> Any:
        # np.arctan2 promotes both operands jointly to a width-dependent float.
        target = _np_inexact_dtype(y, x)
        return jnp.arctan2(self.asarray(y, dtype=target), self.asarray(x, dtype=target))

    def abs(self, x: Any) -> Any:
        return jnp.abs(self.asarray(x))

    def clip(self, x: Any, a_min: Any, a_max: Any) -> Any:
        # JAX refuses to order complex values; NumPy clips them lexicographically.
        if _is_complex(x) or _is_complex(a_min) or _is_complex(a_max):
            return self._numpy_fallback(np.clip, x, a_min, a_max)
        # np.clip promotes by np.result_type(x, a_min, a_max): e.g. an int array
        # with a float32 bound -> float32, int64 with a Python float -> float64,
        # all-integer bounds keep the integer dtype. Python scalar bounds stay
        # weak, so clip(float32, -1.0, 1.0) keeps float32 like NumPy.
        target = _np_result_dtype(x, a_min, a_max)
        return jnp.clip(
            self.asarray(x, dtype=target),
            self._clip_bound(a_min, target),
            self._clip_bound(a_max, target),
        )

    def _clip_bound(self, bound: Any, dtype: "np.dtype") -> Any:
        """Cast a clip bound to ``dtype``; ``None`` (an open bound) passes through."""
        return None if bound is None else self.asarray(bound, dtype=dtype)

    def maximum(self, x1: Any, x2: Any) -> Any:
        return jnp.maximum(*self._promote(x1, x2))

    def minimum(self, x1: Any, x2: Any) -> Any:
        return jnp.minimum(*self._promote(x1, x2))

    def where(self, condition: Any, x: Any, y: Any) -> Any:
        # np.where promotes x/y but not the condition, whose dtype is left alone
        # so a numeric condition is truth-tested exactly as NumPy does.
        return jnp.where(self.asarray(condition), *self._promote(x, y))

    def cross(self, a: Any, b: Any) -> Any:
        # jax 0.12 (like NumPy 2.5) removed 2-component operands from
        # jnp.cross. Keep their old meaning on every JAX version, as
        # NumpyBackend.cross does: a missing z is 0, two 2-vectors give the
        # scalar z. Shapes are static, so this stays jit-traceable.
        a, b = self._promote(a, b)
        la = a.shape[-1] if a.ndim else None
        lb = b.shape[-1] if b.ndim else None
        if la == 2 and lb == 2:
            return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        if la == 2:
            a = jnp.concatenate([a, jnp.zeros_like(a[..., :1])], axis=-1)
        if lb == 2:
            b = jnp.concatenate([b, jnp.zeros_like(b[..., :1])], axis=-1)
        return jnp.cross(a, b)

    def matmul(self, a: Any, b: Any) -> Any:
        a, b = self._promote(a, b)
        if _on_tpu() and a.dtype.kind in "iu" and a.dtype.itemsize == 8:
            return _matmul_without_s64_dot(a, b)
        return jnp.matmul(a, b, precision=jax.lax.Precision.HIGHEST)

    # -- reductions -----------------------------------------------------
    def sum(self, x: Any, axis: Optional[Any] = None) -> Any:
        return jnp.sum(self.asarray(x), axis=axis)

    def amax(self, x: Any, axis: Optional[Any] = None) -> Any:
        return jnp.amax(self.asarray(x), axis=axis)

    def amin(self, x: Any, axis: Optional[Any] = None) -> Any:
        return jnp.amin(self.asarray(x), axis=axis)

    def mean(self, x: Any, axis: Optional[Any] = None) -> Any:
        return jnp.mean(self._promote_float(x), axis=axis)

    def argmax(self, x: Any, axis: Optional[Any] = None) -> Any:
        # NumPy orders complex values lexicographically by (real, imag); JAX
        # raises rather than ordering them at all.
        if _is_complex(x):
            return self._numpy_fallback(np.argmax, x, axis=axis)
        return jnp.argmax(self.asarray(x), axis=axis)

    def all(self, x: Any, axis: Optional[Any] = None) -> Any:
        # A complex value is truthy in NumPy when EITHER part is non-zero; JAX
        # tests the real part alone, so 1j would read as False.
        if _is_complex(x):
            return self._numpy_fallback(np.all, x, axis=axis)
        return jnp.all(self.asarray(x), axis=axis)

    def any(self, x: Any, axis: Optional[Any] = None) -> Any:
        if _is_complex(x):
            return self._numpy_fallback(np.any, x, axis=axis)
        return jnp.any(self.asarray(x), axis=axis)

    def isfinite(self, x: Any) -> Any:
        return jnp.isfinite(self.asarray(x))

    # -- device ---------------------------------------------------------
    def to_device(self, x: Any) -> Any:
        # Arrays are converted first: jax.device_put treats a list as a pytree
        # and would return a list of arrays instead of one array.
        return jax.device_put(self.asarray(x))

    def to_numpy(self, x: Any) -> Any:
        return np.asarray(x)

    def ascontiguous(self, x: Any) -> Any:
        # JAX arrays own a dense, contiguous buffer, so this is just conversion.
        return self.asarray(x)

    # -- predicate ------------------------------------------------------
    def is_backend_array(self, x: Any) -> bool:
        return isinstance(x, jax.Array)
