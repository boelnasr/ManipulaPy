#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Host (NumPy) execution scope for the planner's CPU paths - ManipulaPy.

The planner's CPU paths run many tiny operations (per-point rotations, per-step
dynamics). Under a GPU array backend each one is a device launch, which made
them 30-60x slower than on NumPy. These helpers run such a path on NumPy and
convert once, at its boundary, back to the array type the caller's backend
returns.
"""

import functools
from contextlib import contextmanager

from ..backend import get_backend, use_backend
from ..backend.numpy_backend import NumpyBackend


@contextmanager
def host_compute():
    """Make NumPy the active backend for the body, then restore the caller's.

    A no-op when the active backend already computes on the host with NumPy
    (including NumPy subclasses), so the default path pays nothing.

    The backend selection is process-wide, so concurrent threads see NumPy for
    the duration of the body.
    """
    if isinstance(get_backend(), NumpyBackend):
        yield
    else:
        with use_backend("numpy"):
            yield


@contextmanager
def _models_on_host(backend, *models):
    """Show the robot models' device arrays as NumPy arrays for the body.

    A robot built while a GPU backend was active keeps device arrays (for
    example ``S_list``), which NumPy cannot read implicitly. They are swapped
    for host copies for the body and restored afterwards, even on error.
    """
    swapped = []
    try:
        for model in models:
            if model is None:
                continue
            for name, value in vars(model).items():
                if backend.is_backend_array(value):
                    swapped.append((model, name, value))
                    setattr(model, name, backend.to_numpy(value))
        yield
    finally:
        for model, name, value in swapped:
            setattr(model, name, value)


def _to_host(value, backend):
    return backend.to_numpy(value) if backend.is_backend_array(value) else value


def _to_backend(value, backend):
    """Convert a path result (array, dict or tuple of arrays) to ``backend``."""
    if isinstance(value, dict):
        return {key: _to_backend(item, backend) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_to_backend(item, backend) for item in value)
    return backend.asarray(value)


def on_host(method):
    """Run a planner CPU-path method on NumPy; return the caller's array type.

    Array arguments are moved to the host once on entry and the result (an
    array, a dict of arrays, or a tuple of arrays) is converted back to the
    backend that was active on entry, so the return types do not change.
    """

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        backend = get_backend()
        if isinstance(backend, NumpyBackend):
            return method(self, *args, **kwargs)
        args = tuple(_to_host(arg, backend) for arg in args)
        kwargs = {key: _to_host(arg, backend) for key, arg in kwargs.items()}
        models = (
            getattr(self, "dynamics", None),
            getattr(self, "serial_manipulator", None),
        )
        with _models_on_host(backend, *models), host_compute():
            result = method(self, *args, **kwargs)
        return _to_backend(result, backend)

    return wrapper
