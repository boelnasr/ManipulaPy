#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Host (NumPy) execution scope for the planner's CPU paths - ManipulaPy.

The planner's CPU paths run many tiny operations (per-point rotations, per-step
dynamics). Under a GPU array backend each one is a device launch, which made
them 30-60x slower than on NumPy. These helpers run such a path on NumPy and
convert once, at its boundary, back to the array type the caller's backend
returns.
"""

import copy
import functools
from contextlib import contextmanager

from ..backend import _local_backend, get_backend
from ..backend.numpy_backend import NumpyBackend


@contextmanager
def host_compute():
    """Make NumPy the active backend for the body, then restore the caller's.

    A no-op when the active backend already computes on the host with NumPy
    (including NumPy subclasses), so the default path pays nothing.

    The override is context-local, so other threads keep their own backend.
    """
    if isinstance(get_backend(), NumpyBackend):
        yield
    else:
        with _local_backend("numpy"):
            yield


_MISSING = object()


def _host_copy(model, backend):
    """A shallow copy of ``model`` with device arrays as NumPy, or ``model``.

    A robot built while a GPU backend was active keeps device arrays (for
    example ``S_list``), which NumPy cannot read implicitly. The caller's
    object is never modified; it is returned as is when it holds none.
    """
    if model is None:
        return None
    device = {
        name: value
        for name, value in vars(model).items()
        if backend.is_backend_array(value)
    }
    if not device:
        return model
    clone = copy.copy(model)
    for name, value in device.items():
        setattr(clone, name, backend.to_numpy(value))
    return clone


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
        dynamics = _host_copy(getattr(self, "dynamics", None), backend)
        robot = _host_copy(getattr(self, "serial_manipulator", None), backend)
        target = self
        if dynamics is not getattr(self, "dynamics", None) or robot is not getattr(
            self, "serial_manipulator", None
        ):
            # The path reads self.dynamics, so run it on a shallow copy of the
            # planner that sees the host robot; the shared planner is untouched.
            target = copy.copy(self)
            target.dynamics = dynamics
            target.serial_manipulator = robot
        try:
            with host_compute():
                result = method(target, *args, **kwargs)
        finally:
            if target is not self:
                # Keep what the path assigned on ``self`` (e.g. timing fields);
                # the shared dicts such as performance_stats are already shared.
                for name, value in vars(target).items():
                    if name not in ("dynamics", "serial_manipulator") and (
                        vars(self).get(name, _MISSING) is not value
                    ):
                        setattr(self, name, value)
        return _to_backend(result, backend)

    return wrapper
