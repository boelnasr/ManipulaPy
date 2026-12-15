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


def host_scope_needed(backend) -> bool:
    """True for the CuPy backend, the only one whose small ops are slow.

    Torch (autograd) and JAX (tracing) must keep computing natively, and NumPy
    is already on the host, so the planner behaves as before for them.
    """
    return type(backend).__name__ == "CupyBackend"


@contextmanager
def host_compute():
    """Make NumPy the backend for the body, in this context only (CuPy only).

    A no-op for every other backend. The override is context-local, so other
    threads keep their own backend.
    """
    if host_scope_needed(get_backend()):
        with _local_backend("numpy"):
            yield
    else:
        yield


_MISSING = object()
_VIEW_CLASSES = {}


def _device_to_host(value, backend):
    """``value`` with device arrays (also inside lists/tuples) as NumPy."""
    if backend.is_backend_array(value):
        return backend.to_numpy(value)
    if isinstance(value, (list, tuple)):
        items = [_device_to_host(item, backend) for item in value]
        if any(new is not old for new, old in zip(items, value)):
            return type(value)(items)
    return value


def _host_copy(model, backend):
    """A shallow copy of ``model`` with device arrays as NumPy, or ``model``.

    A robot built while CuPy was active keeps device arrays (for example
    ``S_list``, or CuPy arrays inside the ``Glist`` / ``Mlist_per_link``
    lists), which NumPy cannot read implicitly. The caller's object is never
    modified; it is returned as is when it holds none.
    """
    if model is None:
        return None
    converted = {}
    for name, value in vars(model).items():
        new = _device_to_host(value, backend)
        if new is not value:
            converted[name] = new
    if not converted:
        return model
    clone = copy.copy(model)
    for name, value in converted.items():
        setattr(clone, name, value)
    return clone


def _planner_view(planner, dynamics, robot):
    """A throwaway view of ``planner`` that sees the host robot.

    The view's class has a no-op ``__del__``: the planner's finalizer cleans up
    GPU memory shared with the caller's planner, and must not run when the
    view is collected.
    """
    cls = type(planner)
    view_cls = _VIEW_CLASSES.get(cls)
    if view_cls is None:
        view_cls = type(
            cls.__name__,
            (cls,),
            {"__del__": lambda self: None, "__module__": cls.__module__},
        )
        _VIEW_CLASSES[cls] = view_cls
    view = object.__new__(view_cls)
    view.__dict__.update(planner.__dict__)
    view.dynamics = dynamics
    view.serial_manipulator = robot
    return view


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
        if not host_scope_needed(backend):
            return method(self, *args, **kwargs)
        args = tuple(_to_host(arg, backend) for arg in args)
        kwargs = {key: _to_host(arg, backend) for key, arg in kwargs.items()}
        dynamics = _host_copy(getattr(self, "dynamics", None), backend)
        robot = _host_copy(getattr(self, "serial_manipulator", None), backend)
        target = self
        if dynamics is not getattr(self, "dynamics", None) or robot is not getattr(
            self, "serial_manipulator", None
        ):
            # The path reads self.dynamics, so run it on a view of the planner
            # that sees the host robot; the caller's planner is not modified.
            target = _planner_view(self, dynamics, robot)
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
