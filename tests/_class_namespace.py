#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A class's namespace as its class body defines it, on every supported Python.

CPython 3.13 writes two names into the ``__dict__`` of every class built by a
``class`` statement, whatever the body says: ``__firstlineno__`` (the line the
statement starts on) and ``__static_attributes__`` (the names its methods assign
through ``self``). The restructure guards freeze ``vars(cls)`` exactly, so
without this every frozen class would differ between 3.12 and 3.13 although no
ManipulaPy code changed.

Only those two names are dropped, and only when the running interpreter adds
them: the set is probed on an empty class, so it is empty on 3.11 and 3.12. Any
other name added to or removed from a class body still changes the result.

Copyright (c) 2025 Mohamed Aboelnasr
Licensed under the GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)
"""

from typing import FrozenSet


class _Empty:
    pass


INTERPRETER_CLASS_ATTRIBUTES: FrozenSet[str] = frozenset(
    name
    for name in ("__firstlineno__", "__static_attributes__")
    if name in vars(_Empty)
)


def class_namespace(cls: type) -> FrozenSet[str]:
    """Names in ``vars(cls)``, without the ones the interpreter adds to every class."""
    return frozenset(vars(cls)) - INTERPRETER_CLASS_ATTRIBUTES
