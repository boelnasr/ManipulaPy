#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Platform checks shared by the numerical modules - ManipulaPy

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

import sys
from typing import Any


def _is_jax_on_tpu(backend: Any) -> bool:
    """True when ``backend`` is the JAX backend and JAX runs on a TPU.

    The JAX backend module is looked up rather than imported: an instance of
    its class can only exist once it is imported, and importing it here would
    fail on a NumPy-only install and flip JAX's process-global x64 switch in
    runs on other backends.
    """
    jax_backend = sys.modules.get("ManipulaPy.backend.jax_backend")
    return (
        jax_backend is not None
        and isinstance(backend, jax_backend.JaxBackend)
        and jax_backend._on_tpu()
    )
