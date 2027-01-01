#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
PyBullet-based URDF Visualization (not implemented)

Both functions are stubs that raise. Use ``trimesh_viz``.

Copyright (c) 2025 Mohamed Aboelnasr
"""

import time
from typing import TYPE_CHECKING, Dict, Optional, Union

import numpy as np

if TYPE_CHECKING:
    from ..core import URDF

try:
    import pybullet as p
    import pybullet_data

    PYBULLET_AVAILABLE = True
except ImportError:
    PYBULLET_AVAILABLE = False


def show_pybullet(
    urdf: "URDF",
    cfg: Optional[Union[np.ndarray, Dict[str, float]]] = None,
) -> None:
    """
    Not implemented: PyBullet needs the URDF file, which ``urdf`` does not keep.

    Raises:
        ImportError: pybullet is not installed.
        NotImplementedError: Always, otherwise.
    """
    if not PYBULLET_AVAILABLE:
        raise ImportError("pybullet is required for visualization")

    raise NotImplementedError(
        "PyBullet visualization is not implemented. "
        'Install trimesh and "pyglet<2" to see the robot.'
    )


def animate_pybullet(
    urdf: "URDF",
    cfg_trajectory: Union[Dict[str, np.ndarray], np.ndarray],
    loop_time: float = 3.0,
) -> None:
    """
    Not implemented: PyBullet needs the URDF file, which ``urdf`` does not keep.

    Raises:
        ImportError: pybullet is not installed.
        NotImplementedError: Always, otherwise.
    """
    if not PYBULLET_AVAILABLE:
        raise ImportError("pybullet is required for animation")

    raise NotImplementedError(
        "PyBullet animation is not implemented. "
        'Install trimesh and "pyglet<2" to see the robot.'
    )
