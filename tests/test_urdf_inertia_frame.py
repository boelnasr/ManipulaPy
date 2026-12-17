#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
URDF-built dynamics must use each link's inertia about its centre of mass.

The URDF ``<inertial>`` element gives the rotational inertia about the CoM,
expressed in the inertial frame (``<origin xyz rpy>`` in the link frame), and
ManipulaPy places each dynamics body frame there (``Mlist_per_link``). A
planar 2R arm (both joints about z, gravity along -y) has a textbook closed
form, so the mass matrix, gravity torques and inverse dynamics are checked
against it. The "rotated" variant tilts the inertial frame with a non-zero
rpy and writes the same physical tensor expressed in that frame
(``R^T diag(ixx, iyy, izz) R``), so the closed form holds only if the
CoM-frame orientation is honoured.

Units: m, kg, kg*m^2, rad, rad/s, rad/s^2, N*m; gravity in m/s^2 (space
frame).

Copyright (c) 2025 Mohamed Aboelnasr
Licensed under the GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)
"""

import warnings
from typing import Dict, Optional, Tuple

import numpy as np
import pytest

from ManipulaPy.urdf_processor import URDFToSerialManipulator

# Link lengths (joint 1 -> joint 2, joint 2 -> tool), m.
L1, L2 = 0.6, 0.45
# CoM distance from each link's joint along the link's x axis, m.
LC1, LC2 = 0.25, 0.2
# Link masses, kg.
M1, M2 = 3.0, 2.0
# Principal inertia about each CoM, (ixx, iyy, izz) in the link axes, kg*m^2.
I1 = (0.004, 0.009, 0.011)
I2 = (0.002, 0.005, 0.006)
G0 = 9.81  # gravity magnitude, m/s^2, acting along -y

# Inertial-frame orientation (roll, pitch, yaw) of each link in the rotated
# variant, rad; tilts the z axis so the tensor gets every product term.
RPY1 = (0.4, -0.7, 1.1)
RPY2 = (-1.3, 0.5, -0.6)

CONFIGS = [
    (0.0, 0.0),
    (0.3, -0.7),
    (1.2, 2.1),
    (-2.5, 0.9),
    (np.pi / 2, np.pi),
]


def _rpy_matrix(rpy: Tuple[float, float, float]) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw rotation, ``Rz(yaw) Ry(pitch) Rx(roll)``."""
    r, p, y = rpy
    rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx


def _inertial_xml(
    lc: float,
    mass: float,
    principal: Tuple[float, float, float],
    rpy: Optional[Tuple[float, float, float]],
) -> str:
    """``<inertial>`` for a link whose CoM sits ``lc`` along its x axis.

    The tensor is written in the inertial frame: ``R^T diag(principal) R``
    with ``R`` the frame's rotation in the link frame (identity for no rpy).
    """
    R = np.eye(3) if rpy is None else _rpy_matrix(rpy)
    # Python floats: repr of np.float64 is "np.float64(...)" under NumPy 2.
    tensor = (R.T @ np.diag(principal) @ R).tolist()
    rpy_attr = "" if rpy is None else ' rpy="{!r} {!r} {!r}"'.format(*rpy)
    return (
        f'<inertial><origin xyz="{lc!r} 0 0"{rpy_attr}/>'
        f'<mass value="{mass!r}"/>'
        f'<inertia ixx="{tensor[0][0]!r}" ixy="{tensor[0][1]!r}" '
        f'ixz="{tensor[0][2]!r}" iyy="{tensor[1][1]!r}" '
        f'iyz="{tensor[1][2]!r}" izz="{tensor[2][2]!r}"/></inertial>'
    )


def _planar_2r_urdf(rotated: bool) -> str:
    rpy1, rpy2 = (RPY1, RPY2) if rotated else (None, None)
    return f"""<?xml version="1.0"?>
<robot name="planar_2r">
  <link name="base_link"/>
  <link name="link1">{_inertial_xml(LC1, M1, I1, rpy1)}</link>
  <link name="link2">{_inertial_xml(LC2, M2, I2, rpy2)}</link>
  <link name="tool"/>
  <joint name="j1" type="revolute">
    <parent link="base_link"/><child link="link1"/>
    <origin xyz="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3.2" upper="3.2" effort="100" velocity="10"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="link1"/><child link="link2"/>
    <origin xyz="{L1!r} 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3.2" upper="3.2" effort="100" velocity="10"/>
  </joint>
  <joint name="tool_mount" type="fixed">
    <parent link="link2"/><child link="tool"/>
    <origin xyz="{L2!r} 0 0"/>
  </joint>
</robot>
"""


def _closed_form(
    q: np.ndarray, dq: np.ndarray, ddq: np.ndarray
) -> Dict[str, np.ndarray]:
    """Planar 2R mass matrix, gravity torques and inverse dynamics.

    Izz is the inertia about each CoM about the joint axes (z); the x/y
    inertias do not enter because the angular velocity stays along z.
    """
    izz1, izz2 = I1[2], I2[2]
    c2, s2 = np.cos(q[1]), np.sin(q[1])
    m11 = izz1 + izz2 + M1 * LC1**2 + M2 * (L1**2 + LC2**2 + 2 * L1 * LC2 * c2)
    m12 = izz2 + M2 * (LC2**2 + L1 * LC2 * c2)
    m22 = izz2 + M2 * LC2**2
    mass = np.array([[m11, m12], [m12, m22]])
    grav = G0 * np.array(
        [
            (M1 * LC1 + M2 * L1) * np.cos(q[0]) + M2 * LC2 * np.cos(q[0] + q[1]),
            M2 * LC2 * np.cos(q[0] + q[1]),
        ]
    )
    h = M2 * L1 * LC2 * s2
    coriolis = np.array([-h * (2 * dq[0] * dq[1] + dq[1] ** 2), h * dq[0] ** 2])
    return {
        "mass_matrix": mass,
        "gravity_forces": grav,
        "inverse_dynamics": mass @ ddq + coriolis + grav,
    }


@pytest.fixture(scope="module", params=["aligned", "rotated"])
def dynamics(request, tmp_path_factory):
    path = tmp_path_factory.mktemp("urdf") / f"planar_2r_{request.param}.urdf"
    path.write_text(_planar_2r_urdf(rotated=request.param == "rotated"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return URDFToSerialManipulator(str(path), load_meshes=False).dynamics


GRAVITY = np.array([0.0, -G0, 0.0])


@pytest.mark.parametrize("q", CONFIGS)
def test_mass_matrix_matches_planar_2r_closed_form(dynamics, q):
    q = np.array(q)
    expected = _closed_form(q, np.zeros(2), np.zeros(2))["mass_matrix"]
    np.testing.assert_allclose(dynamics.mass_matrix(q), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("q", CONFIGS)
def test_gravity_forces_match_planar_2r_closed_form(dynamics, q):
    q = np.array(q)
    expected = _closed_form(q, np.zeros(2), np.zeros(2))["gravity_forces"]
    np.testing.assert_allclose(
        dynamics.gravity_forces(q, GRAVITY), expected, rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("q", CONFIGS)
def test_inverse_dynamics_matches_planar_2r_closed_form(dynamics, q):
    q = np.array(q)
    dq = np.array([0.8, -1.3])
    ddq = np.array([-0.4, 1.7])
    expected = _closed_form(q, dq, ddq)["inverse_dynamics"]
    tau = dynamics.inverse_dynamics(q, dq, ddq, GRAVITY, np.zeros(6))
    np.testing.assert_allclose(tau, expected, rtol=0, atol=1e-12)
