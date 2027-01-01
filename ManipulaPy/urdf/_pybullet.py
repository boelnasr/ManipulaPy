#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
What PyBullet changes in, or leaves out of, a URDF file.

PyBullet gives every link without an ``<inertial>`` block 1 kg, also empty
frames such as ``tool0``. It also sets an inertia to zero when no rigid body can
have it, which is the case for Franka's own data of ``panda_link4``. It does not
report mimic joints, and does not look for the package of a ``package://`` mesh.
These helpers put the data of the URDF file back and find the meshes.

Copyright (c) 2025 Mohamed Aboelnasr
"""

import logging
import tempfile
import xml.etree.ElementTree as ET  # nosec B405  # types only, never parses
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from .parser import URDFParser
from .resolver import MESH_HINT, PackageResolver
from .types import Inertial, JointMimic

logger = logging.getLogger(__name__)


def find_file(
    filename: Union[str, Path], search_dir: Union[str, Path]
) -> Optional[Path]:
    """The file PyBullet loads for ``filename``, None if it is not found."""
    paths = [Path(filename), Path(search_dir) / filename]
    return next((p for p in paths if p.is_file()), None)


def _read(
    filename: Union[str, Path], search_dir: Union[str, Path]
) -> Optional[ET.Element]:
    """Root element of a URDF file, None if the file is not found."""
    path = find_file(filename, search_dir)
    if path is None:
        return None
    xml_string = path.read_text(encoding="utf-8")
    try:
        return URDFParser._safe_fromstring(xml_string)
    except ET.ParseError:
        return URDFParser._parse_with_recovery(xml_string)


def load_urdf(p: Any, filename: Union[str, Path], *args: Any, **kwargs: Any) -> int:
    """``p.loadURDF`` that finds ``package://`` meshes the way ``URDF.load`` does.

    PyBullet gets a temporary copy of the file with absolute mesh paths. A file
    without such meshes, or one that is not found as given, is passed on as it is.

    Args:
        p: The ``pybullet`` module.
        filename: Path of the URDF file.
        *args: Passed on to ``p.loadURDF``.
        **kwargs: Passed on to ``p.loadURDF``.

    Returns:
        Body id of the loaded robot.
    """
    try:
        return _load_urdf(p, filename, *args, **kwargs)
    except Exception:
        # PyBullet only says "Cannot load URDF file."
        logger.warning(
            "PyBullet could not load %r. If mesh files are missing: %s",
            str(filename),
            MESH_HINT,
        )
        raise


def _load_urdf(p: Any, filename: Union[str, Path], *args: Any, **kwargs: Any) -> int:
    path = Path(filename).resolve()
    root = _read(path, path.parent)
    meshes = [] if root is None else root.findall(".//mesh")
    if not any(m.get("filename", "").startswith("package://") for m in meshes):
        return p.loadURDF(str(filename), *args, **kwargs)
    resolver = PackageResolver.for_urdf(path)
    resolver.add_search_path(path.parent)
    for mesh in meshes:
        name = mesh.get("filename", "")
        found = resolver.resolve(name) if name.startswith("package://") else name
        if not Path(found).is_absolute():
            # PyBullet looks in the folders above the file, which the copy leaves.
            relative = name.replace("package://", "", 1)
            places = (folder / relative for folder in path.parents)
            found = str(next((f for f in places if f.is_file()), found))
        mesh.set("filename", found)
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / path.name
        ET.ElementTree(root).write(copy, encoding="utf-8", xml_declaration=True)
        return p.loadURDF(str(copy), *args, **kwargs)


def file_inertials(
    filename: Union[str, Path], search_dir: Union[str, Path]
) -> Dict[str, Optional[Inertial]]:
    """Inertial of every link in a URDF file, None where the file has none.

    Args:
        filename: Path of the URDF file.
        search_dir: Where to look when ``filename`` is not found as given, like
            ``pybullet.setAdditionalSearchPath``.

    Returns:
        Link name -> inertial; empty if the file is not found.
    """
    root = _read(filename, search_dir)
    if root is None:
        return {}
    return {
        link.get("name", ""): URDFParser._parse_inertial(link.find("inertial"))
        for link in root.findall("link")
    }


def file_mimics(
    filename: Union[str, Path], search_dir: Union[str, Path]
) -> Dict[str, Optional[JointMimic]]:
    """Mimic data of every joint in a URDF file; see :func:`file_inertials`."""
    root = _read(filename, search_dir)
    if root is None:
        return {}
    return {
        joint.get("name", ""): URDFParser._parse_joint_mimic(joint.find("mimic"))
        for joint in root.findall("joint")
    }


def restore_file_inertials(
    p: Any, robot_id: int, filename: Union[str, Path], search_dir: Union[str, Path]
) -> None:
    """Undo what PyBullet changes in the mass data of a loaded robot.

    Load the robot with ``URDF_USE_INERTIA_FROM_FILE``. Fixed links without mass
    data become weightless; moving ones keep PyBullet's 1 kg, because it cannot
    simulate them without mass. An inertia that PyBullet refused gets its
    diagonal back; its products of inertia cannot be set after loading.

    Args:
        p: The ``pybullet`` module.
        robot_id: Body id of the loaded robot.
        filename: The URDF file it was loaded from.
        search_dir: See :func:`file_inertials`.
    """
    inertials = file_inertials(filename, search_dir)
    if not inertials:
        return
    for i in range(p.getNumJoints(robot_id)):
        joint = p.getJointInfo(robot_id, i)
        name = joint[12].decode()
        if name not in inertials:
            continue
        inertial = inertials[name]
        if inertial is None:
            if joint[2] == p.JOINT_FIXED:
                p.changeDynamics(robot_id, i, mass=0, localInertiaDiagonal=[0, 0, 0])
            continue
        info = p.getDynamicsInfo(robot_id, i)
        if inertial.mass > 0 and inertial.inertia.any() and not any(info[2]):
            # From the axes of the inertial origin to PyBullet's inertial axes.
            R = np.reshape(p.getMatrixFromQuaternion(info[4]), (3, 3)).T
            R = R @ inertial.origin.matrix[:3, :3]
            diagonal = np.diag(R @ inertial.inertia @ R.T)
            if (diagonal > 0).all():
                p.changeDynamics(robot_id, i, localInertiaDiagonal=list(diagonal))
