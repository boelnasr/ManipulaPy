#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
PyBullet gives every link without an ``<inertial>`` block 1 kg, also empty
frames such as ``tool0``, and does not say so. These helpers undo that.

Copyright (c) 2025 Mohamed Aboelnasr
"""

import xml.etree.ElementTree as ET  # nosec B405  # types only, never parses
from pathlib import Path
from typing import Any, Set, Union

from .parser import URDFParser


def links_without_inertial(
    filename: Union[str, Path], search_dir: Union[str, Path]
) -> Set[str]:
    """Names of the links that have no ``<inertial>`` block in a URDF file.

    Args:
        filename: Path of the URDF file.
        search_dir: Where to look when ``filename`` is not found as given, like
            ``pybullet.setAdditionalSearchPath``.

    Returns:
        The link names; empty if the file is not found.
    """
    paths = [Path(filename), Path(search_dir) / filename]
    path = next((p for p in paths if p.is_file()), None)
    if path is None:
        return set()
    xml_string = path.read_text(encoding="utf-8")
    try:
        root = URDFParser._safe_fromstring(xml_string)
    except ET.ParseError:
        root = URDFParser._parse_with_recovery(xml_string)
    links = root.findall("link")
    return {k.get("name", "") for k in links if k.find("inertial") is None}


def remove_invented_masses(
    p: Any, robot_id: int, filename: Union[str, Path], search_dir: Union[str, Path]
) -> None:
    """Make the fixed links without mass data of a loaded robot weightless.

    Moving links keep PyBullet's 1 kg, because it cannot simulate them without
    mass.

    Args:
        p: The ``pybullet`` module.
        robot_id: Body id of the loaded robot.
        filename: The URDF file it was loaded from.
        search_dir: See :func:`links_without_inertial`.
    """
    no_data = links_without_inertial(filename, search_dir)
    if not no_data:
        return
    for i in range(p.getNumJoints(robot_id)):
        info = p.getJointInfo(robot_id, i)
        if info[2] == p.JOINT_FIXED and info[12].decode() in no_data:
            p.changeDynamics(robot_id, i, mass=0, localInertiaDiagonal=[0, 0, 0])
