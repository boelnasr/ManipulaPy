#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""URDF link graph must be a forest: reject two-parent links, cycles, dangling refs."""

import threading
import warnings
from pathlib import Path

import pytest

from ManipulaPy import ManipulaPy_data
from ManipulaPy.urdf import URDF

_J = (
    '<joint name="{n}" type="{t}"><parent link="{p}"/><child link="{c}"/>'
    '<axis xyz="0 0 1"/><limit lower="-3" upper="3" effort="1" velocity="1"/>'
    "</joint>"
)


def _urdf(links, joints):
    body = "".join(f'<link name="{n}"/>' for n in links)
    body += "".join(_J.format(n=n, t=t, p=p, c=c) for n, t, p, c in joints)
    return f'<?xml version="1.0"?><robot name="r">{body}</robot>'


def _load_within_10s(xml):
    outcome: list = []

    def run():
        try:
            outcome.append(URDF.from_xml_string(xml))
        except Exception as exc:  # reported below, not swallowed
            outcome.append(exc)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(timeout=10)
    assert not worker.is_alive(), "loading a bad link graph did not terminate"
    return outcome[0]


def test_valid_tree_loads():
    xml = _urdf(
        ["a", "b", "c"],
        [("j1", "revolute", "a", "b"), ("j2", "fixed", "b", "c")],
    )
    assert len(URDF.from_xml_string(xml).joints) == 2


def test_forest_still_loads_with_warning():
    xml = _urdf(
        ["a", "b", "c", "d"],
        [("j1", "revolute", "a", "b"), ("j2", "revolute", "c", "d")],
    )
    with pytest.warns(UserWarning, match="multiple roots"):
        URDF.from_xml_string(xml)


def test_link_with_two_parent_joints_raises():
    xml = _urdf(
        ["a", "b", "c"],
        [("j1", "revolute", "a", "c"), ("j2", "revolute", "b", "c")],
    )
    exc = _load_within_10s(xml)
    assert isinstance(exc, ValueError)
    assert "c" in str(exc) and "j1" in str(exc) and "j2" in str(exc)


def test_cycle_closing_onto_a_child_raises_as_non_tree():
    xml = _urdf(
        ["root", "a", "b", "c"],
        [
            ("j0", "revolute", "root", "a"),
            ("j1", "revolute", "a", "b"),
            ("j2", "fixed", "b", "c"),
            ("j3", "revolute", "c", "b"),
        ],
    )
    # b has two parents (j1, j3): caught as a non-tree before any walk.
    assert isinstance(_load_within_10s(xml), ValueError)


def test_detached_three_joint_cycle_raises_and_names_joints():
    # A real root exists, so the old "no root" check does not fire.
    xml = _urdf(
        ["root", "leaf", "a", "b", "c"],
        [
            ("j0", "revolute", "root", "leaf"),
            ("ja", "revolute", "a", "b"),
            ("jb", "fixed", "b", "c"),
            ("jc", "revolute", "c", "a"),
        ],
    )
    exc = _load_within_10s(xml)
    assert isinstance(exc, ValueError)
    assert "cycle" in str(exc)
    assert all(j in str(exc) for j in ("ja", "jb", "jc"))


def test_self_loop_joint_raises():
    xml = _urdf(
        ["root", "leaf", "a"],
        [("j0", "revolute", "root", "leaf"), ("js", "fixed", "a", "a")],
    )
    exc = _load_within_10s(xml)
    assert isinstance(exc, ValueError) and "js" in str(exc)


def test_joint_referencing_missing_link_raises():
    xml = _urdf(["a"], [("j1", "revolute", "a", "ghost")])
    exc = _load_within_10s(xml)
    assert isinstance(exc, ValueError)
    assert "ghost" in str(exc) and "j1" in str(exc)


def test_bundled_robots_still_load():
    root = Path(ManipulaPy_data.__file__).parent
    files = sorted(p for p in root.rglob("*.urdf") if "_source" not in p.parts)
    assert files, "no bundled URDFs found"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for path in files:
            URDF.load(str(path))
