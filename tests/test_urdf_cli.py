# SPDX-License-Identifier: AGPL-3.0-or-later
"""URDF validation CLI, file provenance and import diagnostics."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from ManipulaPy import ManipulaPy_data
from ManipulaPy.ManipulaPy_data import get_robot_urdf
from ManipulaPy.urdf import PhysicsValidationResult, URDF, validate_physics
from ManipulaPy.urdf.__main__ import main

FIXTURE = Path(__file__).parent / "urdf_fixtures" / "simple_arm.urdf"


def test_module_outputs_only_json_on_stdout():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ManipulaPy.urdf",
            str(FIXTURE),
            "--json",
            "--expected-mass",
            "1.8",
            "--fail-on-warning",
        ],
        text=True,
        capture_output=True,
        timeout=30,
        check=True,
    )
    report = json.loads(result.stdout)
    assert report["valid"] and report["total_mass"] == pytest.approx(1.8)
    assert report["issues"] == []


def test_warning_policy(capsys):
    args = [str(FIXTURE), "--expected-mass", "2", "--mass-tolerance", "0.05"]
    assert main(args) == 0
    assert "WARNING" in capsys.readouterr().out
    assert main([*args, "--fail-on-warning", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["issues"][0]["code"] == "mass_mismatch"


def test_mesh_check_can_be_skipped(tmp_path, capsys):
    path = tmp_path / "mesh.urdf"
    path.write_text(
        '<robot name="mesh"><link name="base"><visual><geometry>'
        '<mesh filename="absent.stl"/></geometry></visual></link></robot>'
    )
    args = [str(path), "--fail-on-warning"]
    assert main(args) == 1
    assert "absent.stl" in capsys.readouterr().out
    assert main([*args, "--skip-meshes"]) == 0


@pytest.mark.parametrize(
    "filename,xml",
    [
        ("absent.urdf", None),
        ("malformed.urdf", '<link name="base"/><link name="other"/>'),
        ("macro.xacro", '<robot name="macro"><link name="base"/></robot>'),
        (
            "macro.urdf",
            '<robot xmlns:xacro="http://www.ros.org/wiki/xacro"><xacro:arm/></robot>',
        ),
        (
            "current_namespace.urdf",
            '<robot xmlns:xacro="http://wiki.ros.org/xacro"><xacro:arm/></robot>',
        ),
    ],
)
def test_invalid_input_returns_json_error(tmp_path, filename, xml, capsys):
    path = tmp_path / filename
    if xml:
        path.write_text(xml, encoding="utf-8")
    assert main([str(path), "--json"]) == 2
    error = json.loads(capsys.readouterr().out)
    assert error["error"] and not error["valid"]


def test_unused_xacro_namespace_is_valid(tmp_path, capsys):
    """Expanded files often keep the declaration, e.g. the bundled iiwa14."""
    path = tmp_path / "expanded.urdf"
    path.write_text(
        '<robot name="expanded" xmlns:xacro="http://wiki.ros.org/xacro">'
        '<link name="base"/></robot>',
        encoding="utf-8",
    )
    assert main([str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["valid"]


@pytest.mark.parametrize("context", ["inertial", "joint"])
@pytest.mark.parametrize("xyz", ["0 1", "0 bad 1"])
def test_malformed_origin_is_never_silently_replaced(context, xyz):
    xml = FIXTURE.read_text(encoding="utf-8")
    start = xml.index("<origin", xml.index("<" + context))
    end = xml.index("/>", start)
    xml = xml[:start] + f'<origin xyz="{xyz}"' + xml[end:]
    with pytest.raises(ValueError, match=f"Invalid {context}"):
        URDF.from_xml_string(xml)


def test_bundled_data_status_and_strict_dynamics(tmp_path, capsys, monkeypatch):
    # No bundled file is incomplete, so mark one to test what the mark does.
    info = ManipulaPy_data.ROBOT_DATABASE["robotiq_2f_140"]
    monkeypatch.setitem(info, "mass_data_status", "incomplete")
    path = get_robot_urdf("robotiq_2f_140")
    assert main([path, "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["checks"]["dynamics"] == "FAIL"
    assert "incomplete_mass_data" in {i["code"] for i in report["issues"]}
    # A mimic-free tip still requires complete mass data.
    with pytest.raises(ValueError, match="not reliable"):
        URDF.load(path).to_manipulator_dynamics(
            tip_link="left_outer_finger", strict=True
        )

    estimate = validate_physics(URDF.load(get_robot_urdf("iiwa7")))
    assert isinstance(estimate, PhysicsValidationResult)
    assert estimate.dynamics_valid
    assert "estimated_mass_data" in {i.code for i in estimate.warnings}

    # A user model with identical file and robot names has independent data.
    other = tmp_path / Path(path).name
    other.write_text(
        FIXTURE.read_text(encoding="utf-8").replace("simple_arm", report["robot"])
    )
    assert not URDF.load(other).validate_physics().issues
