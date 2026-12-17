#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""XML hardening tests: entity payloads in URDF input must be refused."""

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from defusedxml import ElementTree as DefusedET

from ManipulaPy.urdf import URDF

FIXTURE = Path(__file__).parent / "urdf_fixtures" / "simple_arm.urdf"

BILLION_LAUGHS = """<?xml version="1.0"?>
<!DOCTYPE robot [
  <!ENTITY a "aaaaaaaaaa">
  <!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">
  <!ENTITY c "&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;">
  <!ENTITY d "&c;&c;&c;&c;&c;&c;&c;&c;&c;&c;">
]>
<robot name="&d;"><link name="base"/></robot>
"""

EXTERNAL_ENTITY = """<?xml version="1.0"?>
<!DOCTYPE robot [ <!ENTITY xxe SYSTEM "file:///etc/passwd"> ]>
<robot name="&xxe;"><link name="base"/></robot>
"""


@pytest.mark.parametrize("payload", [BILLION_LAUGHS, EXTERNAL_ENTITY])
def test_entity_payload_rejected_not_recovered(payload, caplog):
    with pytest.raises(ValueError, match="Refusing unsafe URDF XML"):
        URDF.from_xml_string(payload)
    assert "attempting recovery" not in caplog.text


def test_bundled_urdf_still_parses():
    robot = URDF.from_xml_string(FIXTURE.read_text(encoding="utf-8"))
    assert robot.name


ENTITY_DOCTYPE = '<!DOCTYPE robot [ <!ENTITY a "b"> ]>'


def test_package_manifest_with_entity_is_rejected(tmp_path):
    from ManipulaPy.urdf.resolver import PackageResolver

    manifest = tmp_path / "package.xml"
    manifest.write_text(
        '<?xml version="1.0"?>\n'
        '<!DOCTYPE package [ <!ENTITY a "b"> ]>\n'
        "<package><name>demo_pkg</name></package>\n",
        encoding="utf-8",
    )
    assert PackageResolver._package_name_from_manifest(manifest) is None

    # Control: the same manifest without the DTD is accepted.
    manifest.write_text("<package><name>demo_pkg</name></package>", encoding="utf-8")
    assert PackageResolver._package_name_from_manifest(manifest) == "demo_pkg"


def test_junit_script_rejects_entity_declaration(tmp_path):
    script = Path(__file__).parent.parent / "scripts" / "assert_junit_no_skips.py"
    report = tmp_path / "junit.xml"
    report.write_text(
        '<?xml version="1.0"?>\n'
        '<!DOCTYPE testsuites [ <!ENTITY a "b"> ]>\n'
        '<testsuites><testsuite name="s" skipped="0"/></testsuites>\n',
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(script), str(report)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=60,
    )
    assert proc.returncode == 2
    assert "JUnit validation failed" in proc.stderr


def test_recovery_path_still_refuses_entities(monkeypatch, caplog):
    # Junk after the XML declaration makes the first parse fail with a plain
    # ParseError; once recovery strips line 1, the DTD is what remains.
    payload = f'<?xml version="1.0"?> junk\n{ENTITY_DOCTYPE}\n<robot name="x"/>\n'
    with pytest.raises(ET.ParseError):
        DefusedET.fromstring(payload)

    def _stdlib_parse(*args, **kwargs):
        raise AssertionError("stdlib ElementTree must never parse URDF input")

    for name in ("fromstring", "XML", "parse"):
        monkeypatch.setattr(ET, name, _stdlib_parse)

    with pytest.raises(ValueError, match="Refusing unsafe URDF XML"):
        URDF.from_xml_string(payload)
    assert "attempting recovery" in caplog.text
