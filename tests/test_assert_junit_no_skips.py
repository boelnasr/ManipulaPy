# SPDX-License-Identifier: AGPL-3.0-or-later
"""CLI behaviour of scripts/assert_junit_no_skips.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "scripts" / "assert_junit_no_skips.py"


def _write_junit(tmp_path: Path, cases: int, *, skipped: bool = False) -> Path:
    """Write a pytest-style JUnit file with ``cases`` testcases."""
    body = "".join(f'<testcase classname="t" name="test_{i}"/>' for i in range(cases))
    if skipped:
        body += '<testcase classname="t" name="test_skip"><skipped/></testcase>'
    total = cases + int(skipped)
    path = tmp_path / "junit.xml"
    path.write_text(
        '<?xml version="1.0" encoding="utf-8"?><testsuites>'
        f'<testsuite name="pytest" tests="{total}" '
        f'skipped="{int(skipped)}">{body}</testsuite></testsuites>',
        encoding="utf-8",
    )
    return path


def _run(*args: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_matching_count_passes(tmp_path: Path) -> None:
    result = _run(_write_junit(tmp_path, 3), "--expected-tests", 3)
    assert result.returncode == 0, result.stderr


def test_fewer_tests_than_collected_fails(tmp_path: Path) -> None:
    result = _run(_write_junit(tmp_path, 3), "--expected-tests", 4)
    assert result.returncode == 1
    assert "reports 3 test(s), expected 4" in result.stderr


def test_skips_still_fail(tmp_path: Path) -> None:
    result = _run(_write_junit(tmp_path, 2, skipped=True))
    assert result.returncode == 1


def test_plain_usage_still_works(tmp_path: Path) -> None:
    result = _run(_write_junit(tmp_path, 2))
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "flag_args",
    [("--expected-tests=-1",), ("--expected-tests", "-1")],
    ids=["joined", "separate"],
)
def test_negative_count_is_a_usage_error(
    tmp_path: Path, flag_args: tuple[str, ...]
) -> None:
    result = _run(_write_junit(tmp_path, 2), *flag_args)
    assert result.returncode == 2
