"""Static checks on the remote command of ``tpu-release.yml``."""

import re
from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/tpu-release.yml"


def _remote_command() -> str:
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = data["jobs"]["tpu-contract"]["steps"]
    run = next(s["run"] for s in steps if "fail-closed" in s.get("name", ""))
    match = re.search(r'--command="(.*)"\s*$', run, re.S)
    assert match, "remote --command not found"
    return match.group(1)


def test_driver_is_checked_out_at_release_sha_before_it_runs() -> None:
    cmd = _remote_command()
    checkout = cmd.index("-C /tmp/mp-driver checkout -q ${GITHUB_SHA}")
    assert checkout < cmd.index("python3 /tmp/mp-driver/scripts/")


def test_remote_command_is_strict_login_shell() -> None:
    cmd = _remote_command()
    assert cmd.startswith("bash -lc '")
    assert "set -euo pipefail" in cmd
