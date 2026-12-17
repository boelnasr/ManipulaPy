"""Checks on ``tpu-release-gate.yml``, the live-TPU evidence gate for publishing.

The gate counts a successful ``tpu-axes-passed`` check-run on the released
commit. Other GitHub Apps installed on the repository can post check-runs
under any name, so only the GitHub Actions app's run may count. The step's
shell script runs against canned API responses through a stand-in ``curl``.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "tpu-release-gate.yml"
JOB = "tpu-release-gate"
STEP = "Require tpu-axes-passed for the exact commit"
GITHUB_ACTIONS_APP_ID = 15368
CODERABBIT_APP_ID = 347564  # another app that posts check-runs on this repo


def _step() -> dict:
    job = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"][JOB]
    matches = [s for s in job["steps"] if s.get("name") == STEP]
    assert len(matches) == 1, f"expected one step named {STEP!r}"
    return matches[0]


def _check_run(name: str, conclusion: str, app_id: int) -> dict:
    return {"name": name, "conclusion": conclusion, "app": {"id": app_id}}


def _gate_exit_code(tmp_path: Path, check_runs: list) -> int:
    response = tmp_path / "check-runs.json"
    response.write_text(
        json.dumps({"total_count": len(check_runs), "check_runs": check_runs}),
        encoding="utf-8",
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    curl = bin_dir / "curl"
    curl.write_text(f'#!/bin/sh\ncat "{response}"\n', encoding="utf-8")
    curl.chmod(0o755)
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "GITHUB_TOKEN": "not-a-token",
        "GITHUB_REPOSITORY": "boelnasr/ManipulaPy",
        "GITHUB_SHA": "0" * 40,
    }
    # A step with no `shell:` runs as `bash -e {0}` on Linux runners.
    return subprocess.run(
        ["bash", "-e", "-c", _step()["run"]],
        env=env,
        capture_output=True,
        check=False,
    ).returncode


def test_the_gate_names_the_github_actions_app() -> None:
    run = _step()["run"]
    assert '.name == "tpu-axes-passed"' in run
    assert '.conclusion == "success"' in run
    assert f".app.id == {GITHUB_ACTIONS_APP_ID}" in run


ACTIONS_SUCCESS = _check_run("tpu-axes-passed", "success", GITHUB_ACTIONS_APP_ID)
OTHER_APP_SUCCESS = _check_run("tpu-axes-passed", "success", CODERABBIT_APP_ID)


@pytest.mark.skipif(shutil.which("jq") is None, reason="the gate's script uses jq")
@pytest.mark.parametrize(
    ("check_runs", "passes"),
    [
        ([ACTIONS_SUCCESS], True),
        ([OTHER_APP_SUCCESS, ACTIONS_SUCCESS], True),
        ([OTHER_APP_SUCCESS], False),
        ([_check_run("tpu-axes-passed", "failure", GITHUB_ACTIONS_APP_ID)], False),
        ([_check_run("tpu-axes-passed", "skipped", GITHUB_ACTIONS_APP_ID)], False),
        ([_check_run("gpu-axes-passed", "success", GITHUB_ACTIONS_APP_ID)], False),
        ([], False),
    ],
    ids=[
        "actions-success",
        "actions-success-beside-another-app",
        "other-app-only",
        "actions-failure",
        "actions-skipped",
        "other-check-name",
        "no-check-runs",
    ],
)
def test_only_a_successful_github_actions_run_passes(
    tmp_path: Path, check_runs: list, passes: bool
) -> None:
    assert (_gate_exit_code(tmp_path, check_runs) == 0) is passes
