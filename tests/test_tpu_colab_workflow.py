"""Static checks on ``tpu-colab.yml``, the Colab TPU evidence route.

The workflow runs on a self-hosted runner that holds a Google credential, so
its triggers, on/off switch, fork guard and runner labels are pinned exactly
here. The
verdict step's shell script is executed against sample logs, so "only
``RESULT: PASS`` succeeds" is tested by behaviour, not by string matching.
"""

import os
import re
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
WORKFLOW = WORKFLOWS / "tpu-colab.yml"
JOB = "tpu-axes-passed"
RUN_STEP = "Run the TPU contract on a Colab TPU v5e"
VERDICT_STEP = "Require RESULT PASS"

# The switch the owner flips while the runner is online, as GPU_RUNNER_ENABLED
# is for the GPU jobs.
SWITCH = "vars.TPU_RUNNER_ENABLED == 'true'"
# The GPU jobs' guard in test.yml: a fork pull request's head repository
# differs from this one, so this repository's jobs skip it. It does not stop a
# fork's own workflow from targeting the runner; fork-run approval does.
FORK_GUARD = "github.event.pull_request.head.repo.full_name == github.repository"
EXPECTED_IF = (
    f"{SWITCH} && "
    "(github.event_name != 'pull_request' || "
    f"({FORK_GUARD} && "
    "contains(github.event.pull_request.labels.*.name, 'tpu') && "
    "(github.event.action != 'labeled' || github.event.label.name == 'tpu')))"
)
EXPECTED_SHA = (
    "${{ github.event_name == 'pull_request' && "
    "github.event.pull_request.head.sha || github.sha }}"
)
COLAB_COMMAND = (
    "colab --auth adc run --tpu v5e1 --timeout 900 "
    'scripts/run_tpu_contract_colab.py "$TESTED_SHA"'
)


def _workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _job() -> dict:
    return _workflow()["jobs"][JOB]


def _step(name: str) -> dict:
    matches = [s for s in _job()["steps"] if s.get("name") == name]
    assert len(matches) == 1, f"expected one step named {name!r}"
    return matches[0]


def _flat(text: str) -> str:
    """Join shell line continuations and collapse whitespace."""
    return " ".join(text.replace("\\\n", " ").split())


def test_triggers_are_exactly_the_decided_set() -> None:
    data = _workflow()
    # YAML 1.1 reads a bare `on` key as the boolean True.
    triggers = data.get("on", data.get(True))
    assert triggers == {
        "workflow_dispatch": None,
        "workflow_call": None,
        # main and the release tags: the release commit needs a TPU run for
        # tpu-release-gate.yml, as test.yml gives it a GPU run.
        "push": {"branches": ["main", "release/**"], "tags": ["v*.*.*"]},
        "pull_request": {"types": ["opened", "synchronize", "labeled"]},
    }


def test_fork_prs_are_excluded_and_prs_need_the_tpu_label() -> None:
    condition = " ".join(_job()["if"].split())
    assert FORK_GUARD in condition
    assert condition == EXPECTED_IF


def test_every_event_needs_the_on_off_switch() -> None:
    # The switch is a top-level conjunct, so no event, dispatch included, can
    # assign the job while it is off.
    condition = " ".join(_job()["if"].split())
    assert condition.startswith(f"{SWITCH} && (")
    assert condition.endswith(")")


def test_job_is_the_tpu_axes_passed_check_run() -> None:
    jobs = _workflow()["jobs"]
    assert list(jobs) == [JOB]
    assert jobs[JOB]["name"] == JOB


def test_job_runs_only_on_the_colab_tpu_runner() -> None:
    assert _job()["runs-on"] == ["self-hosted", "colab-tpu"]


def test_permissions_are_contents_read_only() -> None:
    assert _workflow()["permissions"] == {"contents": "read"}
    assert "permissions" not in _job()


def test_runs_for_one_ref_do_not_overlap() -> None:
    concurrency = _workflow()["concurrency"]
    assert "${{ github.ref }}" in concurrency["group"]
    assert concurrency["cancel-in-progress"] is False


def test_every_action_is_pinned_to_a_full_sha() -> None:
    uses = [s["uses"] for s in _job()["steps"] if "uses" in s]
    assert uses, "no `uses:` steps found"
    for ref in uses:
        assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", ref), ref


def test_no_github_secret_is_referenced() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert not re.search(r"\bsecrets\s*[.\[:]", text)


def test_pull_requests_test_their_head_commit_not_the_merge_commit() -> None:
    assert _job()["env"]["TESTED_SHA"] == EXPECTED_SHA
    checkout = _step("Checkout the tested commit")
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"]["ref"] == "${{ env.TESTED_SHA }}"
    assert COLAB_COMMAND in _flat(_step(RUN_STEP)["run"])


def test_colab_output_is_logged_and_uploaded_even_on_failure() -> None:
    log = _job()["env"]["LOG"]
    run = _flat(_step(RUN_STEP)["run"])
    assert re.search(r'2>&1 \| tee "\$LOG"', run)
    upload = _step("Upload the TPU log")
    assert upload["if"] == "always()"
    assert upload["uses"].startswith("actions/upload-artifact@")
    assert upload["with"]["path"] in (log, "${{ env.LOG }}")


def test_colab_is_stopped_with_sigint_before_the_job_times_out() -> None:
    # SIGINT lets colab's finally block release the TPU VM; the job timeout
    # would kill it outright.
    run = _flat(_step(RUN_STEP)["run"])
    match = re.search(r"timeout --signal=INT --kill-after=(\d+)m (\d+)m colab ", run)
    assert match, "colab is not wrapped in `timeout --signal=INT`"
    kill_after, limit = int(match.group(1)), int(match.group(2))
    assert limit + kill_after < _job()["timeout-minutes"]


def test_tpu_assignment_wait_fits_inside_the_stop():
    """A slow v5e assignment gets a long request timeout, still shorter
    than the SIGINT stop around colab run."""
    step = _step(RUN_STEP)
    wait_s = float(step["env"]["COLAB_CLI_REQUEST_TIMEOUT"])
    match = re.search(r"--kill-after=\d+m (\d+)m colab ", _flat(step["run"]))
    assert match, "colab is not wrapped in `timeout`"
    stop_s = int(match.group(1)) * 60
    measured_run_s = 37 * 60  # the full run at accc7b9, assignment included
    assert wait_s >= 15 * 60
    assert wait_s + measured_run_s - 8 * 60 < stop_s  # 8 min: that run's wait


def _verdict(tmp_path: Path, log_text: "str | None") -> int:
    step = _step(VERDICT_STEP)
    assert "continue-on-error" not in step and "if" not in step
    log = tmp_path / "tpu-colab.log"
    if log_text is not None:
        log.write_text(log_text, encoding="utf-8")
    env = {"LOG": str(log), "TESTED_SHA": "0" * 40, "PATH": os.environ["PATH"]}
    return subprocess.run(
        ["bash", "-c", step["run"]], env=env, capture_output=True, check=False
    ).returncode


def test_only_a_final_result_pass_line_passes_the_job(tmp_path: Path) -> None:
    assert "continue-on-error" not in _job()
    steps = [s.get("name") for s in _job()["steps"]]
    assert steps.index(VERDICT_STEP) > steps.index(RUN_STEP)
    passed = "Tested commit: x\nRESULT: PASS (contract, freeze, callsites, gradients)\n"
    assert _verdict(tmp_path, passed) == 0
    assert _verdict(tmp_path, "RESULT: FAIL (probe)\nRESULT: PASS (all)\n") == 0
    assert _verdict(tmp_path, passed + "[colab] Session terminated.\r\n") == 0
    assert _verdict(tmp_path, "RESULT: PASS (all)\nRESULT: FAIL (contract)\n") != 0
    assert _verdict(tmp_path, "RESULT: PARTIAL (passed: freeze; not run: x)\n") != 0
    assert _verdict(tmp_path, "RESULT: FAIL (clone)\n") != 0
    assert _verdict(tmp_path, "  RESULT: PASS (indented, not the driver)\n") != 0
    assert _verdict(tmp_path, "[colab] Creating session 'run-1'...\n") != 0
    assert _verdict(tmp_path, None) != 0


def test_publish_requires_both_release_gates() -> None:
    publish = yaml.safe_load((WORKFLOWS / "publish.yml").read_text(encoding="utf-8"))
    jobs = publish["jobs"]
    gate = jobs["tpu-release-gate"]
    assert gate["uses"] == "./.github/workflows/tpu-release-gate.yml"
    assert gate["permissions"] == {"checks": "read", "contents": "read"}
    assert set(jobs["publish"]["needs"]) == {
        "build",
        "gpu-release-gate",
        "tpu-release-gate",
    }
    # Each accelerator keeps its own gate, so neither reads the other's marker.
    gpu_gate = (WORKFLOWS / "gpu-release-gate.yml").read_text(encoding="utf-8")
    assert "tpu-axes-passed" not in gpu_gate
