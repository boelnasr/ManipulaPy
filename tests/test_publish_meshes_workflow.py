"""publish-meshes.yml uploads to PyPI: by hand, from main, with few rights."""

from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def _load(name):
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _actions(workflow, job):
    return {s["uses"] for s in workflow["jobs"][job]["steps"] if "uses" in s}


def test_only_a_person_starts_it_and_only_on_main():
    workflow = _load("publish-meshes.yml")

    # PyYAML reads the key "on" as True.
    assert list(workflow[True]) == ["workflow_dispatch"]
    for job in workflow["jobs"].values():
        assert job["if"] == "github.ref == 'refs/heads/main'"


def test_only_the_publish_job_can_publish():
    workflow = _load("publish-meshes.yml")
    build, publish = workflow["jobs"]["build"], workflow["jobs"]["publish"]

    assert workflow["permissions"] == {"contents": "read"}
    assert "permissions" not in build and "environment" not in build
    assert publish["permissions"] == {"id-token": "write"}
    assert publish["environment"]["name"] == "pypi-meshes"
    assert publish["needs"] == ["build"]


def test_actions_are_the_pinned_ones_of_publish_yml():
    ours, main = _load("publish-meshes.yml"), _load("publish.yml")

    for job in ("build", "publish"):
        assert _actions(ours, job) <= _actions(main, job)
